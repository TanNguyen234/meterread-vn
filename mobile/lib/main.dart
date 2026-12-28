import 'dart:async';
import 'dart:convert';
import 'dart:io' show Platform;

import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:image/image.dart' as img;
import 'package:image_picker/image_picker.dart';

import 'ai/ctc_validator.dart';
import 'ai/frame_tracker.dart';
import 'ai/meter_ai_engine.dart';
import 'ai/quality_gate.dart';
import 'ai/yuv_converter.dart';
import 'models/field_models.dart';
import 'services/sync_service.dart';
import 'ui/field_theme.dart';
import 'ui/quad_overlay_painter.dart';
import 'ui/review_drawer.dart';
import 'ui/route_sheet.dart';

enum TorchPreference { off, on, auto }

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  SystemChrome.setPreferredOrientations([DeviceOrientation.portraitUp]);
  runApp(const MeterReadFieldApp());
}

class MeterReadFieldApp extends StatelessWidget {
  final bool enableLiveCamera;

  const MeterReadFieldApp({super.key, this.enableLiveCamera = true});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'MeterRead-VN Field',
      debugShowCheckedModeBanner: false,
      theme: FieldTheme.darkTheme(),
      home: FieldScannerPage(enableLiveCamera: enableLiveCamera),
    );
  }
}

class _UndoSnapshot {
  final MeterItem meter;
  final String prevStatus;
  final String? prevLatestReading;
  final int? prevLatestUsage;

  const _UndoSnapshot({
    required this.meter,
    required this.prevStatus,
    required this.prevLatestReading,
    required this.prevLatestUsage,
  });
}

class FieldScannerPage extends StatefulWidget {
  final bool enableLiveCamera;

  const FieldScannerPage({super.key, this.enableLiveCamera = true});

  @override
  State<FieldScannerPage> createState() => _FieldScannerPageState();
}

class _FieldScannerPageState extends State<FieldScannerPage> with WidgetsBindingObserver {
  final MeterAiEngine _ai = MeterAiEngine();
  final SyncService _sync = SyncService();
  final ImagePicker _picker = ImagePicker();
  final FrameTracker _tracker = FrameTracker(requiredConsensus: 3, requiredAnomalyFrames: 2);

  List<RouteItem> _routes = defaultSeedRoutes();
  int _selectedRouteIdx = 0;
  List<MeterItem> _meters = defaultSeedMeters(1);
  MeterItem? _activeMeter;
  bool _backendOnline = false;

  // Camera state
  CameraController? _camCtrl;
  int _sensorOrientation = 90;
  bool _camReady = false;
  bool _camError = false;
  String? _camMessage;
  bool _streaming = false;
  bool _paused = false;
  bool _inferInFlight = false;
  int _lastFrameMs = 0;
  TorchPreference _torchPref = TorchPreference.auto;
  bool _torchHardwareOn = false;

  // Tap-to-focus visual feedback
  Offset? _focusTapPos;
  Timer? _focusTimer;

  // Live tracking HUD state
  TrackerOutput _hud = const TrackerOutput(
    phase: ScanPhase.searching,
    candidateReading: null,
    consensusCount: 0,
    requiredConsensus: 3,
    smoothedQuad: null,
    shouldEnableAutoTorch: false,
    shouldDisableAutoTorch: false,
    shouldOpenReview: false,
    canInspectNow: false,
    cueMessage: 'Đưa dãy bánh xe số vào khung',
    subHint: 'Đưa mặt đồng hồ song song với màn hình',
    flags: [],
  );
  EdgePrediction? _lastPred;
  int _frameImgW = 0;
  int _frameImgH = 0;
  int _lastLatencyMs = 0;
  int _lastDetMs = 0;
  int _lastRecMs = 0;
  double _lastLuma = 128;

  // Test Gallery mode
  Uint8List? _galleryBytes;
  bool _galleryBusy = false;

  // Undo banner after auto-lock
  _UndoSnapshot? _undoSnap;
  String? _undoBannerText;
  Timer? _undoTimer;
  bool _reviewSheetOpen = false;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _activeMeter = _meters.isNotEmpty ? _meters.first : null;
    _bootstrap();
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _undoTimer?.cancel();
    _focusTimer?.cancel();
    _stopStreamAndDisposeCamera();
    _ai.dispose();
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (!widget.enableLiveCamera) return;
    if (state == AppLifecycleState.inactive || state == AppLifecycleState.paused) {
      _stopStreamAndDisposeCamera();
    } else if (state == AppLifecycleState.resumed && _galleryBytes == null && !_reviewSheetOpen) {
      _initCamera();
    }
  }

  Future<void> _bootstrap() async {
    try {
      await _sync.init();
      await _ai.init();
      final (routes, online) = await _sync.fetchRoutes();
      final firstRouteId = routes.isNotEmpty ? routes.first.id : 1;
      final (meters, _) = await _sync.fetchMeters(firstRouteId);
      if (!mounted) return;
      setState(() {
        _routes = routes;
        _backendOnline = online;
        _meters = meters;
        _activeMeter ??= meters.isNotEmpty ? meters.first : null;
      });
    } catch (_) {}

    if (widget.enableLiveCamera && !kIsWeb && (Platform.isAndroid || Platform.isIOS)) {
      await _initCamera();
    } else {
      if (!mounted) return;
      setState(() {
        _camReady = false;
        _camMessage = 'Chế độ không có camera live — dùng nút Ảnh test';
      });
    }
  }

  Future<void> _initCamera() async {
    if (_camCtrl != null) return;
    try {
      final cams = await availableCameras();
      if (cams.isEmpty) {
        if (!mounted) return;
        setState(() {
          _camError = true;
          _camMessage = 'Không tìm thấy camera trên thiết bị';
        });
        return;
      }
      final backCam = cams.firstWhere(
        (c) => c.lensDirection == CameraLensDirection.back,
        orElse: () => cams.first,
      );
      _sensorOrientation = backCam.sensorOrientation;

      final ctrl = CameraController(
        backCam,
        ResolutionPreset.high,
        enableAudio: false,
        imageFormatGroup: Platform.isIOS ? ImageFormatGroup.bgra8888 : ImageFormatGroup.yuv420,
      );
      await ctrl.initialize();
      try {
        await ctrl.setFocusMode(FocusMode.auto);
      } catch (_) {}
      try {
        await ctrl.setExposureMode(ExposureMode.auto);
      } catch (_) {}
      await ctrl.setFlashMode(_torchPref == TorchPreference.on ? FlashMode.torch : FlashMode.off);

      if (!mounted) {
        await ctrl.dispose();
        return;
      }

      setState(() {
        _camCtrl = ctrl;
        _camReady = true;
        _camError = false;
        _camMessage = null;
        _torchHardwareOn = _torchPref == TorchPreference.on;
      });
      _tracker.syncTorchState(_torchHardwareOn);
      await _startImageStream();
    } on CameraException catch (e) {
      if (!mounted) return;
      setState(() {
        _camReady = false;
        _camError = true;
        _camMessage = e.code == 'CameraAccessDenied'
            ? 'Chưa có quyền Camera — cấp quyền để quét trực tiếp'
            : 'Lỗi mở Camera: ${e.description ?? e.code}';
      });
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _camReady = false;
        _camError = true;
        _camMessage = 'Không khởi động được Camera: $e';
      });
    }
  }

  Future<void> _stopStreamAndDisposeCamera() async {
    final ctrl = _camCtrl;
    _camCtrl = null;
    _streaming = false;
    _camReady = false;
    _torchHardwareOn = false;
    if (ctrl != null) {
      try {
        if (ctrl.value.isStreamingImages) {
          await ctrl.stopImageStream();
        }
      } catch (_) {}
      try {
        await ctrl.setFlashMode(FlashMode.off);
      } catch (_) {}
      try {
        await ctrl.dispose();
      } catch (_) {}
    }
  }

  Future<void> _startImageStream() async {
    final ctrl = _camCtrl;
    if (ctrl == null || !ctrl.value.isInitialized || _streaming) return;
    _streaming = true;
    await ctrl.startImageStream(_onCameraFrame);
  }

  Future<void> _onTapToFocus(TapUpDetails details, Size viewportSize) async {
    final ctrl = _camCtrl;
    if (ctrl == null || !ctrl.value.isInitialized || _galleryBytes != null) return;
    if (viewportSize.width <= 0 || viewportSize.height <= 0) return;

    final nx = (details.localPosition.dx / viewportSize.width).clamp(0.0, 1.0);
    final ny = (details.localPosition.dy / viewportSize.height).clamp(0.0, 1.0);
    final point = Offset(nx, ny);

    setState(() => _focusTapPos = details.localPosition);
    _focusTimer?.cancel();
    _focusTimer = Timer(const Duration(milliseconds: 900), () {
      if (!mounted) return;
      setState(() => _focusTapPos = null);
    });

    try {
      await ctrl.setFocusPoint(point);
      await ctrl.setFocusMode(FocusMode.auto);
    } catch (_) {}
    try {
      await ctrl.setExposurePoint(point);
      await ctrl.setExposureMode(ExposureMode.auto);
    } catch (_) {}
    HapticFeedback.selectionClick();
  }

  Future<void> _setHardwareTorch(bool turnOn) async {
    final ctrl = _camCtrl;
    if (ctrl == null || !ctrl.value.isInitialized) return;
    if (_torchHardwareOn == turnOn) return;
    try {
      await ctrl.setFlashMode(turnOn ? FlashMode.torch : FlashMode.off);
      _torchHardwareOn = turnOn;
      _tracker.syncTorchState(turnOn);
      if (mounted) setState(() {});
    } catch (_) {}
  }

  Future<void> _cycleTorch() async {
    final next = switch (_torchPref) {
      TorchPreference.off => TorchPreference.on,
      TorchPreference.on => TorchPreference.auto,
      TorchPreference.auto => TorchPreference.off,
    };
    setState(() => _torchPref = next);
    HapticFeedback.selectionClick();
    if (next == TorchPreference.on) {
      await _setHardwareTorch(true);
    } else if (next == TorchPreference.off) {
      await _setHardwareTorch(false);
    } else {
      _tracker.syncTorchState(_torchHardwareOn);
    }
  }

  Future<void> _onCameraFrame(CameraImage frame) async {
    if (_inferInFlight || _paused || _reviewSheetOpen || _galleryBytes != null) return;
    final meter = _activeMeter;
    if (meter == null) return;

    final nowMs = DateTime.now().millisecondsSinceEpoch;
    // Minimal 35ms breather after single-flight finishes so live tracking stays snappy
    if (nowMs - _lastFrameMs < 35) return;
    _lastFrameMs = nowMs;
    _inferInFlight = true;

    try {
      final q = evaluateCameraImageRoiQuality(
        frame,
        rotationDegrees: _sensorOrientation,
        darkThr: 45.0,
        blurThr: 65.0,
      );
      _lastLuma = q.meanLuma;

      if (!q.passed) {
        final out = _tracker.onQualityIssue(
          q,
          nowMs: nowMs,
          autoTorchEnabled: _torchPref == TorchPreference.auto,
        );
        if (out.shouldEnableAutoTorch) await _setHardwareTorch(true);
        if (out.shouldDisableAutoTorch) await _setHardwareTorch(false);
        if (!mounted) return;
        setState(() {
          _lastPred = null;
          _hud = out;
        });
        return;
      }

      if (!_ai.onDeviceReady) return;
      final pred = await _ai.predictCameraFrame(
        frame,
        rotationDegrees: _sensorOrientation,
        nDigits: meter.nDigits,
        prevReading: meter.prevReading,
        historyUsages: meter.historyUsages,
        requirePrev: true,
        enforceReticleGate: true,
        encodeStripPng: false,
      );

      if (!mounted || _paused || _reviewSheetOpen || _galleryBytes != null) return;

      final out = _tracker.onPrediction(
        validation: pred.validation,
        box: pred.box,
        quality: q,
        rot180: pred.rot180,
        nowMs: nowMs,
        autoTorchEnabled: _torchPref == TorchPreference.auto,
        alignmentIssue: pred.alignmentIssue,
      );

      if (out.shouldEnableAutoTorch) await _setHardwareTorch(true);
      if (out.shouldDisableAutoTorch) await _setHardwareTorch(false);

      setState(() {
        _lastPred = (pred.alignmentIssue != null || pred.box == null) ? null : pred;
        _frameImgW = pred.imageWidth;
        _frameImgH = pred.imageHeight;
        _lastLatencyMs = pred.elapsedMs;
        _lastDetMs = pred.detMs;
        _lastRecMs = pred.recMs;
        _hud = out;
      });

      // Live stream NEVER auto-opens ReviewDrawer; only clean 3-frame AUTO_ACCEPT auto-locks.
      if (out.phase == ScanPhase.consensusLocked && pred.validation.reading != null) {
        await _handleAutoLock(meter, pred, null);
      }
    } catch (_) {
      // Keep live stream resilient on rare native frame glitches
    } finally {
      _inferInFlight = false;
    }
  }

  Future<void> _handleAutoLock(MeterItem meter, EdgePrediction pred, Uint8List? origBytes) async {
    HapticFeedback.mediumImpact();
    SystemSound.play(SystemSoundType.click);

    final snap = _UndoSnapshot(
      meter: meter,
      prevStatus: meter.lastStatus,
      prevLatestReading: meter.latestReading,
      prevLatestUsage: meter.latestUsage,
    );
    final reading = pred.validation.reading!;
    final stripPng = pred.ensureStripPng();

    final payload = {
      'meter_id': meter.id,
      'route_id': meter.routeId,
      'meter_code': meter.code,
      'ai_reading': reading,
      'ai_int_reading': pred.validation.intReading,
      'ai_dec_reading': pred.validation.decReading,
      'human_label': null,
      'conf': pred.validation.conf,
      'orient_prob': pred.validation.orientProb,
      'rot180': pred.rot180,
      'status': pred.validation.status,
      'flags': pred.validation.flags,
      'confidence_tier': pred.validation.confidenceTier,
      'char_confs': pred.charConfs,
      'box': pred.box,
      'usage': pred.validation.usage,
      'reviewer_note': '',
      'image_base64': origBytes != null ? base64Encode(origBytes) : null,
      'strip_base64': stripPng != null ? base64Encode(stripPng) : null,
    };

    final synced = await _sync.submitOrQueue(payload);
    if (!mounted) return;

    setState(() {
      meter.lastStatus = pred.validation.status;
      meter.latestReading = reading;
      meter.latestUsage = pred.validation.usage;
      _undoSnap = snap;
      _undoBannerText =
          'Đã chốt ${meter.code}: $reading${pred.validation.usage != null ? " (${pred.validation.usage} m³)" : ""}${synced ? "" : " · Offline"}';
      _advanceToNextPending(meter.id);
    });

    _undoTimer?.cancel();
    _undoTimer = Timer(const Duration(seconds: 3), () {
      if (!mounted) return;
      setState(() {
        _undoSnap = null;
        _undoBannerText = null;
      });
    });
  }

  void _undoLastAutoLock() {
    final snap = _undoSnap;
    if (snap == null) return;
    _undoTimer?.cancel();
    setState(() {
      snap.meter.lastStatus = snap.prevStatus;
      snap.meter.latestReading = snap.prevLatestReading;
      snap.meter.latestUsage = snap.prevLatestUsage;
      _activeMeter = snap.meter;
      _undoSnap = null;
      _undoBannerText = null;
      _resetHud();
    });
  }

  Future<void> _openReviewDrawer(MeterItem meter, EdgePrediction pred, Uint8List? origBytes) async {
    if (_reviewSheetOpen) return;
    _reviewSheetOpen = true;
    final decision = await ReviewDrawer.show(context, meter: meter, pred: pred);
    _reviewSheetOpen = false;
    if (!mounted) return;

    if (decision == null) {
      _tracker.resetReadingState();
      setState(() {
        _galleryBytes = null;
        _paused = false;
        _resetHud();
      });
      return;
    }

    final stripPng = pred.ensureStripPng();
    final isModified = decision.useEdited;
    final finalStatus = isModified ? 'CONFIRMED' : pred.validation.status;
    final payload = {
      'meter_id': meter.id,
      'route_id': meter.routeId,
      'meter_code': meter.code,
      'ai_reading': pred.validation.reading,
      'ai_int_reading': pred.validation.intReading,
      'ai_dec_reading': pred.validation.decReading,
      'human_label': isModified ? decision.finalReading : null,
      'conf': pred.validation.conf,
      'orient_prob': pred.validation.orientProb,
      'rot180': pred.rot180,
      'status': finalStatus,
      'flags': pred.validation.flags,
      'confidence_tier': pred.validation.confidenceTier,
      'char_confs': pred.charConfs,
      'box': pred.box,
      'usage': pred.validation.usage,
      'reviewer_note': decision.note,
      'image_base64': origBytes != null ? base64Encode(origBytes) : null,
      'strip_base64': stripPng != null ? base64Encode(stripPng) : null,
    };

    final synced = await _sync.submitOrQueue(payload);
    if (!mounted) return;
    HapticFeedback.lightImpact();
    setState(() {
      meter.lastStatus = finalStatus;
      meter.latestReading = decision.finalReading;
      meter.latestUsage = pred.validation.usage;
      _galleryBytes = null;
      _paused = false;
      _undoSnap = null;
      _undoBannerText = 'Đã lưu ${meter.code}: ${decision.finalReading}${synced ? "" : " · Offline"}';
      _advanceToNextPending(meter.id);
    });
    _undoTimer?.cancel();
    _undoTimer = Timer(const Duration(seconds: 3), () {
      if (!mounted) return;
      setState(() => _undoBannerText = null);
    });
  }

  void _advanceToNextPending(int currentId) {
    final next = _meters.where((m) => m.lastStatus == 'PENDING' && m.id != currentId).toList();
    if (next.isNotEmpty) {
      _activeMeter = next.first;
    }
    _resetHud();
  }

  void _resetHud() {
    _tracker.resetReadingState();
    _lastPred = null;
    _hud = const TrackerOutput(
      phase: ScanPhase.searching,
      candidateReading: null,
      consensusCount: 0,
      requiredConsensus: 3,
      smoothedQuad: null,
      shouldEnableAutoTorch: false,
      shouldDisableAutoTorch: false,
      shouldOpenReview: false,
      canInspectNow: false,
      cueMessage: 'Đưa dãy bánh xe số vào khung',
      subHint: 'Đưa mặt đồng hồ song song với màn hình',
      flags: [],
    );
  }

  Future<void> _manualInspect() async {
    final meter = _activeMeter;
    if (meter == null) return;
    if (_lastPred != null && _hud.canInspectNow) {
      await _openReviewDrawer(meter, _lastPred!, _galleryBytes);
      return;
    }
    setState(() => _paused = !_paused);
    HapticFeedback.selectionClick();
  }

  Future<void> _pickGalleryTest() async {
    final meter = _activeMeter;
    if (meter == null) return;
    final xfile = await _picker.pickImage(source: ImageSource.gallery, imageQuality: 95);
    if (xfile == null) return;
    final bytes = await xfile.readAsBytes();
    final decoded = img.decodeImage(bytes);
    if (decoded == null) return;
    final upright = img.bakeOrientation(decoded);
    final q = evaluateImageQuality(upright, darkThr: 45.0, blurThr: 50.0);

    setState(() {
      _galleryBytes = bytes;
      _galleryBusy = true;
      _lastLuma = q.meanLuma;
      _tracker.resetReadingState();
    });

    try {
      EdgePrediction pred;
      if (_ai.onDeviceReady) {
        pred = await _ai.predictImage(
          upright,
          nDigits: meter.nDigits,
          prevReading: meter.prevReading,
          historyUsages: meter.historyUsages,
          requirePrev: true,
          encodeStripPng: true,
        );
      } else {
        final srv = await _sync.predictOnServer(bytes, meter.id);
        final val = ReadingValidationResult(
          reading: srv['ai_reading'] as String?,
          intReading: srv['ai_int_reading'] as String?,
          decReading: srv['ai_dec_reading'] as String?,
          conf: (srv['conf'] as num).toDouble(),
          orientProb: (srv['orient_prob'] as num).toDouble(),
          usage: (srv['usage'] as num?)?.toInt(),
          status: srv['status'] as String,
          flags: List<String>.from(srv['flags'] as List),
          confidenceTier: (srv['confidence_tier'] as String?) ?? 'LOW',
        );
        pred = EdgePrediction(
          validation: val,
          charConfs: (srv['char_confs'] as List<dynamic>? ?? []).map((e) => (e as num).toDouble()).toList(),
          rot180: (srv['rot180'] as bool?) ?? false,
          box: (srv['box'] as List<dynamic>?)
              ?.map((pt) => (pt as List<dynamic>).map((v) => (v as num).toInt()).toList())
              .toList(),
          stripPngBytes: null,
          imageWidth: upright.width,
          imageHeight: upright.height,
          elapsedMs: 0,
        );
      }

      if (!mounted) return;
      final out = _tracker.onPrediction(
        validation: pred.validation,
        box: pred.box,
        quality: q,
        rot180: pred.rot180,
        nowMs: DateTime.now().millisecondsSinceEpoch,
        autoTorchEnabled: false,
      );
      setState(() {
        _galleryBusy = false;
        _lastPred = pred;
        _frameImgW = pred.imageWidth;
        _frameImgH = pred.imageHeight;
        _lastLatencyMs = pred.elapsedMs;
        _lastDetMs = pred.detMs;
        _lastRecMs = pred.recMs;
        _hud = out;
      });
      await _openReviewDrawer(meter, pred, bytes);
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _galleryBusy = false;
        _hud = TrackerOutput(
          phase: ScanPhase.anomalyAlert,
          candidateReading: null,
          consensusCount: 0,
          requiredConsensus: 3,
          smoothedQuad: null,
          shouldEnableAutoTorch: false,
          shouldDisableAutoTorch: false,
          shouldOpenReview: false,
          canInspectNow: false,
          cueMessage: 'Lỗi xử lý ảnh test: $e',
          subHint: 'Kiểm tra lại định dạng ảnh',
          flags: const [],
        );
      });
    }
  }

  Future<void> _switchRoute(int idx) async {
    setState(() {
      _selectedRouteIdx = idx;
      _meters = defaultSeedMeters(_routes[idx].id);
      _activeMeter = _meters.isNotEmpty ? _meters.first : null;
      _galleryBytes = null;
      _resetHud();
    });
    final (meters, online) = await _sync.fetchMeters(_routes[idx].id);
    if (!mounted) return;
    setState(() {
      _meters = meters;
      _backendOnline = online;
      _activeMeter = meters.isNotEmpty ? meters.first : null;
    });
  }

  Future<void> _flushOfflineQueue() async {
    final (synced, rem) = await _sync.flushQueue();
    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(content: Text('Đã đồng bộ $synced bản ghi ($rem còn chờ)')),
    );
    setState(() {});
  }

  void _skipMeter() {
    final cur = _activeMeter;
    if (cur == null || _meters.length <= 1) return;
    final idx = _meters.indexWhere((m) => m.id == cur.id);
    final nextIdx = (idx + 1) % _meters.length;
    setState(() {
      _activeMeter = _meters[nextIdx];
      _galleryBytes = null;
      _resetHud();
    });
    HapticFeedback.selectionClick();
  }

  String? _buildOverlayTag() {
    final reading = _hud.candidateReading;
    if (reading == null || reading.isEmpty) return null;
    final conf = _hud.confidence;
    if (conf != null) {
      return '$reading · ${(conf * 100).round()}%';
    }
    return reading;
  }

  @override
  Widget build(BuildContext context) {
    final meter = _activeMeter;
    final doneCount = _meters.where((m) => m.lastStatus != 'PENDING').length;

    return Scaffold(
      backgroundColor: FieldTheme.obsidian,
      body: LayoutBuilder(
        builder: (context, constraints) {
          final viewportSize = Size(constraints.maxWidth, constraints.maxHeight);
          return Stack(
            fit: StackFit.expand,
            children: [
              // Layer 1: Live Camera Preview or Gallery Test Photo with Tap-to-Focus
              GestureDetector(
                behavior: HitTestBehavior.opaque,
                onTapUp: (details) => _onTapToFocus(details, viewportSize),
                child: _buildViewportBackground(),
              ),

              // Layer 2: Real-Time Polygon Tracking & Reticle Overlay
              IgnorePointer(
                child: CustomPaint(
                  painter: QuadOverlayPainter(
                    quad: _hud.smoothedQuad,
                    imageWidth: _frameImgW,
                    imageHeight: _frameImgH,
                    phase: _hud.phase,
                    consensusProgress: _hud.progress,
                    containFit: _galleryBytes != null,
                    readingTag: _buildOverlayTag(),
                  ),
                ),
              ),

              // Layer 2b: Brief animated Tap-to-Focus square
              if (_focusTapPos != null)
                Positioned(
                  left: _focusTapPos!.dx - 28,
                  top: _focusTapPos!.dy - 28,
                  child: IgnorePointer(
                    child: Container(
                      width: 56,
                      height: 56,
                      decoration: BoxDecoration(
                        border: Border.all(color: FieldTheme.cyan, width: 2.2),
                        borderRadius: BorderRadius.circular(8),
                      ),
                    ),
                  ),
                ),

              // Layer 3: Safe Top Floating Meter HUD & Bottom Telemetry Card + Thumb Controls
              SafeArea(
                child: Column(
                  children: [
                    _buildTopHud(meter, doneCount),
                    const Spacer(),
                    if (_undoBannerText != null) _buildUndoBanner(),
                    _buildLiveTelemetryCard(),
                    const SizedBox(height: 10),
                    _buildBottomControls(),
                    const SizedBox(height: 10),
                  ],
                ),
              ),

              if (_galleryBusy)
                Container(
                  color: Colors.black54,
                  alignment: Alignment.center,
                  child: const Column(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      CircularProgressIndicator(color: FieldTheme.emerald),
                      SizedBox(height: 12),
                      Text(
                        'Đang phân tích ảnh bằng INT8...',
                        style: TextStyle(color: FieldTheme.chalk, fontWeight: FontWeight.w700),
                      ),
                    ],
                  ),
                ),
            ],
          );
        },
      ),
    );
  }

  Widget _buildViewportBackground() {
    if (_galleryBytes != null) {
      return Container(
        color: FieldTheme.obsidian,
        alignment: Alignment.center,
        child: Image.memory(_galleryBytes!, fit: BoxFit.contain, width: double.infinity, height: double.infinity),
      );
    }

    if (_camReady && _camCtrl != null && _camCtrl!.value.isInitialized) {
      return ClipRect(
        child: OverflowBox(
          alignment: Alignment.center,
          child: FittedBox(
            fit: BoxFit.cover,
            child: SizedBox(
              width: _camCtrl!.value.previewSize?.height ?? 720,
              height: _camCtrl!.value.previewSize?.width ?? 1280,
              child: CameraPreview(_camCtrl!),
            ),
          ),
        ),
      );
    }

    return Container(
      color: FieldTheme.obsidian,
      alignment: Alignment.center,
      padding: const EdgeInsets.symmetric(horizontal: 28),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          const SizedBox(height: 90),
          Icon(
            _camError ? Icons.videocam_off_outlined : Icons.center_focus_strong_outlined,
            size: 52,
            color: _camError ? FieldTheme.amber : FieldTheme.cyan,
          ),
          const SizedBox(height: 12),
          Text(
            _camMessage ?? 'Đang mở kính ngắm Camera...',
            textAlign: TextAlign.center,
            style: const TextStyle(color: FieldTheme.chalk, fontSize: 15, fontWeight: FontWeight.w700),
          ),
          const SizedBox(height: 14),
          if (_camError)
            ElevatedButton.icon(
              style: ElevatedButton.styleFrom(
                backgroundColor: FieldTheme.emerald,
                foregroundColor: const Color(0xFF052E16),
              ),
              onPressed: _initCamera,
              icon: const Icon(Icons.refresh),
              label: const Text('Thử mở lại Camera', style: TextStyle(fontWeight: FontWeight.w800)),
            ),
          const SizedBox(height: 120),
        ],
      ),
    );
  }

  Widget _buildTopHud(MeterItem? meter, int doneCount) {
    final queueCount = _sync.pendingQueue.length;
    return Padding(
      padding: const EdgeInsets.fromLTRB(12, 8, 12, 0),
      child: Column(
        children: [
          Row(
            children: [
              ClipRRect(
                borderRadius: BorderRadius.circular(8),
                child: Image.asset(
                  'assets/branding/app_logo.png',
                  width: 30,
                  height: 30,
                  fit: BoxFit.cover,
                  errorBuilder: (_, _, _) => Container(
                    width: 30,
                    height: 30,
                    alignment: Alignment.center,
                    decoration: BoxDecoration(color: FieldTheme.slateElevated, borderRadius: BorderRadius.circular(8)),
                    child: const Text('MR', style: TextStyle(color: FieldTheme.chalk, fontWeight: FontWeight.w900, fontSize: 11)),
                  ),
                ),
              ),
              const SizedBox(width: 8),
              Container(
                padding: const EdgeInsets.symmetric(horizontal: 9, vertical: 5),
                decoration: BoxDecoration(
                  color: FieldTheme.obsidian.withValues(alpha: 0.84),
                  borderRadius: BorderRadius.circular(9),
                  border: Border.all(color: FieldTheme.line),
                ),
                child: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Container(
                      width: 8,
                      height: 8,
                      decoration: BoxDecoration(
                        color: _ai.onDeviceReady ? FieldTheme.emerald : FieldTheme.amber,
                        shape: BoxShape.circle,
                      ),
                    ),
                    const SizedBox(width: 6),
                    Text(
                      _ai.onDeviceReady ? 'INT8' : 'SYNC',
                      style: const TextStyle(
                        color: FieldTheme.chalk,
                        fontFamily: 'monospace',
                        fontWeight: FontWeight.w800,
                        fontSize: 11.5,
                      ),
                    ),
                    if (_lastLatencyMs > 0) ...[
                      const SizedBox(width: 6),
                      Text(
                        _lastRecMs > 0 ? '$_lastDetMs+${_lastRecMs}ms' : '${_lastLatencyMs}ms',
                        style: const TextStyle(color: FieldTheme.muted, fontFamily: 'monospace', fontSize: 10.5),
                      ),
                    ],
                  ],
                ),
              ),
              const Spacer(),
              InkWell(
                borderRadius: BorderRadius.circular(9),
                onTap: _flushOfflineQueue,
                child: Container(
                  padding: const EdgeInsets.symmetric(horizontal: 9, vertical: 5),
                  decoration: BoxDecoration(
                    color: FieldTheme.obsidian.withValues(alpha: 0.84),
                    borderRadius: BorderRadius.circular(9),
                    border: Border.all(color: queueCount > 0 ? FieldTheme.amber : FieldTheme.line),
                  ),
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      Icon(
                        Icons.cloud_upload_outlined,
                        size: 14,
                        color: queueCount > 0 ? FieldTheme.amber : FieldTheme.emerald,
                      ),
                      const SizedBox(width: 4),
                      Text(
                        'Q:$queueCount',
                        style: const TextStyle(
                          color: FieldTheme.chalk,
                          fontFamily: 'monospace',
                          fontWeight: FontWeight.w800,
                          fontSize: 11.5,
                        ),
                      ),
                    ],
                  ),
                ),
              ),
              const SizedBox(width: 8),
              InkWell(
                borderRadius: BorderRadius.circular(9),
                onTap: () => RouteSheet.show(
                  context,
                  routes: _routes,
                  selectedRouteIdx: _selectedRouteIdx,
                  meters: _meters,
                  activeMeterId: _activeMeter?.id,
                  backendOnline: _backendOnline,
                  queueCount: queueCount,
                  onSelectRoute: _switchRoute,
                  onSelectMeter: (m) {
                    setState(() {
                      _activeMeter = m;
                      _galleryBytes = null;
                      _resetHud();
                    });
                  },
                  onFlushQueue: _flushOfflineQueue,
                ),
                child: Container(
                  padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
                  decoration: BoxDecoration(
                    color: FieldTheme.slatePlate.withValues(alpha: 0.9),
                    borderRadius: BorderRadius.circular(9),
                    border: Border.all(color: FieldTheme.line),
                  ),
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      const Icon(Icons.route_outlined, size: 15, color: FieldTheme.cyan),
                      const SizedBox(width: 4),
                      Text(
                        '$doneCount/${_meters.length}',
                        style: const TextStyle(
                          color: FieldTheme.chalk,
                          fontFamily: 'monospace',
                          fontWeight: FontWeight.w800,
                          fontSize: 11.5,
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ],
          ),
          const SizedBox(height: 8),
          if (meter != null)
            Container(
              width: double.infinity,
              padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 9),
              decoration: BoxDecoration(
                color: FieldTheme.slatePlate.withValues(alpha: 0.88),
                borderRadius: BorderRadius.circular(12),
                border: Border.all(color: FieldTheme.line),
              ),
              child: Row(
                children: [
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Row(
                          children: [
                            Text(
                              meter.code,
                              style: const TextStyle(
                                color: FieldTheme.cyan,
                                fontFamily: 'monospace',
                                fontWeight: FontWeight.w900,
                                fontSize: 14,
                              ),
                            ),
                            const SizedBox(width: 8),
                            Expanded(
                              child: Text(
                                meter.customerName,
                                overflow: TextOverflow.ellipsis,
                                style: const TextStyle(
                                  color: FieldTheme.chalk,
                                  fontWeight: FontWeight.w700,
                                  fontSize: 13.5,
                                ),
                              ),
                            ),
                          ],
                        ),
                        const SizedBox(height: 2),
                        Text(
                          '${meter.address} · ${meter.nDigits} số · Sáng ${_lastLuma.toStringAsFixed(0)}',
                          overflow: TextOverflow.ellipsis,
                          style: const TextStyle(color: FieldTheme.muted, fontSize: 11.5),
                        ),
                      ],
                    ),
                  ),
                  const SizedBox(width: 10),
                  Column(
                    crossAxisAlignment: CrossAxisAlignment.end,
                    children: [
                      const Text('KỲ TRƯỚC', style: TextStyle(color: FieldTheme.muted, fontSize: 9.5, fontWeight: FontWeight.w700)),
                      Text(
                        meter.prevReading ?? '—',
                        style: const TextStyle(
                          color: FieldTheme.chalk,
                          fontFamily: 'monospace',
                          fontWeight: FontWeight.w900,
                          fontSize: 15,
                        ),
                      ),
                    ],
                  ),
                ],
              ),
            ),
        ],
      ),
    );
  }

  Widget _buildUndoBanner() {
    return Container(
      margin: const EdgeInsets.fromLTRB(14, 0, 14, 8),
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
      decoration: BoxDecoration(
        color: FieldTheme.emerald.withValues(alpha: 0.94),
        borderRadius: BorderRadius.circular(12),
      ),
      child: Row(
        children: [
          const Icon(Icons.check_circle, color: Color(0xFF052E16), size: 20),
          const SizedBox(width: 8),
          Expanded(
            child: Text(
              _undoBannerText!,
              style: const TextStyle(color: Color(0xFF052E16), fontWeight: FontWeight.w800, fontSize: 13),
            ),
          ),
          if (_undoSnap != null)
            TextButton(
              onPressed: _undoLastAutoLock,
              style: TextButton.styleFrom(
                foregroundColor: const Color(0xFF052E16),
                padding: const EdgeInsets.symmetric(horizontal: 10),
              ),
              child: const Text('HOÀN TÁC', style: TextStyle(fontWeight: FontWeight.w900)),
            ),
        ],
      ),
    );
  }

  Widget _buildFormattedReading(String reading) {
    final parts = reading.split('.');
    final intPart = parts[0];
    final decPart = parts.length > 1 ? parts[1] : null;
    return RichText(
      text: TextSpan(
        style: const TextStyle(
          fontFamily: 'monospace',
          fontSize: 20,
          fontWeight: FontWeight.w900,
          letterSpacing: 1.0,
        ),
        children: [
          TextSpan(text: intPart, style: const TextStyle(color: FieldTheme.chalk)),
          if (decPart != null) ...[
            const TextSpan(text: '.', style: TextStyle(color: FieldTheme.muted)),
            TextSpan(text: decPart, style: const TextStyle(color: Color(0xFFF87171))),
          ],
        ],
      ),
    );
  }

  Widget _buildLiveTelemetryCard() {
    final pct = _hud.confidence != null ? '${(_hud.confidence! * 100).round()}%' : null;
    final (accent, badgeLabel, icon) = switch (_paused
        ? ScanPhase.searching
        : _hud.phase) {
      ScanPhase.consensusLocked => (FieldTheme.emerald, 'ĐÃ KHÓA${pct != null ? " · $pct" : ""}', Icons.verified),
      ScanPhase.tracking => (
          FieldTheme.emerald,
          'ĐANG KHÓA ${_hud.consensusCount}/${_hud.requiredConsensus}${pct != null ? " · $pct" : ""}',
          Icons.gps_fixed,
        ),
      ScanPhase.anomalyAlert => (
          FieldTheme.vermilion,
          'CẢNH BÁO${pct != null ? " · $pct" : ""}',
          Icons.warning_amber_rounded,
        ),
      ScanPhase.lowConfidence => (
          FieldTheme.amber,
          'ĐỘ TIN CẬY THẤP${pct != null ? " · $pct" : ""}',
          Icons.blur_on,
        ),
      ScanPhase.alignmentHint => (FieldTheme.amber, 'CĂN KHUNG', Icons.crop_free),
      ScanPhase.qualityWarning => (FieldTheme.amber, 'SÁNG / NÉT', Icons.wb_incandescent_outlined),
      ScanPhase.searching => (
          _paused ? FieldTheme.amber : FieldTheme.cyan,
          _paused ? 'TẠM DỪNG' : 'TÌM ĐỒNG HỒ',
          _paused ? Icons.pause_circle_outline : Icons.center_focus_weak,
        ),
    };

    final displayFlags = _hud.flags
        .where((f) => f != 'TOO_FAR' && f != 'OFF_CENTER' && f != 'NO_METER_DETECTED')
        .toList();
    final canTapInspect = _hud.canInspectNow && _lastPred != null && _activeMeter != null;

    return Container(
      width: double.infinity,
      margin: const EdgeInsets.symmetric(horizontal: 14),
      padding: const EdgeInsets.fromLTRB(12, 10, 12, 10),
      decoration: BoxDecoration(
        color: FieldTheme.slatePlate.withValues(alpha: 0.93),
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: accent.withValues(alpha: 0.85), width: 1.5),
      ),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Container(
                padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3.5),
                decoration: BoxDecoration(
                  color: accent.withValues(alpha: 0.16),
                  borderRadius: BorderRadius.circular(7),
                  border: Border.all(color: accent.withValues(alpha: 0.65)),
                ),
                child: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Icon(icon, size: 13.5, color: accent),
                    const SizedBox(width: 5),
                    Text(
                      badgeLabel,
                      style: TextStyle(
                        color: accent,
                        fontFamily: 'monospace',
                        fontWeight: FontWeight.w900,
                        fontSize: 11,
                      ),
                    ),
                  ],
                ),
              ),
              const Spacer(),
              if (canTapInspect)
                SizedBox(
                  height: 30,
                  child: ElevatedButton.icon(
                    style: ElevatedButton.styleFrom(
                      backgroundColor: accent,
                      foregroundColor: FieldTheme.obsidian,
                      padding: const EdgeInsets.symmetric(horizontal: 10),
                      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(8)),
                    ),
                    onPressed: () => _openReviewDrawer(_activeMeter!, _lastPred!, _galleryBytes),
                    icon: const Icon(Icons.fact_check_outlined, size: 14),
                    label: const Text('Kiểm tra / Sửa', style: TextStyle(fontSize: 11.5, fontWeight: FontWeight.w900)),
                  ),
                ),
            ],
          ),
          if (_hud.candidateReading != null && _hud.candidateReading!.isNotEmpty) ...[
            const SizedBox(height: 6),
            Row(
              children: [
                _buildFormattedReading(_hud.candidateReading!),
                if (_hud.usage != null) ...[
                  const SizedBox(width: 10),
                  Text(
                    '(${_hud.usage! > 0 ? "+" : ""}${_hud.usage} m³)',
                    style: TextStyle(
                      color: _hud.usage! < 0 ? FieldTheme.vermilion : FieldTheme.emerald,
                      fontFamily: 'monospace',
                      fontWeight: FontWeight.w800,
                      fontSize: 13,
                    ),
                  ),
                ],
                if (_hud.rot180) ...[
                  const SizedBox(width: 6),
                  const Text('180°', style: TextStyle(color: FieldTheme.cyan, fontFamily: 'monospace', fontSize: 11, fontWeight: FontWeight.w800)),
                ],
              ],
            ),
          ],
          if (displayFlags.isNotEmpty) ...[
            const SizedBox(height: 6),
            Wrap(
              spacing: 6,
              runSpacing: 4,
              children: [
                for (final fl in displayFlags)
                  Container(
                    padding: const EdgeInsets.symmetric(horizontal: 7, vertical: 2.5),
                    decoration: BoxDecoration(
                      color: accent.withValues(alpha: 0.14),
                      borderRadius: BorderRadius.circular(5),
                      border: Border.all(color: accent.withValues(alpha: 0.45)),
                    ),
                    child: Text(
                      FieldTheme.flagLabelVi(fl),
                      style: const TextStyle(color: FieldTheme.chalk, fontSize: 11, fontWeight: FontWeight.w600),
                    ),
                  ),
              ],
            ),
          ],
          const SizedBox(height: 5),
          Text(
            _paused ? 'Đã tạm dừng — chạm nút giữa để quét tiếp' : _hud.cueMessage,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: const TextStyle(color: FieldTheme.chalk, fontWeight: FontWeight.w800, fontSize: 13),
          ),
          if (!_paused && _hud.subHint != null) ...[
            const SizedBox(height: 1.5),
            Text(
              _hud.subHint!,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: const TextStyle(color: FieldTheme.muted, fontSize: 11.5),
            ),
          ],
        ],
      ),
    );
  }

  Widget _buildBottomControls() {
    final (torchIcon, torchLabel, torchColor) = switch (_torchPref) {
      TorchPreference.off => (Icons.flashlight_off, 'Tắt', FieldTheme.muted),
      TorchPreference.on => (Icons.flashlight_on, 'Bật', FieldTheme.amber),
      TorchPreference.auto => (
          _torchHardwareOn ? Icons.flashlight_on : Icons.flash_auto,
          _torchHardwareOn ? 'Auto*' : 'Auto',
          _torchHardwareOn ? FieldTheme.amber : FieldTheme.cyan,
        ),
    };

    final hasInspectable = _lastPred != null && _hud.canInspectNow;

    return Container(
      margin: const EdgeInsets.symmetric(horizontal: 14),
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
      decoration: BoxDecoration(
        color: FieldTheme.slatePlate.withValues(alpha: 0.92),
        borderRadius: BorderRadius.circular(20),
        border: Border.all(color: FieldTheme.line),
      ),
      child: Row(
        mainAxisAlignment: MainAxisAlignment.spaceAround,
        children: [
          _ThumbControlButton(
            icon: torchIcon,
            label: torchLabel,
            accent: torchColor,
            onTap: _cycleTorch,
          ),
          GestureDetector(
            onTap: _manualInspect,
            child: Container(
              width: 64,
              height: 64,
              decoration: BoxDecoration(
                shape: BoxShape.circle,
                color: hasInspectable ? FieldTheme.emerald : (_paused ? FieldTheme.amber : FieldTheme.cobalt),
                border: Border.all(color: FieldTheme.chalk, width: 3),
                boxShadow: [
                  BoxShadow(
                    color: (hasInspectable ? FieldTheme.emerald : FieldTheme.cobalt).withValues(alpha: 0.35),
                    blurRadius: 12,
                  ),
                ],
              ),
              child: Icon(
                hasInspectable
                    ? Icons.fact_check_outlined
                    : (_paused ? Icons.play_arrow_rounded : Icons.center_focus_strong),
                color: hasInspectable ? const Color(0xFF052E16) : FieldTheme.chalk,
                size: 30,
              ),
            ),
          ),
          _ThumbControlButton(
            icon: Icons.photo_library_outlined,
            label: 'Ảnh test',
            accent: FieldTheme.chalk,
            onTap: _pickGalleryTest,
          ),
          _ThumbControlButton(
            icon: Icons.skip_next_rounded,
            label: 'Hộ kế',
            accent: FieldTheme.muted,
            onTap: _skipMeter,
          ),
        ],
      ),
    );
  }
}

class _ThumbControlButton extends StatelessWidget {
  final IconData icon;
  final String label;
  final Color accent;
  final VoidCallback onTap;

  const _ThumbControlButton({
    required this.icon,
    required this.label,
    required this.accent,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    return InkWell(
      borderRadius: BorderRadius.circular(14),
      onTap: onTap,
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Icon(icon, color: accent, size: 24),
            const SizedBox(height: 3),
            Text(
              label,
              style: TextStyle(color: accent, fontSize: 11, fontWeight: FontWeight.w700),
            ),
          ],
        ),
      ),
    );
  }
}
