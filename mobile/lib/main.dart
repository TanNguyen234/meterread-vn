import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:image/image.dart' as img;
import 'package:image_picker/image_picker.dart';

import 'ai/ctc_validator.dart';
import 'ai/meter_ai_engine.dart';
import 'ai/quality_gate.dart';
import 'models/field_models.dart';
import 'services/sync_service.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const MeterReadFieldApp());
}

class MeterReadFieldApp extends StatelessWidget {
  const MeterReadFieldApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'MeterRead-VN Field',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        useMaterial3: true,
        scaffoldBackgroundColor: const Color(0xFFF5F2EA),
        colorScheme: ColorScheme.fromSeed(
          seedColor: const Color(0xFF0E4DA4),
          surface: const Color(0xFFFCFAF5),
        ),
      ),
      home: const FieldHomePage(),
    );
  }
}

class FieldHomePage extends StatefulWidget {
  const FieldHomePage({super.key});

  @override
  State<FieldHomePage> createState() => _FieldHomePageState();
}

class _FieldHomePageState extends State<FieldHomePage> {
  static const _ink = Color(0xFF0F172A);
  static const _cobalt = Color(0xFF0E4DA4);
  static const _vermilion = Color(0xFFC81E1E);
  static const _emerald = Color(0xFF047857);
  static const _line = Color(0xFFD6CFBF);

  final MeterAiEngine _ai = MeterAiEngine();
  final SyncService _sync = SyncService();
  final ImagePicker _picker = ImagePicker();

  List<RouteItem> _routes = defaultSeedRoutes();
  int _selectedRouteIdx = 0;
  List<MeterItem> _meters = defaultSeedMeters(1);
  bool _backendOnline = false;
  final bool _loading = false;
  bool _torchOn = false;

  MeterItem? _activeMeter;
  Uint8List? _capturedBytes;
  QualityReport? _qualityReport;
  EdgePrediction? _edgePred;
  String? _statusNote;
  bool _busyInfer = false;
  final TextEditingController _editCtrl = TextEditingController();
  final TextEditingController _noteCtrl = TextEditingController();

  @override
  void initState() {
    super.initState();
    _activeMeter = _meters.isNotEmpty ? _meters.first : null;
    _bootstrap();
  }

  @override
  void dispose() {
    _editCtrl.dispose();
    _noteCtrl.dispose();
    _ai.dispose();
    super.dispose();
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
  }

  Future<void> _switchRoute(int idx) async {
    setState(() {
      _selectedRouteIdx = idx;
      _meters = defaultSeedMeters(_routes[idx].id);
      _activeMeter = _meters.isNotEmpty ? _meters.first : null;
      _capturedBytes = null;
      _qualityReport = null;
      _edgePred = null;
    });
    final (meters, online) = await _sync.fetchMeters(_routes[idx].id);
    if (!mounted) return;
    setState(() {
      _meters = meters;
      _backendOnline = online;
      _activeMeter = meters.isNotEmpty ? meters.first : null;
    });
  }

  Future<void> _pickAndInspect(ImageSource source) async {
    if (_activeMeter == null) return;
    final xfile = await _picker.pickImage(source: source, imageQuality: 92);
    if (xfile == null) return;
    final bytes = await xfile.readAsBytes();
    final decoded = img.decodeImage(bytes);
    if (decoded == null) return;
    final qReport = evaluateImageQuality(img.bakeOrientation(decoded));

    setState(() {
      _capturedBytes = bytes;
      _qualityReport = qReport;
      _edgePred = null;
      _statusNote = null;
    });

    if (qReport.passed) {
      await _runInference(bytes);
    } else {
      HapticFeedback.mediumImpact();
    }
  }

  Future<void> _runInference(Uint8List bytes) async {
    final meter = _activeMeter;
    if (meter == null) return;
    setState(() {
      _busyInfer = true;
      _statusNote = null;
    });

    try {
      EdgePrediction pred;
      if (_ai.onDeviceReady) {
        pred = await _ai.predictBytes(
          bytes,
          nDigits: meter.nDigits,
          prevReading: meter.prevReading,
          historyUsages: meter.historyUsages,
          requirePrev: true,
        );
      } else {
        // Fallback to FastAPI /predict when ONNX assets are not bundled locally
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
          elapsedMs: 0,
        );
      }

      if (!mounted) return;
      if (pred.validation.status != 'AUTO_ACCEPT') {
        HapticFeedback.heavyImpact();
      }
      setState(() {
        _edgePred = pred;
        _editCtrl.text = pred.validation.reading ?? '';
        _busyInfer = false;
      });
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _busyInfer = false;
        _statusNote = 'Lỗi chạy AI: $e';
      });
    }
  }

  Future<void> _confirmReading({required bool useEdited}) async {
    final meter = _activeMeter;
    final pred = _edgePred;
    if (meter == null || pred == null) return;

    final finalText = useEdited ? _editCtrl.text.trim() : (pred.validation.reading ?? _editCtrl.text.trim());
    if (finalText.isEmpty) return;

    final isModified = finalText != (pred.validation.reading ?? '');
    final payload = {
      'meter_id': meter.id,
      'route_id': meter.routeId,
      'meter_code': meter.code,
      'ai_reading': pred.validation.reading,
      'ai_int_reading': pred.validation.intReading,
      'ai_dec_reading': pred.validation.decReading,
      'human_label': isModified ? finalText : null,
      'conf': pred.validation.conf,
      'orient_prob': pred.validation.orientProb,
      'rot180': pred.rot180,
      'status': isModified ? 'CONFIRMED' : pred.validation.status,
      'flags': pred.validation.flags,
      'confidence_tier': pred.validation.confidenceTier,
      'char_confs': pred.charConfs,
      'box': pred.box,
      'usage': pred.validation.usage,
      'reviewer_note': _noteCtrl.text.trim(),
      'image_base64': _capturedBytes != null ? base64Encode(_capturedBytes!) : null,
      'strip_base64': pred.stripPngBytes != null ? base64Encode(pred.stripPngBytes!) : null,
    };

    final syncedNow = await _sync.submitOrQueue(payload);
    if (!mounted) return;

    setState(() {
      meter.lastStatus = isModified ? 'CONFIRMED' : pred.validation.status;
      meter.latestReading = finalText;
      meter.latestUsage = pred.validation.usage;
      _statusNote = syncedNow ? 'Đã lưu & đồng bộ lên Server' : 'Mất mạng: đã lưu vào hàng đợi Offline';

      // Advance to next PENDING meter on route automatically
      final nextPending = _meters.where((m) => m.lastStatus == 'PENDING' && m.id != meter.id).toList();
      if (nextPending.isNotEmpty) {
        _activeMeter = nextPending.first;
        _capturedBytes = null;
        _qualityReport = null;
        _edgePred = null;
        _editCtrl.clear();
        _noteCtrl.clear();
      }
    });
  }

  Future<void> _flushOfflineQueue() async {
    final (synced, rem) = await _sync.flushQueue();
    if (!mounted) return;
    setState(() {
      _statusNote = 'Đồng bộ xong $synced bản ghi ($rem còn chờ)';
    });
  }

  @override
  Widget build(BuildContext context) {
    final doneCount = _meters.where((m) => m.lastStatus != 'PENDING').length;
    final wide = MediaQuery.of(context).size.width >= 900;

    return Scaffold(
      appBar: AppBar(
        backgroundColor: const Color(0xFFFCFAF5),
        surfaceTintColor: Colors.transparent,
        bottom: PreferredSize(preferredSize: const Size.fromHeight(1), child: Container(height: 1.5, color: _ink)),
        title: Row(
          children: [
            Container(
              padding: const EdgeInsets.symmetric(horizontal: 9, vertical: 6),
              decoration: BoxDecoration(color: _ink, borderRadius: BorderRadius.circular(6)),
              child: const Text(
                'MR',
                style: TextStyle(color: Colors.white, fontFamily: 'monospace', fontWeight: FontWeight.w800),
              ),
            ),
            const SizedBox(width: 10),
            const Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    'MeterRead-VN Field',
                    overflow: TextOverflow.ellipsis,
                    style: TextStyle(fontSize: 16, fontWeight: FontWeight.w800, color: _ink),
                  ),
                  Text(
                    'On-Device INT8 + Offline Queue',
                    overflow: TextOverflow.ellipsis,
                    style: TextStyle(fontSize: 11, color: Color(0xFF57606F)),
                  ),
                ],
              ),
            ),
          ],
        ),
        actions: [
          _StatusChip(
            label: _ai.onDeviceReady ? (wide ? 'INT8 Edge Ready (19.7MB)' : 'INT8') : (wide ? 'Server Fallback' : 'Sync'),
            color: _ai.onDeviceReady ? _emerald : _cobalt,
          ),
          const SizedBox(width: 6),
          ActionChip(
            label: Text('Q:${_sync.pendingQueue.length}'),
            avatar: Icon(Icons.cloud_upload_outlined, size: 15, color: _sync.pendingQueue.isEmpty ? _emerald : _vermilion),
            onPressed: _flushOfflineQueue,
          ),
          const SizedBox(width: 8),
        ],
      ),
      body: _loading
          ? const Center(child: CircularProgressIndicator())
          : Padding(
              padding: const EdgeInsets.all(14),
              child: wide
                  ? Row(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        SizedBox(width: 360, child: _buildRoutePanel(doneCount)),
                        const SizedBox(width: 14),
                        Expanded(child: _buildCaptureWorkbench()),
                      ],
                    )
                  : ListView(
                      children: [
                        _buildRoutePanel(doneCount),
                        const SizedBox(height: 14),
                        _buildCaptureWorkbench(),
                      ],
                    ),
            ),
    );
  }

  Widget _buildRoutePanel(int doneCount) {
    final route = _routes[_selectedRouteIdx];
    final progress = _meters.isEmpty ? 0.0 : doneCount / _meters.length;

    return Container(
      decoration: BoxDecoration(
        color: const Color(0xFFFCFAF5),
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: _line),
      ),
      padding: const EdgeInsets.all(14),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        mainAxisSize: MainAxisSize.min,
        children: [
          Row(
            children: [
              Expanded(
                child: DropdownButtonFormField<int>(
                  initialValue: _selectedRouteIdx,
                  isExpanded: true,
                  decoration: const InputDecoration(
                    labelText: 'Tuyến ghi số hôm nay',
                    border: OutlineInputBorder(),
                    isDense: true,
                  ),
                  items: [
                    for (int i = 0; i < _routes.length; i++)
                      DropdownMenuItem(value: i, child: Text('${_routes[i].code} · ${_routes[i].name}', overflow: TextOverflow.ellipsis)),
                  ],
                  onChanged: (v) {
                    if (v != null) _switchRoute(v);
                  },
                ),
              ),
            ],
          ),
          const SizedBox(height: 10),
          Row(
            children: [
              Expanded(
                child: Text(
                  '${route.area} · ${_backendOnline ? "Server Connected" : "Offline Cache"}',
                  overflow: TextOverflow.ellipsis,
                  style: const TextStyle(fontSize: 12, color: Color(0xFF57606F)),
                ),
              ),
              const SizedBox(width: 8),
              Text('$doneCount/${_meters.length} hộ', style: const TextStyle(fontWeight: FontWeight.w700, fontSize: 12)),
            ],
          ),
          const SizedBox(height: 6),
          ClipRRect(
            borderRadius: BorderRadius.circular(4),
            child: LinearProgressIndicator(value: progress, minHeight: 7, color: _cobalt, backgroundColor: _line),
          ),
          const SizedBox(height: 12),
          for (final m in _meters) _buildMeterCard(m),
        ],
      ),
    );
  }

  Widget _buildMeterCard(MeterItem m) {
    final selected = _activeMeter?.id == m.id;
    final statusColor = switch (m.lastStatus) {
      'AUTO_ACCEPT' || 'CONFIRMED' => _emerald,
      'REVIEW' => _vermilion,
      _ => const Color(0xFF57606F),
    };
    return InkWell(
      onTap: () {
        setState(() {
          _activeMeter = m;
          _capturedBytes = null;
          _qualityReport = null;
          _edgePred = null;
          _statusNote = null;
          _editCtrl.clear();
        });
      },
      child: Container(
        margin: const EdgeInsets.only(bottom: 8),
        padding: const EdgeInsets.all(10),
        decoration: BoxDecoration(
          color: selected ? const Color(0xFFEAF1FC) : Colors.white,
          borderRadius: BorderRadius.circular(9),
          border: Border.all(color: selected ? _cobalt : _line, width: selected ? 1.6 : 1),
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              mainAxisAlignment: MainAxisAlignment.spaceBetween,
              children: [
                Text('${m.code} · ${m.nDigits}d', style: const TextStyle(fontFamily: 'monospace', fontWeight: FontWeight.w700)),
                Container(
                  padding: const EdgeInsets.symmetric(horizontal: 7, vertical: 2),
                  decoration: BoxDecoration(color: statusColor.withValues(alpha: 0.12), borderRadius: BorderRadius.circular(5)),
                  child: Text(m.lastStatus, style: TextStyle(fontSize: 11, fontWeight: FontWeight.w700, color: statusColor)),
                ),
              ],
            ),
            const SizedBox(height: 4),
            Text(m.customerName, style: const TextStyle(fontWeight: FontWeight.w600, fontSize: 13)),
            Text(m.address, style: const TextStyle(fontSize: 11.5, color: Color(0xFF57606F))),
            const SizedBox(height: 4),
            Text(
              'Kỳ trước: ${m.prevReading ?? "—"} · TB: ${m.historyUsages.isEmpty ? "—" : "${(m.historyUsages.reduce((a, b) => a + b) / m.historyUsages.length).round()} m³"}${m.latestReading != null ? " → Mới: ${m.latestReading}" : ""}',
              style: const TextStyle(fontFamily: 'monospace', fontSize: 11.5, color: _ink),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildCaptureWorkbench() {
    final meter = _activeMeter;
    if (meter == null) {
      return const Center(child: Text('Chọn hộ đồng hồ để bắt đầu ghi số.'));
    }

    return Container(
      decoration: BoxDecoration(
        color: const Color(0xFFFCFAF5),
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: _line),
      ),
      padding: const EdgeInsets.all(16),
      child: SingleChildScrollView(
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Wrap(
              alignment: WrapAlignment.spaceBetween,
              crossAxisAlignment: WrapCrossAlignment.center,
              spacing: 12,
              runSpacing: 10,
              children: [
                Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text('${meter.code} — ${meter.customerName}',
                        style: const TextStyle(fontSize: 18, fontWeight: FontWeight.w800, color: _ink)),
                    Text('${meter.address} · Kỳ trước: ${meter.prevReading ?? "—"} (${meter.nDigits} chữ số)',
                        style: const TextStyle(fontSize: 13, color: Color(0xFF57606F))),
                  ],
                ),
                Wrap(
                  spacing: 8,
                  runSpacing: 8,
                  children: [
                    OutlinedButton.icon(
                      onPressed: () => setState(() => _torchOn = !_torchOn),
                      icon: Icon(_torchOn ? Icons.flashlight_on : Icons.flashlight_off, size: 18),
                      label: Text(_torchOn ? 'Flash ON' : 'Flash'),
                    ),
                    ElevatedButton.icon(
                      style: ElevatedButton.styleFrom(backgroundColor: _cobalt, foregroundColor: Colors.white),
                      onPressed: () => _pickAndInspect(ImageSource.camera),
                      icon: const Icon(Icons.camera_alt_outlined, size: 18),
                      label: const Text('Chụp đồng hồ'),
                    ),
                    OutlinedButton.icon(
                      onPressed: () => _pickAndInspect(ImageSource.gallery),
                      icon: const Icon(Icons.photo_library_outlined, size: 18),
                      label: const Text('Chọn ảnh'),
                    ),
                  ],
                ),
              ],
            ),
            if (_statusNote != null) ...[
              const SizedBox(height: 10),
              Container(
                width: double.infinity,
                padding: const EdgeInsets.all(10),
                decoration: BoxDecoration(
                  color: _emerald.withValues(alpha: 0.1),
                  borderRadius: BorderRadius.circular(8),
                  border: Border.all(color: _emerald.withValues(alpha: 0.35)),
                ),
                child: Text(_statusNote!, style: const TextStyle(fontWeight: FontWeight.w600, color: _emerald)),
              ),
            ],
            const SizedBox(height: 14),
            if (_capturedBytes == null)
              Container(
                width: double.infinity,
                height: 220,
                decoration: BoxDecoration(
                  color: const Color(0xFF10141D),
                  borderRadius: BorderRadius.circular(10),
                  border: Border.all(color: _cobalt, width: 1.5),
                ),
                child: Center(
                  child: Container(
                    width: 260,
                    height: 68,
                    decoration: BoxDecoration(
                      border: Border.all(color: const Color(0xFF22C55E), width: 2),
                      borderRadius: BorderRadius.circular(6),
                    ),
                    child: const Center(
                      child: Text(
                        'Đưa dãy bánh xe số vào khung\n(Nhấn Chụp hoặc Chọn ảnh để chạy AI)',
                        textAlign: TextAlign.center,
                        style: TextStyle(color: Colors.white70, fontSize: 12),
                      ),
                    ),
                  ),
                ),
              ),
            if (_qualityReport != null) ...[
              const SizedBox(height: 10),
              Container(
                padding: const EdgeInsets.all(10),
                decoration: BoxDecoration(
                  color: (_qualityReport!.passed ? _emerald : _vermilion).withValues(alpha: 0.1),
                  borderRadius: BorderRadius.circular(8),
                  border: Border.all(color: (_qualityReport!.passed ? _emerald : _vermilion).withValues(alpha: 0.4)),
                ),
                child: Row(
                  children: [
                    Icon(_qualityReport!.passed ? Icons.verified_outlined : Icons.warning_amber_rounded,
                        color: _qualityReport!.passed ? _emerald : _vermilion),
                    const SizedBox(width: 8),
                    Expanded(child: Text(_qualityReport!.message, style: const TextStyle(fontSize: 12.5, fontWeight: FontWeight.w600))),
                    if (!_qualityReport!.passed && _capturedBytes != null && _edgePred == null)
                      TextButton(
                        onPressed: () => _runInference(_capturedBytes!),
                        child: const Text('Chụp tiếp (Override)'),
                      ),
                  ],
                ),
              ),
            ],
            if (_busyInfer) ...[
              const SizedBox(height: 16),
              const LinearProgressIndicator(),
              const SizedBox(height: 6),
              const Text('Đang chạy ResNet18-UNet + DualOrientCRNN INT8...', style: TextStyle(fontSize: 12)),
            ],
            if (_edgePred != null) _buildResultPanel(_edgePred!, meter),
          ],
        ),
      ),
    );
  }

  Widget _buildResultPanel(EdgePrediction pred, MeterItem meter) {
    final val = pred.validation;
    final isAuto = val.status == 'AUTO_ACCEPT';
    final bannerColor = isAuto ? _emerald : _vermilion;

    return Container(
      margin: const EdgeInsets.only(top: 14),
      padding: const EdgeInsets.all(14),
      decoration: BoxDecoration(
        color: Colors.white,
        borderRadius: BorderRadius.circular(10),
        border: Border.all(color: bannerColor, width: 1.6),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Wrap(
            alignment: WrapAlignment.spaceBetween,
            crossAxisAlignment: WrapCrossAlignment.center,
            spacing: 8,
            runSpacing: 6,
            children: [
              Wrap(
                crossAxisAlignment: WrapCrossAlignment.center,
                spacing: 8,
                children: [
                  Container(
                    padding: const EdgeInsets.symmetric(horizontal: 9, vertical: 4),
                    decoration: BoxDecoration(color: bannerColor.withValues(alpha: 0.14), borderRadius: BorderRadius.circular(6)),
                    child: Text(val.status, style: TextStyle(fontFamily: 'monospace', fontWeight: FontWeight.w800, color: bannerColor)),
                  ),
                  Text('conf ${(val.conf * 100).toStringAsFixed(1)}% · ${val.confidenceTier}',
                      style: const TextStyle(fontFamily: 'monospace', fontSize: 12)),
                ],
              ),
              Text('${pred.elapsedMs > 0 ? "${pred.elapsedMs} ms · " : ""}${pred.rot180 ? "Auto-Flipped 180°" : "0°"}',
                  style: const TextStyle(fontFamily: 'monospace', fontSize: 11.5, color: Color(0xFF57606F))),
            ],
          ),
          const SizedBox(height: 12),
          // Mechanical wheel display
          Wrap(
            crossAxisAlignment: WrapCrossAlignment.center,
            spacing: 14,
            runSpacing: 10,
            children: [
              _buildWheelRow(val.intReading ?? '-----', val.decReading),
              Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text('Tiêu thụ dự kiến: ${val.usage ?? "—"} m³',
                      style: const TextStyle(fontWeight: FontWeight.w700, fontSize: 14)),
                  if (val.flags.isNotEmpty)
                    Wrap(
                      spacing: 6,
                      children: [
                        for (final fl in val.flags)
                          Chip(
                            label: Text(fl, style: const TextStyle(fontSize: 11, fontFamily: 'monospace', color: _vermilion)),
                            backgroundColor: _vermilion.withValues(alpha: 0.1),
                            visualDensity: VisualDensity.compact,
                          ),
                      ],
                    ),
                ],
              ),
            ],
          ),
          if (pred.stripPngBytes != null) ...[
            const SizedBox(height: 12),
            const Text('Dải số nắn thẳng (Strip Zoom 48×256 — đối chiếu trực tiếp khi sửa):',
                style: TextStyle(fontSize: 12, fontWeight: FontWeight.w600)),
            const SizedBox(height: 6),
            ClipRRect(
              borderRadius: BorderRadius.circular(6),
              child: Image.memory(pred.stripPngBytes!, height: 64, width: double.infinity, fit: BoxFit.contain),
            ),
          ],
          const SizedBox(height: 12),
          Row(
            children: [
              Expanded(
                flex: 2,
                child: TextField(
                  controller: _editCtrl,
                  keyboardType: const TextInputType.numberWithOptions(decimal: true),
                  style: const TextStyle(fontFamily: 'monospace', fontSize: 17, fontWeight: FontWeight.w700),
                  decoration: const InputDecoration(
                    labelText: 'Chỉ số chốt (sửa nhanh nếu REVIEW)',
                    border: OutlineInputBorder(),
                    isDense: true,
                  ),
                ),
              ),
              const SizedBox(width: 10),
              Expanded(
                flex: 3,
                child: TextField(
                  controller: _noteCtrl,
                  decoration: const InputDecoration(
                    labelText: 'Ghi chú hiện trường (rò rỉ / mờ kính...)',
                    border: OutlineInputBorder(),
                    isDense: true,
                  ),
                ),
              ),
            ],
          ),
          const SizedBox(height: 12),
          Wrap(
            spacing: 10,
            runSpacing: 8,
            children: [
              if (isAuto)
                ElevatedButton.icon(
                  style: ElevatedButton.styleFrom(backgroundColor: _emerald, foregroundColor: Colors.white),
                  onPressed: () => _confirmReading(useEdited: false),
                  icon: const Icon(Icons.check_circle_outline),
                  label: const Text('1-Tap Xác nhận & Hộ kế tiếp'),
                ),
              ElevatedButton.icon(
                style: ElevatedButton.styleFrom(backgroundColor: _cobalt, foregroundColor: Colors.white),
                onPressed: () => _confirmReading(useEdited: true),
                icon: const Icon(Icons.save_outlined),
                label: Text(isAuto ? 'Lưu số đã sửa' : 'Xác nhận / Lưu nhãn sửa tay'),
              ),
            ],
          ),
        ],
      ),
    );
  }

  Widget _buildWheelRow(String intPart, String? decPart) {
    Widget tile(String ch, Color bg) => Container(
          width: 28,
          height: 38,
          margin: const EdgeInsets.only(right: 3),
          alignment: Alignment.center,
          decoration: BoxDecoration(color: bg, borderRadius: BorderRadius.circular(5)),
          child: Text(ch, style: const TextStyle(color: Colors.white, fontFamily: 'monospace', fontSize: 18, fontWeight: FontWeight.w800)),
        );
    return Row(
      children: [
        for (final ch in intPart.split('')) tile(ch, _ink),
        if (decPart != null) ...[
          const Padding(
            padding: EdgeInsets.symmetric(horizontal: 2),
            child: Text('.', style: TextStyle(fontFamily: 'monospace', fontSize: 22, fontWeight: FontWeight.w900)),
          ),
          for (final ch in decPart.split('')) tile(ch, _vermilion),
        ],
      ],
    );
  }
}

class _StatusChip extends StatelessWidget {
  final String label;
  final Color color;
  const _StatusChip({required this.label, required this.color});

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 9, vertical: 5),
      decoration: BoxDecoration(
        color: color.withValues(alpha: 0.12),
        borderRadius: BorderRadius.circular(6),
        border: Border.all(color: color.withValues(alpha: 0.35)),
      ),
      child: Text(label, style: TextStyle(color: color, fontFamily: 'monospace', fontSize: 11.5, fontWeight: FontWeight.w700)),
    );
  }
}
