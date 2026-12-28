import 'ctc_validator.dart';
import 'quality_gate.dart';

enum ScanPhase {
  searching,
  qualityWarning,
  alignmentHint,
  lowConfidence,
  tracking,
  consensusLocked,
  anomalyAlert,
}

class TrackerOutput {
  final ScanPhase phase;
  final String? candidateReading;
  final double? confidence;
  final int? usage;
  final bool rot180;
  final int consensusCount;
  final int requiredConsensus;
  final List<List<double>>? smoothedQuad;
  final bool shouldEnableAutoTorch;
  final bool shouldDisableAutoTorch;
  final bool shouldOpenReview;
  final bool canInspectNow;
  final String cueMessage;
  final String? subHint;
  final List<String> flags;

  const TrackerOutput({
    required this.phase,
    required this.candidateReading,
    this.confidence,
    this.usage,
    this.rot180 = false,
    required this.consensusCount,
    required this.requiredConsensus,
    required this.smoothedQuad,
    required this.shouldEnableAutoTorch,
    required this.shouldDisableAutoTorch,
    required this.shouldOpenReview,
    this.canInspectNow = false,
    required this.cueMessage,
    this.subHint,
    required this.flags,
  });

  double get progress => requiredConsensus <= 0 ? 0.0 : (consensusCount / requiredConsensus).clamp(0.0, 1.0);
}

/// Pure-Dart temporal consensus tracker & auto-torch hysteresis controller.
/// Keeps all alerts, confidence %, and guidance live on the camera screen and
/// NEVER force-opens modal review drawers over the live stream.
class FrameTracker {
  final int requiredConsensus;
  final int requiredAnomalyFrames;
  final double quadAlpha;
  final double darkThr;
  final double brightOffThr;
  final int darkHoldMs;
  final double lowConfWarnThr;

  String? _lastAutoReading;
  int _autoCount = 0;
  List<List<double>>? _smoothedQuad;
  int? _darkSinceMs;
  bool _autoTorchActive = false;

  FrameTracker({
    this.requiredConsensus = 3,
    this.requiredAnomalyFrames = 2,
    this.quadAlpha = 0.72,
    this.darkThr = 45.0,
    this.brightOffThr = 90.0,
    this.darkHoldMs = 1000,
    this.lowConfWarnThr = 0.75,
  });

  void resetReadingState() {
    _lastAutoReading = null;
    _autoCount = 0;
    _smoothedQuad = null;
  }

  void resetAll() {
    resetReadingState();
    _darkSinceMs = null;
    _autoTorchActive = false;
  }

  void syncTorchState(bool isTorchOn) {
    _autoTorchActive = isTorchOn;
    if (!isTorchOn) {
      _darkSinceMs = null;
    }
  }

  (bool enable, bool disable) _updateAutoTorch(double meanLuma, int nowMs, bool autoModeEnabled) {
    if (!autoModeEnabled) {
      _darkSinceMs = null;
      return (false, false);
    }

    if (!_autoTorchActive) {
      if (meanLuma < darkThr) {
        _darkSinceMs ??= nowMs;
        if (nowMs - _darkSinceMs! >= darkHoldMs) {
          _autoTorchActive = true;
          return (true, false);
        }
      } else {
        _darkSinceMs = null;
      }
      return (false, false);
    } else {
      // Hysteresis: only suggest auto-off when scene is genuinely bright
      if (meanLuma > brightOffThr) {
        _autoTorchActive = false;
        _darkSinceMs = null;
        return (false, true);
      }
      return (false, false);
    }
  }

  List<List<double>>? _smoothQuad(List<List<int>>? rawBox) {
    if (rawBox == null || rawBox.length != 4) {
      _smoothedQuad = null;
      return null;
    }
    final incoming = [for (final pt in rawBox) [pt[0].toDouble(), pt[1].toDouble()]];
    if (_smoothedQuad == null || _smoothedQuad!.length != 4) {
      _smoothedQuad = incoming;
      return incoming;
    }
    final prev = _smoothedQuad!;
    final next = <List<double>>[];
    for (int i = 0; i < 4; i++) {
      next.add([
        prev[i][0] + quadAlpha * (incoming[i][0] - prev[i][0]),
        prev[i][1] + quadAlpha * (incoming[i][1] - prev[i][1]),
      ]);
    }
    _smoothedQuad = next;
    return next;
  }

  /// Processes a camera quality report when AI inference is skipped due to poor exposure/focus.
  TrackerOutput onQualityIssue(
    QualityReport q, {
    required int nowMs,
    bool autoTorchEnabled = true,
  }) {
    _lastAutoReading = null;
    _autoCount = 0;
    final (enableTorch, disableTorch) = _updateAutoTorch(q.meanLuma, nowMs, autoTorchEnabled);

    final cue = q.isTooDark && q.isBlurry
        ? 'Hố tối & rung mờ — bật Flash và giữ yên tay'
        : q.isTooDark
            ? (autoTorchEnabled ? 'Thiếu sáng — đang kích hoạt Flash tự động...' : 'Hố tối — chạm nút Flash bên dưới')
            : 'Ảnh bị nhòe — giữ chắc tay hoặc chạm lấy nét';
    final sub = q.isTooDark
        ? 'Sáng ${q.meanLuma.toStringAsFixed(0)} < 45 · Nét ${q.laplacianVar.toStringAsFixed(0)}'
        : 'Độ nét ${q.laplacianVar.toStringAsFixed(0)} < 65 · Giữ yên máy trước mặt đồng hồ';

    return TrackerOutput(
      phase: ScanPhase.qualityWarning,
      candidateReading: null,
      consensusCount: 0,
      requiredConsensus: requiredConsensus,
      smoothedQuad: _smoothedQuad,
      shouldEnableAutoTorch: enableTorch,
      shouldDisableAutoTorch: disableTorch,
      shouldOpenReview: false,
      canInspectNow: false,
      cueMessage: cue,
      subHint: sub,
      flags: [
        if (q.isTooDark) 'TOO_DARK',
        if (q.isBlurry) 'BLURRY',
      ],
    );
  }

  /// Processes a completed AI inference frame alongside its quality metrics & reticle gate.
  TrackerOutput onPrediction({
    required ReadingValidationResult validation,
    required List<List<int>>? box,
    required QualityReport quality,
    required bool rot180,
    required int nowMs,
    bool autoTorchEnabled = true,
    String? alignmentIssue,
  }) {
    final (enableTorch, disableTorch) = _updateAutoTorch(quality.meanLuma, nowMs, autoTorchEnabled);
    final quad = _smoothQuad(box);

    if (alignmentIssue == 'TOO_FAR' && box != null) {
      _lastAutoReading = null;
      _autoCount = 0;
      return TrackerOutput(
        phase: ScanPhase.alignmentHint,
        candidateReading: null,
        consensusCount: 0,
        requiredConsensus: requiredConsensus,
        smoothedQuad: quad,
        shouldEnableAutoTorch: enableTorch,
        shouldDisableAutoTorch: disableTorch,
        shouldOpenReview: false,
        canInspectNow: false,
        cueMessage: 'Đưa camera lại gần dãy số hơn',
        subHint: 'Dãy số còn quá nhỏ để đọc chính xác',
        flags: const ['TOO_FAR'],
      );
    }

    if (alignmentIssue == 'OFF_CENTER' && box != null) {
      _lastAutoReading = null;
      _autoCount = 0;
      return TrackerOutput(
        phase: ScanPhase.alignmentHint,
        candidateReading: null,
        consensusCount: 0,
        requiredConsensus: requiredConsensus,
        smoothedQuad: quad,
        shouldEnableAutoTorch: enableTorch,
        shouldDisableAutoTorch: disableTorch,
        shouldOpenReview: false,
        canInspectNow: false,
        cueMessage: 'Căn dãy số vào giữa khung ngắm',
        subHint: 'Giữ dãy bánh xe nằm trong 4 góc khung',
        flags: const ['OFF_CENTER'],
      );
    }

    if (box == null || validation.flags.contains('NO_METER_DETECTED')) {
      _lastAutoReading = null;
      _autoCount = 0;
      return TrackerOutput(
        phase: ScanPhase.searching,
        candidateReading: null,
        consensusCount: 0,
        requiredConsensus: requiredConsensus,
        smoothedQuad: null,
        shouldEnableAutoTorch: enableTorch,
        shouldDisableAutoTorch: disableTorch,
        shouldOpenReview: false,
        canInspectNow: false,
        cueMessage: 'Đưa dãy bánh xe số vào khung',
        subHint: 'Đưa mặt đồng hồ song song với màn hình',
        flags: validation.flags,
      );
    }

    if (validation.status == 'AUTO_ACCEPT' && validation.reading != null) {
      final r = validation.reading!;
      if (_lastAutoReading == r) {
        _autoCount++;
      } else {
        _lastAutoReading = r;
        _autoCount = 1;
      }

      if (_autoCount >= requiredConsensus) {
        final lockedReading = r;
        _lastAutoReading = null;
        _autoCount = requiredConsensus;
        return TrackerOutput(
          phase: ScanPhase.consensusLocked,
          candidateReading: lockedReading,
          confidence: validation.conf,
          usage: validation.usage,
          rot180: rot180,
          consensusCount: requiredConsensus,
          requiredConsensus: requiredConsensus,
          smoothedQuad: quad,
          shouldEnableAutoTorch: enableTorch,
          shouldDisableAutoTorch: disableTorch,
          shouldOpenReview: false,
          canInspectNow: true,
          cueMessage: rot180 ? 'Đã khóa số · Tự lật 180°' : 'Đã khóa số chuẩn',
          subHint: 'Tự lưu & chuyển sang hộ kế tiếp',
          flags: const [],
        );
      }

      final flipNote = rot180 ? ' · Tự lật 180°' : '';
      return TrackerOutput(
        phase: ScanPhase.tracking,
        candidateReading: r,
        confidence: validation.conf,
        usage: validation.usage,
        rot180: rot180,
        consensusCount: _autoCount,
        requiredConsensus: requiredConsensus,
        smoothedQuad: quad,
        shouldEnableAutoTorch: enableTorch,
        shouldDisableAutoTorch: disableTorch,
        shouldOpenReview: false,
        canInspectNow: true,
        cueMessage: 'Giữ yên $_autoCount/$requiredConsensus$flipNote',
        subHint: 'Đủ $requiredConsensus khung giống nhau sẽ tự chốt',
        flags: const [],
      );
    }

    // Non-accept reading: NEVER auto-pop modal drawer during live stream.
    _lastAutoReading = null;
    _autoCount = 0;

    final pct = (validation.conf * 100).round();
    final hasStructuralAlert = validation.flags.any((f) =>
        f == 'ABNORMAL_SPIKE' ||
        f == 'BACKWARD_READING' ||
        f == 'MINOR_BACKWARD_1' ||
        f == 'ZERO_USAGE' ||
        f == 'ROLLOVER' ||
        f == 'EXCEEDS_MAX_USAGE' ||
        f == 'WRONG_LENGTH');
    final hasReading = validation.reading != null && validation.reading!.isNotEmpty;

    if (validation.conf < lowConfWarnThr || (!hasStructuralAlert && validation.flags.contains('LOW_CONFIDENCE'))) {
      return TrackerOutput(
        phase: ScanPhase.lowConfidence,
        candidateReading: hasReading ? validation.reading : null,
        confidence: validation.conf,
        usage: validation.usage,
        rot180: rot180,
        consensusCount: 0,
        requiredConsensus: requiredConsensus,
        smoothedQuad: quad,
        shouldEnableAutoTorch: enableTorch,
        shouldDisableAutoTorch: disableTorch,
        shouldOpenReview: false,
        canInspectNow: hasReading,
        cueMessage: 'Độ tin cậy thấp ($pct%) — giữ yên & đưa gần hơn',
        subHint: 'Chạm màn hình để lấy nét hoặc bật Flash',
        flags: validation.flags,
      );
    }

    return TrackerOutput(
      phase: ScanPhase.anomalyAlert,
      candidateReading: hasReading ? validation.reading : null,
      confidence: validation.conf,
      usage: validation.usage,
      rot180: rot180,
      consensusCount: 0,
      requiredConsensus: requiredConsensus,
      smoothedQuad: quad,
      shouldEnableAutoTorch: enableTorch,
      shouldDisableAutoTorch: disableTorch,
      shouldOpenReview: false,
      canInspectNow: hasReading,
      cueMessage: buildCompactCue(validation.flags, rot180: rot180),
      subHint: 'Chạm Kiểm tra / Sửa để đối chiếu dải số zoom',
      flags: validation.flags,
    );
  }

  static String buildCompactCue(List<String> flags, {bool rot180 = false}) {
    if (flags.contains('BACKWARD_READING') || flags.contains('MINOR_BACKWARD_1')) {
      return 'Chỉ số nhỏ hơn kỳ trước!';
    }
    if (flags.contains('ROLLOVER')) {
      return 'Nghi quay vòng đồng hồ — cần xác nhận';
    }
    if (flags.contains('ABNORMAL_SPIKE') || flags.contains('EXCEEDS_MAX_USAGE')) {
      return 'Tiêu thụ tăng đột biến!';
    }
    if (flags.contains('ZERO_USAGE')) {
      return 'Nghi kẹt số (0 m³) — kiểm tra đồng hồ';
    }
    if (flags.contains('WRONG_DECIMAL_LENGTH')) {
      return 'Sai số bánh xe đỏ — căn đủ phần thập phân';
    }
    if (flags.contains('WRONG_LENGTH')) {
      return 'Sai số chữ số — căn sát khung số';
    }
    if (flags.contains('LOW_ORIENT_CONF')) {
      return 'Góc nghiêng khó đọc — xoay thẳng camera';
    }
    if (flags.contains('LOW_CONFIDENCE')) {
      return 'Số chưa đủ rõ (<95%) — giữ yên tay';
    }
    if (flags.contains('INVALID_FORMAT')) {
      return 'Đọc chưa trọn dãy số — căn lại khung';
    }
    if (flags.contains('NO_PREV_CONTEXT')) {
      return 'Thiếu chỉ số kỳ trước — kiểm tra tay';
    }
    return rot180 ? 'Tự lật 180° — cần kiểm tra' : 'Cần kiểm tra chỉ số';
  }
}
