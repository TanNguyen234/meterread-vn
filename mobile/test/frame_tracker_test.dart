import 'package:flutter_test/flutter_test.dart';
import 'package:meterread_field/ai/ctc_validator.dart';
import 'package:meterread_field/ai/frame_tracker.dart';
import 'package:meterread_field/ai/quality_gate.dart';

ReadingValidationResult _autoRes(String r) => ReadingValidationResult(
      reading: r,
      intReading: r.split('.').first,
      decReading: r.contains('.') ? r.split('.')[1] : null,
      conf: 0.99,
      orientProb: 0.99,
      usage: 15,
      status: 'AUTO_ACCEPT',
      flags: const [],
      confidenceTier: 'HIGH',
    );

ReadingValidationResult _reviewRes(String r, List<String> flags, {double conf = 0.91, int? usage = 180}) =>
    ReadingValidationResult(
      reading: r,
      intReading: r.split('.').first,
      decReading: r.contains('.') ? r.split('.')[1] : null,
      conf: conf,
      orientProb: 0.98,
      usage: usage,
      status: 'REVIEW',
      flags: flags,
      confidenceTier: 'LOW',
    );

const _qOk = QualityReport(isTooDark: false, isBlurry: false, meanLuma: 110, laplacianVar: 120);
const _qDark = QualityReport(isTooDark: true, isBlurry: false, meanLuma: 28, laplacianVar: 100);
const _qBright = QualityReport(isTooDark: false, isBlurry: false, meanLuma: 118, laplacianVar: 100);

const _boxA = [
  [10, 10],
  [110, 10],
  [110, 40],
  [10, 40],
];
const _boxB = [
  [30, 10],
  [130, 10],
  [130, 40],
  [30, 40],
];

void main() {
  test('locks reading after 3 consecutive identical AUTO_ACCEPT frames', () {
    final t = FrameTracker(requiredConsensus: 3);
    final o1 = t.onPrediction(validation: _autoRes('00423.037'), box: _boxA, quality: _qOk, rot180: false, nowMs: 100);
    expect(o1.phase, ScanPhase.tracking);
    expect(o1.consensusCount, 1);

    final o2 = t.onPrediction(validation: _autoRes('00423.037'), box: _boxA, quality: _qOk, rot180: false, nowMs: 350);
    expect(o2.phase, ScanPhase.tracking);
    expect(o2.consensusCount, 2);

    final o3 = t.onPrediction(validation: _autoRes('00423.037'), box: _boxA, quality: _qOk, rot180: false, nowMs: 600);
    expect(o3.phase, ScanPhase.consensusLocked);
    expect(o3.consensusCount, 3);
    expect(o3.candidateReading, '00423.037');
    expect(o3.shouldOpenReview, isFalse);
  });

  test('resets consensus count when reading changes mid-stream', () {
    final t = FrameTracker(requiredConsensus: 3);
    t.onPrediction(validation: _autoRes('00423.037'), box: _boxA, quality: _qOk, rot180: false, nowMs: 100);
    t.onPrediction(validation: _autoRes('00423.037'), box: _boxA, quality: _qOk, rot180: false, nowMs: 300);

    final changed = t.onPrediction(validation: _autoRes('00423.038'), box: _boxA, quality: _qOk, rot180: false, nowMs: 500);
    expect(changed.phase, ScanPhase.tracking);
    expect(changed.consensusCount, 1);
    expect(changed.candidateReading, '00423.038');
  });

  test('reports alignmentHint for TOO_FAR and OFF_CENTER without opening review', () {
    final t = FrameTracker();
    final far = t.onPrediction(
      validation: _reviewRes('', const ['NO_METER_DETECTED'], conf: 0.0, usage: null),
      box: _boxA,
      quality: _qOk,
      rot180: false,
      nowMs: 100,
      alignmentIssue: 'TOO_FAR',
    );
    expect(far.phase, ScanPhase.alignmentHint);
    expect(far.shouldOpenReview, isFalse);
    expect(far.canInspectNow, isFalse);
    expect(far.cueMessage, contains('lại gần'));

    final off = t.onPrediction(
      validation: _reviewRes('', const ['NO_METER_DETECTED'], conf: 0.0, usage: null),
      box: _boxA,
      quality: _qOk,
      rot180: false,
      nowMs: 300,
      alignmentIssue: 'OFF_CENTER',
    );
    expect(off.phase, ScanPhase.alignmentHint);
    expect(off.cueMessage, contains('giữa khung'));
  });

  test('reports lowConfidence live with exact percentage and never auto-opens drawer', () {
    final t = FrameTracker(lowConfWarnThr: 0.75);
    final low = t.onPrediction(
      validation: _reviewRes('00099.812', const ['WRONG_LENGTH', 'LOW_CONFIDENCE'], conf: 0.52, usage: null),
      box: _boxA,
      quality: _qOk,
      rot180: false,
      nowMs: 100,
    );
    expect(low.phase, ScanPhase.lowConfidence);
    expect(low.shouldOpenReview, isFalse);
    expect(low.canInspectNow, isTrue);
    expect(low.confidence, closeTo(0.52, 1e-6));
    expect(low.cueMessage, contains('52%'));
  });

  test('keeps structural anomaly alerts live on screen without auto-opening review drawer', () {
    final t = FrameTracker(requiredAnomalyFrames: 2);
    final a1 = t.onPrediction(
      validation: _reviewRes('00001.056', const ['LOW_CONFIDENCE', 'BACKWARD_READING'], conf: 0.93, usage: -404),
      box: _boxA,
      quality: _qOk,
      rot180: false,
      nowMs: 100,
    );
    expect(a1.phase, ScanPhase.anomalyAlert);
    expect(a1.shouldOpenReview, isFalse);
    expect(a1.canInspectNow, isTrue);
    expect(a1.usage, -404);

    final a2 = t.onPrediction(
      validation: _reviewRes('00001.056', const ['ABNORMAL_SPIKE'], conf: 0.93, usage: 180),
      box: _boxA,
      quality: _qOk,
      rot180: false,
      nowMs: 350,
    );
    expect(a2.phase, ScanPhase.anomalyAlert);
    expect(a2.shouldOpenReview, isFalse);
    expect(a2.canInspectNow, isTrue);
  });

  test('auto-torch enables after 1s continuous darkness and uses hysteresis before auto-off', () {
    final t = FrameTracker(darkThr: 45, brightOffThr: 90, darkHoldMs: 1000);
    final d0 = t.onQualityIssue(_qDark, nowMs: 0, autoTorchEnabled: true);
    expect(d0.shouldEnableAutoTorch, isFalse);

    final d1 = t.onQualityIssue(_qDark, nowMs: 700, autoTorchEnabled: true);
    expect(d1.shouldEnableAutoTorch, isFalse);

    final d2 = t.onQualityIssue(_qDark, nowMs: 1050, autoTorchEnabled: true);
    expect(d2.shouldEnableAutoTorch, isTrue);

    // Mid-brightness (60) must NOT disable torch (prevents strobe oscillation)
    const qMid = QualityReport(isTooDark: false, isBlurry: false, meanLuma: 60, laplacianVar: 100);
    final m = t.onPrediction(validation: _autoRes('00423.000'), box: _boxA, quality: qMid, rot180: false, nowMs: 1400);
    expect(m.shouldDisableAutoTorch, isFalse);

    // Genuinely bright (> 90) allows auto-off
    final b = t.onPrediction(validation: _autoRes('00423.000'), box: _boxA, quality: _qBright, rot180: false, nowMs: 1800);
    expect(b.shouldDisableAutoTorch, isTrue);
  });

  test('smooths quad coordinates with EMA to reduce live jitter', () {
    final t = FrameTracker(quadAlpha: 0.5);
    final o1 = t.onPrediction(validation: _autoRes('00423.000'), box: _boxA, quality: _qOk, rot180: false, nowMs: 0);
    expect(o1.smoothedQuad![0][0], closeTo(10.0, 1e-6));

    final o2 = t.onPrediction(validation: _autoRes('00423.000'), box: _boxB, quality: _qOk, rot180: false, nowMs: 250);
    expect(o2.smoothedQuad![0][0], closeTo(20.0, 1e-6));
  });
}
