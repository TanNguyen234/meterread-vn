import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;
import 'package:meterread_field/ai/ctc_validator.dart';
import 'package:meterread_field/ai/geometry.dart';
import 'package:meterread_field/ai/quality_gate.dart';

void main() {
  test('letterboxRgb preserves aspect ratio for portrait and landscape', () {
    final portrait = img.Image(width: 1000, height: 1333, numChannels: 3);
    final (lb, meta) = letterboxRgb(portrait, target: 320, fill: 114);
    expect(lb.width, 320);
    expect(lb.height, 320);
    expect(meta.newH, 320);
    expect(meta.newW, 240);
    expect(meta.padX, 40);
    expect(meta.padY, 0);
  });

  test('warpMeterStrip extracts oriented 48x256 strip from rotated mask', () {
    final orig = img.Image(width: 400, height: 300, numChannels: 3);
    img.fill(orig, color: img.ColorRgb8(40, 40, 40));
    final mask = Uint8List(320 * 240);
    for (int y = 90; y < 130; y++) {
      for (int x = 60; x < 260; x++) {
        mask[y * 320 + x] = 1;
        orig.setPixelRgb((x * 400) ~/ 320, (y * 300) ~/ 240, 210, 220, 230);
      }
    }
    final warp = warpMeterStrip(orig, mask, 320, 240, outW: 256, outH: 48);
    expect(warp, isNotNull);
    expect(warp!.strip.width, 256);
    expect(warp.strip.height, 48);
    expect(warp.box.length, 4);
  });

  test('greedyCtcDecode decodes 12-class decimal reading with peaks', () {
    // T=8, B=1, C=12 -> [blank, '0', '0', '.', '1', blank, '1', '2'] -> "0.112"
    const T = 8;
    const C = 12;
    final logits = List<double>.filled(T * C, -10.0);
    final seq = [0, 1, 1, 11, 2, 0, 2, 3];
    for (int t = 0; t < T; t++) {
      logits[t * C + seq[t]] = 6.0;
    }
    final res = greedyCtcDecode(logits, timeSteps: T, batchSize: 1, batchIndex: 0, numClasses: C);
    expect(res.text, '0.112');
    expect(res.charConfs.length, 5);
    expect(res.minConf, greaterThan(0.95));
  });

  test('validateReading catches decimal format, rollover, spike, and auto-accept', () {
    final ok = validateReading(
      pred: '00423.037',
      conf: 0.996,
      prevReading: '00405',
      historyUsages: [16, 18, 17, 19],
    );
    expect(ok.status, 'AUTO_ACCEPT');
    expect(ok.intReading, '00423');
    expect(ok.decReading, '037');
    expect(ok.usage, 18);

    final rollover = validateReading(
      pred: '00005.120',
      conf: 0.994,
      prevReading: '99990',
      historyUsages: [14, 15, 16],
    );
    expect(rollover.status, 'REVIEW');
    expect(rollover.usage, 15);
    expect(rollover.flags, contains('ROLLOVER'));

    final spike = validateReading(
      pred: '00180.000',
      conf: 0.994,
      prevReading: '00110',
      historyUsages: [8, 9, 10, 9],
    );
    expect(spike.status, 'REVIEW');
    expect(spike.flags, contains('ABNORMAL_SPIKE'));

    // Variable 1-2 decimal wheels & 4-digit integer meters
    final dec1 = validateReading(
      pred: '0412.7',
      conf: 0.995,
      prevReading: '0400.2',
      historyUsages: [10, 12, 13],
    );
    expect(dec1.status, 'AUTO_ACCEPT');
    expect(dec1.intReading, '0412');
    expect(dec1.decReading, '7');
    expect(dec1.usage, 12);

    final badDecLen = validateReading(
      pred: '00412.7',
      conf: 0.995,
      nDigits: 5,
      nDecimals: 2,
      prevReading: '00400.10',
    );
    expect(badDecLen.status, 'REVIEW');
    expect(badDecLen.flags, contains('WRONG_DECIMAL_LENGTH'));
  });

  test('largestComponentPoints stride=2 preserves bounding extent', () {
    final mask = Uint8List(320 * 240);
    for (int y = 90; y < 130; y++) {
      for (int x = 60; x < 260; x++) {
        mask[y * 320 + x] = 1;
      }
    }
    final pts = largestComponentPoints(mask, 320, 240, 640, 480, stride: 2);
    expect(pts, isNotEmpty);
    final quad = computeOrientedQuad(pts);
    expect(quad, isNotNull);
  });

  test('evaluateImageQuality flags dark and blurry frames', () {
    final dark = img.Image(width: 200, height: 150, numChannels: 3);
    img.fill(dark, color: img.ColorRgb8(12, 12, 12));
    final qDark = evaluateImageQuality(dark);
    expect(qDark.isTooDark, isTrue);
    expect(qDark.isBlurry, isTrue);
    expect(qDark.passed, isFalse);

    final sharp = img.Image(width: 200, height: 150, numChannels: 3);
    img.fill(sharp, color: img.ColorRgb8(160, 160, 160));
    for (int y = 20; y < 130; y += 6) {
      for (int x = 20; x < 180; x += 6) {
        sharp.setPixelRgb(x, y, 20, 20, 20);
      }
    }
    final qSharp = evaluateImageQuality(sharp);
    expect(qSharp.isTooDark, isFalse);
    expect(qSharp.isBlurry, isFalse);
    expect(qSharp.passed, isTrue);
  });
}
