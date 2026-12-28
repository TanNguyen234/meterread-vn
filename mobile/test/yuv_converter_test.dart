import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:meterread_field/ai/geometry.dart';
import 'package:meterread_field/ai/yuv_converter.dart';

void main() {
  test('evaluateLumaPlaneQuality detects dark and sharp scenes directly from Y plane', () {
    final dark = Uint8List(64 * 48)..fillRange(0, 64 * 48, 20);
    final qrDark = evaluateLumaPlaneQuality(yPlane: dark, width: 64, height: 48, bytesPerRow: 64);
    expect(qrDark.isTooDark, isTrue);
    expect(qrDark.isBlurry, isTrue);
    expect(qrDark.meanLuma, closeTo(20.0, 0.5));

    final sharp = Uint8List(64 * 48);
    for (int y = 0; y < 48; y++) {
      for (int x = 0; x < 64; x++) {
        sharp[y * 64 + x] = ((x + y) % 2 == 0) ? 40 : 200;
      }
    }
    final qrSharp = evaluateLumaPlaneQuality(yPlane: sharp, width: 64, height: 48, bytesPerRow: 64);
    expect(qrSharp.isTooDark, isFalse);
    expect(qrSharp.isBlurry, isFalse);
    expect(qrSharp.meanLuma, closeTo(120.0, 2.0));
  });

  test('evaluateLumaRoiQuality catches blur inside center reticle despite sharp outer border', () {
    const w = 100;
    const h = 100;
    final y = Uint8List(w * h);
    for (int r = 0; r < h; r++) {
      for (int c = 0; c < w; c++) {
        final inCenter = c >= 12 && c <= 88 && r >= 22 && r <= 75;
        y[r * w + c] = inCenter ? 128 : (((r + c) % 2 == 0) ? 20 : 240);
      }
    }
    final roi = evaluateLumaRoiQuality(yPlane: y, width: w, height: h, bytesPerRow: w, rotationDegrees: 0);
    expect(roi.isTooDark, isFalse);
    expect(roi.isBlurry, isTrue);
    expect(roi.laplacianVar, lessThan(10.0));
  });

  test('convertYuv420PlanesToRgb rotates 90 degrees accurately', () {
    const w = 4;
    const h = 2;
    final y = Uint8List.fromList([
      250, 250, 20, 20,
      250, 250, 20, 20,
    ]);
    final u = Uint8List(2)..fillRange(0, 2, 128);
    final v = Uint8List(2)..fillRange(0, 2, 128);

    final rot = convertYuv420PlanesToRgb(
      yBytes: y,
      yBytesPerRow: w,
      uBytes: u,
      uBytesPerRow: 2,
      uBytesPerPixel: 1,
      vBytes: v,
      vBytesPerRow: 2,
      vBytesPerPixel: 1,
      width: w,
      height: h,
      rotationDegrees: 90,
    );

    expect(rot.width, h);
    expect(rot.height, w);
    expect(rot.getPixel(1, 0).r, greaterThan(230));
    expect(rot.getPixel(1, 3).r, lessThan(40));
  });

  test('yuv420ToLetterboxNchw matches convertYuv420PlanesToRgb + letterboxRgb for 0 and 90 deg', () {
    const w = 80;
    const h = 40;
    final y = Uint8List(w * h);
    final u = Uint8List((w ~/ 2) * (h ~/ 2));
    final v = Uint8List((w ~/ 2) * (h ~/ 2));
    for (int r = 0; r < h; r++) {
      for (int c = 0; c < w; c++) {
        y[r * w + c] = (c < w ~/ 2) ? 210 : 45;
      }
    }
    for (int r = 0; r < h ~/ 2; r++) {
      for (int c = 0; c < w ~/ 2; c++) {
        final idx = r * (w ~/ 2) + c;
        u[idx] = (r < h ~/ 4) ? 160 : 100;
        v[idx] = (c < w ~/ 4) ? 150 : 110;
      }
    }

    for (final rot in [0, 90]) {
      final rgb = convertYuv420PlanesToRgb(
        yBytes: y,
        yBytesPerRow: w,
        uBytes: u,
        uBytesPerRow: w ~/ 2,
        uBytesPerPixel: 1,
        vBytes: v,
        vBytesPerRow: w ~/ 2,
        vBytesPerPixel: 1,
        width: w,
        height: h,
        rotationDegrees: rot,
      );
      final (lb, meta) = letterboxRgb(rgb, target: 320, fill: 114);
      final ref = imageToNchwNorm(lb);

      final (direct, dMeta, uw, uh) = yuv420ToLetterboxNchw(
        yBytes: y,
        yBytesPerRow: w,
        uBytes: u,
        uBytesPerRow: w ~/ 2,
        uBytesPerPixel: 1,
        vBytes: v,
        vBytesPerRow: w ~/ 2,
        vBytesPerPixel: 1,
        width: w,
        height: h,
        rotationDegrees: rot,
        target: 320,
        fill: 114,
      );

      expect(uw, rgb.width);
      expect(uh, rgb.height);
      expect(dMeta.padX, meta.padX);
      expect(dMeta.padY, meta.padY);
      expect(dMeta.newW, meta.newW);
      expect(dMeta.newH, meta.newH);

      // Check letterbox fill border matches exactly
      expect(direct[0], closeTo(ref[0], 1e-4));
      // Check interior region average matches closely (nearest vs linear resize)
      double diffSum = 0.0;
      int cnt = 0;
      for (int ty = 10; ty < dMeta.newH - 10; ty += 8) {
        for (int tx = 10; tx < dMeta.newW - 10; tx += 8) {
          final idx = (dMeta.padY + ty) * 320 + dMeta.padX + tx;
          diffSum += (direct[idx] - ref[idx]).abs();
          cnt++;
        }
      }
      expect(diffSum / cnt, lessThan(0.08));
    }
  });

  test('warpMeterStripFromYuv420 matches RGB warpMeterStrip orientation and values', () {
    const w = 64;
    const h = 32;
    final y = Uint8List(w * h);
    final u = Uint8List((w ~/ 2) * (h ~/ 2))..fillRange(0, (w ~/ 2) * (h ~/ 2), 128);
    final v = Uint8List((w ~/ 2) * (h ~/ 2))..fillRange(0, (w ~/ 2) * (h ~/ 2), 128);
    for (int r = 0; r < h; r++) {
      for (int c = 0; c < w; c++) {
        y[r * w + c] = c < w ~/ 2 ? 220 : 30;
      }
    }

    final quad = [
      const Point2D(4, 4),
      const Point2D(60, 4),
      const Point2D(60, 28),
      const Point2D(4, 28),
    ];

    final strip = warpMeterStripFromYuv420(
      yBytes: y,
      yBytesPerRow: w,
      uBytes: u,
      uBytesPerRow: w ~/ 2,
      uBytesPerPixel: 1,
      vBytes: v,
      vBytesPerRow: w ~/ 2,
      vBytesPerPixel: 1,
      width: w,
      height: h,
      quadUpright: quad,
      rotationDegrees: 0,
      outW: 64,
      outH: 16,
    );

    expect(strip.width, 64);
    expect(strip.height, 16);
    // Left half should be bright, right half dark
    expect(strip.getPixel(8, 8).r, greaterThan(200));
    expect(strip.getPixel(56, 8).r, lessThan(50));
  });
}
