import 'dart:math' as math;
import 'dart:typed_data';

import 'package:camera/camera.dart';
import 'package:image/image.dart' as img;

import 'geometry.dart';
import 'quality_gate.dart';

/// Evaluates exposure and sharpness directly from a camera Y (luminance) plane
/// without decoding JPEG or converting U/V planes.
QualityReport evaluateLumaPlaneQuality({
  required Uint8List yPlane,
  required int width,
  required int height,
  required int bytesPerRow,
  int bytesPerPixel = 1,
  double darkThr = 45.0,
  double blurThr = 55.0,
}) {
  return _evaluateYSubregion(
    yPlane: yPlane,
    width: width,
    height: height,
    bytesPerRow: bytesPerRow,
    bytesPerPixel: bytesPerPixel,
    x0: 0,
    y0: 0,
    roiW: width,
    roiH: height,
    darkThr: darkThr,
    blurThr: blurThr,
  );
}

/// Evaluates exposure & Laplacian sharpness inside the central reticle ROI
/// mapped into upright coordinates (`rotationDegrees`), so background walls or
/// bright monitor bezels cannot mask blur on the actual water meter.
QualityReport evaluateLumaRoiQuality({
  required Uint8List yPlane,
  required int width,
  required int height,
  required int bytesPerRow,
  int bytesPerPixel = 1,
  int rotationDegrees = 0,
  double darkThr = 45.0,
  double blurThr = 65.0,
}) {
  final rot = ((rotationDegrees % 360) + 360) % 360;
  final swapWH = rot == 90 || rot == 270;
  final uprightW = swapWH ? height : width;
  final uprightH = swapWH ? width : height;

  final uX0 = (uprightW * 0.15).floor();
  final uX1 = (uprightW * 0.85).ceil();
  final uY0 = (uprightH * 0.25).floor();
  final uY1 = (uprightH * 0.72).ceil();

  // Map upright ROI corners back into raw sensor coordinates
  int minRx = width - 1, maxRx = 0, minRy = height - 1, maxRy = 0;
  for (final corner in [
    [uX0, uY0],
    [uX1 - 1, uY0],
    [uX0, uY1 - 1],
    [uX1 - 1, uY1 - 1],
  ]) {
    final (rx, ry) = _uprightToRaw(corner[0], corner[1], width, height, rot);
    minRx = math.min(minRx, rx);
    maxRx = math.max(maxRx, rx);
    minRy = math.min(minRy, ry);
    maxRy = math.max(maxRy, ry);
  }
  minRx = minRx.clamp(0, math.max(0, width - 1));
  maxRx = maxRx.clamp(minRx, math.max(0, width - 1));
  minRy = minRy.clamp(0, math.max(0, height - 1));
  maxRy = maxRy.clamp(minRy, math.max(0, height - 1));

  return _evaluateYSubregion(
    yPlane: yPlane,
    width: width,
    height: height,
    bytesPerRow: bytesPerRow,
    bytesPerPixel: bytesPerPixel,
    x0: minRx,
    y0: minRy,
    roiW: maxRx - minRx + 1,
    roiH: maxRy - minRy + 1,
    darkThr: darkThr,
    blurThr: blurThr,
  );
}

QualityReport _evaluateYSubregion({
  required Uint8List yPlane,
  required int width,
  required int height,
  required int bytesPerRow,
  required int bytesPerPixel,
  required int x0,
  required int y0,
  required int roiW,
  required int roiH,
  required double darkThr,
  required double blurThr,
}) {
  const sampleW = 160;
  const sampleH = 120;
  final outW = math.min(sampleW, roiW);
  final outH = math.min(sampleH, roiH);
  if (outW < 3 || outH < 3 || yPlane.isEmpty) {
    return const QualityReport(
      isTooDark: false,
      isBlurry: false,
      meanLuma: 128.0,
      laplacianVar: 100.0,
    );
  }

  final luma = Float32List(outW * outH);
  double sum = 0.0;
  final maxLen = yPlane.length;

  for (int sy = 0; sy < outH; sy++) {
    final srcY = (y0 + (sy * roiH) ~/ outH).clamp(0, math.max(0, height - 1)).toInt();
    final rowBase = srcY * bytesPerRow;
    for (int sx = 0; sx < outW; sx++) {
      final srcX = (x0 + (sx * roiW) ~/ outW).clamp(0, math.max(0, width - 1)).toInt();
      final idx = rowBase + srcX * bytesPerPixel;
      final v = idx < maxLen ? yPlane[idx].toDouble() : 0.0;
      luma[sy * outW + sx] = v;
      sum += v;
    }
  }

  final meanLuma = sum / (outW * outH);

  double lapSum = 0.0;
  double lapSqSum = 0.0;
  int cnt = 0;
  for (int y = 1; y < outH - 1; y++) {
    final row = y * outW;
    for (int x = 1; x < outW - 1; x++) {
      final idx = row + x;
      final lap = luma[idx - outW] + luma[idx + outW] + luma[idx - 1] + luma[idx + 1] - 4.0 * luma[idx];
      lapSum += lap;
      lapSqSum += lap * lap;
      cnt++;
    }
  }

  final lapMean = cnt > 0 ? lapSum / cnt : 0.0;
  final lapVar = cnt > 0 ? math.max(0.0, (lapSqSum / cnt) - (lapMean * lapMean)) : 0.0;

  return QualityReport(
    isTooDark: meanLuma < darkThr,
    isBlurry: lapVar < blurThr,
    meanLuma: meanLuma,
    laplacianVar: lapVar,
  );
}

(int rx, int ry) _uprightToRaw(int ux, int uy, int rawW, int rawH, int rot) {
  return switch (rot) {
    90 => (uy, rawH - 1 - ux),
    180 => (rawW - 1 - ux, rawH - 1 - uy),
    270 => (rawW - 1 - uy, ux),
    _ => (ux, uy),
  };
}

(int r, int g, int b) _sampleYuvRgb(
  int rx,
  int ry,
  Uint8List yBytes,
  int yBytesPerRow,
  int yBytesPerPixel,
  Uint8List uBytes,
  int uBytesPerRow,
  int uBytesPerPixel,
  Uint8List vBytes,
  int vBytesPerRow,
  int vBytesPerPixel,
) {
  final yIdx = ry * yBytesPerRow + rx * yBytesPerPixel;
  final uvY = ry >> 1;
  final uvX = rx >> 1;
  final uIdx = uvY * uBytesPerRow + uvX * uBytesPerPixel;
  final vIdx = uvY * vBytesPerRow + uvX * vBytesPerPixel;

  final yv = yIdx < yBytes.length ? yBytes[yIdx] : 0;
  final uv = (uIdx < uBytes.length ? uBytes[uIdx] : 128) - 128;
  final vv = (vIdx < vBytes.length ? vBytes[vIdx] : 128) - 128;

  final r = (yv + ((1436 * vv) >> 10)).clamp(0, 255);
  final g = (yv - ((352 * uv + 731 * vv) >> 10)).clamp(0, 255);
  final b = (yv + ((1814 * uv) >> 10)).clamp(0, 255);
  return (r, g, b);
}

/// Zero-copy letterbox resize + ImageNet normalization straight from YUV420 planes
/// into a `[1, 3, target, target]` NCHW `Float32List` without allocating a full-res RGB image.
(Float32List tensor, LetterboxMeta meta, int uprightW, int uprightH) yuv420ToLetterboxNchw({
  required Uint8List yBytes,
  required int yBytesPerRow,
  int yBytesPerPixel = 1,
  required Uint8List uBytes,
  required int uBytesPerRow,
  required int uBytesPerPixel,
  required Uint8List vBytes,
  required int vBytesPerRow,
  required int vBytesPerPixel,
  required int width,
  required int height,
  int rotationDegrees = 0,
  int target = 320,
  int fill = 114,
}) {
  final rot = ((rotationDegrees % 360) + 360) % 360;
  final swapWH = rot == 90 || rot == 270;
  final uprightW = swapWH ? height : width;
  final uprightH = swapWH ? width : height;
  final meta = computeLetterboxParams(uprightH, uprightW, target: target);

  final hw = target * target;
  final out = Float32List(3 * hw);
  final fillR = ((fill / 255.0) - imagenetMean[0]) / imagenetStd[0];
  final fillG = ((fill / 255.0) - imagenetMean[1]) / imagenetStd[1];
  final fillB = ((fill / 255.0) - imagenetMean[2]) / imagenetStd[2];
  out.fillRange(0, hw, fillR);
  out.fillRange(hw, 2 * hw, fillG);
  out.fillRange(2 * hw, 3 * hw, fillB);

  final maxUX = uprightW - 1;
  final maxUY = uprightH - 1;

  for (int ty = 0; ty < meta.newH; ty++) {
    final uy = ((ty * uprightH) / meta.newH).clamp(0.0, maxUY.toDouble()).round();
    final dstRow = (meta.padY + ty) * target + meta.padX;
    for (int tx = 0; tx < meta.newW; tx++) {
      final ux = ((tx * uprightW) / meta.newW).clamp(0.0, maxUX.toDouble()).round();
      final (rx, ry) = _uprightToRaw(ux, uy, width, height, rot);
      final (r, g, b) = _sampleYuvRgb(
        rx,
        ry,
        yBytes,
        yBytesPerRow,
        yBytesPerPixel,
        uBytes,
        uBytesPerRow,
        uBytesPerPixel,
        vBytes,
        vBytesPerRow,
        vBytesPerPixel,
      );
      final idx = dstRow + tx;
      out[idx] = ((r / 255.0) - imagenetMean[0]) / imagenetStd[0];
      out[hw + idx] = ((g / 255.0) - imagenetMean[1]) / imagenetStd[1];
      out[2 * hw + idx] = ((b / 255.0) - imagenetMean[2]) / imagenetStd[2];
    }
  }

  return (out, meta, uprightW, uprightH);
}

/// Bilinearly warps the `outH x outW` meter strip straight from full-resolution YUV420
/// planes given the 4 upright quad corners in `(uprightW, uprightH)` pixel space.
img.Image warpMeterStripFromYuv420({
  required Uint8List yBytes,
  required int yBytesPerRow,
  int yBytesPerPixel = 1,
  required Uint8List uBytes,
  required int uBytesPerRow,
  required int uBytesPerPixel,
  required Uint8List vBytes,
  required int vBytesPerRow,
  required int vBytesPerPixel,
  required int width,
  required int height,
  required List<Point2D> quadUpright,
  int rotationDegrees = 0,
  int outW = 256,
  int outH = 48,
}) {
  final rot = ((rotationDegrees % 360) + 360) % 360;
  final swapWH = rot == 90 || rot == 270;
  final uprightW = swapWH ? height : width;
  final uprightH = swapWH ? width : height;
  final maxX = uprightW - 1;
  final maxY = uprightH - 1;

  final dstCorners = [
    const Point2D(0, 0),
    Point2D(outW - 1.0, 0),
    Point2D(outW - 1.0, outH - 1.0),
    Point2D(0, outH - 1.0),
  ];
  final hMat = solveHomography(dstCorners, quadUpright);
  final out = img.Image(width: outW, height: outH, numChannels: 3);

  (int r, int g, int b) sampleUpright(int ux, int uy) {
    final (rx, ry) = _uprightToRaw(ux, uy, width, height, rot);
    return _sampleYuvRgb(
      rx,
      ry,
      yBytes,
      yBytesPerRow,
      yBytesPerPixel,
      uBytes,
      uBytesPerRow,
      uBytesPerPixel,
      vBytes,
      vBytesPerRow,
      vBytesPerPixel,
    );
  }

  for (int y = 0; y < outH; y++) {
    for (int x = 0; x < outW; x++) {
      final denom = hMat[6] * x + hMat[7] * y + hMat[8];
      final sx = (hMat[0] * x + hMat[1] * y + hMat[2]) / denom;
      final sy = (hMat[3] * x + hMat[4] * y + hMat[5]) / denom;

      final cx = sx.clamp(0.0, maxX.toDouble());
      final cy = sy.clamp(0.0, maxY.toDouble());
      final x0 = cx.floor();
      final y0 = cy.floor();
      final x1 = math.min(x0 + 1, maxX);
      final y1 = math.min(y0 + 1, maxY);
      final wx = cx - x0;
      final wy = cy - y0;

      final (r00, g00, b00) = sampleUpright(x0, y0);
      final (r10, g10, b10) = sampleUpright(x1, y0);
      final (r01, g01, b01) = sampleUpright(x0, y1);
      final (r11, g11, b11) = sampleUpright(x1, y1);

      final r = (1 - wy) * ((1 - wx) * r00 + wx * r10) + wy * ((1 - wx) * r01 + wx * r11);
      final g = (1 - wy) * ((1 - wx) * g00 + wx * g10) + wy * ((1 - wx) * g01 + wx * g11);
      final b = (1 - wy) * ((1 - wx) * b00 + wx * b10) + wy * ((1 - wx) * b01 + wx * b11);
      out.setPixelRgb(x, y, r.round().clamp(0, 255), g.round().clamp(0, 255), b.round().clamp(0, 255));
    }
  }
  return out;
}

/// Pure-Dart YUV420 (3-plane Android/CameraX) -> RGB [img.Image] with sensor rotation.
img.Image convertYuv420PlanesToRgb({
  required Uint8List yBytes,
  required int yBytesPerRow,
  required Uint8List uBytes,
  required int uBytesPerRow,
  required int uBytesPerPixel,
  required Uint8List vBytes,
  required int vBytesPerRow,
  required int vBytesPerPixel,
  required int width,
  required int height,
  int rotationDegrees = 0,
}) {
  final rot = ((rotationDegrees % 360) + 360) % 360;
  final swapWH = rot == 90 || rot == 270;
  final outW = swapWH ? height : width;
  final outH = swapWH ? width : height;
  final image = img.Image(width: outW, height: outH, numChannels: 3);

  final yLen = yBytes.length;
  final uLen = uBytes.length;
  final vLen = vBytes.length;

  for (int y = 0; y < height; y++) {
    final yRow = y * yBytesPerRow;
    final uvY = y >> 1;
    final uRow = uvY * uBytesPerRow;
    final vRow = uvY * vBytesPerRow;

    for (int x = 0; x < width; x++) {
      final yIdx = yRow + x;
      final uvX = x >> 1;
      final uIdx = uRow + uvX * uBytesPerPixel;
      final vIdx = vRow + uvX * vBytesPerPixel;

      final yv = yIdx < yLen ? yBytes[yIdx] : 0;
      final uv = (uIdx < uLen ? uBytes[uIdx] : 128) - 128;
      final vv = (vIdx < vLen ? vBytes[vIdx] : 128) - 128;

      final r = (yv + ((1436 * vv) >> 10)).clamp(0, 255);
      final g = (yv - ((352 * uv + 731 * vv) >> 10)).clamp(0, 255);
      final b = (yv + ((1814 * uv) >> 10)).clamp(0, 255);

      switch (rot) {
        case 90:
          image.setPixelRgb(height - 1 - y, x, r, g, b);
        case 180:
          image.setPixelRgb(width - 1 - x, height - 1 - y, r, g, b);
        case 270:
          image.setPixelRgb(y, width - 1 - x, r, g, b);
        default:
          image.setPixelRgb(x, y, r, g, b);
      }
    }
  }
  return image;
}

/// Pure-Dart BGRA8888 (iOS / desktop fallback) -> RGB [img.Image] with rotation.
img.Image convertBgra8888ToRgb({
  required Uint8List bytes,
  required int width,
  required int height,
  required int bytesPerRow,
  int rotationDegrees = 0,
}) {
  final rot = ((rotationDegrees % 360) + 360) % 360;
  final swapWH = rot == 90 || rot == 270;
  final outW = swapWH ? height : width;
  final outH = swapWH ? width : height;
  final image = img.Image(width: outW, height: outH, numChannels: 3);

  for (int y = 0; y < height; y++) {
    final row = y * bytesPerRow;
    for (int x = 0; x < width; x++) {
      final idx = row + x * 4;
      if (idx + 2 >= bytes.length) continue;
      final b = bytes[idx];
      final g = bytes[idx + 1];
      final r = bytes[idx + 2];

      switch (rot) {
        case 90:
          image.setPixelRgb(height - 1 - y, x, r, g, b);
        case 180:
          image.setPixelRgb(width - 1 - x, height - 1 - y, r, g, b);
        case 270:
          image.setPixelRgb(y, width - 1 - x, r, g, b);
        default:
          image.setPixelRgb(x, y, r, g, b);
      }
    }
  }
  return image;
}

/// Evaluates quality directly from a [CameraImage] frame.
QualityReport evaluateCameraImageQuality(CameraImage frame, {double darkThr = 45.0, double blurThr = 55.0}) {
  if (frame.planes.isEmpty) {
    return const QualityReport(isTooDark: false, isBlurry: false, meanLuma: 128, laplacianVar: 100);
  }
  if (frame.format.group == ImageFormatGroup.bgra8888) {
    final rgb = convertBgra8888ToRgb(
      bytes: frame.planes[0].bytes,
      width: frame.width,
      height: frame.height,
      bytesPerRow: frame.planes[0].bytesPerRow,
    );
    return evaluateImageQuality(rgb, darkThr: darkThr, blurThr: blurThr);
  }
  final yPlane = frame.planes[0];
  return evaluateLumaPlaneQuality(
    yPlane: yPlane.bytes,
    width: frame.width,
    height: frame.height,
    bytesPerRow: yPlane.bytesPerRow,
    bytesPerPixel: yPlane.bytesPerPixel ?? 1,
    darkThr: darkThr,
    blurThr: blurThr,
  );
}

/// Evaluates exposure & sharpness specifically inside the central reticle ROI of a [CameraImage].
QualityReport evaluateCameraImageRoiQuality(
  CameraImage frame, {
  int rotationDegrees = 0,
  double darkThr = 45.0,
  double blurThr = 65.0,
}) {
  if (frame.planes.isEmpty) {
    return const QualityReport(isTooDark: false, isBlurry: false, meanLuma: 128, laplacianVar: 100);
  }
  if (frame.format.group == ImageFormatGroup.bgra8888) {
    final rgb = convertBgra8888ToRgb(
      bytes: frame.planes[0].bytes,
      width: frame.width,
      height: frame.height,
      bytesPerRow: frame.planes[0].bytesPerRow,
      rotationDegrees: rotationDegrees,
    );
    return evaluateImageQuality(rgb, darkThr: darkThr, blurThr: blurThr);
  }
  final yPlane = frame.planes[0];
  return evaluateLumaRoiQuality(
    yPlane: yPlane.bytes,
    width: frame.width,
    height: frame.height,
    bytesPerRow: yPlane.bytesPerRow,
    bytesPerPixel: yPlane.bytesPerPixel ?? 1,
    rotationDegrees: rotationDegrees,
    darkThr: darkThr,
    blurThr: blurThr,
  );
}

/// Converts a live [CameraImage] (YUV420, NV21, or BGRA8888) to upright RGB [img.Image].
img.Image? convertCameraImageToRgb(CameraImage frame, {int rotationDegrees = 0}) {
  if (frame.planes.isEmpty) return null;

  if (frame.format.group == ImageFormatGroup.bgra8888) {
    return convertBgra8888ToRgb(
      bytes: frame.planes[0].bytes,
      width: frame.width,
      height: frame.height,
      bytesPerRow: frame.planes[0].bytesPerRow,
      rotationDegrees: rotationDegrees,
    );
  }

  // Standard 3-plane YUV_420_888
  if (frame.planes.length >= 3) {
    final p0 = frame.planes[0];
    final p1 = frame.planes[1];
    final p2 = frame.planes[2];
    return convertYuv420PlanesToRgb(
      yBytes: p0.bytes,
      yBytesPerRow: p0.bytesPerRow,
      uBytes: p1.bytes,
      uBytesPerRow: p1.bytesPerRow,
      uBytesPerPixel: p1.bytesPerPixel ?? 1,
      vBytes: p2.bytes,
      vBytesPerRow: p2.bytesPerRow,
      vBytesPerPixel: p2.bytesPerPixel ?? 1,
      width: frame.width,
      height: frame.height,
      rotationDegrees: rotationDegrees,
    );
  }

  // 2-plane NV21 / NV12 fallback (Android CameraX sometimes emits 2 planes)
  if (frame.planes.length == 2) {
    final p0 = frame.planes[0];
    final p1 = frame.planes[1];
    final vu = p1.bytes;
    final bpp = p1.bytesPerPixel ?? 2;
    return convertYuv420PlanesToRgb(
      yBytes: p0.bytes,
      yBytesPerRow: p0.bytesPerRow,
      uBytes: bpp >= 2 && vu.length > 1 ? Uint8List.sublistView(vu, 1) : vu,
      uBytesPerRow: p1.bytesPerRow,
      uBytesPerPixel: bpp,
      vBytes: vu,
      vBytesPerRow: p1.bytesPerRow,
      vBytesPerPixel: bpp,
      width: frame.width,
      height: frame.height,
      rotationDegrees: rotationDegrees,
    );
  }

  return null;
}
