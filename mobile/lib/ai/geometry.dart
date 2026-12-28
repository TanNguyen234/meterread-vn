import 'dart:math' as math;
import 'dart:typed_data';

import 'package:image/image.dart' as img;

const List<double> imagenetMean = [0.485, 0.456, 0.406];
const List<double> imagenetStd = [0.229, 0.224, 0.225];

class LetterboxMeta {
  final int padX;
  final int padY;
  final int newW;
  final int newH;
  final double scale;

  const LetterboxMeta(this.padX, this.padY, this.newW, this.newH, this.scale);
}

class Point2D {
  final double x;
  final double y;

  const Point2D(this.x, this.y);
}

class WarpResult {
  final img.Image strip;
  final List<List<int>> box;

  const WarpResult(this.strip, this.box);
}

class QuadMetrics {
  final double width;
  final double height;
  final double aspect;
  final double centerX;
  final double centerY;
  final double areaRatio;

  const QuadMetrics({
    required this.width,
    required this.height,
    required this.aspect,
    required this.centerX,
    required this.centerY,
    required this.areaRatio,
  });
}

QuadMetrics measureQuad(List<List<int>> box, int imgW, int imgH) {
  if (box.length != 4 || imgW <= 0 || imgH <= 0) {
    return const QuadMetrics(width: 0, height: 0, aspect: 0, centerX: 0, centerY: 0, areaRatio: 0);
  }
  double dist(List<int> a, List<int> b) {
    final dx = (a[0] - b[0]).toDouble();
    final dy = (a[1] - b[1]).toDouble();
    return math.sqrt(dx * dx + dy * dy);
  }

  final e1 = dist(box[0], box[1]);
  final e2 = dist(box[1], box[2]);
  final w = math.max(e1, e2);
  final h = math.min(e1, e2);
  final cx = (box[0][0] + box[1][0] + box[2][0] + box[3][0]) / 4.0;
  final cy = (box[0][1] + box[1][1] + box[2][1] + box[3][1]) / 4.0;
  return QuadMetrics(
    width: w,
    height: h,
    aspect: h > 1e-6 ? w / h : 0.0,
    centerX: cx,
    centerY: cy,
    areaRatio: (w * h) / (imgW * imgH),
  );
}

/// Detects the largest foreground mask region and returns its 4 oriented quad corners
/// in upright `(origW, origH)` pixel coordinates.
List<Point2D>? detectOrientedQuad(
  Uint8List binaryMask,
  int maskW,
  int maskH,
  int origW,
  int origH, {
  double padW = 1.08,
  double padH = 1.18,
  int stride = 1,
}) {
  final pts = largestComponentPoints(binaryMask, maskW, maskH, origW, origH, stride: stride);
  if (pts.isEmpty) return null;
  return computeOrientedQuad(pts, padW: padW, padH: padH);
}

LetterboxMeta computeLetterboxParams(int origH, int origW, {int target = 320}) {
  final scale = math.min(target / origW.toDouble(), target / origH.toDouble());
  final newW = math.max(1, (origW * scale).round());
  final newH = math.max(1, (origH * scale).round());
  final padX = (target - newW) ~/ 2;
  final padY = (target - newH) ~/ 2;
  return LetterboxMeta(padX, padY, newW, newH, scale);
}

(img.Image, LetterboxMeta) letterboxRgb(img.Image src, {int target = 320, int fill = 114}) {
  final meta = computeLetterboxParams(src.height, src.width, target: target);
  final resized = img.copyResize(
    src,
    width: meta.newW,
    height: meta.newH,
    interpolation: img.Interpolation.linear,
  );
  final canvas = img.Image(width: target, height: target, numChannels: 3);
  img.fill(canvas, color: img.ColorRgb8(fill, fill, fill));
  img.compositeImage(canvas, resized, dstX: meta.padX, dstY: meta.padY);
  return (canvas, meta);
}

Float32List imageToNchwNorm(img.Image im) {
  final h = im.height;
  final w = im.width;
  final hw = h * w;
  final out = Float32List(3 * hw);
  for (int y = 0; y < h; y++) {
    for (int x = 0; x < w; x++) {
      final p = im.getPixel(x, y);
      final idx = y * w + x;
      out[idx] = ((p.r / 255.0) - imagenetMean[0]) / imagenetStd[0];
      out[hw + idx] = ((p.g / 255.0) - imagenetMean[1]) / imagenetStd[1];
      out[2 * hw + idx] = ((p.b / 255.0) - imagenetMean[2]) / imagenetStd[2];
    }
  }
  return out;
}

/// Concatenate [0 deg, 180 deg flipped] normalized NCHW tensors for DualOrientCRNN.
Float32List stripToDualBatchNchw(img.Image strip) {
  final s0 = imageToNchwNorm(strip);
  final n = s0.length;
  final out = Float32List(2 * n);
  out.setRange(0, n, s0);
  final hw = strip.height * strip.width;
  for (int c = 0; c < 3; c++) {
    final base0 = c * hw;
    final base1 = n + c * hw;
    for (int i = 0; i < hw; i++) {
      out[base1 + i] = s0[base0 + (hw - 1 - i)];
    }
  }
  return out;
}

/// Unletterboxes square 320x320 mask logits -> binary uint8 mask of size (meta.newH x meta.newW).
Uint8List unletterboxBinaryMask(List<double> logits320, LetterboxMeta meta, {int target = 320, double thrLogit = 0.0}) {
  final out = Uint8List(meta.newW * meta.newH);
  for (int y = 0; y < meta.newH; y++) {
    final srcRow = (meta.padY + y) * target + meta.padX;
    final dstRow = y * meta.newW;
    for (int x = 0; x < meta.newW; x++) {
      out[dstRow + x] = logits320[srcRow + x] >= thrLogit ? 1 : 0;
    }
  }
  return out;
}

/// Finds pixels belonging to the largest 4-connected foreground component.
/// Supports [stride] > 1 to reduce BFS pixel visits by stride^2 on large masks.
List<Point2D> largestComponentPoints(
  Uint8List mask,
  int mw,
  int mh,
  int origW,
  int origH, {
  int stride = 1,
}) {
  final st = stride < 1 ? 1 : stride;
  final gw = (mw + st - 1) ~/ st;
  final gh = (mh + st - 1) ~/ st;
  final visited = Uint8List(gw * gh);
  List<int> bestPixels = const [];
  final queue = <int>[];

  int isFg(int gx, int gy) {
    final mx = math.min(gx * st, mw - 1);
    final my = math.min(gy * st, mh - 1);
    return mask[my * mw + mx];
  }

  for (int gy = 0; gy < gh; gy++) {
    for (int gx = 0; gx < gw; gx++) {
      final start = gy * gw + gx;
      if (visited[start] != 0 || isFg(gx, gy) == 0) continue;
      visited[start] = 1;
      queue.clear();
      queue.add(start);
      int head = 0;
      while (head < queue.length) {
        final cur = queue[head++];
        final cx = cur % gw;
        final cy = cur ~/ gw;
        if (cx > 0 && visited[cur - 1] == 0 && isFg(cx - 1, cy) != 0) {
          visited[cur - 1] = 1;
          queue.add(cur - 1);
        }
        if (cx + 1 < gw && visited[cur + 1] == 0 && isFg(cx + 1, cy) != 0) {
          visited[cur + 1] = 1;
          queue.add(cur + 1);
        }
        if (cy > 0 && visited[cur - gw] == 0 && isFg(cx, cy - 1) != 0) {
          visited[cur - gw] = 1;
          queue.add(cur - gw);
        }
        if (cy + 1 < gh && visited[cur + gw] == 0 && isFg(cx, cy + 1) != 0) {
          visited[cur + gw] = 1;
          queue.add(cur + gw);
        }
      }
      if (queue.length > bestPixels.length) {
        bestPixels = List<int>.from(queue);
      }
    }
  }

  final minPx = math.max(4, 16 ~/ (st * st));
  if (bestPixels.length < minPx) return const [];
  final sx = origW / gw.toDouble();
  final sy = origH / gh.toDouble();
  return [
    for (final idx in bestPixels) Point2D((idx % gw) * sx, (idx ~/ gw) * sy),
  ];
}

List<Point2D> convexHull(List<Point2D> pts) {
  final sorted = List<Point2D>.from(pts)
    ..sort((a, b) => a.x != b.x ? a.x.compareTo(b.x) : a.y.compareTo(b.y));
  double cross(Point2D o, Point2D a, Point2D b) => (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
  final lower = <Point2D>[];
  for (final p in sorted) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower.last, p) <= 0) {
      lower.removeLast();
    }
    lower.add(p);
  }
  final upper = <Point2D>[];
  for (final p in sorted.reversed) {
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper.last, p) <= 0) {
      upper.removeLast();
    }
    upper.add(p);
  }
  lower.removeLast();
  upper.removeLast();
  return [...lower, ...upper];
}

/// Computes minimum-area oriented quad matching warp_meter_strip in meterread_infer.py.
List<Point2D>? computeOrientedQuad(
  List<Point2D> pts, {
  double padW = 1.08,
  double padH = 1.18,
}) {
  if (pts.length < 4) return null;
  final hull = convexHull(pts);
  if (hull.length < 3) return null;

  double bestArea = double.infinity;
  Point2D bestU = const Point2D(1, 0);
  Point2D bestV = const Point2D(0, 1);
  double bestMinU = 0, bestMaxU = 0, bestMinV = 0, bestMaxV = 0;

  for (int i = 0; i < hull.length; i++) {
    final a = hull[i];
    final b = hull[(i + 1) % hull.length];
    final dx = b.x - a.x;
    final dy = b.y - a.y;
    final len = math.sqrt(dx * dx + dy * dy);
    if (len < 1e-6) continue;
    final ux = dx / len;
    final uy = dy / len;
    final vx = -uy;
    final vy = ux;

    double minU = double.infinity, maxU = -double.infinity;
    double minV = double.infinity, maxV = -double.infinity;
    for (final p in hull) {
      final pu = p.x * ux + p.y * uy;
      final pv = p.x * vx + p.y * vy;
      if (pu < minU) minU = pu;
      if (pu > maxU) maxU = pu;
      if (pv < minV) minV = pv;
      if (pv > maxV) maxV = pv;
    }
    final w = maxU - minU;
    final h = maxV - minV;
    final area = w * h;
    if (area < bestArea) {
      bestArea = area;
      bestU = Point2D(ux, uy);
      bestV = Point2D(vx, vy);
      bestMinU = minU;
      bestMaxU = maxU;
      bestMinV = minV;
      bestMaxV = maxV;
    }
  }

  final du = bestMaxU - bestMinU;
  final dv = bestMaxV - bestMinV;
  if (du < 2.0 || dv < 2.0) return null;

  var u = du >= dv ? bestU : bestV;
  var v = du >= dv ? bestV : bestU;
  final lw = du >= dv ? du : dv;
  final lh = du >= dv ? dv : du;

  if (u.x < 0.0) {
    u = Point2D(-u.x, -u.y);
  }
  if (u.x * v.y - u.y * v.x < 0.0) {
    v = Point2D(-v.x, -v.y);
  }

  final cu = 0.5 * (bestMinU + bestMaxU);
  final cv = 0.5 * (bestMinV + bestMaxV);
  final cx = cu * bestU.x + cv * bestV.x;
  final cy = cu * bestU.y + cv * bestV.y;

  final hw = 0.5 * lw * padW;
  final hh = 0.5 * lh * padH;

  return [
    Point2D(cx - hw * u.x - hh * v.x, cy - hw * u.y - hh * v.y),
    Point2D(cx + hw * u.x - hh * v.x, cy + hw * u.y - hh * v.y),
    Point2D(cx + hw * u.x + hh * v.x, cy + hw * u.y + hh * v.y),
    Point2D(cx - hw * u.x + hh * v.x, cy - hw * u.y + hh * v.y),
  ];
}

/// Solves 3x3 homography mapping dst -> src (inverse mapping for clean bilinear sampling).
List<double> solveHomography(List<Point2D> src, List<Point2D> dst) {
  final a = List.generate(8, (_) => List<double>.filled(9, 0.0));
  for (int i = 0; i < 4; i++) {
    final sx = src[i].x;
    final sy = src[i].y;
    final dx = dst[i].x;
    final dy = dst[i].y;
    final r1 = 2 * i;
    final r2 = r1 + 1;
    a[r1][0] = sx;
    a[r1][1] = sy;
    a[r1][2] = 1.0;
    a[r1][6] = -dx * sx;
    a[r1][7] = -dx * sy;
    a[r1][8] = dx;

    a[r2][3] = sx;
    a[r2][4] = sy;
    a[r2][5] = 1.0;
    a[r2][6] = -dy * sx;
    a[r2][7] = -dy * sy;
    a[r2][8] = dy;
  }

  for (int col = 0; col < 8; col++) {
    int piv = col;
    for (int r = col + 1; r < 8; r++) {
      if (a[r][col].abs() > a[piv][col].abs()) piv = r;
    }
    final tmp = a[col];
    a[col] = a[piv];
    a[piv] = tmp;
    final div = a[col][col];
    if (div.abs() < 1e-12) continue;
    for (int c = col; c < 9; c++) {
      a[col][c] /= div;
    }
    for (int r = 0; r < 8; r++) {
      if (r == col) continue;
      final f = a[r][col];
      for (int c = col; c < 9; c++) {
        a[r][c] -= f * a[col][c];
      }
    }
  }
  return [a[0][8], a[1][8], a[2][8], a[3][8], a[4][8], a[5][8], a[6][8], a[7][8], 1.0];
}

WarpResult? warpMeterStrip(
  img.Image orig,
  Uint8List binaryMask,
  int maskW,
  int maskH, {
  int outW = 256,
  int outH = 48,
  double padW = 1.08,
  double padH = 1.18,
}) {
  final quad = detectOrientedQuad(binaryMask, maskW, maskH, orig.width, orig.height, padW: padW, padH: padH);
  if (quad == null) return null;

  final dstCorners = [
    const Point2D(0, 0),
    Point2D(outW - 1.0, 0),
    Point2D(outW - 1.0, outH - 1.0),
    Point2D(0, outH - 1.0),
  ];
  final hMat = solveHomography(dstCorners, quad);
  final out = img.Image(width: outW, height: outH, numChannels: 3);
  final maxX = orig.width - 1;
  final maxY = orig.height - 1;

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

      final p00 = orig.getPixel(x0, y0);
      final p10 = orig.getPixel(x1, y0);
      final p01 = orig.getPixel(x0, y1);
      final p11 = orig.getPixel(x1, y1);

      final r = (1 - wy) * ((1 - wx) * p00.r + wx * p10.r) + wy * ((1 - wx) * p01.r + wx * p11.r);
      final g = (1 - wy) * ((1 - wx) * p00.g + wx * p10.g) + wy * ((1 - wx) * p01.g + wx * p11.g);
      final b = (1 - wy) * ((1 - wx) * p00.b + wx * p10.b) + wy * ((1 - wx) * p01.b + wx * p11.b);
      out.setPixelRgb(x, y, r.round().clamp(0, 255), g.round().clamp(0, 255), b.round().clamp(0, 255));
    }
  }

  final boxInt = quad.map((p) => [p.x.round(), p.y.round()]).toList();
  return WarpResult(out, boxInt);
}
