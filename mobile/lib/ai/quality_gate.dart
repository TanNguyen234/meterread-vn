import 'package:image/image.dart' as img;

class QualityReport {
  final bool isTooDark;
  final bool isBlurry;
  final double meanLuma;
  final double laplacianVar;

  const QualityReport({
    required this.isTooDark,
    required this.isBlurry,
    required this.meanLuma,
    required this.laplacianVar,
  });

  bool get passed => !isTooDark && !isBlurry;

  String get message {
    if (isTooDark && isBlurry) {
      return 'Ảnh quá tối (${meanLuma.toStringAsFixed(0)}) và bị rung mờ (net ${laplacianVar.toStringAsFixed(0)}). Bật Flash & giữ chắc tay hoặc bấm Chụp tiếp.';
    }
    if (isTooDark) {
      return 'Hố đồng hồ thiếu sáng (luma ${meanLuma.toStringAsFixed(0)} < 45). Hãy bật đèn Flash hoặc bấm Chụp tiếp.';
    }
    if (isBlurry) {
      return 'Ảnh bị mờ/nhòe (độ nét ${laplacianVar.toStringAsFixed(0)} < 55). Lau kính/giữ chắc tay hoặc bấm Chụp tiếp.';
    }
    return 'Chất lượng ảnh đạt chuẩn (Sáng ${meanLuma.toStringAsFixed(0)} · Nét ${laplacianVar.toStringAsFixed(0)})';
  }
}

/// Evaluates exposure & focus quality on a downsampled 160x120 grayscale frame.
QualityReport evaluateImageQuality(img.Image src, {double darkThr = 45.0, double blurThr = 55.0}) {
  final small = img.copyResize(src, width: 160, height: 120, interpolation: img.Interpolation.linear);
  final w = small.width;
  final h = small.height;
  final luma = List<double>.filled(w * h, 0.0);
  double sum = 0.0;
  for (int y = 0; y < h; y++) {
    for (int x = 0; x < w; x++) {
      final p = small.getPixel(x, y);
      final v = 0.299 * p.r + 0.587 * p.g + 0.114 * p.b;
      luma[y * w + x] = v;
      sum += v;
    }
  }
  final meanLuma = sum / (w * h);

  // 4-neighbor discrete Laplacian variance on interior pixels
  double lapSum = 0.0;
  double lapSqSum = 0.0;
  int cnt = 0;
  for (int y = 1; y < h - 1; y++) {
    for (int x = 1; x < w - 1; x++) {
      final idx = y * w + x;
      final lap = luma[idx - w] + luma[idx + w] + luma[idx - 1] + luma[idx + 1] - 4.0 * luma[idx];
      lapSum += lap;
      lapSqSum += lap * lap;
      cnt++;
    }
  }
  final lapMean = lapSum / cnt;
  final lapVar = (lapSqSum / cnt) - (lapMean * lapMean);

  return QualityReport(
    isTooDark: meanLuma < darkThr,
    isBlurry: lapVar < blurThr,
    meanLuma: meanLuma,
    laplacianVar: lapVar,
  );
}
