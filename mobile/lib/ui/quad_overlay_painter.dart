import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../ai/frame_tracker.dart';
import 'field_theme.dart';

/// Paints live AI detection polygon, reticle brackets, and consensus progress
/// mapped from upright image coordinates into either `cover` (live camera)
/// or `contain` (gallery test photo) viewports.
class QuadOverlayPainter extends CustomPainter {
  final List<List<double>>? quad;
  final int imageWidth;
  final int imageHeight;
  final ScanPhase phase;
  final double consensusProgress;
  final bool containFit;
  final String? readingTag;

  const QuadOverlayPainter({
    required this.quad,
    required this.imageWidth,
    required this.imageHeight,
    required this.phase,
    required this.consensusProgress,
    this.containFit = false,
    this.readingTag,
  });

  Color get _accent => switch (phase) {
        ScanPhase.consensusLocked => FieldTheme.emerald,
        ScanPhase.tracking => FieldTheme.emerald,
        ScanPhase.anomalyAlert => FieldTheme.vermilion,
        ScanPhase.lowConfidence => FieldTheme.amber,
        ScanPhase.alignmentHint => FieldTheme.amber,
        ScanPhase.qualityWarning => FieldTheme.amber,
        ScanPhase.searching => FieldTheme.cyan,
      };

  @override
  void paint(Canvas canvas, Size size) {
    final accent = _accent;

    // Draw subtle guide reticle when searching or no quad locked yet
    if (quad == null || quad!.length != 4 || imageWidth <= 0 || imageHeight <= 0) {
      _paintReticle(canvas, size, accent);
      return;
    }

    final mapped = _mapQuad(size);
    final poly = Path()..addPolygon(mapped, true);

    // Subtle dark scrim outside polygon for visual focus
    final scrim = Path()
      ..fillType = PathFillType.evenOdd
      ..addRect(Offset.zero & size)
      ..addPolygon(mapped, true);
    canvas.drawPath(
      scrim,
      Paint()..color = Colors.black.withValues(alpha: phase == ScanPhase.searching ? 0.16 : 0.34),
    );

    // Translucent fill & crisp border around detected meter window
    canvas.drawPath(poly, Paint()..color = accent.withValues(alpha: 0.14));
    canvas.drawPath(
      poly,
      Paint()
        ..color = accent
        ..style = PaintingStyle.stroke
        ..strokeWidth = 2.6
        ..strokeJoin = StrokeJoin.round,
    );

    // Thick corner emphasis dots
    final dotPaint = Paint()..color = accent;
    for (final pt in mapped) {
      canvas.drawCircle(pt, 4.5, dotPaint);
    }

    // Draw consensus bar + candidate reading badge above or below quad
    double minX = double.infinity, maxX = -double.infinity;
    double minY = double.infinity, maxY = -double.infinity;
    for (final pt in mapped) {
      minX = math.min(minX, pt.dx);
      maxX = math.max(maxX, pt.dx);
      minY = math.min(minY, pt.dy);
      maxY = math.max(maxY, pt.dy);
    }

    final cx = ((minX + maxX) / 2.0).clamp(90.0, math.max(90.0, size.width - 90.0)).toDouble();
    final barW = math.max(120.0, math.min(240.0, maxX - minX)).toDouble();
    final barTop = (maxY + 12.0).clamp(16.0, math.max(16.0, size.height - 44.0)).toDouble();

    if (consensusProgress > 0.0) {
      final trackRect = RRect.fromRectAndRadius(
        Rect.fromCenter(center: Offset(cx, barTop), width: barW, height: 7.0),
        const Radius.circular(4),
      );
      canvas.drawRRect(trackRect, Paint()..color = Colors.black.withValues(alpha: 0.65));
      final fillRect = RRect.fromRectAndRadius(
        Rect.fromLTWH(cx - barW / 2.0, barTop - 3.5, barW * consensusProgress.clamp(0.0, 1.0), 7.0),
        const Radius.circular(4),
      );
      canvas.drawRRect(fillRect, Paint()..color = accent);
    }

    if (readingTag != null && readingTag!.isNotEmpty) {
      final tp = TextPainter(
        text: TextSpan(
          text: readingTag,
          style: const TextStyle(
            color: FieldTheme.chalk,
            fontFamily: 'monospace',
            fontWeight: FontWeight.w800,
            fontSize: 14,
            letterSpacing: 1.0,
          ),
        ),
        textDirection: TextDirection.ltr,
      )..layout();
      final pillW = tp.width + 20.0;
      final pillH = tp.height + 10.0;
      final pillY = math.max(12.0, minY - pillH - 10.0);
      final pillRect = RRect.fromRectAndRadius(
        Rect.fromCenter(center: Offset(cx, pillY + pillH / 2.0), width: pillW, height: pillH),
        const Radius.circular(8),
      );
      canvas.drawRRect(pillRect, Paint()..color = FieldTheme.obsidian.withValues(alpha: 0.88));
      canvas.drawRRect(
        pillRect,
        Paint()
          ..color = accent
          ..style = PaintingStyle.stroke
          ..strokeWidth = 1.6,
      );
      tp.paint(canvas, Offset(cx - tp.width / 2, pillY + 5));
    }
  }

  List<Offset> _mapQuad(Size viewSize) {
    final sx = viewSize.width / imageWidth;
    final sy = viewSize.height / imageHeight;
    final scale = containFit ? math.min(sx, sy) : math.max(sx, sy);
    final dx = (viewSize.width - imageWidth * scale) / 2.0;
    final dy = (viewSize.height - imageHeight * scale) / 2.0;
    return [
      for (final p in quad!) Offset(p[0] * scale + dx, p[1] * scale + dy),
    ];
  }

  void _paintReticle(Canvas canvas, Size size, Color accent) {
    final w = math.min(size.width * 0.82, 330.0);
    final h = math.min(w * 0.34, 118.0);
    final rect = Rect.fromCenter(center: Offset(size.width / 2, size.height * 0.48), width: w, height: h);
    final corner = 24.0;

    final p = Paint()
      ..color = accent.withValues(alpha: 0.9)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 3.2
      ..strokeCap = StrokeCap.square;

    // 4 sleek viewfinder corner brackets
    final path = Path()
      ..moveTo(rect.left, rect.top + corner)
      ..lineTo(rect.left, rect.top)
      ..lineTo(rect.left + corner, rect.top)
      ..moveTo(rect.right - corner, rect.top)
      ..lineTo(rect.right, rect.top)
      ..lineTo(rect.right, rect.top + corner)
      ..moveTo(rect.right, rect.bottom - corner)
      ..lineTo(rect.right, rect.bottom)
      ..lineTo(rect.right - corner, rect.bottom)
      ..moveTo(rect.left + corner, rect.bottom)
      ..lineTo(rect.left, rect.bottom)
      ..lineTo(rect.left, rect.bottom - corner);
    canvas.drawPath(path, p);

    // Subtle horizontal scan axis guide
    canvas.drawLine(
      Offset(rect.left + 12, rect.center.dy),
      Offset(rect.right - 12, rect.center.dy),
      Paint()
        ..color = accent.withValues(alpha: 0.25)
        ..strokeWidth = 1.2,
    );
  }

  @override
  bool shouldRepaint(covariant QuadOverlayPainter oldDelegate) {
    return oldDelegate.quad != quad ||
        oldDelegate.phase != phase ||
        oldDelegate.consensusProgress != consensusProgress ||
        oldDelegate.readingTag != readingTag ||
        oldDelegate.imageWidth != imageWidth ||
        oldDelegate.imageHeight != imageHeight ||
        oldDelegate.containFit != containFit;
  }
}
