import 'package:flutter/material.dart';

/// Industrial Field Instrument palette — built for high-contrast readability
/// in glaring outdoor sun and dark underground water-meter pits.
class FieldTheme {
  static const obsidian = Color(0xFF0A0F14);
  static const slatePlate = Color(0xFF131B24);
  static const slateElevated = Color(0xFF1C2733);
  static const line = Color(0xFF2B3A4A);
  static const chalk = Color(0xFFF8FAFC);
  static const muted = Color(0xFF94A3B8);

  static const cyan = Color(0xFF38BDF8);
  static const cobalt = Color(0xFF2563EB);
  static const amber = Color(0xFFF59E0B);
  static const emerald = Color(0xFF10B981);
  static const vermilion = Color(0xFFEF4444);

  static ThemeData darkTheme() {
    return ThemeData(
      useMaterial3: true,
      brightness: Brightness.dark,
      scaffoldBackgroundColor: obsidian,
      colorScheme: const ColorScheme.dark(
        primary: emerald,
        secondary: cyan,
        surface: slatePlate,
        error: vermilion,
        onPrimary: Color(0xFF052E16),
        onSurface: chalk,
      ),
      snackBarTheme: SnackBarThemeData(
        backgroundColor: slateElevated,
        contentTextStyle: const TextStyle(color: chalk, fontWeight: FontWeight.w600),
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
        behavior: SnackBarBehavior.floating,
      ),
      inputDecorationTheme: InputDecorationTheme(
        filled: true,
        fillColor: obsidian,
        border: OutlineInputBorder(
          borderRadius: BorderRadius.circular(10),
          borderSide: const BorderSide(color: line),
        ),
        enabledBorder: OutlineInputBorder(
          borderRadius: BorderRadius.circular(10),
          borderSide: const BorderSide(color: line),
        ),
        focusedBorder: OutlineInputBorder(
          borderRadius: BorderRadius.circular(10),
          borderSide: const BorderSide(color: emerald, width: 1.6),
        ),
        labelStyle: const TextStyle(color: muted, fontSize: 13),
      ),
    );
  }

  static String flagLabelVi(String flag) => switch (flag) {
        'NO_METER_DETECTED' => 'Chưa thấy dãy số',
        'INVALID_FORMAT' => 'Sai định dạng số',
        'WRONG_LENGTH' => 'Sai số chữ số',
        'WRONG_DECIMAL_LENGTH' => 'Sai số chữ số lẻ (đỏ)',
        'LOW_CONFIDENCE' => 'Độ tin cậy thấp (<95%)',
        'LOW_ORIENT_CONF' => 'Khó xác định chiều 0°/180°',
        'NO_PREV_CONTEXT' => 'Thiếu chỉ số kỳ trước',
        'INVALID_PREV_READING' => 'Chỉ số kỳ trước không khớp',
        'ZERO_USAGE' => 'Nghi kẹt đồng hồ (0 m³)',
        'ROLLOVER' => 'Nghi quay vòng (99999 → 00000)',
        'MINOR_BACKWARD_1' => 'Lùi 1 đơn vị',
        'BACKWARD_READING' => 'Thấp hơn kỳ trước',
        'EXCEEDS_MAX_USAGE' => 'Vượt ngưỡng tối đa',
        'ABNORMAL_SPIKE' => 'Tiêu thụ tăng đột biến',
        'TOO_DARK' => 'Thiếu sáng',
        'BLURRY' => 'Rung mờ',
        _ => flag,
      };
}
