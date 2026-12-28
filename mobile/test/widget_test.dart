import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:meterread_field/main.dart';
import 'package:shared_preferences/shared_preferences.dart';

void main() {
  testWidgets('Camera-First FieldScannerPage renders live HUD card cleanly on phone and tablet widths',
      (WidgetTester tester) async {
    SharedPreferences.setMockInitialValues({});
    await tester.binding.setSurfaceSize(const Size(390, 844));
    await tester.pumpWidget(const MeterReadFieldApp(enableLiveCamera: false));
    await tester.pump(const Duration(milliseconds: 200));

    expect(find.textContaining('WM-0101'), findsOneWidget);
    expect(find.text('KỲ TRƯỚC'), findsOneWidget);
    expect(find.text('TÌM ĐỒNG HỒ'), findsOneWidget);
    expect(find.text('Ảnh test'), findsOneWidget);
    expect(find.text('Hộ kế'), findsOneWidget);
    expect(find.text('Auto'), findsOneWidget);

    // Wide tablet/desktop viewport check
    await tester.binding.setSurfaceSize(const Size(1280, 820));
    await tester.pump(const Duration(milliseconds: 200));
    expect(find.textContaining('WM-0101'), findsOneWidget);
    expect(find.text('TÌM ĐỒNG HỒ'), findsOneWidget);
  });
}
