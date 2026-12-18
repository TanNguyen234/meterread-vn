import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:meterread_field/main.dart';
import 'package:shared_preferences/shared_preferences.dart';

void main() {
  testWidgets('FieldHomePage renders seeded route and capture controls on mobile and tablet widths',
      (WidgetTester tester) async {
    SharedPreferences.setMockInitialValues({});
    await tester.binding.setSurfaceSize(const Size(1280, 820));
    await tester.pumpWidget(const MeterReadFieldApp());
    await tester.pump(const Duration(milliseconds: 200));

    expect(find.text('MeterRead-VN Field'), findsOneWidget);
    expect(find.textContaining('WM-0101'), findsWidgets);
    expect(find.text('Chụp đồng hồ'), findsOneWidget);

    // Also verify narrow mobile phone portrait width (390x844) renders without overflow
    await tester.binding.setSurfaceSize(const Size(390, 844));
    await tester.pump(const Duration(milliseconds: 200));
    expect(find.text('MeterRead-VN Field'), findsOneWidget);
  });
}
