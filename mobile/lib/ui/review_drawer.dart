import 'dart:typed_data';

import 'package:flutter/material.dart';

import '../ai/meter_ai_engine.dart';
import '../models/field_models.dart';
import 'field_theme.dart';

class ReviewDecision {
  final String finalReading;
  final String note;
  final bool useEdited;

  const ReviewDecision({
    required this.finalReading,
    required this.note,
    required this.useEdited,
  });
}

/// Bottom sheet opened when an anomaly/REVIEW reading occurs or when the worker
/// taps manual capture to verify/edit against the zoomed rectified meter strip.
class ReviewDrawer extends StatefulWidget {
  final MeterItem meter;
  final EdgePrediction pred;
  final Uint8List? stripPng;

  const ReviewDrawer({
    super.key,
    required this.meter,
    required this.pred,
    required this.stripPng,
  });

  static Future<ReviewDecision?> show(
    BuildContext context, {
    required MeterItem meter,
    required EdgePrediction pred,
  }) {
    final stripBytes = pred.ensureStripPng();
    return showModalBottomSheet<ReviewDecision>(
      context: context,
      isScrollControlled: true,
      backgroundColor: FieldTheme.slatePlate,
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.vertical(top: Radius.circular(20)),
        side: BorderSide(color: FieldTheme.line),
      ),
      builder: (_) => ReviewDrawer(meter: meter, pred: pred, stripPng: stripBytes),
    );
  }

  @override
  State<ReviewDrawer> createState() => _ReviewDrawerState();
}

class _ReviewDrawerState extends State<ReviewDrawer> {
  late final TextEditingController _editCtrl;
  final TextEditingController _noteCtrl = TextEditingController();

  @override
  void initState() {
    super.initState();
    _editCtrl = TextEditingController(text: widget.pred.validation.reading ?? '');
  }

  @override
  void dispose() {
    _editCtrl.dispose();
    _noteCtrl.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final val = widget.pred.validation;
    final isAuto = val.status == 'AUTO_ACCEPT';
    final statusColor = isAuto ? FieldTheme.emerald : FieldTheme.vermilion;
    final bottomInset = MediaQuery.of(context).viewInsets.bottom;

    return SafeArea(
      top: false,
      child: Padding(
        padding: EdgeInsets.fromLTRB(16, 12, 16, 16 + bottomInset),
        child: SingleChildScrollView(
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Center(
                child: Container(
                  width: 42,
                  height: 4,
                  margin: const EdgeInsets.only(bottom: 14),
                  decoration: BoxDecoration(color: FieldTheme.line, borderRadius: BorderRadius.circular(2)),
                ),
              ),
              Row(
                children: [
                  Container(
                    padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
                    decoration: BoxDecoration(
                      color: statusColor.withValues(alpha: 0.16),
                      borderRadius: BorderRadius.circular(7),
                      border: Border.all(color: statusColor),
                    ),
                    child: Text(
                      isAuto ? 'ĐẠT · AUTO_ACCEPT' : 'CẦN KIỂM TRA',
                      style: TextStyle(
                        color: statusColor,
                        fontFamily: 'monospace',
                        fontWeight: FontWeight.w800,
                        fontSize: 12,
                      ),
                    ),
                  ),
                  const SizedBox(width: 10),
                  Expanded(
                    child: Text(
                      '${widget.meter.code} · Trước: ${widget.meter.prevReading ?? "—"}',
                      overflow: TextOverflow.ellipsis,
                      style: const TextStyle(color: FieldTheme.chalk, fontWeight: FontWeight.w700, fontSize: 13),
                    ),
                  ),
                  Text(
                    '${(val.conf * 100).toStringAsFixed(0)}%',
                    style: TextStyle(
                      color: statusColor,
                      fontFamily: 'monospace',
                      fontWeight: FontWeight.w800,
                      fontSize: 14,
                    ),
                  ),
                ],
              ),
              if (val.flags.isNotEmpty) ...[
                const SizedBox(height: 10),
                Wrap(
                  spacing: 6,
                  runSpacing: 6,
                  children: [
                    for (final fl in val.flags)
                      Container(
                        padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
                        decoration: BoxDecoration(
                          color: FieldTheme.vermilion.withValues(alpha: 0.14),
                          borderRadius: BorderRadius.circular(6),
                          border: Border.all(color: FieldTheme.vermilion.withValues(alpha: 0.5)),
                        ),
                        child: Text(
                          FieldTheme.flagLabelVi(fl),
                          style: const TextStyle(color: FieldTheme.chalk, fontSize: 11.5, fontWeight: FontWeight.w600),
                        ),
                      ),
                  ],
                ),
              ],
              if (widget.stripPng != null) ...[
                const SizedBox(height: 12),
                Row(
                  mainAxisAlignment: MainAxisAlignment.spaceBetween,
                  children: [
                    const Text(
                      'Dải số nắn thẳng (đối chiếu trực tiếp)',
                      style: TextStyle(color: FieldTheme.muted, fontSize: 12, fontWeight: FontWeight.w600),
                    ),
                    Text(
                      '${widget.pred.elapsedMs > 0 ? "${widget.pred.elapsedMs}ms · " : ""}${widget.pred.rot180 ? "180°" : "0°"}',
                      style: const TextStyle(color: FieldTheme.muted, fontFamily: 'monospace', fontSize: 11),
                    ),
                  ],
                ),
                const SizedBox(height: 6),
                Container(
                  width: double.infinity,
                  padding: const EdgeInsets.all(6),
                  decoration: BoxDecoration(
                    color: FieldTheme.obsidian,
                    borderRadius: BorderRadius.circular(10),
                    border: Border.all(color: FieldTheme.line),
                  ),
                  child: ClipRRect(
                    borderRadius: BorderRadius.circular(6),
                    child: Image.memory(widget.stripPng!, height: 74, fit: BoxFit.contain),
                  ),
                ),
              ],
              const SizedBox(height: 12),
              Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: [
                  const Text(
                    'Chỉ số AI đọc (chấm màu dưới mỗi số = độ tin cậy)',
                    style: TextStyle(color: FieldTheme.muted, fontSize: 11.5, fontWeight: FontWeight.w600),
                  ),
                  Text(
                    'Tiêu thụ: ${val.usage != null ? "${val.usage} m³" : "—"}',
                    style: TextStyle(
                      color: (val.usage != null && val.usage! < 0) ? FieldTheme.vermilion : FieldTheme.chalk,
                      fontFamily: 'monospace',
                      fontWeight: FontWeight.w800,
                      fontSize: 13,
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 8),
              SingleChildScrollView(
                scrollDirection: Axis.horizontal,
                child: _buildMechanicalWheels(val.intReading ?? '-----', val.decReading, widget.pred.charConfs),
              ),
              const SizedBox(height: 14),
              TextField(
                controller: _editCtrl,
                keyboardType: const TextInputType.numberWithOptions(decimal: true),
                style: const TextStyle(
                  color: FieldTheme.chalk,
                  fontFamily: 'monospace',
                  fontSize: 22,
                  fontWeight: FontWeight.w800,
                  letterSpacing: 1.5,
                ),
                decoration: const InputDecoration(labelText: 'Chỉ số chốt (chỉnh nếu AI đọc lệch)'),
              ),
              const SizedBox(height: 10),
              TextField(
                controller: _noteCtrl,
                style: const TextStyle(color: FieldTheme.chalk, fontSize: 14),
                decoration: const InputDecoration(labelText: 'Ghi chú hiện trường (mờ kính, rò rỉ, kẹt số...)'),
              ),
              const SizedBox(height: 14),
              Row(
                children: [
                  Expanded(
                    child: SizedBox(
                      height: 52,
                      child: OutlinedButton(
                        style: OutlinedButton.styleFrom(
                          foregroundColor: FieldTheme.chalk,
                          side: const BorderSide(color: FieldTheme.line),
                          shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
                        ),
                        onPressed: () => Navigator.of(context).pop(null),
                        child: const Text('Quét lại', style: TextStyle(fontWeight: FontWeight.w700, fontSize: 15)),
                      ),
                    ),
                  ),
                  const SizedBox(width: 10),
                  Expanded(
                    flex: 2,
                    child: SizedBox(
                      height: 52,
                      child: ElevatedButton.icon(
                        style: ElevatedButton.styleFrom(
                          backgroundColor: FieldTheme.emerald,
                          foregroundColor: const Color(0xFF052E16),
                          shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
                        ),
                        onPressed: () {
                          final txt = _editCtrl.text.trim();
                          if (txt.isEmpty) return;
                          Navigator.of(context).pop(
                            ReviewDecision(
                              finalReading: txt,
                              note: _noteCtrl.text.trim(),
                              useEdited: txt != (val.reading ?? ''),
                            ),
                          );
                        },
                        icon: const Icon(Icons.check_circle, size: 20),
                        label: const Text('Xác nhận & Hộ kế', style: TextStyle(fontWeight: FontWeight.w800, fontSize: 15)),
                      ),
                    ),
                  ),
                ],
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildMechanicalWheels(String intPart, String? decPart, List<double> charConfs) {
    int confIdx = 0;
    Widget tile(String ch, Color bg) {
      final c = confIdx < charConfs.length ? charConfs[confIdx++] : 1.0;
      final dotColor = c >= 0.95
          ? FieldTheme.emerald
          : c >= 0.80
              ? FieldTheme.amber
              : FieldTheme.vermilion;
      return Column(
        children: [
          Container(
            width: 28,
            height: 38,
            margin: const EdgeInsets.only(right: 3),
            alignment: Alignment.center,
            decoration: BoxDecoration(
              color: bg,
              borderRadius: BorderRadius.circular(6),
              border: Border.all(color: Colors.white24),
            ),
            child: Text(
              ch,
              style: const TextStyle(
                color: Colors.white,
                fontFamily: 'monospace',
                fontSize: 19,
                fontWeight: FontWeight.w900,
              ),
            ),
          ),
          const SizedBox(height: 3),
          Container(width: 14, height: 3, decoration: BoxDecoration(color: dotColor, borderRadius: BorderRadius.circular(2))),
        ],
      );
    }

    return Row(
      children: [
        for (final ch in intPart.split('')) tile(ch, const Color(0xFF05070A)),
        if (decPart != null) ...[
          // Advance past the '.' separator entry in charConfs so red decimal digits align 1:1
          Builder(builder: (_) {
            if (confIdx < charConfs.length) confIdx++;
            return const Padding(
              padding: EdgeInsets.only(right: 3, bottom: 8),
              child: Text(
                '.',
                style: TextStyle(color: FieldTheme.chalk, fontFamily: 'monospace', fontSize: 22, fontWeight: FontWeight.w900),
              ),
            );
          }),
          for (final ch in decPart.split('')) tile(ch, const Color(0xFFB91C1C)),
        ],
      ],
    );
  }
}
