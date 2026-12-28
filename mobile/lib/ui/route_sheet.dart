import 'package:flutter/material.dart';

import '../models/field_models.dart';
import 'field_theme.dart';

class RouteSheet extends StatelessWidget {
  final List<RouteItem> routes;
  final int selectedRouteIdx;
  final List<MeterItem> meters;
  final int? activeMeterId;
  final bool backendOnline;
  final int queueCount;
  final ValueChanged<int> onSelectRoute;
  final ValueChanged<MeterItem> onSelectMeter;
  final VoidCallback onFlushQueue;

  const RouteSheet({
    super.key,
    required this.routes,
    required this.selectedRouteIdx,
    required this.meters,
    required this.activeMeterId,
    required this.backendOnline,
    required this.queueCount,
    required this.onSelectRoute,
    required this.onSelectMeter,
    required this.onFlushQueue,
  });

  static Future<void> show(
    BuildContext context, {
    required List<RouteItem> routes,
    required int selectedRouteIdx,
    required List<MeterItem> meters,
    required int? activeMeterId,
    required bool backendOnline,
    required int queueCount,
    required ValueChanged<int> onSelectRoute,
    required ValueChanged<MeterItem> onSelectMeter,
    required VoidCallback onFlushQueue,
  }) {
    return showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      backgroundColor: FieldTheme.slatePlate,
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.vertical(top: Radius.circular(20)),
        side: BorderSide(color: FieldTheme.line),
      ),
      builder: (_) => RouteSheet(
        routes: routes,
        selectedRouteIdx: selectedRouteIdx,
        meters: meters,
        activeMeterId: activeMeterId,
        backendOnline: backendOnline,
        queueCount: queueCount,
        onSelectRoute: onSelectRoute,
        onSelectMeter: onSelectMeter,
        onFlushQueue: onFlushQueue,
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final doneCount = meters.where((m) => m.lastStatus != 'PENDING').length;
    final progress = meters.isEmpty ? 0.0 : doneCount / meters.length;

    return SafeArea(
      top: false,
      child: FractionallySizedBox(
        heightFactor: 0.78,
        child: Padding(
          padding: const EdgeInsets.fromLTRB(16, 12, 16, 16),
          child: Column(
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
                  const Expanded(
                    child: Text(
                      'Tuyến ghi số & Hàng đợi',
                      style: TextStyle(color: FieldTheme.chalk, fontSize: 18, fontWeight: FontWeight.w800),
                    ),
                  ),
                  ActionChip(
                    backgroundColor: FieldTheme.slateElevated,
                    side: BorderSide(color: queueCount > 0 ? FieldTheme.amber : FieldTheme.emerald),
                    avatar: Icon(
                      Icons.cloud_upload_outlined,
                      size: 16,
                      color: queueCount > 0 ? FieldTheme.amber : FieldTheme.emerald,
                    ),
                    label: Text(
                      queueCount > 0 ? 'Đồng bộ ($queueCount)' : 'Đã đồng bộ',
                      style: const TextStyle(color: FieldTheme.chalk, fontWeight: FontWeight.w700, fontSize: 12),
                    ),
                    onPressed: () {
                      Navigator.of(context).pop();
                      onFlushQueue();
                    },
                  ),
                ],
              ),
              const SizedBox(height: 12),
              DropdownButtonFormField<int>(
                initialValue: selectedRouteIdx,
                isExpanded: true,
                dropdownColor: FieldTheme.slateElevated,
                style: const TextStyle(color: FieldTheme.chalk, fontSize: 14, fontWeight: FontWeight.w600),
                decoration: const InputDecoration(labelText: 'Chọn tuyến', isDense: true),
                items: [
                  for (int i = 0; i < routes.length; i++)
                    DropdownMenuItem(
                      value: i,
                      child: Text('${routes[i].code} · ${routes[i].name}', overflow: TextOverflow.ellipsis),
                    ),
                ],
                onChanged: (v) {
                  if (v != null) {
                    Navigator.of(context).pop();
                    onSelectRoute(v);
                  }
                },
              ),
              const SizedBox(height: 10),
              Row(
                children: [
                  Expanded(
                    child: Text(
                      '${routes[selectedRouteIdx].area} · ${backendOnline ? "Server online" : "Offline cache"}',
                      style: const TextStyle(color: FieldTheme.muted, fontSize: 12),
                    ),
                  ),
                  Text(
                    '$doneCount/${meters.length} hộ',
                    style: const TextStyle(color: FieldTheme.emerald, fontFamily: 'monospace', fontWeight: FontWeight.w800),
                  ),
                ],
              ),
              const SizedBox(height: 6),
              ClipRRect(
                borderRadius: BorderRadius.circular(4),
                child: LinearProgressIndicator(
                  value: progress,
                  minHeight: 7,
                  color: FieldTheme.emerald,
                  backgroundColor: FieldTheme.line,
                ),
              ),
              const SizedBox(height: 12),
              Expanded(
                child: ListView.builder(
                  itemCount: meters.length,
                  itemBuilder: (context, i) {
                    final m = meters[i];
                    final selected = m.id == activeMeterId;
                    final stColor = switch (m.lastStatus) {
                      'AUTO_ACCEPT' || 'CONFIRMED' => FieldTheme.emerald,
                      'REVIEW' => FieldTheme.vermilion,
                      _ => FieldTheme.muted,
                    };
                    return Padding(
                      padding: const EdgeInsets.only(bottom: 8),
                      child: InkWell(
                        borderRadius: BorderRadius.circular(12),
                        onTap: () {
                          Navigator.of(context).pop();
                          onSelectMeter(m);
                        },
                        child: Container(
                          padding: const EdgeInsets.all(12),
                          decoration: BoxDecoration(
                            color: selected ? FieldTheme.cobalt.withValues(alpha: 0.2) : FieldTheme.obsidian,
                            borderRadius: BorderRadius.circular(12),
                            border: Border.all(
                              color: selected ? FieldTheme.cyan : FieldTheme.line,
                              width: selected ? 1.6 : 1,
                            ),
                          ),
                          child: Row(
                            children: [
                              Expanded(
                                child: Column(
                                  crossAxisAlignment: CrossAxisAlignment.start,
                                  children: [
                                    Text(
                                      '${m.code} · ${m.customerName}',
                                      overflow: TextOverflow.ellipsis,
                                      style: const TextStyle(
                                        color: FieldTheme.chalk,
                                        fontWeight: FontWeight.w700,
                                        fontSize: 14,
                                      ),
                                    ),
                                    const SizedBox(height: 2),
                                    Text(
                                      '${m.address} · Trước: ${m.prevReading ?? "—"}${m.latestReading != null ? " → ${m.latestReading}" : ""}',
                                      overflow: TextOverflow.ellipsis,
                                      style: const TextStyle(
                                        color: FieldTheme.muted,
                                        fontFamily: 'monospace',
                                        fontSize: 11.5,
                                      ),
                                    ),
                                  ],
                                ),
                              ),
                              const SizedBox(width: 8),
                              Container(
                                padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
                                decoration: BoxDecoration(
                                  color: stColor.withValues(alpha: 0.16),
                                  borderRadius: BorderRadius.circular(6),
                                ),
                                child: Text(
                                  m.lastStatus,
                                  style: TextStyle(
                                    color: stColor,
                                    fontFamily: 'monospace',
                                    fontWeight: FontWeight.w800,
                                    fontSize: 11,
                                  ),
                                ),
                              ),
                            ],
                          ),
                        ),
                      ),
                    );
                  },
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
