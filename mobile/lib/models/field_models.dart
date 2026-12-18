class RouteItem {
  final int id;
  final String code;
  final String name;
  final String area;
  final int totalMeters;
  final int completedMeters;

  const RouteItem({
    required this.id,
    required this.code,
    required this.name,
    required this.area,
    required this.totalMeters,
    required this.completedMeters,
  });

  factory RouteItem.fromJson(Map<String, dynamic> j) => RouteItem(
        id: (j['id'] as num).toInt(),
        code: j['code'] as String,
        name: j['name'] as String,
        area: j['area'] as String,
        totalMeters: (j['total_meters'] as num?)?.toInt() ?? 0,
        completedMeters: (j['completed_meters'] as num?)?.toInt() ?? 0,
      );

  Map<String, dynamic> toJson() => {
        'id': id,
        'code': code,
        'name': name,
        'area': area,
        'total_meters': totalMeters,
        'completed_meters': completedMeters,
      };
}

class MeterItem {
  final int id;
  final int routeId;
  final String code;
  final String customerName;
  final String address;
  final int nDigits;
  final String? prevReading;
  final List<int> historyUsages;
  String lastStatus;
  String? latestReading;
  int? latestUsage;

  MeterItem({
    required this.id,
    required this.routeId,
    required this.code,
    required this.customerName,
    required this.address,
    required this.nDigits,
    required this.prevReading,
    required this.historyUsages,
    required this.lastStatus,
    this.latestReading,
    this.latestUsage,
  });

  factory MeterItem.fromJson(Map<String, dynamic> j) => MeterItem(
        id: (j['id'] as num).toInt(),
        routeId: (j['route_id'] as num).toInt(),
        code: j['code'] as String,
        customerName: j['customer_name'] as String,
        address: j['address'] as String,
        nDigits: (j['n_digits'] as num?)?.toInt() ?? 5,
        prevReading: j['prev_reading'] as String?,
        historyUsages: (j['history_usages'] as List<dynamic>? ?? []).map((e) => (e as num).toInt()).toList(),
        lastStatus: (j['last_status'] as String?) ?? 'PENDING',
        latestReading: j['latest_reading'] as String?,
        latestUsage: (j['latest_usage'] as num?)?.toInt(),
      );

  Map<String, dynamic> toJson() => {
        'id': id,
        'route_id': routeId,
        'code': code,
        'customer_name': customerName,
        'address': address,
        'n_digits': nDigits,
        'prev_reading': prevReading,
        'history_usages': historyUsages,
        'last_status': lastStatus,
        'latest_reading': latestReading,
        'latest_usage': latestUsage,
      };
}

class SyncQueueItem {
  final String localId;
  final Map<String, dynamic> payload;
  final String createdAt;

  const SyncQueueItem({required this.localId, required this.payload, required this.createdAt});

  factory SyncQueueItem.fromJson(Map<String, dynamic> j) => SyncQueueItem(
        localId: j['local_id'] as String,
        payload: Map<String, dynamic>.from(j['payload'] as Map),
        createdAt: j['created_at'] as String,
      );

  Map<String, dynamic> toJson() => {
        'local_id': localId,
        'payload': payload,
        'created_at': createdAt,
      };
}

List<RouteItem> defaultSeedRoutes() => const [
      RouteItem(
        id: 1,
        code: 'R-Q1-NT45',
        name: 'Tuyến 01 — Hẻm 45 Nguyễn Trãi',
        area: 'Quận 1, TP.HCM',
        totalMeters: 5,
        completedMeters: 0,
      ),
      RouteItem(
        id: 2,
        code: 'R-AB-B1',
        name: 'Tuyến 02 — Chung cư An Bình (Hầm B1)',
        area: 'Bình Thạnh, TP.HCM',
        totalMeters: 3,
        completedMeters: 0,
      ),
    ];

List<MeterItem> defaultSeedMeters(int routeId) {
  if (routeId == 2) {
    return [
      MeterItem(
        id: 6,
        routeId: 2,
        code: 'WM-0201',
        customerName: 'Căn hộ A1.04',
        address: 'Hộp kỹ thuật B1-01',
        nDigits: 5,
        prevReading: '00105',
        historyUsages: [12, 11, 13, 12],
        lastStatus: 'PENDING',
      ),
      MeterItem(
        id: 7,
        routeId: 2,
        code: 'WM-0202',
        customerName: 'Căn hộ A1.08',
        address: 'Hộp kỹ thuật B1-02 (Ca kiểm tra kẹt số)',
        nDigits: 5,
        prevReading: '00370',
        historyUsages: [14, 15, 16, 15],
        lastStatus: 'PENDING',
      ),
      MeterItem(
        id: 8,
        routeId: 2,
        code: 'WM-0203',
        customerName: 'Căn hộ B2.12',
        address: 'Hộp kỹ thuật B1-03',
        nDigits: 5,
        prevReading: '00438',
        historyUsages: [15, 14, 16, 15],
        lastStatus: 'PENDING',
      ),
    ];
  }
  return [
    MeterItem(
      id: 1,
      routeId: 1,
      code: 'WM-0101',
      customerName: 'Nguyễn Văn Minh',
      address: '45/12 Nguyễn Trãi',
      nDigits: 5,
      prevReading: '00405',
      historyUsages: [16, 18, 17, 19],
      lastStatus: 'PENDING',
    ),
    MeterItem(
      id: 2,
      routeId: 1,
      code: 'WM-0102',
      customerName: 'Trần Thị Lan',
      address: '45/14 Nguyễn Trãi',
      nDigits: 5,
      prevReading: '00295',
      historyUsages: [14, 15, 13, 14],
      lastStatus: 'PENDING',
    ),
    MeterItem(
      id: 3,
      routeId: 1,
      code: 'WM-0103',
      customerName: 'Hộ Kinh Doanh Quán Phở 45',
      address: '45/18 Nguyễn Trãi (Ca kiểm tra Rollover)',
      nDigits: 5,
      prevReading: '99990',
      historyUsages: [22, 24, 21, 23],
      lastStatus: 'PENDING',
    ),
    MeterItem(
      id: 4,
      routeId: 1,
      code: 'WM-0104',
      customerName: 'Lê Hoàng Phúc',
      address: '45/22 Nguyễn Trãi (Ca kiểm tra Spike)',
      nDigits: 5,
      prevReading: '00110',
      historyUsages: [8, 9, 10, 9],
      lastStatus: 'PENDING',
    ),
    MeterItem(
      id: 5,
      routeId: 1,
      code: 'WM-0105',
      customerName: 'Nhà Trọ Cô Ba',
      address: '45/30 Nguyễn Trãi (6 chữ số)',
      nDigits: 6,
      prevReading: '000180',
      historyUsages: [32, 35, 34, 31],
      lastStatus: 'PENDING',
    ),
  ];
}
