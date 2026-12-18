import 'dart:convert';
import 'dart:typed_data';

import 'package:http/http.dart' as http;
import 'package:shared_preferences/shared_preferences.dart';

import '../models/field_models.dart';

class SyncService {
  static const _queueKey = 'meterread_pending_sync_v1';
  static const _baseUrlKey = 'meterread_backend_url_v1';
  static const defaultBaseUrl = 'http://127.0.0.1:8000';

  String baseUrl = defaultBaseUrl;
  List<SyncQueueItem> pendingQueue = [];

  Future<void> init() async {
    final prefs = await SharedPreferences.getInstance();
    baseUrl = prefs.getString(_baseUrlKey) ?? defaultBaseUrl;
    final raw = prefs.getString(_queueKey);
    if (raw != null && raw.isNotEmpty) {
      final list = jsonDecode(raw) as List<dynamic>;
      pendingQueue = list.map((e) => SyncQueueItem.fromJson(Map<String, dynamic>.from(e as Map))).toList();
    }
  }

  Future<void> setBaseUrl(String url) async {
    baseUrl = url.trim().replaceAll(RegExp(r'/$'), '');
    final prefs = await SharedPreferences.getInstance();
    await prefs.setString(_baseUrlKey, baseUrl);
  }

  Future<void> _saveQueue() async {
    final prefs = await SharedPreferences.getInstance();
    await prefs.setString(_queueKey, jsonEncode(pendingQueue.map((e) => e.toJson()).toList()));
  }

  Future<(List<RouteItem>, bool)> fetchRoutes() async {
    try {
      final res = await http.get(Uri.parse('$baseUrl/api/v1/routes')).timeout(const Duration(seconds: 3));
      if (res.statusCode == 200) {
        final data = jsonDecode(res.body) as Map<String, dynamic>;
        final routes = (data['routes'] as List<dynamic>)
            .map((e) => RouteItem.fromJson(Map<String, dynamic>.from(e as Map)))
            .toList();
        return (routes, true);
      }
    } catch (_) {}
    return (defaultSeedRoutes(), false);
  }

  Future<(List<MeterItem>, bool)> fetchMeters(int routeId) async {
    try {
      final res = await http
          .get(Uri.parse('$baseUrl/api/v1/routes/$routeId/meters'))
          .timeout(const Duration(seconds: 3));
      if (res.statusCode == 200) {
        final data = jsonDecode(res.body) as Map<String, dynamic>;
        final meters = (data['meters'] as List<dynamic>)
            .map((e) => MeterItem.fromJson(Map<String, dynamic>.from(e as Map)))
            .toList();
        return (meters, true);
      }
    } catch (_) {}
    return (defaultSeedMeters(routeId), false);
  }

  /// Sends captured image to FastAPI /predict when on-device ONNX is unavailable.
  Future<Map<String, dynamic>> predictOnServer(Uint8List imageBytes, int meterId) async {
    final req = http.MultipartRequest('POST', Uri.parse('$baseUrl/api/v1/readings/predict'));
    req.fields['meter_id'] = '$meterId';
    req.fields['require_prev'] = 'true';
    req.files.add(http.MultipartFile.fromBytes('image', imageBytes, filename: 'capture.jpg'));
    final streamed = await req.send().timeout(const Duration(seconds: 15));
    final body = await streamed.stream.bytesToString();
    if (streamed.statusCode != 200) {
      throw Exception('Server predict failed (${streamed.statusCode}): $body');
    }
    return Map<String, dynamic>.from(jsonDecode(body) as Map);
  }

  /// Submits reading immediately or buffers it into the persistent offline queue.
  Future<bool> submitOrQueue(Map<String, dynamic> syncPayload) async {
    try {
      final res = await http
          .post(
            Uri.parse('$baseUrl/api/v1/readings/sync'),
            headers: {'Content-Type': 'application/json'},
            body: jsonEncode(syncPayload),
          )
          .timeout(const Duration(seconds: 4));
      if (res.statusCode == 200) {
        return true;
      }
    } catch (_) {}

    pendingQueue.add(
      SyncQueueItem(
        localId: DateTime.now().microsecondsSinceEpoch.toString(),
        payload: syncPayload,
        createdAt: DateTime.now().toIso8601String(),
      ),
    );
    await _saveQueue();
    return false;
  }

  Future<(int synced, int remaining)> flushQueue() async {
    if (pendingQueue.isEmpty) return (0, 0);
    final stillPending = <SyncQueueItem>[];
    int synced = 0;
    for (final item in pendingQueue) {
      try {
        final res = await http
            .post(
              Uri.parse('$baseUrl/api/v1/readings/sync'),
              headers: {'Content-Type': 'application/json'},
              body: jsonEncode(item.payload),
            )
            .timeout(const Duration(seconds: 5));
        if (res.statusCode == 200) {
          synced++;
        } else {
          stillPending.add(item);
        }
      } catch (_) {
        stillPending.add(item);
      }
    }
    pendingQueue = stillPending;
    await _saveQueue();
    return (synced, pendingQueue.length);
  }
}
