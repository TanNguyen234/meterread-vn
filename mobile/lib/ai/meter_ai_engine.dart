import 'dart:typed_data';

import 'package:flutter/services.dart' show rootBundle;
import 'package:flutter_onnxruntime/flutter_onnxruntime.dart';
import 'package:image/image.dart' as img;

import 'ctc_validator.dart';
import 'geometry.dart';

class EdgePrediction {
  final ReadingValidationResult validation;
  final List<double> charConfs;
  final bool rot180;
  final List<List<int>>? box;
  final Uint8List? stripPngBytes;
  final int elapsedMs;

  const EdgePrediction({
    required this.validation,
    required this.charConfs,
    required this.rot180,
    required this.box,
    required this.stripPngBytes,
    required this.elapsedMs,
  });
}

class MeterAiEngine {
  static const detAsset = 'assets/models/det_unet_v2_320_int8.onnx';
  static const recAsset = 'assets/models/rec_crnn_v2_48x256_int8.onnx';

  final OnnxRuntime _ort = OnnxRuntime();
  OrtSession? _detSess;
  OrtSession? _recSess;
  bool onDeviceReady = false;
  String? initError;

  Future<void> init() async {
    if (onDeviceReady) return;
    try {
      // Check asset presence before invoking native extraction
      await rootBundle.load(detAsset);
      await rootBundle.load(recAsset);
      _detSess = await _ort.createSessionFromAsset(detAsset);
      _recSess = await _ort.createSessionFromAsset(recAsset);
      onDeviceReady = true;
      initError = null;
    } catch (e) {
      onDeviceReady = false;
      initError = e.toString();
    }
  }

  Future<EdgePrediction> predictBytes(
    Uint8List imageBytes, {
    int? nDigits,
    String? prevReading,
    List<int>? historyUsages,
    bool requirePrev = true,
  }) async {
    if (!onDeviceReady || _detSess == null || _recSess == null) {
      throw StateError('On-device ONNX runtime not initialized: ${initError ?? "missing assets"}');
    }
    final sw = Stopwatch()..start();
    final decoded = img.decodeImage(imageBytes);
    if (decoded == null) {
      throw ArgumentError('Could not decode image bytes');
    }
    final orig = img.bakeOrientation(decoded);
    final (lbImg, lbMeta) = letterboxRgb(orig, target: 320, fill: 114);
    final detInData = imageToNchwNorm(lbImg);

    OrtValue? detInTensor;
    Map<String, OrtValue>? detOutMap;
    List<double> detLogits;
    try {
      detInTensor = await OrtValue.fromList(detInData, [1, 3, 320, 320]);
      final detKey = _detSess!.inputNames.first;
      detOutMap = await _detSess!.run({detKey: detInTensor});
      final raw = await detOutMap.values.first.asFlattenedList();
      detLogits = raw.map((e) => (e as num).toDouble()).toList();
    } finally {
      await detInTensor?.dispose();
      if (detOutMap != null) {
        for (final v in detOutMap.values) {
          await v.dispose();
        }
      }
    }

    final binMask = unletterboxBinaryMask(detLogits, lbMeta, target: 320, thrLogit: 0.0);
    final warp = warpMeterStrip(orig, binMask, lbMeta.newW, lbMeta.newH, outW: 256, outH: 48);
    if (warp == null) {
      sw.stop();
      final val = validateReading(
        pred: '',
        conf: 0.0,
        confThr: 0.95,
        detectOk: false,
        requirePrev: requirePrev,
      );
      return EdgePrediction(
        validation: val,
        charConfs: const [],
        rot180: false,
        box: null,
        stripPngBytes: null,
        elapsedMs: sw.elapsedMilliseconds,
      );
    }

    final dualTensorData = stripToDualBatchNchw(warp.strip);
    OrtValue? recInTensor;
    Map<String, OrtValue>? recOutMap;
    List<double> ml;
    List<double> ol;
    try {
      recInTensor = await OrtValue.fromList(dualTensorData, [2, 3, 48, 256]);
      final recKey = _recSess!.inputNames.first;
      recOutMap = await _recSess!.run({recKey: recInTensor});
      final outNames = _recSess!.outputNames;
      final mlRaw = await recOutMap[outNames[0]]!.asFlattenedList();
      final olRaw = await recOutMap[outNames[1]]!.asFlattenedList();
      ml = mlRaw.map((e) => (e as num).toDouble()).toList();
      ol = olRaw.map((e) => (e as num).toDouble()).toList();
    } finally {
      await recInTensor?.dispose();
      if (recOutMap != null) {
        for (final v in recOutMap.values) {
          await v.dispose();
        }
      }
    }

    final flip180 = ol[1] > ol[0];
    final orientProb = sigmoid((ol[1] - ol[0]).abs());
    final ctc = greedyCtcDecode(
      ml,
      timeSteps: 64,
      batchSize: 2,
      batchIndex: flip180 ? 1 : 0,
      numClasses: 12,
      chars: defaultChars,
    );

    final orientedStrip = flip180 ? img.copyRotate(warp.strip, angle: 180) : warp.strip;
    final stripPng = Uint8List.fromList(img.encodePng(orientedStrip));

    final val = validateReading(
      pred: ctc.text,
      conf: ctc.minConf,
      nDigits: nDigits,
      prevReading: prevReading,
      historyUsages: historyUsages,
      confThr: 0.95,
      highThr: 0.985,
      orientProb: orientProb,
      detectOk: true,
      requirePrev: requirePrev,
    );
    sw.stop();

    return EdgePrediction(
      validation: val,
      charConfs: ctc.charConfs,
      rot180: flip180,
      box: warp.box,
      stripPngBytes: stripPng,
      elapsedMs: sw.elapsedMilliseconds,
    );
  }

  Future<void> dispose() async {
    await _detSess?.close();
    await _recSess?.close();
  }
}
