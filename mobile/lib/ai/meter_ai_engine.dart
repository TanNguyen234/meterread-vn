import 'dart:math' as math;
import 'dart:typed_data';

import 'package:camera/camera.dart';
import 'package:flutter/services.dart' show PlatformException, rootBundle;
import 'package:flutter_onnxruntime/flutter_onnxruntime.dart';
import 'package:image/image.dart' as img;

import 'ctc_validator.dart';
import 'geometry.dart';
import 'yuv_converter.dart';

class EdgePrediction {
  final ReadingValidationResult validation;
  final List<double> charConfs;
  final bool rot180;
  final List<List<int>>? box;
  final Uint8List? stripPngBytes;
  final img.Image? orientedStripImage;
  final int imageWidth;
  final int imageHeight;
  final int elapsedMs;
  final int detMs;
  final int recMs;
  final String? alignmentIssue; // 'TOO_FAR' | 'OFF_CENTER' | 'BAD_SHAPE' | null

  const EdgePrediction({
    required this.validation,
    required this.charConfs,
    required this.rot180,
    required this.box,
    required this.stripPngBytes,
    this.orientedStripImage,
    this.imageWidth = 0,
    this.imageHeight = 0,
    required this.elapsedMs,
    this.detMs = 0,
    this.recMs = 0,
    this.alignmentIssue,
  });

  Uint8List? ensureStripPng() {
    if (stripPngBytes != null) return stripPngBytes;
    final im = orientedStripImage;
    if (im == null) return null;
    return Uint8List.fromList(img.encodePng(im));
  }
}

class MeterAiEngine {
  static const detAsset = 'assets/models/det_unet_v2_320_int8.onnx';
  static const recAsset = 'assets/models/rec_crnn_v2_48x256_int8.onnx';

  final OnnxRuntime _ort = OnnxRuntime();
  OrtSession? _detSess;
  OrtSession? _recSess;
  bool onDeviceReady = false;
  bool xnnpackActive = false;
  String? initError;

  Future<OrtSession> _createOptimizedSession(String assetPath) async {
    try {
      final opts = OrtSessionOptions(
        providers: [OrtProvider.XNNPACK, OrtProvider.CPU],
        intraOpNumThreads: 4,
      );
      final s = await _ort.createSessionFromAsset(assetPath, options: opts);
      xnnpackActive = true;
      return s;
    } on PlatformException {
      return _ort.createSessionFromAsset(assetPath);
    } catch (_) {
      return _ort.createSessionFromAsset(assetPath);
    }
  }

  Future<void> init() async {
    if (onDeviceReady) return;
    try {
      await rootBundle.load(detAsset);
      await rootBundle.load(recAsset);
      _detSess = await _createOptimizedSession(detAsset);
      _recSess = await _createOptimizedSession(recAsset);
      onDeviceReady = true;
      initError = null;
    } catch (e) {
      onDeviceReady = false;
      initError = e.toString();
    }
  }

  Future<List<double>> _runDetector(Float32List detInData) async {
    OrtValue? detInTensor;
    Map<String, OrtValue>? detOutMap;
    try {
      detInTensor = await OrtValue.fromList(detInData, [1, 3, 320, 320]);
      final detKey = _detSess!.inputNames.first;
      detOutMap = await _detSess!.run({detKey: detInTensor});
      final raw = await detOutMap.values.first.asFlattenedList();
      return List<double>.generate(raw.length, (i) => (raw[i] as num).toDouble(), growable: false);
    } finally {
      await detInTensor?.dispose();
      if (detOutMap != null) {
        for (final v in detOutMap.values) {
          await v.dispose();
        }
      }
    }
  }

  Future<(List<double> ml, List<double> ol)> _runRecognizer(Float32List dualTensorData) async {
    OrtValue? recInTensor;
    Map<String, OrtValue>? recOutMap;
    try {
      recInTensor = await OrtValue.fromList(dualTensorData, [2, 3, 48, 256]);
      final recKey = _recSess!.inputNames.first;
      recOutMap = await _recSess!.run({recKey: recInTensor});
      final outNames = _recSess!.outputNames;
      final mlRaw = await recOutMap[outNames[0]]!.asFlattenedList();
      final olRaw = await recOutMap[outNames[1]]!.asFlattenedList();
      return (
        List<double>.generate(mlRaw.length, (i) => (mlRaw[i] as num).toDouble(), growable: false),
        List<double>.generate(olRaw.length, (i) => (olRaw[i] as num).toDouble(), growable: false),
      );
    } finally {
      await recInTensor?.dispose();
      if (recOutMap != null) {
        for (final v in recOutMap.values) {
          await v.dispose();
        }
      }
    }
  }

  String? _checkReticleAlignment(List<List<int>> box, int imgW, int imgH) {
    final m = measureQuad(box, imgW, imgH);
    if (m.aspect < 1.6 || m.aspect > 10.5) return 'BAD_SHAPE';
    if (m.width < imgW * 0.22 || m.height < 18.0) return 'TOO_FAR';
    if ((m.centerX - 0.5 * imgW).abs() > 0.32 * imgW || (m.centerY - 0.48 * imgH).abs() > 0.26 * imgH) {
      return 'OFF_CENTER';
    }
    return null;
  }

  /// Dynamically extracts oriented quad supporting both 160x160 (v2.2) and 320x320 (v2.0) masks.
  List<Point2D>? _detectQuadDynamic(List<double> detLogits, int origW, int origH) {
    final maskTarget = math.sqrt(detLogits.length).round();
    if (maskTarget <= 0 || maskTarget * maskTarget != detLogits.length) return null;
    final maskMeta = computeLetterboxParams(origH, origW, target: maskTarget);
    final binMask = unletterboxBinaryMask(detLogits, maskMeta, target: maskTarget, thrLogit: 0.0);
    // Stride-2 BFS on 320x320 reduces visited pixels 4x with negligible box error; 160x160 uses stride 1
    final bfsStride = maskTarget >= 240 ? 2 : 1;
    return detectOrientedQuad(binMask, maskMeta.newW, maskMeta.newH, origW, origH, stride: bfsStride);
  }

  Future<EdgePrediction> _finishRecognition({
    required img.Image strip,
    required List<List<int>> boxInt,
    required int origW,
    required int origH,
    required Stopwatch sw,
    required int detMs,
    int? nDigits,
    int? nDecimals,
    String? prevReading,
    List<int>? historyUsages,
    bool requirePrev = true,
    bool encodeStripPng = false,
  }) async {
    final tRec = Stopwatch()..start();
    final dualTensorData = stripToDualBatchNchw(strip);
    final (ml, ol) = await _runRecognizer(dualTensorData);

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

    final orientedStrip = flip180 ? img.copyRotate(strip, angle: 180) : strip;
    final stripPng = encodeStripPng ? Uint8List.fromList(img.encodePng(orientedStrip)) : null;

    final val = validateReading(
      pred: ctc.text,
      conf: ctc.minConf,
      nDigits: nDigits,
      nDecimals: nDecimals,
      prevReading: prevReading,
      historyUsages: historyUsages,
      confThr: 0.95,
      highThr: 0.985,
      orientProb: orientProb,
      detectOk: true,
      requirePrev: requirePrev,
    );
    tRec.stop();
    sw.stop();

    return EdgePrediction(
      validation: val,
      charConfs: ctc.charConfs,
      rot180: flip180,
      box: boxInt,
      stripPngBytes: stripPng,
      orientedStripImage: orientedStrip,
      imageWidth: origW,
      imageHeight: origH,
      elapsedMs: sw.elapsedMilliseconds,
      detMs: detMs,
      recMs: tRec.elapsedMilliseconds,
    );
  }

  Future<EdgePrediction> predictBytes(
    Uint8List imageBytes, {
    int? nDigits,
    int? nDecimals,
    String? prevReading,
    List<int>? historyUsages,
    bool requirePrev = true,
    bool encodeStripPng = true,
  }) async {
    final decoded = img.decodeImage(imageBytes);
    if (decoded == null) {
      throw ArgumentError('Could not decode image bytes');
    }
    final orig = img.bakeOrientation(decoded);
    return predictImage(
      orig,
      nDigits: nDigits,
      nDecimals: nDecimals,
      prevReading: prevReading,
      historyUsages: historyUsages,
      requirePrev: requirePrev,
      encodeStripPng: encodeStripPng,
    );
  }

  /// Zero-copy live HD camera inference directly from YUV420 / NV21 planes with
  /// reticle geometry & aspect-ratio gating before running CRNN.
  Future<EdgePrediction> predictCameraFrame(
    CameraImage frame, {
    required int rotationDegrees,
    int? nDigits,
    int? nDecimals,
    String? prevReading,
    List<int>? historyUsages,
    bool requirePrev = true,
    bool enforceReticleGate = true,
    bool encodeStripPng = false,
  }) async {
    if (!onDeviceReady || _detSess == null || _recSess == null) {
      throw StateError('On-device ONNX runtime not initialized: ${initError ?? "missing assets"}');
    }

    if (frame.format.group == ImageFormatGroup.bgra8888 || frame.planes.length < 2) {
      final rgb = convertCameraImageToRgb(frame, rotationDegrees: rotationDegrees);
      if (rgb == null) {
        return EdgePrediction(
          validation: validateReading(pred: '', conf: 0.0, detectOk: false, requirePrev: requirePrev),
          charConfs: const [],
          rot180: false,
          box: null,
          stripPngBytes: null,
          elapsedMs: 0,
        );
      }
      return predictImage(
        rgb,
        nDigits: nDigits,
        nDecimals: nDecimals,
        prevReading: prevReading,
        historyUsages: historyUsages,
        requirePrev: requirePrev,
        encodeStripPng: encodeStripPng,
      );
    }

    final sw = Stopwatch()..start();
    final p0 = frame.planes[0];
    final Uint8List uBytes;
    final int uRow;
    final int uBpp;
    final Uint8List vBytes;
    final int vRow;
    final int vBpp;

    if (frame.planes.length >= 3) {
      final p1 = frame.planes[1];
      final p2 = frame.planes[2];
      uBytes = p1.bytes;
      uRow = p1.bytesPerRow;
      uBpp = p1.bytesPerPixel ?? 1;
      vBytes = p2.bytes;
      vRow = p2.bytesPerRow;
      vBpp = p2.bytesPerPixel ?? 1;
    } else {
      final p1 = frame.planes[1];
      final vu = p1.bytes;
      final bpp = p1.bytesPerPixel ?? 2;
      uBytes = bpp >= 2 && vu.length > 1 ? Uint8List.sublistView(vu, 1) : vu;
      uRow = p1.bytesPerRow;
      uBpp = bpp;
      vBytes = vu;
      vRow = p1.bytesPerRow;
      vBpp = bpp;
    }

    final (detInData, _, uprightW, uprightH) = yuv420ToLetterboxNchw(
      yBytes: p0.bytes,
      yBytesPerRow: p0.bytesPerRow,
      yBytesPerPixel: p0.bytesPerPixel ?? 1,
      uBytes: uBytes,
      uBytesPerRow: uRow,
      uBytesPerPixel: uBpp,
      vBytes: vBytes,
      vBytesPerRow: vRow,
      vBytesPerPixel: vBpp,
      width: frame.width,
      height: frame.height,
      rotationDegrees: rotationDegrees,
      target: 320,
      fill: 114,
    );

    final detLogits = await _runDetector(detInData);
    final quad = _detectQuadDynamic(detLogits, uprightW, uprightH);
    final detMs = sw.elapsedMilliseconds;
    if (quad == null) {
      sw.stop();
      return EdgePrediction(
        validation: validateReading(pred: '', conf: 0.0, confThr: 0.95, detectOk: false, requirePrev: requirePrev),
        charConfs: const [],
        rot180: false,
        box: null,
        stripPngBytes: null,
        imageWidth: uprightW,
        imageHeight: uprightH,
        elapsedMs: sw.elapsedMilliseconds,
        detMs: detMs,
      );
    }

    final boxInt = quad.map((p) => [p.x.round(), p.y.round()]).toList();
    if (enforceReticleGate) {
      final issue = _checkReticleAlignment(boxInt, uprightW, uprightH);
      if (issue != null) {
        sw.stop();
        return EdgePrediction(
          validation: validateReading(pred: '', conf: 0.0, confThr: 0.95, detectOk: false, requirePrev: requirePrev),
          charConfs: const [],
          rot180: false,
          box: issue == 'BAD_SHAPE' ? null : boxInt,
          stripPngBytes: null,
          imageWidth: uprightW,
          imageHeight: uprightH,
          elapsedMs: sw.elapsedMilliseconds,
          detMs: detMs,
          alignmentIssue: issue == 'BAD_SHAPE' ? null : issue,
        );
      }
    }

    final strip = warpMeterStripFromYuv420(
      yBytes: p0.bytes,
      yBytesPerRow: p0.bytesPerRow,
      yBytesPerPixel: p0.bytesPerPixel ?? 1,
      uBytes: uBytes,
      uBytesPerRow: uRow,
      uBytesPerPixel: uBpp,
      vBytes: vBytes,
      vBytesPerRow: vRow,
      vBytesPerPixel: vBpp,
      width: frame.width,
      height: frame.height,
      quadUpright: quad,
      rotationDegrees: rotationDegrees,
      outW: 256,
      outH: 48,
    );

    return _finishRecognition(
      strip: strip,
      boxInt: boxInt,
      origW: uprightW,
      origH: uprightH,
      sw: sw,
      detMs: detMs,
      nDigits: nDigits,
      nDecimals: nDecimals,
      prevReading: prevReading,
      historyUsages: historyUsages,
      requirePrev: requirePrev,
      encodeStripPng: encodeStripPng,
    );
  }

  /// Runs end-to-end detector + DualOrientCRNN INT8 inference on an upright RGB [img.Image].
  Future<EdgePrediction> predictImage(
    img.Image orig, {
    int? nDigits,
    int? nDecimals,
    String? prevReading,
    List<int>? historyUsages,
    bool requirePrev = true,
    bool encodeStripPng = false,
  }) async {
    if (!onDeviceReady || _detSess == null || _recSess == null) {
      throw StateError('On-device ONNX runtime not initialized: ${initError ?? "missing assets"}');
    }
    final sw = Stopwatch()..start();
    final (lbImg, _) = letterboxRgb(orig, target: 320, fill: 114);
    final detInData = imageToNchwNorm(lbImg);
    final detLogits = await _runDetector(detInData);
    final quad = _detectQuadDynamic(detLogits, orig.width, orig.height);
    final detMs = sw.elapsedMilliseconds;

    if (quad == null) {
      sw.stop();
      return EdgePrediction(
        validation: validateReading(pred: '', conf: 0.0, confThr: 0.95, detectOk: false, requirePrev: requirePrev),
        charConfs: const [],
        rot180: false,
        box: null,
        stripPngBytes: null,
        orientedStripImage: null,
        imageWidth: orig.width,
        imageHeight: orig.height,
        elapsedMs: sw.elapsedMilliseconds,
        detMs: detMs,
      );
    }

    final maskTarget = math.sqrt(detLogits.length).round();
    final maskMeta = computeLetterboxParams(orig.height, orig.width, target: maskTarget);
    final binMask = unletterboxBinaryMask(detLogits, maskMeta, target: maskTarget, thrLogit: 0.0);
    final warp = warpMeterStrip(orig, binMask, maskMeta.newW, maskMeta.newH, outW: 256, outH: 48);
    if (warp == null) {
      sw.stop();
      return EdgePrediction(
        validation: validateReading(pred: '', conf: 0.0, confThr: 0.95, detectOk: false, requirePrev: requirePrev),
        charConfs: const [],
        rot180: false,
        box: null,
        stripPngBytes: null,
        orientedStripImage: null,
        imageWidth: orig.width,
        imageHeight: orig.height,
        elapsedMs: sw.elapsedMilliseconds,
        detMs: detMs,
      );
    }

    return _finishRecognition(
      strip: warp.strip,
      boxInt: warp.box,
      origW: orig.width,
      origH: orig.height,
      sw: sw,
      detMs: detMs,
      nDigits: nDigits,
      nDecimals: nDecimals,
      prevReading: prevReading,
      historyUsages: historyUsages,
      requirePrev: requirePrev,
      encodeStripPng: encodeStripPng,
    );
  }

  Future<void> dispose() async {
    await _detSess?.close();
    await _recSess?.close();
  }
}
