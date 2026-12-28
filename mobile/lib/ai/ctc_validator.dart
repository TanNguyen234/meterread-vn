import 'dart:math' as math;

const int blankId = 0;
const String defaultChars = '0123456789.';

class CtcDecodeResult {
  final String text;
  final double meanConf;
  final double minConf;
  final double minMargin;
  final List<double> charConfs;

  const CtcDecodeResult({
    required this.text,
    required this.meanConf,
    required this.minConf,
    required this.minMargin,
    required this.charConfs,
  });
}

class ReadingValidationResult {
  final String? reading;
  final String? intReading;
  final String? decReading;
  final double conf;
  final double orientProb;
  final int? usage;
  final String status;
  final List<String> flags;
  final String confidenceTier;

  const ReadingValidationResult({
    required this.reading,
    required this.intReading,
    required this.decReading,
    required this.conf,
    required this.orientProb,
    required this.usage,
    required this.status,
    required this.flags,
    required this.confidenceTier,
  });
}

double sigmoid(double val) {
  return val >= 0.0 ? 1.0 / (1.0 + math.exp(-val)) : math.exp(val) / (1.0 + math.exp(val));
}

String confidenceTier(double score, {double reviewThr = 0.95, double highThr = 0.985}) {
  if (score >= math.max(reviewThr, highThr)) return 'HIGH';
  return score >= reviewThr ? 'MEDIUM' : 'LOW';
}

/// Decodes a single batch index from flattened logits of shape [T, B, C].
CtcDecodeResult greedyCtcDecode(
  List<double> logitsTbc, {
  required int timeSteps,
  required int batchSize,
  required int batchIndex,
  required int numClasses,
  String chars = defaultChars,
}) {
  final outChars = <String>[];
  final peaks = <double>[];
  final pmgs = <double>[];

  int prev = blankId;
  double bestP = 0.0;
  double bestM = 0.0;

  for (int t = 0; t < timeSteps; t++) {
    final base = (t * batchSize + batchIndex) * numClasses;
    double maxLogit = -double.infinity;
    for (int c = 0; c < numClasses; c++) {
      final v = logitsTbc[base + c];
      if (v > maxLogit) maxLogit = v;
    }

    double sumExp = 0.0;
    final probs = List<double>.filled(numClasses, 0.0);
    for (int c = 0; c < numClasses; c++) {
      final e = math.exp(logitsTbc[base + c] - maxLogit);
      probs[c] = e;
      sumExp += e;
    }

    int top1Idx = 0;
    double p1 = -1.0;
    double p2 = -1.0;
    for (int c = 0; c < numClasses; c++) {
      final p = probs[c] / sumExp;
      if (p > p1) {
        p2 = p1;
        p1 = p;
        top1Idx = c;
      } else if (p > p2) {
        p2 = p;
      }
    }
    final mg = p1 - math.max(0.0, p2);

    if (top1Idx == blankId) {
      if (prev != blankId) {
        peaks.add(bestP);
        pmgs.add(bestM);
      }
    } else if (top1Idx == prev) {
      if (p1 > bestP) bestP = p1;
      if (mg > bestM) bestM = mg;
    } else {
      if (prev != blankId) {
        peaks.add(bestP);
        pmgs.add(bestM);
      }
      if (top1Idx >= 1 && top1Idx <= chars.length) {
        outChars.add(chars[top1Idx - 1]);
      }
      bestP = p1;
      bestM = mg;
    }
    prev = top1Idx;
  }
  if (prev != blankId) {
    peaks.add(bestP);
    pmgs.add(bestM);
  }

  final meanP = peaks.isEmpty ? 0.0 : peaks.reduce((a, b) => a + b) / peaks.length;
  final minP = peaks.isEmpty ? 0.0 : peaks.reduce(math.min);
  final minMg = pmgs.isEmpty ? 0.0 : pmgs.reduce(math.min);

  return CtcDecodeResult(
    text: outChars.join(),
    meanConf: meanP,
    minConf: minP,
    minMargin: minMg,
    charConfs: peaks.map((x) => double.parse(x.toStringAsFixed(4))).toList(),
  );
}

(String?, String?, bool) splitReadingParts(String pred) {
  if (pred.isEmpty) return (null, null, false);
  final digitsOnly = RegExp(r'^\d+$');
  if (!pred.contains('.')) {
    if (!digitsOnly.hasMatch(pred)) return (null, null, false);
    return (pred, null, true);
  }
  final parts = pred.split('.');
  if (parts.length != 2) return (null, null, false);
  final intP = parts[0];
  final decP = parts[1];
  if (!digitsOnly.hasMatch(intP) || !digitsOnly.hasMatch(decP) || decP.isEmpty || decP.length > 3) {
    return (null, null, false);
  }
  return (intP, decP, true);
}

double _median(List<int> vals) {
  final sorted = List<int>.from(vals)..sort();
  final mid = sorted.length ~/ 2;
  if (sorted.length.isOdd) return sorted[mid].toDouble();
  return 0.5 * (sorted[mid - 1] + sorted[mid]);
}

ReadingValidationResult validateReading({
  required String pred,
  required double conf,
  int? nDigits,
  int? nDecimals,
  String? prevReading,
  List<int>? historyUsages,
  double confThr = 0.95,
  double highThr = 0.985,
  double orientProb = 1.0,
  double orientThr = 0.90,
  int maxUsageAbs = 200,
  int? rolloverMargin,
  double spikeFactor = 3.0,
  int minSpikeAbs = 10,
  bool detectOk = true,
  bool requirePrev = false,
}) {
  final tier = confidenceTier(conf, reviewThr: confThr, highThr: highThr);
  if (!detectOk) {
    return ReadingValidationResult(
      reading: null,
      intReading: null,
      decReading: null,
      conf: double.parse(conf.toStringAsFixed(4)),
      orientProb: double.parse(orientProb.toStringAsFixed(4)),
      usage: null,
      status: 'REVIEW',
      flags: const ['NO_METER_DETECTED'],
      confidenceTier: 'LOW',
    );
  }

  final (intPart, decPart, fmtOk) = splitReadingParts(pred);
  if (!fmtOk || intPart == null) {
    return ReadingValidationResult(
      reading: pred,
      intReading: null,
      decReading: null,
      conf: double.parse(conf.toStringAsFixed(4)),
      orientProb: double.parse(orientProb.toStringAsFixed(4)),
      usage: null,
      status: 'REVIEW',
      flags: const ['INVALID_FORMAT'],
      confidenceTier: tier,
    );
  }

  final flags = <String>[];
  final okLen = nDigits != null ? (intPart.length == nDigits) : (intPart.length >= 4 && intPart.length <= 6);
  if (!okLen) flags.add('WRONG_LENGTH');
  if (nDecimals != null && (decPart?.length ?? 0) != nDecimals) flags.add('WRONG_DECIMAL_LENGTH');
  if (conf < confThr) flags.add('LOW_CONFIDENCE');
  if (orientProb < orientThr) flags.add('LOW_ORIENT_CONF');

  int? usage;
  if (prevReading == null) {
    if (requirePrev) flags.add('NO_PREV_CONTEXT');
  } else if (!flags.contains('WRONG_LENGTH')) {
    final (prevInt, _, prevOk) = splitReadingParts(prevReading);
    if (!prevOk || prevInt == null || prevInt.length != intPart.length) {
      flags.add('INVALID_PREV_READING');
    } else {
      final curV = int.parse(intPart);
      final prevV = int.parse(prevInt);
      final mod = math.pow(10, intPart.length).toInt();
      final rm = rolloverMargin ?? math.min(maxUsageAbs, (0.05 * mod).toInt());
      if (curV >= prevV) {
        usage = curV - prevV;
        if (usage == 0 && historyUsages != null && historyUsages.length >= 3 && _median(historyUsages) >= 5.0) {
          flags.add('ZERO_USAGE');
        }
      } else {
        final wrap = (curV - prevV) % mod;
        if (wrap <= rm) {
          usage = wrap;
          flags.add('ROLLOVER');
        } else if (prevV - curV == 1) {
          usage = -1;
          flags.add('MINOR_BACKWARD_1');
        } else {
          usage = curV - prevV;
          flags.add('BACKWARD_READING');
        }
      }
    }
  }

  if (usage != null && usage >= 0) {
    if (usage > maxUsageAbs) {
      flags.add('EXCEEDS_MAX_USAGE');
    } else if (historyUsages != null && historyUsages.length >= 3) {
      final med = _median(historyUsages);
      if (usage > math.max(med * spikeFactor, med + minSpikeAbs)) {
        flags.add('ABNORMAL_SPIKE');
      }
    }
  }

  return ReadingValidationResult(
    reading: pred,
    intReading: intPart,
    decReading: decPart,
    conf: double.parse(conf.toStringAsFixed(4)),
    orientProb: double.parse(orientProb.toStringAsFixed(4)),
    usage: usage,
    status: flags.isEmpty ? 'AUTO_ACCEPT' : 'REVIEW',
    flags: flags,
    confidenceTier: tier,
  );
}
