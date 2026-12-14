# MeterRead-VN

End-to-end water meter OCR & anomaly detection system built for real-world field meter reading — featuring two-stage ONNX CPU inference (`ResNet18-UNet` + `DualOrientCRNN`), selective confidence gating, and domain business-rule validation.

> **Current Status:** `v1.0.0` ONNX inference core + benchmark reports released. Currently in **Phase 1** (independent notebook audit, OOD evaluation, and Vietnam real-world benchmark) ahead of building the FastAPI + Flutter field app.

---

## Architecture

```mermaid
flowchart LR
    A[Input Meter Image<br/>EXIF-corrected RGB] --> B[ResNet18-UNet<br/>320x320 ONNX]
    B --> C[Mask Contour + minAreaRect<br/>Perspective Warp 48x192]
    C --> D[DualOrientCRNN<br/>0 deg & 180 deg Batch]
    D --> E[Orientation Head<br/>Select 0 deg / 180 deg]
    E --> F[Greedy CTC Decode<br/>min_conf & min_margin]
    F --> G[Business-Rule Validator<br/>Prev Reading + Usage History]
    G --> H{Status}
    H -->|No flags| I[AUTO_ACCEPT]
    H -->|Any flag| J[REVIEW Queue]
```

### Key Engineering Design
- **Rotation-invariant recognition (`DualOrientCRNN`, 3.78M params):** Runs a single batched forward pass on both `0°` and `180°` flipped meter strips, resolves orientation via a learned orientation head (`orient_prob`), and decodes digits with CTC (`blank + 0..9`, 48 time steps).
- **Selective Prediction & Confidence Tiers:** Uses bottleneck character confidence (`min_conf`) and logit margin (`min_margin`) to bucket predictions into `HIGH` (`>= 0.9938`), `MEDIUM` (`>= 0.984695`), and `LOW` (`< 0.984695`).
- **Field Business-Rule Validation:** Flags `NO_METER_DETECTED`, `INVALID_FORMAT`, `WRONG_LENGTH`, `LOW_CONFIDENCE`, `LOW_ORIENT_CONF`, `ROLLOVER`, `MINOR_BACKWARD_1`, `BACKWARD_READING`, `ZERO_USAGE`, `EXCEEDS_MAX_USAGE`, and `ABNORMAL_SPIKE`.

---

## Benchmark & Controlled Ablation (v1)

Metrics reported from `pipeline_config.json` and `reports/ablation_rec.csv` on the Dryad Wheel Water Meter dataset:

### Detection (`ResNet18UNet`, 14.33M params)

| Split | mIoU | Dice | Recall@0.5 | Recall@0.75 |
| --- | --- | --- | --- | --- |
| Dryad `det_test` (13,391) | 0.8555 | 0.9209 | 99.93% | 94.57% |

### Recognition Ablation (`val`, n = 1,442) & Test (`dryad_test`, n = 2,400)

| Model | Params | Val EM | Val CER | Notes |
| --- | ---: | ---: | ---: | --- |
| A: TinyCNN (32x32 gray) | 94,410 | 40.01% | 27.82% | Ep 5 final (peak ep 3 Val EM: 43.41%) |
| B: MobileNetV3-Small (pretrained) | 1,528,106 | 58.46% | 19.02% | Equal n-slice baseline (5d: 67.65%, 6d: 31.76%) |
| C0: PlainCRNN (no orient head) | 3,773,515 | 91.68% | 2.26% | 0°: 93.65%, 180°: 87.55% |
| C: DualOrientCRNN (ep 15/15) | 3,776,599 | 95.21% | 1.22% | +3.53% EM vs C0 (+3,084 params) |
| **D: DualOrientCRNN V2 (ep 24/25, 6d x2.5)** | **3,776,599** | **95.84%** | **1.11%** | **Dryad `rec_test` (2,400): 97.50% EM (5d: 99.10%, 6d: 89.50%), 0.57% CER** |

### Selective Prediction & Prior Rules (`dryad_test`, n = 2,400)

| Operating Mode | Exact Match | Coverage |
| --- | ---: | ---: |
| Raw DualOrientCRNN V2 | 97.50% | 100.00% |
| Selective (`min_conf >= 0.9847`) | 99.25% | 95.04% |
| Simulated prior rules (`5..30 m³`) | 99.52% | 94.79% |

### Out-of-Distribution (OOD) Evaluation (`Kaggle Yandex Toloka`, n = 1,244)

Evaluated via [`scripts/eval_ood.py`](scripts/eval_ood.py) — full breakdown in [`docs/ood_v1_report.md`](docs/ood_v1_report.md) and [`docs/v1_audit_report.md`](docs/v1_audit_report.md):

| Track | Metric | Result | Notes |
| --- | --- | ---: | --- |
| Detector OOD (`ResNet18UNet`) | mIoU / Dice / R@0.5 | 0.5123 / 0.6295 / 64.47% | False-positive hits on printed serial numbers; clips red decimal wheels |
| Oracle-Crop CRNN OOD (`GT mask`) | `int5_prefix_EM` / `full8_EM` | 26.85% / 9.97% | **72.2%** `int5` EM on `gt_dec3 == 000` (5-wheel integer meters, n=36) |
| End-to-End OOD | `int5_prefix_EM` / `full8_EM` | 29.02% / 1.85% | Detector crops out red decimals on some 8-wheel meters |
| Selective Gating (`AUTO_ACCEPT`) | Coverage / `int5_prefix_EM` | 11.90% (148/1,244) / 71.62% | Flags `88.1%` for review; `42/148` false accepts highlight 10x decimal-shift risk |

---

## Quickstart (CPU)

```bash
# 1. Clone and install dependencies
git clone https://github.com/TanNguyen234/meterread-vn.git
cd meterread-vn
pip install -r requirements.txt

# 2. Download ONNX weights from GitHub Releases v1.0.0 & verify SHA-256
python scripts/download_models.py --only onnx
# (Optional: include PyTorch .pt checkpoints)
# python scripts/download_models.py --only all

# 3. Run single-image inference
python meterread_infer.py path/to/meter.jpg --prev 00120

# 4. Run tests
pytest -v
```

---

## Known Limitations (v1)

- **OOD domain gap (measured on Kaggle Toloka, 1,244 images):** Detector mIoU drops from `0.8555` (Dryad) to `0.5123` (false positives on serial-number boxes; truncation of 3 red decimal wheels). While `AUTO_ACCEPT` routes `88.1%` of OOD images to `REVIEW`, `42/148` auto-accepted samples include 10x decimal shifts from unseparated red decimal wheels. See [`docs/ood_v1_report.md`](docs/ood_v1_report.md).
- **6-digit accuracy gap:** `rec_test` 6-digit EM is **89.50%** vs **99.10%** on 5-digit meters (driven largely by rolling-wheel `±1` ambiguity and high-confidence symmetry traps — see [`docs/v1_audit_report.md`](docs/v1_audit_report.md)).
- **Vietnam real-world domain gap:** Field water meters in Vietnam often feature red decimal wheels, glare/condensation on glass covers, and dark underground meter boxes not covered by Dryad.

---

## Roadmap

- [x] **Phase 0 — Release v1.0.0:** Clean inference repo, SHA-256 verified Release weights (`v1.0.0`), unit/smoke tests.
- [x] **Phase 1a — Notebook Audit & OOD Benchmark:** Audited Kaggle notebook ([`docs/v1_audit_report.md`](docs/v1_audit_report.md)) and ran 1,244-image Kaggle OOD evaluation ([`docs/ood_v1_report.md`](docs/ood_v1_report.md)).
- [ ] **Phase 1b — v1.5 / v2 AI Fixes & VN Field Eval:** Separate integer vs red decimal wheels, add hard-background/letterbox detector training, and verify on a Vietnam water-meter field set.
- [ ] **Phase 2 — Field Operations App (Hybrid v1):** FastAPI + SQLite backend (reading history, active-learning review queue) + Flutter mobile field app with offline capture queue and AI X-Ray overlay.
- [ ] **Phase 3 — Edge AI (v2):** INT8 ONNX quantization and on-device inference inside the Flutter app for 100% offline meter reading.

---

## License

[MIT](LICENSE)
