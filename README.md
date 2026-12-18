# MeterRead-VN

End-to-end water meter OCR & anomaly detection system built for real-world field meter reading — featuring two-stage ONNX CPU inference (letterboxed `ResNet18-UNet` + 12-class decimal-aware `DualOrientCRNN`), selective confidence gating, and domain business-rule validation.

> **Current Status:** `v2.0.0` multi-domain ONNX core released (`94.74%` E2E integer EM and `99.00%` `AUTO_ACCEPT` accuracy at `81.38%` coverage on held-out real-world Toloka meters; `97.25%` EM on Dryad). Ready for **Phase 2** (FastAPI backend + Flutter field operations app).

---

## Architecture

```mermaid
flowchart LR
    A[Input Meter Image<br/>EXIF-corrected RGB] --> B[Letterbox 320x320<br/>ResNet18-UNet ONNX]
    B --> C[Unletterbox + minAreaRect<br/>Perspective Warp 48x256]
    C --> D[DualOrientCRNN-12<br/>0 deg & 180 deg Batch]
    D --> E[Orientation Head<br/>Select 0 deg / 180 deg]
    E --> F[Greedy CTC Decode<br/>'0-9' + '.' Separator]
    F --> G[Business-Rule Validator<br/>Prev Reading + Usage History]
    G --> H{Status}
    H -->|No flags| I[AUTO_ACCEPT]
    H -->|Any flag| J[REVIEW Queue]
```

### Key Engineering Design
- **Aspect-preserving Letterbox Detector (`ResNet18-UNet`, 14.33M params):** Preserves phone camera aspect ratios at `320×320`, eliminating v1's serial-number false positives and scaling Toloka held-out `mIoU` from `0.5123` → **`0.8825`** (`Recall@0.5 = 100.0%`).
- **12-Class Rotation-Invariant Recognizer (`DualOrientCRNN`, 3.78M params, `48×256`, `T=64`):** Processes both `0°` and `180°` orientations in one batch and explicitly emits `'.'` to separate black integer wheels (`m³`) from red decimal wheels (`0.001 m³`), preventing silent `10×` decimal-shift readings.
- **Selective Prediction & Confidence Tiers:** Uses bottleneck character confidence (`min_conf`) and logit margin (`min_margin`) to bucket predictions into `HIGH` (`>= 0.985`), `MEDIUM` (`>= 0.95`), and `LOW` (`< 0.95`).
- **Field Business-Rule Validation:** Flags `NO_METER_DETECTED`, `INVALID_FORMAT`, `WRONG_LENGTH`, `LOW_CONFIDENCE`, `LOW_ORIENT_CONF`, `NO_PREV_CONTEXT` (optional), `ROLLOVER`, `MINOR_BACKWARD_1`, `BACKWARD_READING`, `ZERO_USAGE`, `EXCEEDS_MAX_USAGE`, and `ABNORMAL_SPIKE`.

---

## Benchmarks (v1.0 vs v2.0)

Full details in [`docs/v2_report.md`](docs/v2_report.md), [`docs/ood_v1_report.md`](docs/ood_v1_report.md), and [`docs/v1_audit_report.md`](docs/v1_audit_report.md).

### Detection (`ResNet18UNet` 320×320 ONNX)

| Dataset | v1.0 mIoU / R@0.5 | v2.0 mIoU / R@0.5 / R@0.75 |
| --- | --- | --- |
| Dryad `det_test` (13,391) | 0.8555 / 99.93% | **0.8562 / 99.97% / 94.82%** |
| Toloka Real-World (`v1: 1,244` / `v2 test: 247`) | 0.5123 / 64.47% | **0.8825 / 100.00% / 98.38%** |

### End-to-End Recognition & Selective Gating

| Benchmark | v1.0 | v2.0 |
| --- | ---: | ---: |
| Dryad `rec_test` (2,400) EM / CER | **97.50% / 0.57%** | 97.25% / 0.64% (`5d: 99.05%`, `6d: 88.25%`) |
| Dryad `rec_test` Selective (`conf >= 0.95` for v2) | 99.25% @ 95.04% cov | **99.23% @ 92.4% cov** |
| **Toloka Test E2E `int5_EM`** (247) | 29.02% (OOD) | **94.74%** (`234/247`) |
| **Toloka Test E2E `full8_EM`** (241 w/ decimals) | 1.85% (OOD) | **83.40%** (`201/241`) |
| **Toloka Test `AUTO_ACCEPT`** (`conf >= 0.95`) | 11.90% cov / 71.62% `int5` | **81.38% cov / 99.00% `int5`** (`full8: 93.37%`) |
| Local CPU End-to-End Latency (mean / median) | ~210 ms (NN only) | **245.1 ms / 237.4 ms** (full pipeline incl. PIL + warp) |

### Recognition Ablation History (`val`, Dryad n = 1,442, from `reports/ablation_rec.csv`)

| Model | Params | Val EM | Val CER |
| --- | ---: | ---: | ---: |
| A: TinyCNN (32x32 gray) | 94,410 | 40.01% | 27.82% |
| B: MobileNetV3-Small (pretrained) | 1,528,106 | 58.46% | 19.02% |
| C0: PlainCRNN (no orient head) | 3,773,515 | 91.68% | 2.26% |
| C: DualOrientCRNN (ep 15/15) | 3,776,599 | 95.21% | 1.22% |
| D: DualOrientCRNN V1-locked (Dryad only) | 3,776,599 | 95.84% | 1.11% |

---

## Quickstart (CPU)

```bash
# 1. Clone and install dependencies
git clone https://github.com/TanNguyen234/meterread-vn.git
cd meterread-vn
pip install -r requirements.txt

# 2. Download v2.0.0 ONNX weights from GitHub Releases & verify SHA-256
python scripts/download_models.py --only onnx
# (Optional: include PyTorch .pt checkpoints)
# python scripts/download_models.py --only all

# 3. Run single-image inference
python meterread_infer.py path/to/meter.jpg --prev 00120

# 4. Run tests
pytest -v
```

---

## Known Limitations (v2.0)

- **6-digit rolling-wheel ambiguity:** Dryad 6-digit `rec_test` EM is `88.25%` vs `99.05%` on 5-digit meters (primarily half-turned wheel `±1` transitions).
- **Vietnam real-world domain check:** While Toloka (`247` held-out real phone photos) verified strong generalization (`94.74%` E2E `int5`, `100%` detector R@0.5), a dedicated Vietnam water-meter field eval set (condensation, underground meter pits, local meter brands) is still pending in Phase 2.

---

## Roadmap

- [x] **Phase 0 — Release v1.0.0:** Clean inference repo, SHA-256 verified Release weights (`v1.0.0`), unit/smoke tests.
- [x] **Phase 1a — Notebook Audit & OOD Benchmark:** Audited Kaggle notebook ([`docs/v1_audit_report.md`](docs/v1_audit_report.md)) and ran 1,244-image OOD evaluation ([`docs/ood_v1_report.md`](docs/ood_v1_report.md)).
- [x] **Phase 1b — Multi-Domain v2.0:** Letterbox detector + 12-class decimal-aware `DualOrientCRNN` (`training/train_v2.py`), verified ONNX parity and held-out Toloka test ([`docs/v2_report.md`](docs/v2_report.md)).
- [ ] **Phase 2 — Field Operations App (Hybrid v1):** FastAPI + SQLite backend (reading history, active-learning review queue) + Flutter mobile field app with offline capture queue and AI X-Ray overlay.
- [ ] **Phase 3 — Edge AI (v2):** INT8 ONNX quantization and on-device inference inside the Flutter app for 100% offline meter reading.

---

## License

[MIT](LICENSE)
