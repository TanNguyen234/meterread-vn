# MeterRead-VN

**End-to-end Water Meter OCR, Anomaly Detection & Field Operations System** — anchored by a multi-domain two-stage vision pipeline (letterboxed `ResNet18-UNet` + 12-class decimal-aware `DualOrientCRNN`), compressed to **19.7 MB Static QDQ INT8 ONNX (`155 ms` median CPU)** for offline mobile inference, and wrapped inside a closed-loop **FastAPI + Web Audit/Active-Learning Console + Flutter Field App**.

[![Tests](https://img.shields.io/badge/pytest-17%20passed-047857)](tests/)
[![Flutter](https://img.shields.io/badge/flutter%20test-6%20passed-0E4DA4)](mobile/test/)
[![ONNX Release](https://img.shields.io/badge/release-v2.0.0%20(FP32%20%2B%20INT8)-0F172A)](https://github.com/TanNguyen234/meterread-vn/releases/tag/v2.0.0)
[![License: MIT](https://img.shields.io/badge/License-MIT-57606F)](LICENSE)

---

## Why This Project Exists (Real-World ROI vs. Toy OCR)

Field meter reading in Vietnam fails when apps merely "replace typing 5 digits with snapping a photo" — typing on a keypad is faster unless the AI operates on the **mandatory audit photo** and catches costly mistakes **before the worker closes the meter pit**:

- **Zero 10× decimal-shift billing errors:** Explicitly emits `'.'` to separate black integer wheels (`m³`) from red decimal wheels (`0.001 m³`).
- **Real-time pit guardrails:** Flags `ABNORMAL_SPIKE` (underground leaks), `ROLLOVER` (`99990 → 00005`), `ZERO_USAGE` (stuck wheel), `BACKWARD_READING`, `LOW_CONFIDENCE`, and `LOW_ORIENT_CONF` on the spot.
- **Offline-first edge execution:** Static QDQ INT8 (`19.7 MB`, **1.73× faster than FP32**) runs directly on-device inside Flutter in basement/alley dead zones and syncs when online.
- **Closed-loop Active Learning:** Every human correction on the zoomed `48×256` strip exports directly into a `.zip` dataset (`labels.csv` + `images/` + `strips/`) matching [`training/train_v2.py`](training/train_v2.py).

---

## System Architecture

```mermaid
flowchart LR
    subgraph EDGE["Flutter Field App (Android & Windows)"]
        CAM["Camera / Photo<br/>+ Quality Gate (Blur/Luma)"]
        DET["Letterbox 320x320<br/>ResNet18-UNet INT8 (13.7 MB)"]
        WARP["Convex Hull + Rotating Calipers<br/>Perspective Warp 48x256"]
        REC["DualOrientCRNN-12 INT8 (5.9 MB)<br/>0° & 180° Batch + CTC '0-9.'"]
        VAL["Business-Rule Validator<br/>Prev Reading + History"]
        UI["1-Tap AUTO_ACCEPT<br/>or Strip-Zoom 2s Fix"]
        Q["Persistent Offline Queue"]
        CAM --> DET --> WARP --> REC --> VAL --> UI --> Q
    end

    subgraph SERVER["FastAPI + SQLite + Active Learning"]
        API["/api/v1/readings/sync & /predict"]
        DB[("SQLite + Captures")]
        WEB["Web Audit Ledger<br/>AI X-Ray & Drift KPIs"]
        EXP["Export Active-Learning Pack (.zip)"]
        API --> DB --> WEB --> EXP
    end

    Q -->|"Sync when online"| API
    EXP -->|"Retrain"| TR["training/train_v2.py (Kaggle T4)"]
```

---

## AI Core: Results, Ablations & Root-Cause Evidence

> All charts below are generated deterministically from committed CSV/JSON reports via [`scripts/generate_charts.py`](scripts/generate_charts.py).

### 1. Recognition Ablation & Error Taxonomy (Dryad Dataset)

Controlled ablation on Dryad `val` (`n = 1,442`) isolated each design choice — notably, adding the orientation head to `PlainCRNN` (`+3,084` parameters) boosted Exact-Match by **+3.53%** (`91.68% → 95.21%`). Error decomposition on `dryad_test` (`n = 2,400`) revealed that **`42/60` (70.0%)** of residual errors are rolling-wheel `±1` ambiguities rather than CTC length collapse (`wrong_len = 0/2,400`).

![Recognition Ablation and Error Taxonomy](docs/assets/chart_ablation_and_errors.png)

### 2. Real-World Leap: v1.0 → v2.0 & Selective Prediction Safety

Evaluating v1.0 zero-shot on Kaggle Yandex Toloka (`n = 1,244`, [`docs/ood_v1_report.md`](docs/ood_v1_report.md)) exposed three real-world failures: detector false positives on serial-number boxes (`mIoU = 0.5123`), aspect-ratio squashing on portrait phone photos, and 8-wheel red-decimal confusion (`1.85% full8_EM`, `42/148` false `AUTO_ACCEPT`).

v2.0 ([`docs/v2_report.md`](docs/v2_report.md)) fixed all three with **symmetric letterboxing**, **group-split multi-domain training** (`round(value, 3)` disjoint splits), **12-class `'.'` decimal separation**, and **synthetic red-decimal compositing** — raising held-out Toloka performance from **`29.02% → 94.74%` E2E `int5_EM`** and cutting `AUTO_ACCEPT` false accepts from **`42/148 → 2/201` (`99.00%` precision at `81.38%` coverage)**.

![v1 vs v2 Real-World OOD Leap and Selective Prediction Curves](docs/assets/chart_v1_vs_v2_ood.png)

### 3. Edge Quantization Benchmark: Why Static QDQ INT8 Won

Benchmarking 5 quantization configurations on the exact 247 held-out Toloka test images ([`reports/quant_benchmark.json`](reports/quant_benchmark.json), [`scripts/quantize_onnx.py`](scripts/quantize_onnx.py)):

- **Dynamic INT8 was *slower* than FP32** (`331.8 ms` vs `267.8 ms` median) because `ConvInteger` lacks optimized CPU kernels.
- **Static QDQ INT8 (calibrated on 80 `toloka_train` images)** shrank the bundle **3.5× (`69.0 MB → 19.7 MB`)**, sped up CPU inference **1.73× (`267.8 ms → 155.1 ms` NN+warp median; `184.8 ms` incl. PIL EXIF decode)**, preserved `full8_EM = 83.40%`, and raised `AUTO_ACCEPT` precision to **`99.48%` (`193/194`)**.

![Edge Quantization Benchmark Pareto Chart](docs/assets/chart_quantization_pareto.png)

### Summary Benchmark Table

| Track / Dataset | v1.0 (FP32) | v2.0 (FP32) | v2.0 (Static QDQ INT8) |
| --- | ---: | ---: | ---: |
| **Bundle Size** (`Det + Rec`) | 69.0 MB | 69.0 MB | **19.7 MB** (3.5× smaller) |
| **Median CPU Latency** (NN + warp) | ~210 ms *(NN only)* | 267.8 ms | **155.1 ms** (1.73× faster) |
| **Dryad `det_test`** (`n=13,391`) mIoU / R@0.5 | 0.8555 / 99.93% | **0.8562 / 99.97%** | — |
| **Toloka `det_test`** (`v1: 1,244` / `v2: 247`) mIoU / R@0.5 | 0.5123 / 64.47% | **0.8825 / 100.00%** | — |
| **Dryad `rec_test`** (`n=2,400`) EM / Selective | **97.50%** / 99.25% | 97.25% / 99.23% (`≥0.95`) | — |
| **Toloka E2E `int5_EM`** (`n=247`) | 29.02% *(OOD)* | **94.74%** | **94.33%** |
| **Toloka E2E `full8_EM`** (`n=241` w/ decimals) | 1.85% *(OOD)* | **83.40%** | **83.40%** |
| **Toloka `AUTO_ACCEPT`** (`conf ≥ 0.95`) | 11.9% / 71.62% EM | **81.4% / 99.00% EM** | **78.5% / 99.48% EM** |

*(PyTorch ↔ ONNX FP32 parity verified locally: `det max_abs_diff = 2.38e-05`, `rec_ml = 1.10e-05`, `rec_ol = 7.63e-06`.)*

---

## Live System Screenshots

### Web Audit Ledger & Active-Learning Console (FastAPI + Vanilla JS)
*Real screenshot captured from `http://127.0.0.1:8765` running live `det_unet_v2_320_int8.onnx` + `rec_crnn_v2_48x256_int8.onnx` predictions on held-out Toloka meters (`WM-0101` `00423.037` `AUTO_ACCEPT` + `WM-0104` corrected via Active Learning → `20.0%` AL signal).*

![MeterRead-VN Web Audit Ledger Screenshot](docs/assets/web_console_review.png)

### Flutter Field Operations App (On-Device INT8 ONNX — Android & Windows)
*Real screenshot of the compiled Windows release (`flutter build windows --release`) confirming `flutter_onnxruntime` loaded both Static QDQ INT8 models directly from bundled assets (**`INT8 Edge Ready (19.7MB)`**), with route progress, prior readings, offline queue (`Q:0`), and camera/quality-gate controls.*

![MeterRead-VN Flutter Field App Screenshot](docs/assets/flutter_field_app.png)

---

## Quickstart

### 1. AI Inference Core (CLI & Python)
```bash
git clone https://github.com/TanNguyen234/meterread-vn.git
cd meterread-vn
pip install -r requirements.txt

# Download verified v2.0.0 ONNX weights (use --only int8 for 19.7 MB mobile bundle, or --only all)
python scripts/download_models.py --only int8

# Run single-image inference with business-rule checks
python meterread_infer.py path/to/meter.jpg --prev 00405 --require-prev --int8
```

### 2. FastAPI Backend & Web Audit Console
```bash
pip install -r requirements-server.txt
uvicorn backend.app:app --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000  (or run: docker compose up --build)
```

### 3. Flutter Field App (Android & Windows)
```bash
# Bundle the 19.7 MB INT8 models into mobile/assets/models/ (gitignored)
python scripts/download_models.py --only int8 --mobile-assets

cd mobile
flutter pub get
flutter test          # 6/6 Dart AI core & responsive UI tests
flutter run           # Android device or Windows desktop
```

### 4. Reproducing Verification & Charts
```bash
pytest -v                               # 17/17 unit, ONNX & FastAPI integration tests
python scripts/generate_charts.py       # Regenerates docs/assets/chart_*.png from reports/
python scripts/quantize_onnx.py --verify
```

---

## Repository Structure

```text
meterread-vn/
├── meterread_infer.py            # Shared FP32/INT8 ONNX inference & business-rule validator
├── pipeline_config.json          # Model shapes, CTC vocab ('0-9.'), thresholds, artifact paths
├── manifest.json                 # SHA-256 manifest for Release v2.0.0 weights & reports
├── scripts/
│   ├── download_models.py        # Atomic GitHub Release downloader + SHA-256 verifier
│   ├── quantize_onnx.py          # Static QDQ INT8 calibration & verification pipeline
│   ├── eval_ood.py               # 3-track OOD evaluation (Detector / Oracle / E2E)
│   └── generate_charts.py        # Reproducible matplotlib charts from CSV/JSON reports
├── training/
│   └── train_v2.py               # Kaggle T4 multi-domain trainer + ONNX exporter
├── backend/
│   ├── app.py, db.py, seed.py    # FastAPI sync/predict API, SQLite store, AL .zip export
│   └── static/                   # Web Audit Ledger & Active-Learning Console UI
├── mobile/
│   ├── lib/ai/                   # Pure-Dart letterbox, rotating calipers warp, CTC & quality gate
│   ├── lib/services/             # Offline route cache & persistent sync queue
│   ├── lib/main.dart             # Responsive Field App UI (Android & Windows)
│   └── test/                     # AI parity & mobile/tablet layout tests
├── docs/                         # Audit, OOD v1, v2.0 reports & real chart/UI assets
├── reports/                      # Ablation, split, prediction & quantization benchmark logs
└── tests/                        # pytest suite (inference, OOD helpers, FastAPI integration)
```

---

## Known Limitations & Next Steps

- **6-digit rolling-wheel ambiguity:** Dryad 6-digit `rec_test` EM is `88.25%` vs `99.05%` on 5-digit meters (primarily half-turned `±1` wheel transitions).
- **Vietnam-specific field benchmark:** Toloka verifies generalization on real Cyrillic/European phone photos, but a dedicated **Vietnam water-meter eval set** (4/5/6-digit Sanwa, Asahi, Zenner, Itron meters with condensation & dark pits) should be collected through the app's Active-Learning Pack for v2.1 fine-tuning.
- **Physical Android latency profiling:** INT8 latency (`155 ms` NN+warp) is measured on x86_64 desktop CPU; on-device Android ARM latency (`NNAPI` / `XNNPACK`) should be profiled once tested on physical hardware.

---

## License

[MIT](LICENSE)
