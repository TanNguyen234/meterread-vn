<p align="center">
  <img src="docs/assets/app_logo.png" alt="MeterRead-VN Logo" width="112" />
</p>

<h1 align="center">MeterRead-VN</h1>

**End-to-end Water Meter OCR, Anomaly Detection & Field Operations System** — anchored by a multi-domain two-stage vision pipeline (letterboxed `ResNet18-UNet` + 12-class decimal-aware `DualOrientCRNN`), compressed to **19.7 MB Static QDQ INT8 ONNX (`155 ms` x86_64 CPU · `290 ms` Android ARM64 `XNNPACK` HD live)**, and shipped as a **Camera-First Flutter Field App (live tracking + hardware torch + offline queue) + FastAPI Web Audit/Active-Learning Console + Kaggle-Only Cloud APK Builder**.

[![Tests](https://img.shields.io/badge/pytest-18%20passed-047857)](tests/)
[![Flutter](https://img.shields.io/badge/flutter%20test-19%20passed-0E4DA4)](mobile/test/)
[![ONNX Release](https://img.shields.io/badge/models-v2.0.0%20(FP32%20%2B%20INT8)-0F172A)](https://github.com/TanNguyen234/meterread-vn/releases/tag/v2.0.0)
[![APK Release](https://img.shields.io/badge/Android%20APK-v2.1.0%20(arm64)-10B981)](https://github.com/TanNguyen234/meterread-vn/releases/tag/v2.1.0)
[![License: MIT](https://img.shields.io/badge/License-MIT-57606F)](LICENSE)

---

## Why This Project Exists (Real-World ROI vs. Toy OCR)

Field meter reading in Vietnam fails when apps merely "replace typing 5 digits with snapping a photo" — typing on a keypad is faster unless the AI operates on the **mandatory audit photo** and catches costly mistakes **before the worker closes the meter pit**:

- **Zero 10×–1000× decimal-shift billing errors:** Explicitly emits `'.'` to separate black integer wheels (`4–6` digits, `m³`) from red decimal wheels (`0–3` digits, `0.1 / 0.01 / 0.001 m³`), with optional per-meter `n_decimals` validation (`WRONG_DECIMAL_LENGTH`).
- **Camera-First Live Auto-Tracking & Guardrails:** Continuous `720×1280` HD `startImageStream` with zero-copy YUV420→NCHW preprocessing, ROI luma/blur quality gate, **real hardware torch (`off / on / auto` with hysteresis)**, reticle alignment gate (`TOO_FAR`, `OFF_CENTER`, `BAD_SHAPE`), **3-frame temporal consensus auto-lock** (with 3-second Undo), and non-intrusive live alert cards (`ABNORMAL_SPIKE`, `ROLLOVER`, `ZERO_USAGE`, `BACKWARD_READING`, `LOW_CONFIDENCE`).
- **Offline-first edge execution (`XNNPACK` ARM64):** Static QDQ INT8 (`19.7 MB`, **1.73× faster than FP32**) runs on-device via `flutter_onnxruntime` with `OrtProvider.XNNPACK` + 4 threads, stride-2 mask BFS, and Android R8/ProGuard JNI keep rules (`proguard-rules.pro`).
- **Closed-loop Active Learning:** Every human correction on the zoomed `48×256` strip exports directly into a `.zip` dataset (`labels.csv` + `images/` + `strips/`) matching [`training/train_v2.py`](training/train_v2.py).
- **Zero-local-load Kaggle-Only Builds:** Heavy ML training (`training/train_v2.py`, `training_v22/train_v2_2.py`) **and** Flutter Android `arm64-v8a` APK compilation ([`kaggle_build/build_apk.py`](kaggle_build/build_apk.py)) run off-machine on Kaggle without burning GitHub Actions quota.

---

## System Architecture

```mermaid
flowchart LR
    subgraph EDGE["Flutter Field App v2.1 (Android 16 arm64 & Windows)"]
        CAM["Live HD 720x1280 Stream<br/>ROI Blur/Luma + Auto Torch"]
        YUV["Zero-Copy YUV420 -> NCHW<br/>+ Reticle Alignment Gate"]
        DET["Letterbox 320x320<br/>ResNet18-UNet INT8 (13.7 MB)"]
        WARP["Stride-2 BFS + Rotating Calipers<br/>HD YUV Warp 48x256"]
        REC["DualOrientCRNN-12 INT8 (5.9 MB)<br/>0° & 180° Batch + CTC '0-9.'"]
        VAL["Validator (4-6 int, 0-3 red dec)<br/>Prev Reading + History"]
        TRK["3-Frame Consensus Tracker<br/>Live Alert Card + Strip-Zoom Fix"]
        Q["Persistent Offline Queue"]
        CAM --> YUV --> DET --> WARP --> REC --> VAL --> TRK --> Q
    end

    subgraph SERVER["FastAPI + SQLite + Active Learning"]
        API["/api/v1/readings/sync & /predict"]
        DB[("SQLite + Captures")]
        WEB["Web Audit Ledger<br/>AI X-Ray & Drift KPIs"]
        EXP["Export Active-Learning Pack (.zip)"]
        API --> DB --> WEB --> EXP
    end

    subgraph CLOUD["Kaggle Off-Machine Pipeline"]
        KCPU["Kaggle CPU APK Builder<br/>flutter analyze/test + arm64 APK"]
        KGPU["Kaggle T4 Trainer<br/>train_v2.py / train_v2_2.py"]
    end

    Q -->|"Sync when online"| API
    EXP -->|"Retrain"| KGPU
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

### 4. On-Device Android ARM64 Live Benchmark (`24094RAD4G`, Android 16, `arm64-v8a`)

Measured live on physical hardware running the **Kaggle CPU-built release APK** ([`dist/meterread-vn-v2.1.0-arm64.apk`](https://github.com/TanNguyen234/meterread-vn/releases/tag/v2.1.0), `114.05 MB`, SHA-256 `c5ea625b...`) with both Static QDQ INT8 models bundled locally (`0` crashes after adding R8/ProGuard keep rule `-keep class ai.onnxruntime.** { *; }`):

| Build / Runtime Configuration | Detector | Recognizer + HD Warp | Live E2E Latency | Throughput | Memory (PSS / RSS) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **v2.1-rc2** (480×640, default CPU EP) | — | — | **305–512 ms** *(median 333 ms)* | ~2.0–3.3 FPS | 269.3 / 400.3 MB |
| **v2.1-rc3** (720×1280 HD, default CPU EP) | — | — | **443–552 ms** | ~1.8–2.2 FPS | 293.2 / 427.9 MB |
| **v2.1.0** (720×1280 HD, **`XNNPACK` + 4T + stride-2 BFS**) | **211 ms** *(72.8%)* | **79 ms** *(27.2%)* | **290 ms** | **~3.4 FPS** *(1.53×–1.90× faster)* | 297.0 / 428.8 MB |

> The `211 + 79 ms` split pinpoints **72.8%** of mobile latency inside Stage 1 (`ResNet18-UNet`, 14.3M params). [`training_v22/train_v2_2.py`](training_v22/train_v2_2.py) is already written and unit-checked to replace it with an XNNPACK-native `MobileNetV2-LiteUNet` (`160×160` output) plus synthetic `1/2/3`-red-decimal strips and hard-negative bars (currently awaiting a Kaggle T4 GPU slot).

---

## Live System Screenshots

### Android 16 Field Scanner v2.1 (Live HD Camera, `XNNPACK`, Auto-Torch & Alert Card)
*Real captures from `24094RAD4G` (`arm64-v8a`, Android 16) running 100% on-device Static QDQ INT8 — zero popups over live video, clear Vietnamese telemetry, working hardware torch (`Auto`), and SafeArea clearance above the 3-button navigation bar.*

| Live Meter Tracking (`00401 · 100%`, Backward Alert) | Strip-Zoom Review Drawer (`00001.056`, 305 ms) | XNNPACK Breakdown (`211+79ms`, False-Positive Guard) |
| :---: | :---: | :---: |
| ![Android Live Meter Scanner](docs/assets/android_live_scanner.png) | ![Android Review Drawer](docs/assets/android_review_drawer.png) | ![Android XNNPACK Latency Profile](docs/assets/android_xnnpack_profile.png) |

### Web Audit Ledger & Active-Learning Console (FastAPI + Vanilla JS)
*Real screenshot captured from `http://127.0.0.1:8765` running live `det_unet_v2_320_int8.onnx` + `rec_crnn_v2_48x256_int8.onnx` predictions on held-out Toloka meters (`WM-0101` `00423.037` `AUTO_ACCEPT` + `WM-0104` corrected via Active Learning → `20.0%` AL signal).*

![MeterRead-VN Web Audit Ledger Screenshot](docs/assets/web_console_review.png)

### Flutter Desktop Build (Windows x86_64 On-Device INT8)
*Real screenshot of the compiled Windows release (`flutter build windows --release`) confirming `flutter_onnxruntime` loaded both Static QDQ INT8 models directly from bundled assets (**`INT8 Edge Ready (19.7MB)`**).*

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
flutter test          # 19/19 Dart AI, tracker, YUV parity & responsive UI tests
flutter run           # Android device or Windows desktop
```

### 4. Kaggle-Only Cloud APK Build (Zero Local Gradle)
```powershell
# Packs mobile/ (~428 KB, excluding models/build), uploads private Kaggle dataset,
# and triggers CPU kernel foxy0505/meterread-vn-apk-builder-cpu (~10-12 min)
.\scripts\push_kaggle_apk_build.ps1
```

### 5. Reproducing Verification & Charts
```bash
pytest -v                               # 18/18 unit, ONNX & FastAPI integration tests
python scripts/generate_charts.py       # Regenerates docs/assets/chart_*.png from reports/
python scripts/quantize_onnx.py --verify
```

---

## Repository Structure

```text
meterread-vn/
├── meterread_infer.py            # Shared FP32/INT8 ONNX inference (4-6 int, 0-3 red dec, 160/320)
├── pipeline_config.json          # Model shapes, CTC vocab ('0-9.'), thresholds, artifact paths
├── manifest.json                 # SHA-256 manifest for Release v2.0.0 weights & reports
├── scripts/
│   ├── download_models.py        # Atomic GitHub Release downloader + SHA-256 verifier
│   ├── quantize_onnx.py          # Static QDQ INT8 calibration & verification pipeline
│   ├── eval_ood.py               # 3-track OOD evaluation (Detector / Oracle / E2E)
│   ├── generate_charts.py        # Reproducible matplotlib charts from CSV/JSON reports
│   └── push_kaggle_apk_build.ps1 # Packs mobile source & launches Kaggle CPU APK builder
├── kaggle_build/                 # Off-machine Kaggle CPU Flutter/Android SDK 36 APK builder
├── training/
│   └── train_v2.py               # Kaggle T4 v2.0 multi-domain trainer + ONNX exporter
├── training_v22/
│   └── train_v2_2.py             # v2.2 MobileNetV2-LiteUNet (160x160) + 0/1/2/3-dec trainer
├── backend/
│   ├── app.py, db.py, seed.py    # FastAPI sync/predict API, SQLite store, AL .zip export
│   └── static/                   # Web Audit Ledger & Active-Learning Console UI
├── mobile/
│   ├── android/app/proguard-rules.pro # Keeps ai.onnxruntime.** JNI classes in release builds
│   ├── assets/branding/          # App logo mark (also exported as Android adaptive icons)
│   ├── lib/ai/                   # Zero-copy YUV->NCHW, HD warp, XNNPACK engine, FrameTracker
│   ├── lib/services/             # Offline route cache & persistent sync queue
│   ├── lib/ui/                   # Industrial Field Instrument HUD, overlay, ReviewDrawer
│   ├── lib/main.dart             # Camera-First live scanner, real torch & tap-to-focus
│   └── test/                     # 19/19 parity, tracker, validator & layout tests
├── docs/                         # Audit, OOD v1, v2.0 reports, app logo & real screenshots
├── reports/                      # Ablation, split, prediction & quantization benchmark logs
└── tests/                        # 18/18 pytest suite (inference, OOD helpers, FastAPI API)
```

---

## Known Limitations & Next Steps

- **6-digit rolling-wheel ambiguity:** Dryad 6-digit `rec_test` EM is `88.25%` vs `99.05%` on 5-digit meters (primarily half-turned `±1` wheel transitions).
- **Detector latency & background distractors (v2.2 ready):** On Android ARM64, `ResNet18-UNet` (`211 ms`) is 72.8% of total runtime and can briefly lock onto keyboard rows/browser bars (safely caught by low confidence `< 60%`). [`training_v22/train_v2_2.py`](training_v22/train_v2_2.py) addresses both with `MobileNetV2-LiteUNet` (`160×160`), 10% hard-negative distractors, and synthetic `1/2/3`-red-decimal strips once Kaggle T4 GPU scheduling clears.
- **Vietnam-specific field benchmark:** Toloka verifies generalization on real Cyrillic/European phone photos, but a dedicated **Vietnam water-meter eval set** (4/5/6-digit Sanwa, Asahi, Zenner, Itron meters with condensation & dark pits) should be collected through the app's Active-Learning Pack for fine-tuning.

---

## License

[MIT](LICENSE)
