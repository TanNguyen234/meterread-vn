# MeterRead-VN v1 Out-of-Distribution (OOD) Evaluation Report

**Dataset:** `tapakah68/yandextoloka-water-meters-dataset` (`n = 1,244` real-world meter photos + segmentation masks)  
**Checkpoints:** `models/det_unet_320.onnx` (`ResNet18UNet`) + `models/rec_crnn_orient_48x192.onnx` (`DualOrientCRNN V2`)  
**Evaluation Script:** [`scripts/eval_ood.py`](../scripts/eval_ood.py) | **Raw Per-Image Results:** [`reports/ood_kaggle_preds_v1.csv`](../reports/ood_kaggle_preds_v1.csv)  
**Date:** 2026-12-15

---

## 1. Dataset Characteristics & Visual Pre-Check

Before running the full benchmark, 12 diverse samples and all 1,244 image/mask/EXIF pairs were inspected:
- **EXIF orientation critical:** `288/1,244` images carry non-identity EXIF orientation tags (`6: 270`, `3: 15`, `8: 3`). Without `ImageOps.exif_transpose()`, `268/1,244` images misalign with their GT masks; after EXIF transpose, `0/1,244` size mismatches remain (`1,044` portrait, `200` landscape).
- **GT mask scope (black + red decimal wheels):** Unlike Dryad (5 or 6 integer wheels only), **97.1% (`1,208/1,244`)** of Toloka meters have non-zero 3-decimal labels (`gt_dec3 != 000`), where the GT mask wraps **all mechanical wheels (integer black + 3 red decimal wheels, typically 7–8 wheels total)**. Only `36/1,244` samples have `gt_dec3 == 000` (5-wheel integer display with dial pointers for decimals).
- **Because v1 models were trained strictly on Dryad (5/6 black integer wheels):** We report both `int5_prefix_EM` (first 5 integer m³ digits) and `full8_EM` (all 8 integer+decimal digits) separately rather than conflating denominators.

---

## 2. Benchmark Results (`n = 1,244`, Runtime: 405.9s CPU / ~3.1 img/s)

### Track 1 — Detector OOD (`ResNet18UNet` 320×320 ONNX)

| Metric | Dryad `det_test` (13,391) | Kaggle OOD (1,244) | Portrait (1,044) | Landscape (200) |
| --- | ---: | ---: | ---: | ---: |
| mIoU | 0.8555 | **0.5123** (median 0.5934) | 0.5130 | 0.5086 |
| Dice | 0.9209 | **0.6295** | — | — |
| Recall@0.5 | 99.93% | **64.47%** | 65.33% | 60.00% |
| Recall@0.75 | 94.57% | **16.16%** | — | — |
| Detection Found Rate | — | **97.91%** (`1,218/1,244`) | — | — |

IoU distribution: `< 0.2`: `210` (`16.9%`), `0.2–0.5`: `232` (`18.6%`), `0.5–0.75`: `601` (`48.3%`), `>= 0.75`: `201` (`16.2%`).

### Track 2 & Track 3 — Recognition OOD (Oracle-Crop vs End-to-End)

| Track | `int5_prefix_EM` | `full8_EM` | `full8_CER` | `gt_dec3 == 000` (`n=36`) `int5` | `gt_dec3 != 000` (`n=1,208`) `int5` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Oracle-Crop** (`GT mask` → CRNN) | **26.85%** (`334/1,244`) | **9.97%** (`124/1,244`) | 42.20% | **72.2%** | 25.5% |
| **End-to-End** (`Det` → `CRNN`) | **29.02%** (`361/1,244`) | **1.85%** (`23/1,244`) | 48.84% | 22.2% | 29.2% |

### Selective Prediction & Business-Rule Gating (`conf_thr = 0.984695`)

| Subset | Count / Coverage | `int5_prefix_EM` | `full8_EM` |
| --- | ---: | ---: | ---: |
| All `min_conf >= 0.984695` | `267 / 1,244` (`21.46%`) | 58.43% | — |
| `status == AUTO_ACCEPT` (all rules pass) | **`148 / 1,244` (`11.90%`)** | **71.62%** (`106/148`) | 0.00% |
| `status == REVIEW` (flagged for human) | `1,096 / 1,244` (`88.10%`) | — | — |

E2E flags triggered: `LOW_CONFIDENCE` (`950`), `WRONG_LENGTH` (`662`), `LOW_ORIENT_CONF` (`251`), `NO_METER_DETECTED` (`26`), `INVALID_FORMAT` (`1`).

---

## 3. Visual Failure Taxonomy (Grounded in Contact-Sheet Inspection)

Inspecting both the 12-sample pre-check and the 16-tile post-run failure gallery revealed **4 concrete root causes**:

1. **False-positive detector attraction to printed serial numbers/barcodes (`210/1,244` with `IoU < 0.2`):**
   - On cluttered meter faces (e.g., `id_924`, `id_988`, `id_1019`, `id_1204`), `ResNet18UNet` frequently segments rectangular printed serial blocks or brand logos (`GERRIDA`, `8704653 07`, barcodes) instead of the mechanical wheel window (`e2e_int5 = 0.0%` in this bucket).
2. **Detector aspect-ratio truncation of red decimal wheels (why E2E `int5` > Oracle `int5` on `gt_dec3 != 000`):**
   - Because Dryad training masks span only 5–6 wheels, `ResNet18UNet` systematically crops the 5–6 leftmost black wheels and excludes the right-side red decimal wheels. On pure 5-black + 3-red meters, this accidentally helps CRNN (`29.2%` vs `25.5%` Oracle), while dropping `full8_EM` to `1.85%`.
3. **10× Decimal-Shift Hazard in `AUTO_ACCEPT` (`42/148` false accepts):**
   - `validate_reading()` currently treats any 5- or 6-digit string with `min_conf >= 0.984695` as `AUTO_ACCEPT` without checking whether any digit belongs to a **red decimal wheel**. On meters where the detector shifts right by 1 wheel (e.g., `id_486`: `26.018` → `00260` @ `0.9991`; `id_967`: `588.276` → `05882` @ `0.9950`; `id_531`: `246.651` → `02466` @ `0.9993`), the system auto-accepts a **10× inflated reading** unless `prev_reading` catches `EXCEEDS_MAX_USAGE` / `ABNORMAL_SPIKE`.
4. **8-wheel compression & domain shift in `DualOrientCRNN` (`48×192`):**
   - On the `36` integer-only 5-wheel OOD meters (`gt_dec3 == 000`), Oracle-Crop `DualOrientCRNN` achieves **72.2% zero-shot `int5` EM** despite unseen Cyrillic fonts and lighting. On 7–8 wheel strips crammed into `48×192` with red decimal backgrounds, CTC frequently collapses middle digits or drops characters with high confidence (`id_1228`, `id_1236`).

---

## 4. Recommended Actions for v1.5 / v2 (Before FastAPI + Flutter)

1. **Separate integer black wheels from red decimal wheels at the detector/post-processing level (highest ROI for Vietnam meters):**
   - Either train/fine-tune the detector with **2 classes (`int_wheels` vs `dec_wheels`)** or apply HSV/chromatic red-region trimming on the warped strip before integer recognition so red decimal digits never cause silent 10× shifts in `AUTO_ACCEPT`.
2. **Add negative/hard-background training & domain augmentation for `ResNet18UNet`:**
   - Include full-meter backgrounds with serial numbers/text outside the wheel box, glare, blur, and varied aspect ratios (letterbox-pad to `320×320` instead of squashing portrait phone photos).
3. **Require `prev_reading` context for `AUTO_ACCEPT` in production:**
   - As shown by the `42/148` `AUTO_ACCEPT` false accepts when `prev_reading=None`, single-image confidence alone is insufficient under OOD shift; the FastAPI backend + Flutter route list should always supply `prev_reading` and `history_usages`, and flag `NO_PREV_CONTEXT` when missing.
4. **Collect a 50–100 image Vietnam field eval set** before locking the v2 model weights and building the Flutter offline capture workflow.
