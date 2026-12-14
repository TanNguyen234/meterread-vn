# MeterRead-VN v1 Audit Report (Phase 1)

**Target:** `foxy0505/meterread-vn-water-meter-reading-anomaly-check` + `meterread_vn_v1_release.zip`  
**Audit Date:** 2026-12-15

---

## 1. Reproducibility & Artifact Integrity

- **SHA-256 verification:** All 4 model weights (`best_unet_det.pt`, `det_unet_320.onnx`, `best_crnn_v2.pt`, `rec_crnn_orient_48x192.onnx`) pass `scripts/download_models.py --only all --verify-only` against `manifest.json`.
- **Notebook completeness gap:** The pulled Kaggle notebook (`notebooks/meterread-vn-water-meter-reading-anomaly-check.ipynb`, 38 cells) covers Steps 0 through 5b (EDA, split, ablation A/B/C0/C/D, ResNet18-UNet detection, confidence calibration, business rules, and `pipeline_config.json`), but **does not include the Step 6 ONNX export cell or `meterread_infer.py` generation**. Those were produced outside the saved kernel snapshot (per `manifest.json` created `2026-12-13T18:08:45Z`).
- **Split hygiene (`reports/det_split.csv`, `reports/rec_split.csv`):**
  - `det_split.csv`: 9,000 rows (`train=8,000`, `val=1,000`), 0 overlap.
  - `rec_split.csv`: 16,816 rows (`train=12,974`, `val=1,442`, `test=2,400`), 0 path overlap across splits (`456` filename collisions between `train` and `val` are across distinct `5-digit` vs `6-digit` folders).
- **Threshold selection hygiene (`conf_thr = 0.984695`):** Confirmed clean — `0.984695` is the exact `10%` quantile of `min_conf` on `val_preds_scored.csv` (because max achievable `val` EM at `>=80%` coverage is `98.45% < 99.0%`), not tuned on `dryad_test`.

---

## 2. Independent CSV Metric Recomputation

Recomputed directly from `reports/val_preds_scored.csv` (`n=1,442`) and `reports/dryad_test_preds_scored.csv` (`n=2,400`):

| Split | Overall EM | 5-Digit EM | 6-Digit EM | CER | Selective EM (`min_conf >= 0.984695`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `val` (1,442) | 95.84% (1,382/1,442) | 97.47% (1,157/1,187) | 88.24% (225/255) | 1.11% | 98.15% @ 89.94% coverage (1,273/1,297) |
| `dryad_test` (2,400) | 97.50% (2,340/2,400) | 99.10% (1,982/2,000) | 89.50% (358/400) | 0.57% | 99.25% @ 95.04% coverage (2,264/2,281) |

### Error Breakdown (Root-Cause Findings)

| Split & Slice | Total Errors | `roll ±1` (half-turned wheel) | `wrong_len` | Other | High-Conf Errors (`>= 0.984695`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `val` 5-digit (1,187) | 30 | 21 (70.0%) | 0 | 9 | 12 |
| `val` 6-digit (255) | 30 | 11 (36.7%) | 2 | 17 | 12 |
| `dryad_test` 5-digit (2,000) | 18 | 15 (83.3%) | 0 | 3 | 2 |
| `dryad_test` 6-digit (400) | 42 | 27 (64.3%) | 0 | 15 | 15 |

**Key insights:**
1. **CTC sequence length is NOT the bottleneck:** `wrong_len` is `0/2,400` on `dryad_test`. `IMG_W=192` (`T=48`) suffices for 6 digits.
2. **Primary error source is rolling-wheel `±1` ambiguity:** Accounts for **42/60 (70.0%)** of all `dryad_test` errors (`15/18` on 5-digit, `27/42` on 6-digit). The business-rule layer already anticipates `MINOR_BACKWARD_1`, while forward `+1` half-wheel transitions remain hard without temporal/prior context.
3. **6-digit selective gating weakness:** Only **2** high-confidence errors slip through on 2,000 5-digit test samples (`99.90%` selective EM), vs **15** high-confidence errors on 400 6-digit test samples (`96.0%` range). Inspection of `val` high-conf errors also shows **180° rotational symmetry traps** (e.g., `train810.jpg`: truth `160600` vs pred `009091` at `min_conf=0.9995, rot180=False`).

---

## 3. ONNX Runtime Inspection & CPU Latency

Measured with `onnxruntime 1.32.0` (`CPUExecutionProvider`, 3 warmup + 20 timed runs on Windows x86_64):

| Model | Input Shape | Output Shape | Mean | Median | Min / Max |
| --- | --- | --- | ---: | ---: | ---: |
| `det_unet_320.onnx` (54.7 MB) | `(1, 3, 320, 320)` | `(1, 1, 320, 320)` | 191.28 ms | 175.57 ms | 151.02 / 259.30 ms |
| `rec_crnn_orient_48x192.onnx` (14.4 MB) | `(2, 3, 48, 192)` | `(48, 2, 11)`, `(2,)` | 18.54 ms | 18.55 ms | 15.14 / 26.46 ms |

- **Total NN CPU inference:** **~210 ms mean (~194 ms median)** — well within real-time FastAPI budgets.
- **Mobile/Edge implication (Phase 3):** `det_unet_320.onnx` accounts for **~91% of CPU latency** and **79% of ONNX disk size** (`54.7 MB` of `69.1 MB`). Detector quantization (INT8) or replacing ResNet18-UNet with a lighter backbone will yield the biggest mobile speedup.
- **Minor ONNX metadata note:** `det_unet_320.onnx` output symbolic dim 2 is named `'batch'` in graph metadata (`['batch', 1, 'batch', 'Convmask_logits_dim_3']`), though `batch=2` execution verified cleanly as `(2, 1, 320, 320)`.

---

## 4. Critical Gaps Before Building FastAPI + Flutter

1. **Kaggle OOD (`tapakah68/yandextoloka-water-meters-dataset`, 1,244 images) is still unverified:**
   - `reports/ood_kaggle_labels.csv` uses 3-decimal floats (`value` up to `99999.539`), meaning OOD meters include **red decimal wheels** alongside integer wheels and mixed meter types (including gas meters noted in the notebook). Evaluation must explicitly account for decimal vs integer wheels and detector aspect-ratio distortion (`resize(320, 320)` without letterboxing).
2. **Real-world Vietnam field eval set:** Needed before locking the v1.5/v2 model contract (glare, condensation, dark meter pits, 5+3 decimal red wheels).
3. **ONNX export script missing from repo:** Should be added cleanly under `scripts/` or `training/` alongside PyTorch model definitions when upgrading to v1.5/v2.
