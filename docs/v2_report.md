# MeterRead-VN v2.0 Upgrade & Verification Report

**Training Script:** [`training/train_v2.py`](../training/train_v2.py) (`foxy0505/meterread-vn-v2-multidomain`, Kaggle Tesla T4 GPU)  
**Checkpoints:** `models/det_unet_v2_320.onnx` + `models/rec_crnn_v2_48x256.onnx`  
**Date:** 2026-12-19

---

## 1. Root Causes Fixed From v1 → v2.0

1. **Aspect-ratio-preserving Letterbox Detector (`320×320`) + Multi-Domain Hard-Background Training:**
   - Replaced v1's squashed `resize(320, 320)` with symmetric `letterbox_rgb` (`fill=114`) + `unletterbox_mask`, trained jointly on Dryad (`8,000`) and Toloka `train` (`873`, 4× weighted, group-split by `round(value, 3)` with 0 overlap against val/test).
2. **12-Class Decimal-Aware `DualOrientCRNN` (`48×256`, `T=64`):**
   - Expanded strip width from `192` (`T=48`) to `256` (`T=64`) and CTC vocabulary from `10` digits to `11` tokens (`"0123456789."`, 12 classes with blank) so the recognizer explicitly emits `'.'` between integer black wheels and red decimal wheels.
   - Combined Dryad `rec_train` (`12,974`, 6d ×2.5) with Toloka `train` (`846` clean 8-wheel strips, 8× weighted) plus on-the-fly **synthetic red-decimal compositing** (`22%` on Dryad 5-digit strips).
3. **Production Safeguard (`require_prev` & Decimal-Aware Validation):**
   - Updated [`meterread_infer.py`](../meterread_infer.py) to separate `int_reading` and `dec_reading`, enforce 3-digit decimal structure when `'.'` is present, and support `require_prev=True` (`NO_PREV_CONTEXT`).

---

## 2. Side-by-Side Benchmark: v1.0 vs v2.0

### Detection (`ResNet18UNet`, 320×320 ONNX)

| Dataset | v1.0 mIoU / Dice / R@0.5 | v2.0 mIoU / Dice / R@0.5 | Notes |
| --- | --- | --- | --- |
| Dryad `det_test` (`n=13,391`) | 0.8555 / 0.9209 / 99.93% | **0.8562 / 0.9214 / 99.97%** | `R@0.75`: `94.57%` → **`94.82%`** |
| Toloka OOD (`v1: 1,244` / `v2 held-out test: 247`) | 0.5123 / 0.6295 / 64.47% | **0.8825 / 0.9369 / 100.0%** | `R@0.75`: `16.16%` → **`98.38%`** (full-res after unletterbox) |

### Recognition & End-to-End (`DualOrientCRNN` ONNX)

| Dataset & Track | v1.0 | v2.0 | Notes |
| --- | ---: | ---: | --- |
| Dryad `rec_test` (`n=2,400`) EM / CER | **97.50% / 0.57%** | 97.25% / 0.64% | 5d: `99.05%`, 6d: `88.25%` |
| Dryad `rec_test` Selective EM | 99.25% @ 95.04% cov | **99.23% @ 92.4% cov** (`conf >= 0.95`) | `98.95% @ 95.21%` at `conf >= 0.874` |
| **Toloka Test E2E `int5_EM`** (`n=247`) | 29.02% (1,244 OOD) | **94.74%** (`234/247`) | **+65.7 pts** |
| **Toloka Test E2E `full8_EM`** (`n=241` w/ decimals) | 1.85% (1,244 OOD) | **83.40%** (`201/241`) | **+81.5 pts** |
| **Toloka Test `AUTO_ACCEPT`** (`conf >= 0.95`) | 11.90% cov / 71.62% `int5` | **81.38% cov (`201/247`) / 99.00% `int5`** | `full8_EM = 93.37%`; false accepts dropped `42/148` → **`2/201`** |

---

## 3. PyTorch ↔ ONNX Parity, CPU Latency & Visual Audit

- **PyTorch ↔ ONNX numerical parity (verified locally after `.eval()`):**
  - `det_unet_v2_320.onnx` vs `best_unet_det_v2.pt`: `max_abs_diff = 2.38e-05`
  - `rec_crnn_v2_48x256.onnx` vs `best_crnn_v2_multi.pt`: `max_abs_diff = 1.10e-05` (`main_logits`), `7.63e-06` (`orient_logit`)
  - *(Note: On Kaggle, legacy TorchScript `torch.onnx.export(..., dynamo=False)` mutated `rec_cpu` out of eval mode before the inline check; `training/train_v2.py` was patched to re-assert `.eval()` before parity verification.)*
- **End-to-End CPU latency (`n=247`, incl. PIL EXIF + letterbox + warp + ONNX):** `245.1 ms` mean / `237.4 ms` median (~4.1 img/s single-threaded CPU).
- **Visual gallery inspection (`n=247` held-out Toloka test):**
  - Zero serial-number detector false positives observed in the 16-tile gallery; bounding boxes lock cleanly onto mechanical wheel windows.
  - Of the 13 `int5` mismatches, `11/13` were caught by `REVIEW` (`LOW_CONFIDENCE` / `WRONG_LENGTH` / `INVALID_FORMAT`), and **3 of those** (`id_567`, `id_1031`, `id_338`) were actually **6-black-wheel meters** where the model read the true integer value (`000011`, `000199`, `000781`) rather than 5-zero-padded `gt_int5`.
  - Only 1 true digit misread reached `AUTO_ACCEPT` (`id_202`: blurry dark `4` → `7` at `conf=0.9795`), which `prev_reading` historical validation addresses in Phase 2.
