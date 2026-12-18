"""Generate publication-grade benchmark charts directly from verified CSV/JSON reports."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "docs" / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

# Cohesive Waterworks Ledger palette matching Web Console & Flutter UI
BG = "#F5F2EA"
SURFACE = "#FCFAF5"
INK = "#0F172A"
MUTED = "#57606F"
LINE = "#D6CFBF"
COBALT = "#0E4DA4"
EMERALD = "#047857"
VERMILION = "#C81E1E"
AMBER = "#B45309"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": LINE,
    "axes.linewidth": 1.0,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "font.family": "DejaVu Sans",
    "grid.color": "#E5DFD2",
    "grid.linewidth": 0.7,
})


def _is_roll_by_1(truth: str, pred: str) -> bool:
    if len(truth) != len(pred) or not pred.isdigit():
        return False
    mod = 10 ** len(truth)
    d = (int(pred) - int(truth)) % mod
    return d == 1 or d == mod - 1


def make_ablation_and_errors() -> None:
    ab_rows = list(csv.DictReader((ROOT / "reports" / "ablation_rec.csv").open(encoding="utf-8")))
    labels = [
        "A: TinyCNN\n(94K params)",
        "B: MobileNetV3\n(1.53M params)",
        "C0: PlainCRNN\n(3.77M, no orient)",
        "C: DualOrient\n(3.78M, ep 15)",
        "D: DualOrient V2\n(3.78M, 6d x2.5)",
    ]
    val_ems = [float(r["val_EM(%)"]) for r in ab_rows]
    val_cers = [float(r["val_CER(%)"]) for r in ab_rows]

    # Error breakdown on Dryad rec_test (v1 locked CSV)
    te_rows = list(csv.DictReader((ROOT / "reports" / "dryad_test_preds_scored.csv").open(encoding="utf-8")))
    stats = {}
    for nd in ("5", "6"):
        sub = [r for r in te_rows if r["n"] == nd]
        errs = [r for r in sub if r["ok"] == "0"]
        roll1 = sum(_is_roll_by_1(r["label"], r["pred"]) for r in errs)
        other = len(errs) - roll1
        hc_err = sum(float(r["min_conf"]) >= 0.984695 for r in errs)
        stats[nd] = (roll1, other, hc_err, len(sub))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.subplots_adjust(wspace=0.26, top=0.82, bottom=0.19, left=0.135, right=0.97)

    # Panel 1: Ablation EM
    y = np.arange(len(labels))
    colors = ["#94A3B8", "#64748B", AMBER, COBALT, EMERALD]
    bars = ax1.barh(y, val_ems, color=colors, height=0.60, edgecolor=INK, linewidth=0.5)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.0, color=INK)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 132)
    ax1.grid(axis="x")
    ax1.set_axisbelow(True)
    ax1.set_xlabel("Dryad Val Exact-Match (%)", fontsize=10, fontweight="bold")
    ax1.set_title("Controlled Recognition Ablation (n = 1,442)", fontsize=11.5, fontweight="bold", pad=10)
    for b, em, cer_v in zip(bars, val_ems, val_cers):
        ax1.text(em + 1.4, b.get_y() + b.get_height() / 2, f"{em:.2f}%  (CER {cer_v:.2f}%)",
                 va="center", fontsize=8.5, fontweight="bold", color=INK)
    ax1.annotate(
        "+3.53% EM from\norient head\n(+3,084 params)",
        xy=(95.21, 2.72), xytext=(101, 0.48),
        arrowprops={"arrowstyle": "->", "color": COBALT, "lw": 1.3, "connectionstyle": "arc3,rad=-0.16"},
        fontsize=8.0, color=COBALT, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#EEF4FD", "ec": COBALT, "lw": 0.8},
    )

    # Panel 2: Dryad test error breakdown (5d vs 6d)
    x = np.arange(2)
    roll_vals = [stats["5"][0], stats["6"][0]]
    oth_vals = [stats["5"][1], stats["6"][1]]
    hc_vals = [stats["5"][2], stats["6"][2]]

    w = 0.34
    ax2.bar(x - w / 2, roll_vals, w, label="Rolling-wheel ±1", color=COBALT, edgecolor=INK, linewidth=0.5)
    ax2.bar(x - w / 2, oth_vals, w, bottom=roll_vals, label="Other errors", color="#94A3B8", edgecolor=INK, linewidth=0.5)
    ax2.bar(x + w / 2, hc_vals, w, label="High-conf escapes (≥0.985)", color=VERMILION, edgecolor=INK, linewidth=0.5)

    for i, nd in enumerate(("5", "6")):
        tot_e = roll_vals[i] + oth_vals[i]
        ax2.text(x[i] - w / 2, tot_e + 1.0, f"{tot_e} errs\n({roll_vals[i]} roll ±1)", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
        ax2.text(x[i] + w / 2, hc_vals[i] + 1.0, f"{hc_vals[i]}", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=VERMILION)

    ax2.set_xticks(x)
    ax2.set_xticklabels(["5-digit\n(n = 2,000 | 99.10% EM)", "6-digit\n(n = 400 | 89.50% EM)"], fontsize=9.2, color=INK)
    ax2.set_ylim(0, 52)
    ax2.grid(axis="y")
    ax2.set_axisbelow(True)
    ax2.set_ylabel("Error Count", fontsize=10, fontweight="bold")
    ax2.set_title("Dryad Test Error Taxonomy (n = 2,400)", fontsize=11.5, fontweight="bold", pad=10)
    ax2.legend(frameon=True, facecolor=SURFACE, edgecolor=LINE, fontsize=8.2, loc="upper left")

    fig.suptitle("MeterRead-VN — Recognition Ablation & Root-Cause Error Breakdown", fontsize=14, fontweight="bold", y=0.95)
    fig.text(0.5, 0.03, "Source: reports/ablation_rec.csv & reports/dryad_test_preds_scored.csv", ha="center", fontsize=8.2, color=MUTED)
    fig.savefig(ASSETS / "chart_ablation_and_errors.png", dpi=180)
    plt.close(fig)


def make_v1_vs_v2_ood() -> None:
    # Read real CSVs directly
    v1_rows = list(csv.DictReader((ROOT / "reports" / "ood_kaggle_preds_v1.csv").open(encoding="utf-8")))
    v2_tol = list(csv.DictReader((ROOT / "reports" / "toloka_test_preds_v2.csv").open(encoding="utf-8")))
    v2_dry = list(csv.DictReader((ROOT / "reports" / "dryad_test_preds_v2.csv").open(encoding="utf-8")))
    cfg = json.loads((ROOT / "pipeline_config.json").read_text(encoding="utf-8"))

    v1_det_miou = np.mean([float(r["det_iou"]) for r in v1_rows]) * 100
    v1_det_r50 = np.mean([float(r["det_iou"]) >= 0.5 for r in v1_rows]) * 100
    v1_e2e_int5 = np.mean([int(r["e2e_int5_ok"]) for r in v1_rows]) * 100
    v1_e2e_full8 = np.mean([int(r["e2e_full8_ok"]) for r in v1_rows]) * 100
    v1_auto = [r for r in v1_rows if r["e2e_status"] == "AUTO_ACCEPT"]
    v1_auto_cov = len(v1_auto) / len(v1_rows) * 100
    v1_auto_em = np.mean([int(r["e2e_int5_ok"]) for r in v1_auto]) * 100

    v2_det_miou = cfg["detection"]["toloka_test_247"]["mIoU"] * 100
    v2_det_r50 = cfg["detection"]["toloka_test_247"]["recall_0_5"] * 100
    v2_e2e_int5 = np.mean([int(r["e2e_int5_ok"]) for r in v2_tol]) * 100
    v2_dec = [r for r in v2_tol if r["has_dec"] == "1"]
    v2_e2e_full8 = np.mean([int(r["e2e_full_ok"]) for r in v2_dec]) * 100
    v2_auto = [r for r in v2_tol if r["e2e_status"] == "AUTO_ACCEPT"]
    v2_auto_cov = len(v2_auto) / len(v2_tol) * 100
    v2_auto_em = np.mean([int(r["e2e_int5_ok"]) for r in v2_auto]) * 100

    metrics = ["Det\nmIoU", "Det\nR@0.5", "E2E\nint5 EM", "E2E\nfull8 EM", "AUTO_ACCEPT\nCoverage", "AUTO_ACCEPT\nint5 EM"]
    v1_vals = [v1_det_miou, v1_det_r50, v1_e2e_int5, v1_e2e_full8, v1_auto_cov, v1_auto_em]
    v2_vals = [v2_det_miou, v2_det_r50, v2_e2e_int5, v2_e2e_full8, v2_auto_cov, v2_auto_em]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.subplots_adjust(wspace=0.25, top=0.82, bottom=0.18, left=0.06, right=0.97)

    x = np.arange(len(metrics))
    w = 0.36
    b1 = ax1.bar(x - w / 2, v1_vals, w, label="v1.0 (Dryad-only, 1,244 OOD)", color="#94A3B8", edgecolor=INK, linewidth=0.5)
    b2 = ax1.bar(x + w / 2, v2_vals, w, label="v2.0 (Letterbox + 12-class, 247 held-out)", color=COBALT, edgecolor=INK, linewidth=0.5)
    for b in b1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.4, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=7.6, color=MUTED, fontweight="bold")
    for b in b2:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.4, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=7.9, color=COBALT, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontsize=8.8, color=INK)
    ax1.set_ylim(0, 126)
    ax1.set_ylabel("Percentage (%)", fontsize=10, fontweight="bold")
    ax1.set_title("Real-World Toloka Generalization: v1.0 vs v2.0", fontsize=11.5, fontweight="bold", pad=10)
    ax1.grid(axis="y")
    ax1.set_axisbelow(True)
    ax1.legend(frameon=True, facecolor=SURFACE, edgecolor=LINE, fontsize=8.0, loc="upper center", ncol=2)

    # Panel 2: Selective Prediction Curves (Coverage vs EM) for v2.0
    def _risk_cov(scores: np.ndarray, oks: np.ndarray):
        order = np.argsort(-scores, kind="mergesort")
        ok_ord = oks[order]
        covs = np.linspace(0.55, 1.0, 90)
        ems = [ok_ord[: max(1, int(round(c * len(ok_ord))))].mean() * 100 for c in covs]
        return covs * 100, ems

    dc, de = _risk_cov(
        np.array([float(r["min_conf"]) for r in v2_dry]),
        np.array([int(r["ok"]) for r in v2_dry]),
    )
    tc, te = _risk_cov(
        np.array([float(r["e2e_conf"]) for r in v2_tol]),
        np.array([int(r["e2e_int5_ok"]) for r in v2_tol]),
    )
    ax2.plot(dc, de, color=EMERALD, lw=2.3, label="v2.0 Dryad rec_test (n = 2,400)")
    ax2.plot(tc, te, color=COBALT, lw=2.3, label="v2.0 Toloka held-out int5 (n = 247)")
    ax2.axhline(99.0, color=VERMILION, ls="--", lw=1.1, alpha=0.8, label="99.0% EM Target")
    ax2.scatter([v2_auto_cov], [v2_auto_em], color=VERMILION, s=65, zorder=5)
    ax2.annotate(
        f"conf ≥ 0.95\n{v2_auto_cov:.1f}% cov, {v2_auto_em:.2f}% EM",
        xy=(v2_auto_cov, v2_auto_em), xytext=(63, 95.8),
        arrowprops={"arrowstyle": "->", "color": VERMILION, "lw": 1.2},
        fontsize=8.0, color=VERMILION, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.25", "fc": "#FEF2F2", "ec": VERMILION, "lw": 0.7},
    )
    ax2.set_xlim(55, 101)
    ax2.set_ylim(93.5, 100.4)
    ax2.set_xlabel("Auto-Accept Coverage (%)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Exact-Match on Accepted Subset (%)", fontsize=10, fontweight="bold")
    ax2.set_title("v2.0 Selective Prediction Curves (min_conf)", fontsize=11.5, fontweight="bold", pad=10)
    ax2.grid(True)
    ax2.legend(frameon=True, facecolor=SURFACE, edgecolor=LINE, fontsize=8.0, loc="lower left")

    fig.suptitle("MeterRead-VN v2.0 — Real-World Leap & Selective Prediction Safety", fontsize=14, fontweight="bold", y=0.95)
    fig.text(0.5, 0.03, "Source: reports/ood_kaggle_preds_v1.csv, reports/toloka_test_preds_v2.csv, reports/dryad_test_preds_v2.csv, pipeline_config.json", ha="center", fontsize=8.0, color=MUTED)
    fig.savefig(ASSETS / "chart_v1_vs_v2_ood.png", dpi=180)
    plt.close(fig)


def make_quantization_pareto() -> None:
    data = json.loads((ROOT / "reports" / "quant_benchmark.json").read_text(encoding="utf-8"))
    vs = data["variants"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), gridspec_kw={"width_ratios": [1.1, 1.2]})
    fig.subplots_adjust(wspace=0.25, top=0.82, bottom=0.19, left=0.06, right=0.97)

    # Panel 1: Size vs Latency Pareto
    point_colors = [MUTED, VERMILION, EMERALD, COBALT, AMBER]
    for v, c in zip(vs, point_colors):
        ax1.scatter([v["total_mb"]], [v["total_ms"]], s=170, color=c, edgecolor=INK, linewidth=1.0, zorder=4)
    offsets = {
        "FP32 Baseline": (-68, -32),
        "Dynamic INT8": (10, -14),
        "Static QDQ INT8": (10, -14),
        "StatDet + DynRec": (10, 6),
        "StatDet + FP32Rec": (10, 8),
    }
    for v, c in zip(vs, point_colors):
        dx, dy = offsets[v["name"]]
        ax1.annotate(
            f"{v['name']}\n({v['total_mb']:.1f} MB, {v['total_ms']:.0f} ms)",
            xy=(v["total_mb"], v["total_ms"]), xytext=(dx, dy),
            textcoords="offset points", fontsize=8.0, fontweight="bold", color=c,
        )
    ax1.set_xlim(10, 78)
    ax1.set_ylim(125, 365)
    ax1.set_xlabel("Total ONNX Bundle Size (MB)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Median CPU Latency (ms / image)", fontsize=10, fontweight="bold")
    ax1.set_title("Size vs CPU Latency (Lower-Left is Better)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.grid(True)

    # Panel 2: Accuracy Retention
    names = [v["name"].replace(" ", "\n") for v in vs]
    int5 = [v["int5_em"] for v in vs]
    full8 = [v["full8_em"] for v in vs]
    auto_em = [v["auto_em"] for v in vs]
    x = np.arange(len(vs))
    w = 0.25
    ax2.bar(x - w, int5, w, label="E2E int5 EM", color=COBALT, edgecolor=INK, linewidth=0.5)
    ax2.bar(x, full8, w, label="E2E full8 EM", color=AMBER, edgecolor=INK, linewidth=0.5)
    ax2.bar(x + w, auto_em, w, label="AUTO_ACCEPT int5 EM", color=EMERALD, edgecolor=INK, linewidth=0.5)
    for i in range(len(vs)):
        ax2.text(x[i] - w, int5[i] + 0.4, f"{int5[i]:.1f}", ha="center", va="bottom", fontsize=6.9, color=COBALT, fontweight="bold")
        ax2.text(x[i], full8[i] + 0.4, f"{full8[i]:.1f}", ha="center", va="bottom", fontsize=6.9, color=AMBER, fontweight="bold")
        ax2.text(x[i] + w, auto_em[i] + 0.4, f"{auto_em[i]:.1f}", ha="center", va="bottom", fontsize=6.9, color=EMERALD, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(names, fontsize=8.3, color=INK)
    ax2.set_ylim(75, 110)
    ax2.set_ylabel("Accuracy (%)", fontsize=10, fontweight="bold")
    ax2.set_title("Accuracy Retention on Held-Out Toloka Test (n = 247)", fontsize=11.5, fontweight="bold", pad=10)
    ax2.grid(axis="y")
    ax2.set_axisbelow(True)
    ax2.legend(frameon=True, facecolor=SURFACE, edgecolor=LINE, fontsize=7.9, loc="upper center", ncol=3)

    fig.suptitle("MeterRead-VN v2.0 — Edge Quantization Benchmark (FP32 vs INT8)", fontsize=14, fontweight="bold", y=0.95)
    fig.text(0.5, 0.03, "Source: reports/quant_benchmark.json | Static QDQ INT8 calibrated on 80 toloka_train images (19.7 MB, 1.73x faster)", ha="center", fontsize=8.0, color=MUTED)
    fig.savefig(ASSETS / "chart_quantization_pareto.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    make_ablation_and_errors()
    make_v1_vs_v2_ood()
    make_quantization_pareto()
    print("Generated charts in", ASSETS)
