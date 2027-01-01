"""Publication-grade 300-DPI Matplotlib plotting & transcript exporter (CPU-only)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # Headless CPU-safe backend
import matplotlib.pyplot as plt
import numpy as np

from src.logging_utils import JsonlLogger

_RUN_STYLES: dict[str, dict[str, Any]] = {
    "base": {"label": "Base (untuned)", "color": "#6c757d", "ls": "--", "marker": "s"},
    "base_L1": {"label": "Base (L=1)", "color": "#adb5bd", "ls": "--", "marker": "s"},
    "base_L3": {"label": "Base (L=3)", "color": "#6c757d", "ls": "--", "marker": "o"},
    "R0_nhop_L1_unconstrained": {
        "label": "R0 (L=1, unconstrained)",
        "color": "#74b816",
        "ls": "--",
        "marker": "v",
    },
    "R0_nhop_L3_unconstrained": {
        "label": "R0 (L=3, unconstrained)",
        "color": "#2b8a3e",
        "ls": "-",
        "marker": "^",
    },
    "R1_nhop_L1_squeezed": {
        "label": "R1 (L=1, squeezed)",
        "color": "#e03131",
        "ls": "-",
        "marker": "s",
    },
    "R2_nhop_L3_squeezed": {
        "label": "R2 (L=3, squeezed)",
        "color": "#1971c2",
        "ls": "-",
        "marker": "o",
    },
    "R3_nhop_L5_squeezed": {
        "label": "R3 (L=5, squeezed)",
        "color": "#7048e8",
        "ls": "-",
        "marker": "D",
    },
    "R4_trackB_L1_squeezed": {
        "label": "R4 (Track B, L=1)",
        "color": "#f76707",
        "ls": "-",
        "marker": "s",
    },
    "R5_trackB_L3_squeezed": {
        "label": "R5 (Track B, L=3)",
        "color": "#0ca678",
        "ls": "-",
        "marker": "o",
    },
}


def _style_for_run(run_id: str) -> dict[str, Any]:
    if run_id in _RUN_STYLES:
        return dict(_RUN_STYLES[run_id])
    return {"label": run_id, "color": None, "ls": "-", "marker": "o"}


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _collect_eval_rows(eval_root: str | Path) -> list[dict[str, Any]]:
    root = Path(eval_root)
    summary = _load_json_if_exists(root / "suite_summary.json")
    if summary and isinstance(summary.get("all_metrics"), list):
        return list(summary["all_metrics"])

    rows: list[dict[str, Any]] = []
    if not root.exists():
        return rows
    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or entry.name.startswith("extrapolation_") or entry.name == "probes":
            continue
        m_path = entry / "metrics.jsonl"
        if m_path.exists():
            rows.extend(JsonlLogger(m_path).read_all())
    return rows


def plot_training_curves(
    runs_root: str | Path,
    output_path: str | Path,
    run_ids: Sequence[str] | None = None,
) -> Path | None:
    """Plot (a) training accuracy and (b) mean CoT tokens vs. step with phase lines."""
    root = Path(runs_root)
    candidates = (
        list(run_ids)
        if run_ids is not None
        else [
            "R0_nhop_L1_unconstrained",
            "R0_nhop_L3_unconstrained",
            "R1_nhop_L1_squeezed",
            "R2_nhop_L3_squeezed",
            "R3_nhop_L5_squeezed",
        ]
    )

    series: list[tuple[str, list[dict[str, Any]]]] = []
    for rid in candidates:
        m_path = root / rid / "metrics.jsonl"
        if m_path.exists():
            rows = JsonlLogger(m_path).read_all()
            if rows:
                rows.sort(key=lambda r: int(r.get("step", 0)))
                series.append((rid, rows))

    if not series:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), constrained_layout=True)
    ax_acc, ax_tok = axes

    for rid, rows in series:
        style = _style_for_run(rid)
        steps = [int(r["step"]) for r in rows]
        accs = [100.0 * float(r["accuracy"]) for r in rows]
        toks = [float(r["mean_tokens"]) for r in rows]
        ax_acc.plot(
            steps,
            accs,
            label=style["label"],
            color=style["color"],
            linestyle=style["ls"],
            marker=style["marker"],
            linewidth=2.0,
            markersize=5,
        )
        ax_tok.plot(
            steps,
            toks,
            label=style["label"],
            color=style["color"],
            linestyle=style["ls"],
            marker=style["marker"],
            linewidth=2.0,
            markersize=5,
        )

    for ax in (ax_acc, ax_tok):
        for boundary, text in ((25, "Phase B"), (60, "Phase C")):
            ax.axvline(boundary, color="#868e96", linestyle=":", linewidth=1.2)
            ax.text(boundary + 1, ax.get_ylim()[1] * 0.98, text, fontsize=8, color="#495057", va="top")
        ax.set_xlabel("GRPO Step")
        ax.grid(True, alpha=0.25)

    ax_acc.set_ylabel("Training Accuracy (%)")
    ax_acc.set_title("(a) Accuracy Under Token Squeezing")
    ax_acc.set_ylim(-2, 108)
    ax_tok.set_ylabel("Mean Generated CoT Tokens")
    ax_tok.set_title("(b) CoT Length Compression")
    ax_tok.legend(frameon=True, fontsize=8.5)

    fig.suptitle("GRPO Training Dynamics (Track A: N-Hop Pointer Chasing)", fontsize=12, fontweight="bold")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_depth_vs_accuracy(
    eval_root: str | Path,
    output_path: str | Path,
) -> Path | None:
    """Plot held-out (a) pass@1 accuracy and (b) mean CoT tokens vs. depth."""
    rows = [r for r in _collect_eval_rows(eval_root) if r.get("task", "nhop") == "nhop"]
    if not rows:
        return None

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = str(row.get("run_id", "unknown"))
        if key == "base":
            key = f"base_L{int(row.get('num_loops', 0))}"
        grouped[key].append(row)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), constrained_layout=True)
    ax_acc, ax_tok = axes

    for key in sorted(grouped.keys()):
        pts = sorted(grouped[key], key=lambda r: int(r["depth"]))
        style = _style_for_run(key)
        depths = [int(p["depth"]) for p in pts]
        accs = [100.0 * float(p["pass_at_1"]) for p in pts]
        toks = [float(p["mean_tokens"]) for p in pts]
        ax_acc.plot(
            depths,
            accs,
            label=style["label"],
            color=style["color"],
            linestyle=style["ls"],
            marker=style["marker"],
            linewidth=2.0,
            markersize=6,
        )
        ax_tok.plot(
            depths,
            toks,
            label=style["label"],
            color=style["color"],
            linestyle=style["ls"],
            marker=style["marker"],
            linewidth=2.0,
            markersize=6,
        )

    for ax in (ax_acc, ax_tok):
        ax.axvline(14, color="#868e96", linestyle=":", linewidth=1.2)
        ax.text(14.15, ax.get_ylim()[0] + (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.05, "OOD", fontsize=8, color="#495057")
        ax.set_xlabel("Hop Depth (d)")
        ax.grid(True, alpha=0.25)

    ax_acc.set_ylabel("Held-Out Greedy Accuracy (%)")
    ax_acc.set_title("(a) Depth vs. Accuracy (d=16 Unseen)")
    ax_acc.set_ylim(-2, 108)
    ax_tok.set_ylabel("Mean CoT Tokens")
    ax_tok.set_title("(b) Depth vs. Generated CoT Tokens")
    ax_tok.legend(frameon=True, fontsize=8.5)

    fig.suptitle("Held-Out Evaluation Across Hop Depths", fontsize=12, fontweight="bold")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_systems_pareto(
    eval_root: str | Path,
    output_path: str | Path,
) -> Path | None:
    """Plot (a) Depth vs. A100 Wall-Clock Latency and (b) Hard-Depth Accuracy vs. Latency."""
    rows = [r for r in _collect_eval_rows(eval_root) if r.get("task", "nhop") == "nhop"]
    if not rows:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5), constrained_layout=True)
    ax_curve, ax_pareto = axes

    by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        key = str(r.get("run_id", "unknown"))
        if key == "base":
            key = f"base_L{int(r.get('num_loops', 0))}"
        by_run[key].append(r)

    all_depths = sorted({int(r["depth"]) for r in rows})
    hard_depths = [d for d in all_depths if d >= 12] or all_depths[-2:]

    for key in sorted(by_run.keys()):
        pts = sorted(by_run[key], key=lambda r: int(r["depth"]))
        style = _style_for_run(key)
        depths = [int(p["depth"]) for p in pts]
        lats_sec = [float(p["latency_ms_per_problem"]) / 1000.0 for p in pts]
        ax_curve.plot(
            depths,
            lats_sec,
            label=style["label"],
            color=style["color"],
            linestyle=style["ls"],
            marker=style["marker"],
            linewidth=2.0,
            markersize=6,
        )

    ax_curve.axvline(14, color="#868e96", linestyle=":", linewidth=1.2)
    y_lo, y_hi = ax_curve.get_ylim()
    ax_curve.text(14.2, y_lo + (y_hi - y_lo) * 0.05, "OOD", fontsize=8, color="#495057")
    ax_curve.set_xlabel("Hop Depth (d)")
    ax_curve.set_ylabel("A100 Wall-Clock Latency (s / problem)")
    ax_curve.set_title("(a) Depth vs. Wall-Clock Latency")
    ax_curve.grid(True, alpha=0.25)
    ax_curve.legend(frameon=True, fontsize=8.3, loc="upper left")

    # Panel (b): Hard-depth (d >= 12) Pareto frontier with clean non-overlapping labels.
    label_offsets: dict[tuple[str, int], tuple[float, float]] = {
        ("R1_nhop_L1_squeezed", 12): (-10, -14),
        ("R1_nhop_L1_squeezed", 16): (-10, 8),
        ("R2_nhop_L3_squeezed", 12): (6, -12),
        ("R2_nhop_L3_squeezed", 16): (6, -12),
        ("base_L1", 12): (6, 4),
        ("base_L1", 16): (6, 4),
        ("base_L3", 12): (-30, 5),
        ("base_L3", 16): (-30, 5),
        ("R0_nhop_L3_unconstrained", 12): (-30, 5),
        ("R0_nhop_L3_unconstrained", 16): (-30, 10),
    }

    for key in sorted(by_run.keys()):
        pts = [p for p in by_run[key] if int(p["depth"]) in hard_depths]
        if not pts:
            continue
        style = _style_for_run(key)
        lats_sec = [float(p["latency_ms_per_problem"]) / 1000.0 for p in pts]
        accs = [100.0 * float(p["pass_at_1"]) for p in pts]
        depths = [int(p["depth"]) for p in pts]
        ax_pareto.scatter(
            lats_sec,
            accs,
            label=style["label"],
            color=style["color"],
            marker=style["marker"],
            s=75,
            alpha=0.92,
            zorder=4,
        )
        for lat, acc, d in zip(lats_sec, accs, depths):
            dx, dy = label_offsets.get((key, d), (5, 4))
            ax_pareto.annotate(
                f"d={d}",
                (lat, acc),
                textcoords="offset points",
                xytext=(dx, dy),
                fontsize=7.5,
                color="#343a40",
            )

    ax_pareto.set_xlabel("A100 Wall-Clock Latency (s / problem)")
    ax_pareto.set_ylabel("Held-Out Greedy Accuracy (%)")
    ax_pareto.set_title(f"(b) Hard-Depth Pareto ({', '.join(f'd={d}' for d in hard_depths)})")
    ax_pareto.set_ylim(-6, 110)
    ax_pareto.grid(True, alpha=0.25)
    ax_pareto.legend(frameon=True, fontsize=8.0, loc="center left")

    fig.suptitle("Systems Latency Paradox: Token Compression vs. Per-Pass Decode Cost", fontsize=12, fontweight="bold")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_loop_extrapolation(
    eval_root: str | Path,
    output_path: str | Path,
    source_run_id: str = "R2_nhop_L3_squeezed",
) -> Path | None:
    """Plot R2 (trained at L=3) evaluated untouched at L={1,3,5,7} on d=12, 16."""
    m_path = Path(eval_root) / f"extrapolation_{source_run_id}" / "metrics.jsonl"
    if not m_path.exists():
        return None
    rows = JsonlLogger(m_path).read_all()
    if not rows:
        return None

    by_depth: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_depth[int(r["depth"])].append(r)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3), constrained_layout=True)
    ax_acc, ax_tok = axes
    depth_colors = {12: "#1971c2", 16: "#e03131"}

    for depth in sorted(by_depth.keys()):
        pts = sorted(by_depth[depth], key=lambda r: int(r["num_loops"]))
        loops = [int(p["num_loops"]) for p in pts]
        accs = [100.0 * float(p["pass_at_1"]) for p in pts]
        toks = [float(p["mean_tokens"]) for p in pts]
        color = depth_colors.get(depth)
        ax_acc.plot(loops, accs, label=f"Depth d={depth}", color=color, marker="o", linewidth=2.2, markersize=7)
        ax_tok.plot(loops, toks, label=f"Depth d={depth}", color=color, marker="o", linewidth=2.2, markersize=7)

    for ax in (ax_acc, ax_tok):
        ax.axvline(3, color="#2b8a3e", linestyle="--", linewidth=1.5, label="Train L=3")
        ax.set_xlabel("Test-Time Loop Count (L)")
        ax.set_xticks(sorted({int(r["num_loops"]) for r in rows}))
        ax.grid(True, alpha=0.25)

    ax_acc.set_ylabel("Greedy Accuracy (%)")
    ax_acc.set_title("(a) Accuracy Extrapolation")
    ax_acc.set_ylim(-2, 108)
    ax_tok.set_ylabel("Mean Generated CoT Tokens")
    ax_tok.set_title("(b) CoT Length vs. Loop Count")
    ax_tok.legend(frameon=True, fontsize=8.5)

    fig.suptitle(f"Zero-Shot Test-Time Loop Extrapolation ({source_run_id})", fontsize=12, fontweight="bold")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_probe_heatmaps(
    probe_root: str | Path,
    output_path: str | Path,
) -> Path | None:
    """Plot Loop x Hop factored Digit & Letter probe heatmaps for R0 vs R2 (+ delta)."""
    root = Path(probe_root)
    summary = _load_json_if_exists(root / "probe_summary.json")
    results: dict[str, dict[str, Any]] = {}
    if summary and isinstance(summary.get("results"), dict):
        results = dict(summary["results"])
    elif root.exists():
        for path in sorted(root.glob("*_probe_results.json")):
            data = _load_json_if_exists(path)
            if data and "tag" in data:
                results[str(data["tag"])] = data

    if not results:
        return None

    base_key = next((k for k in results if k.startswith("base")), None)
    r0_key = next((k for k in results if "R0" in k), None)
    r2_key = next((k for k in results if "R2" in k), None)
    if r0_key and r2_key:
        r0_res, r2_res = results[r0_key], results[r2_key]
        include_base = False
        if base_key:
            # Guard against stale base_L3 captures where an adapter remained active.
            b_dig = np.asarray(results[base_key]["digit_acc"], dtype=np.float64)
            r2_dig = np.asarray(r2_res["digit_acc"], dtype=np.float64)
            b_let = np.asarray(results[base_key]["letter_acc"], dtype=np.float64)
            r2_let = np.asarray(r2_res["letter_acc"], dtype=np.float64)
            if not (
                b_dig.shape == r2_dig.shape
                and np.allclose(b_dig, r2_dig)
                and b_let.shape == r2_let.shape
                and np.allclose(b_let, r2_let)
            ):
                include_base = True
        row_specs = [
            ("digit_acc", f"Digit Probe (chance={100.0 * float(r2_res['chance_digit']):.1f}%)"),
            ("letter_acc", f"Letter Probe (chance={100.0 * float(r2_res['chance_letter']):.1f}%)"),
        ]
        r0_title = _style_for_run(r0_key)["label"]
        r2_title = _style_for_run(r2_key)["label"]
        col_titles = (
            [_style_for_run(base_key)["label"], r0_title, r2_title, "Delta (R2 - R0) pp"]
            if include_base and base_key is not None
            else [r0_title, r2_title, "Delta (R2 - R0) pp"]
        )
        hop_labels = list(r2_res["hop_labels"])
        loop_labels = list(r2_res["loop_labels"])
        ncols = len(col_titles)
        fig, axes = plt.subplots(2, ncols, figsize=(4.3 * ncols, 6.8), constrained_layout=True)

        for r_idx, (metric_key, metric_label) in enumerate(row_specs):
            m0 = np.asarray(r0_res[metric_key], dtype=np.float64) * 100.0
            m2 = np.asarray(r2_res[metric_key], dtype=np.float64) * 100.0
            matrices: list[tuple[np.ndarray, str, float, float, bool]] = []
            if include_base and base_key is not None:
                mb = np.asarray(results[base_key][metric_key], dtype=np.float64) * 100.0
                matrices.append((mb, "viridis", 0.0, 100.0, False))
            matrices.extend(
                [
                    (m0, "viridis", 0.0, 100.0, False),
                    (m2, "viridis", 0.0, 100.0, False),
                    (m2 - m0, "RdBu_r", -40.0, 40.0, True),
                ]
            )
            for c_idx, (mat, cmap, vmin, vmax, is_delta) in enumerate(matrices):
                ax = axes[r_idx, c_idx]
                im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
                ax.set_xticks(range(len(hop_labels)))
                ax.set_xticklabels(hop_labels, fontsize=8)
                ax.set_yticks(range(len(loop_labels)))
                ax.set_yticklabels(loop_labels, fontsize=8)
                ax.set_xlabel("Intermediate Hop State")
                ax.set_ylabel(f"Loop Pass\n{metric_label}" if c_idx == 0 else "Loop Pass")
                ax.set_title(col_titles[c_idx], fontsize=9.5)
                for i in range(mat.shape[0]):
                    for j in range(mat.shape[1]):
                        val = mat[i, j]
                        txt = f"{val:+.0f}" if is_delta else f"{val:.0f}"
                        txt_color = "white" if (not is_delta and val < 45) or (is_delta and abs(val) > 22) else "black"
                        ax.text(j, i, txt, ha="center", va="center", fontsize=7.5, color=txt_color)
                fig.colorbar(im, ax=ax, shrink=0.85)
    else:
        ordered = sorted(results.keys())
        sample = results[ordered[0]]
        hop_labels = list(sample["hop_labels"])
        loop_labels = list(sample["loop_labels"])
        row_specs = [
            ("digit_acc", f"Digit (chance={100.0 * float(sample['chance_digit']):.1f}%)"),
            ("letter_acc", f"Letter (chance={100.0 * float(sample['chance_letter']):.1f}%)"),
        ]
        fig, axes = plt.subplots(2, len(ordered), figsize=(4.5 * len(ordered), 6.8), squeeze=False, constrained_layout=True)
        for r_idx, (metric_key, metric_label) in enumerate(row_specs):
            for c_idx, key in enumerate(ordered):
                ax = axes[r_idx, c_idx]
                mat = np.asarray(results[key][metric_key], dtype=np.float64) * 100.0
                im = ax.imshow(mat, aspect="auto", cmap="viridis", vmin=0.0, vmax=100.0)
                ax.set_xticks(range(len(hop_labels)))
                ax.set_xticklabels(hop_labels, fontsize=8)
                ax.set_yticks(range(len(loop_labels)))
                ax.set_yticklabels(loop_labels, fontsize=8)
                ax.set_xlabel("Intermediate Hop State")
                ax.set_ylabel(f"Loop Pass\n{metric_label}" if c_idx == 0 else "Loop Pass")
                ax.set_title(key, fontsize=9.5)
                for i in range(mat.shape[0]):
                    for j in range(mat.shape[1]):
                        val = mat[i, j]
                        ax.text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=7.5, color="white" if val < 45 else "black")
                fig.colorbar(im, ax=ax, shrink=0.85)

    fig.suptitle(
        "Factored Linear Probe Accuracy by Loop Pass & Intermediate Hop",
        fontsize=11.5,
        fontweight="bold",
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_decode_probes(
    decode_probe_root: str | Path,
    output_path: str | Path,
) -> Path | None:
    """Plot Loop 1..L decode-position probe accuracy for Curr, +1 Hop, +2 Lookahead, Final."""
    root = Path(decode_probe_root)
    summary = _load_json_if_exists(root / "decode_probe_summary.json")
    results: dict[str, dict[str, Any]] = {}
    if summary and isinstance(summary.get("results"), dict):
        results = dict(summary["results"])
    elif root.exists():
        for path in sorted(root.glob("*_decode_probe_results.json")):
            data = _load_json_if_exists(path)
            if data and "tag" in data:
                results[str(data["tag"])] = data

    if not results:
        return None

    ordered = [
        k
        for k in ("base_L3", "R0_nhop_L3_unconstrained", "R2_nhop_L3_squeezed")
        if k in results
    ] + [
        k
        for k in sorted(results.keys())
        if k not in ("base_L3", "R0_nhop_L3_unconstrained", "R2_nhop_L3_squeezed")
    ]

    target_specs = [
        ("current_s_k", "Current ($s_k$)", "#495057", "--", "s"),
        ("next_1hop", "Next +1 Hop ($s_{k+1}$)", "#1971c2", "-", "o"),
        ("lookahead_2hop", "Lookahead +2 ($s_{k+2}$)", "#e03131", "-", "^"),
        ("final_s_d", "Final Target ($s_6$)", "#f08c00", ":", "D"),
    ]

    ncols = len(ordered)
    fig, axes = plt.subplots(2, ncols, figsize=(4.2 * ncols, 6.2), squeeze=False, constrained_layout=True)

    for r_idx, (metric_key, ylabel, chance_key) in enumerate(
        (
            ("pooled_digit", "Digit Probe Accuracy (%)", "chance_digit"),
            ("pooled_letter", "Letter Probe Accuracy (%)", "chance_letter"),
        )
    ):
        for c_idx, tag in enumerate(ordered):
            ax = axes[r_idx, c_idx]
            res = results[tag]
            loops = list(range(1, int(res["num_loops"]) + 1))
            chance_pct = 100.0 * float(res[chance_key])
            ax.axhline(
                chance_pct,
                color="#adb5bd",
                linestyle=":",
                linewidth=1.2,
                label=f"Chance ({chance_pct:.1f}%)",
            )
            for key, label, color, ls, marker in target_specs:
                vals = [100.0 * float(v) for v in res[metric_key][key]]
                ax.plot(
                    loops,
                    vals,
                    label=label,
                    color=color,
                    linestyle=ls,
                    marker=marker,
                    linewidth=2.0,
                    markersize=6,
                )
            ax.set_xticks(loops)
            ax.set_xticklabels([f"Loop {l}" for l in loops], fontsize=8.5)
            ax.set_ylim(-2, 106)
            ax.grid(True, alpha=0.25)
            if r_idx == 0:
                ax.set_title(_style_for_run(tag)["label"], fontsize=10, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(ylabel, fontsize=9)
            if r_idx == 1:
                ax.set_xlabel("Recurrent Loop Pass (Layer 17 Core Exit)", fontsize=8.5)
            if r_idx == 0 and c_idx == ncols - 1:
                ax.legend(frameon=True, fontsize=7.5, loc="best")

    fig.suptitle(
        "Decode-Position Linear Probes: 1-Hop Lookup vs. 2-Hop Latent Lookahead",
        fontsize=11.5,
        fontweight="bold",
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def export_compression_transcripts(
    runs_root: str | Path,
    output_md_path: str | Path,
    run_ids: Sequence[str] = (
        "R2_nhop_L3_squeezed",
        "R1_nhop_L1_squeezed",
        "R0_nhop_L3_unconstrained",
        "R0_nhop_L1_unconstrained",
    ),
) -> Path | None:
    """Export qualitative CoT compression transcripts across saved checkpoints."""
    root = Path(runs_root)
    lines: list[str] = ["# Qualitative CoT Compression Transcripts", ""]
    found_any = False

    for rid in run_ids:
        run_dir = root / rid
        samples_path = run_dir / "samples.jsonl"
        audit_path = run_dir / "step1_audit.json"
        if not samples_path.exists() and not audit_path.exists():
            continue
        found_any = True
        lines.append(f"## `{rid}`")
        lines.append("")

        audit = _load_json_if_exists(audit_path)
        if audit and isinstance(audit.get("records"), list):
            lines.append("### Step 1 Eyeball Sample (first 2)")
            lines.append("")
            for rec in audit["records"][:2]:
                snippet = str(rec.get("raw_text", "")).replace("\n", " ").strip()[:240]
                lines.append(
                    f"- `{rec.get('prompt_id')}` | gt=`{rec.get('ground_truth')}` | "
                    f"pred=`{rec.get('extracted_pred')}` | toks={rec.get('token_count')} | "
                    f"rwd={float(rec.get('reward', 0.0)):.3f}: `{snippet}`"
                )
            lines.append("")

        if samples_path.exists():
            rows = JsonlLogger(samples_path).read_all()
            by_step: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for row in rows:
                by_step[int(row.get("step", 0))].append(row)
            if by_step:
                lines.append("| Step | Prompt ID | Depth | GT | Pred | Correct | Tokens | Output Snippet |")
                lines.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |")
                for step in sorted(by_step.keys()):
                    for row in by_step[step]:
                        snippet = str(row.get("raw_text", "")).replace("\n", " ").replace("|", "\\|").strip()
                        if len(snippet) > 140:
                            snippet = snippet[:137] + "..."
                        lines.append(
                            f"| {step} | `{row.get('id')}` | {row.get('depth')} | "
                            f"`{row.get('ground_truth')}` | `{row.get('extracted_pred')}` | "
                            f"{'✓' if row.get('correct') else '✗'} | {row.get('token_count')} | {snippet} |"
                        )
                lines.append("")

    if not found_any:
        return None

    out = Path(output_md_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return out


def generate_all_figures(
    runs_root: str | Path = "runs",
    figures_dir: str | Path | None = None,
) -> dict[str, Path | None]:
    """Generate all available 300-DPI paper figures and CoT compression markdown."""
    root = Path(runs_root)
    eval_root = root / "final_eval"
    probe_root = eval_root / "probes"
    decode_probe_root = eval_root / "decode_probes"
    out_dir = Path(figures_dir) if figures_dir is not None else root / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    artifacts: dict[str, Path | None] = {
        "training_curves": plot_training_curves(root, out_dir / "fig1_training_curves.png"),
        "depth_vs_accuracy": plot_depth_vs_accuracy(eval_root, out_dir / "fig2_depth_vs_accuracy.png"),
        "systems_pareto": plot_systems_pareto(eval_root, out_dir / "fig3_systems_pareto.png"),
        "loop_extrapolation": plot_loop_extrapolation(eval_root, out_dir / "fig4_loop_extrapolation.png"),
        "probe_heatmaps": plot_probe_heatmaps(probe_root, out_dir / "fig5_probe_heatmaps.png"),
        "compression_transcripts": export_compression_transcripts(
            root, out_dir / "compression_transcripts.md"
        ),
    }
    decode_fig = plot_decode_probes(decode_probe_root, out_dir / "fig6_decode_probes.png")
    if decode_fig is not None:
        artifacts["decode_probes"] = decode_fig
    return artifacts
