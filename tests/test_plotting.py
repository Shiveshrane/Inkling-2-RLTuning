"""CPU-only unit tests for src/plotting.py and Phase 6 notebooks (04 & 05)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from src.logging_utils import JsonlLogger, atomic_write_json
from src.plotting import generate_all_figures

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_plotting_zero_top_level_gpu_imports() -> None:
    code = (
        "import sys\n"
        "import src.plotting\n"
        "for mod in ('torch', 'unsloth', 'trl', 'transformers', 'peft'):\n"
        "    assert mod not in sys.modules, f'Unexpected top-level import: {mod}'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr: {proc.stderr}"


def test_generate_all_figures_full_and_partial(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"

    # 1. Training curves & fixed val transcripts for R0, R1, R2 (R3/R4/R5 intentionally absent)
    for rid, acc_vals, tok_vals in (
        ("R0_nhop_L3_unconstrained", [0.8, 0.9, 1.0], [270, 260, 255]),
        ("R1_nhop_L1_squeezed", [0.5, 0.9, 0.95], [290, 160, 125]),
        ("R2_nhop_L3_squeezed", [0.6, 1.0, 1.0], [280, 128, 98]),
    ):
        rdir = runs_root / rid
        m_logger = JsonlLogger(rdir / "metrics.jsonl")
        s_logger = JsonlLogger(rdir / "samples.jsonl")
        for step, acc, tok in zip((10, 45, 90), acc_vals, tok_vals):
            m_logger.append({"step": step, "accuracy": acc, "mean_tokens": tok})
            s_logger.append(
                {
                    "step": step,
                    "id": "nhop_d06_00000",
                    "depth": 6,
                    "ground_truth": "C2",
                    "extracted_pred": "C2",
                    "correct": True,
                    "token_count": tok,
                    "raw_text": f"Step {step} reasoning -> \\boxed{{C2}}",
                }
            )
        atomic_write_json(
            rdir / "step1_audit.json",
            {
                "step": 1,
                "records": [
                    {
                        "prompt_id": "nhop_d06_00000",
                        "ground_truth": "C2",
                        "extracted_pred": "C2",
                        "token_count": 265,
                        "reward": 0.7,
                        "raw_text": "Initial verbose CoT \\boxed{C2}",
                    }
                ],
            },
        )

    # 2. Held-out eval suite summary
    eval_root = runs_root / "final_eval"
    all_metrics = []
    for rid, L, accs, toks, lats in (
        ("base", 1, [0.9, 0.5], [220, 310], [8000, 12000]),
        ("base", 3, [1.0, 0.7], [210, 290], [11000, 15000]),
        ("R1_nhop_L1_squeezed", 1, [0.95, 0.65], [115, 190], [4500, 7500]),
        ("R2_nhop_L3_squeezed", 3, [1.0, 0.9], [75, 120], [5000, 8200]),
    ):
        for depth, acc, tok, lat in zip((6, 16), accs, toks, lats):
            all_metrics.append(
                {
                    "run_id": rid,
                    "task": "nhop",
                    "num_loops": L,
                    "depth": depth,
                    "pass_at_1": acc,
                    "mean_tokens": tok,
                    "latency_ms_per_problem": lat,
                }
            )
    atomic_write_json(eval_root / "suite_summary.json", {"all_metrics": all_metrics})

    # 3. Extrapolation metrics
    extrap_logger = JsonlLogger(eval_root / "extrapolation_R2_nhop_L3_squeezed" / "metrics.jsonl")
    for L in (1, 3, 5, 7):
        for depth, acc, tok in ((12, min(1.0, 0.7 + 0.05 * L), 110 - 5 * L), (16, min(1.0, 0.5 + 0.07 * L), 150 - 6 * L)):
            extrap_logger.append({"num_loops": L, "depth": depth, "pass_at_1": acc, "mean_tokens": tok})

    # 4. Probe summary (base_L3, R0 & R2 -> 4-column heatmap)
    probe_root = eval_root / "probes"
    atomic_write_json(
        probe_root / "probe_summary.json",
        {
            "results": {
                "base_L3": {
                    "hop_labels": ["s_0", "s_1", "s_2"],
                    "loop_labels": ["Loop 1", "Loop 2", "Loop 3"],
                    "digit_acc": [[0.78, 0.11, 0.10], [0.82, 0.22, 0.11], [0.88, 0.28, 0.14]],
                    "letter_acc": [[0.68, 0.04, 0.04], [0.72, 0.12, 0.05], [0.78, 0.18, 0.05]],
                    "chance_digit": 1.0 / 9.0,
                    "chance_letter": 1.0 / 26.0,
                },
                "R0_nhop_L3_unconstrained": {
                    "hop_labels": ["s_0", "s_1", "s_2"],
                    "loop_labels": ["Loop 1", "Loop 2", "Loop 3"],
                    "digit_acc": [[0.8, 0.12, 0.11], [0.85, 0.25, 0.12], [0.9, 0.3, 0.15]],
                    "letter_acc": [[0.7, 0.05, 0.04], [0.75, 0.15, 0.05], [0.8, 0.2, 0.06]],
                    "chance_digit": 1.0 / 9.0,
                    "chance_letter": 1.0 / 26.0,
                },
                "R2_nhop_L3_squeezed": {
                    "hop_labels": ["s_0", "s_1", "s_2"],
                    "loop_labels": ["Loop 1", "Loop 2", "Loop 3"],
                    "digit_acc": [[0.82, 0.2, 0.12], [0.88, 0.55, 0.3], [0.95, 0.78, 0.62]],
                    "letter_acc": [[0.72, 0.1, 0.05], [0.78, 0.4, 0.2], [0.85, 0.65, 0.48]],
                    "chance_digit": 1.0 / 9.0,
                    "chance_letter": 1.0 / 26.0,
                },
            }
        },
    )

    # 5. Decode-position probe summary (R0 & R2)
    decode_root = eval_root / "decode_probes"
    atomic_write_json(
        decode_root / "decode_probe_summary.json",
        {
            "results": {
                "R0_nhop_L3_unconstrained": {
                    "num_loops": 3,
                    "depth": 6,
                    "pooled_digit": {
                        "current_s_k": [0.9, 0.9, 0.9],
                        "next_1hop": [0.2, 0.5, 0.7],
                        "lookahead_2hop": [0.12, 0.11, 0.13],
                        "final_s_d": [0.10, 0.11, 0.12],
                    },
                    "pooled_letter": {
                        "current_s_k": [0.85, 0.85, 0.85],
                        "next_1hop": [0.15, 0.45, 0.65],
                        "lookahead_2hop": [0.04, 0.05, 0.04],
                        "final_s_d": [0.04, 0.03, 0.04],
                    },
                    "chance_digit": 1.0 / 9.0,
                    "chance_letter": 1.0 / 26.0,
                },
                "R2_nhop_L3_squeezed": {
                    "num_loops": 3,
                    "depth": 6,
                    "pooled_digit": {
                        "current_s_k": [0.92, 0.92, 0.92],
                        "next_1hop": [0.25, 0.65, 0.90],
                        "lookahead_2hop": [0.11, 0.13, 0.12],
                        "final_s_d": [0.11, 0.10, 0.11],
                    },
                    "pooled_letter": {
                        "current_s_k": [0.88, 0.88, 0.88],
                        "next_1hop": [0.20, 0.60, 0.88],
                        "lookahead_2hop": [0.04, 0.04, 0.05],
                        "final_s_d": [0.03, 0.04, 0.04],
                    },
                    "chance_digit": 1.0 / 9.0,
                    "chance_letter": 1.0 / 26.0,
                },
            }
        },
    )

    artifacts = generate_all_figures(runs_root=runs_root)
    assert "decode_probes" in artifacts
    for key, path in artifacts.items():
        assert path is not None, f"Expected artifact {key} to be generated"
        assert path.exists() and path.stat().st_size > 100, f"Artifact {key} missing or empty"

    md_text = artifacts["compression_transcripts"].read_text(encoding="utf-8")
    assert "R2_nhop_L3_squeezed" in md_text
    assert "nhop_d06_00000" in md_text

    # Empty runs dir gracefully skips everything without raising
    empty_artifacts = generate_all_figures(runs_root=tmp_path / "empty_runs")
    assert all(p is None for p in empty_artifacts.values())


def test_phase6_notebooks_structure() -> None:
    nb04 = json.loads((REPO_ROOT / "notebooks" / "04_eval_and_probes.ipynb").read_text(encoding="utf-8"))
    code04 = "\n".join("".join(c["source"]) for c in nb04["cells"] if c["cell_type"] == "code")
    for token in (
        "HF_HUB_ENABLE_HF_TRANSFER",
        "--no-build-isolation",
        "discover_trained_adapters",
        "run_heldout_eval_suite",
        "run_loop_extrapolation_sweep",
        "run_probe_suite",
        "extract_only=True",
        "GREEDY_ONLY = True",
        "RESUME = True",
        "AUTO_SHUTDOWN = True",
        "runtime.unassign()",
        "crash.log",
    ):
        assert token in code04, f"Missing {token!r} in notebooks/04_eval_and_probes.ipynb"

    nb05 = json.loads((REPO_ROOT / "notebooks" / "05_plots_and_analysis.ipynb").read_text(encoding="utf-8"))
    code05 = "\n".join("".join(c["source"]) for c in nb05["cells"] if c["cell_type"] == "code")
    for token in ("fit_saved_probe_activations", "fit_saved_decode_probes", "generate_all_figures", "resolve_runs_root", "Image("):
        assert token in code05, f"Missing {token!r} in notebooks/05_plots_and_analysis.ipynb"
    assert "pip install" not in code05
    assert "unsloth" not in code05.lower()

    nb06 = json.loads((REPO_ROOT / "notebooks" / "06_decode_probes.ipynb").read_text(encoding="utf-8"))
    code06 = "\n".join("".join(c["source"]) for c in nb06["cells"] if c["cell_type"] == "code")
    for token in (
        "run_decode_probe_suite",
        "extract_only=True",
        "DECODE_SEED = 6000",
        "AUTO_SHUTDOWN = True",
        "runtime.unassign()",
        "crash.log",
    ):
        assert token in code06, f"Missing {token!r} in notebooks/06_decode_probes.ipynb"
