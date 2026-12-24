"""CPU-only unit tests for src/eval_runner.py and notebooks/02_baseline_eval.ipynb."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.config import EvalConfig
from src.eval_runner import (
    compute_pass_at_k,
    evaluate_sft_gate,
    format_kv_latency_check,
    format_summary_table,
    run_baseline_eval,
)
from src.model_loader import get_num_loops

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_tml_mock_config(num_passes: int = 3) -> SimpleNamespace:
    text_cfg = SimpleNamespace(
        model_type="inkling2_loop_text",
        hidden_size=2304,
        num_hidden_layers=24,
        loop_config={
            "core_start": 6,
            "core_end": 18,
            "num_passes": num_passes,
            "gate_rank": 64,
            "is_varloop": True,
        },
    )
    return SimpleNamespace(
        architectures=["Inkling2LoopForConditionalGeneration"],
        model_type="inkling2_loop",
        eos_token_id=2,
        text_config=text_cfg,
    )


class _SubtokenMockTokenizer:
    """Deterministic tokenizer whose exact token counts differ from word/char counts."""

    def __init__(self, *, pad_token_id: int | None = None, padding_side: str = "right") -> None:
        self.eos_token_id = 2
        self.eos_token = "<eos>"
        self.pad_token_id = pad_token_id
        self.pad_token = None if pad_token_id is None else "<pad>"
        self.padding_side = padding_side
        self._id_to_text: dict[int, str] = {0: "<pad>", 2: "<eos>"}
        self._text_to_id: dict[str, int] = {"<pad>": 0, "<eos>": 2}
        self._next_id = 10

    def _register(self, text: str) -> int:
        if text not in self._text_to_id:
            tok_id = self._next_id
            self._next_id += 1
            self._text_to_id[text] = tok_id
            self._id_to_text[tok_id] = text
        return self._text_to_id[text]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        # Produce exactly 2 tokens per word so token count != word count != char count.
        words = text.split()
        if not words:
            return []
        ids: list[int] = []
        for word in words:
            ids.append(self._register(word))
            ids.append(self._register(f"##sub:{word}"))
        return ids

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        special_ids: set[int] = {0, 2}
        if isinstance(self.pad_token_id, int):
            special_ids.add(self.pad_token_id)
        if isinstance(self.eos_token_id, int):
            special_ids.add(self.eos_token_id)
        elif isinstance(self.eos_token_id, (list, tuple)):
            special_ids.update(int(x) for x in self.eos_token_id if isinstance(x, int))
        pieces: list[str] = []
        for tok_id in token_ids:
            if skip_special_tokens and tok_id in special_ids:
                continue
            token = self._id_to_text.get(tok_id, "")
            if token.startswith("##sub:"):
                continue
            if token:
                pieces.append(token)
        return " ".join(pieces)

    def __call__(self, texts: list[str], padding: bool = True, **kwargs: Any) -> dict[str, Any]:
        del padding, kwargs
        encoded = [self.encode(t, add_special_tokens=False) for t in texts]
        max_len = max(len(seq) for seq in encoded)
        pad_id = self.pad_token_id if self.pad_token_id is not None else self.eos_token_id
        input_ids: list[list[int]] = []
        attention_mask: list[list[int]] = []
        for seq in encoded:
            pad_len = max_len - len(seq)
            if self.padding_side == "left":
                input_ids.append([pad_id] * pad_len + seq)
                attention_mask.append([0] * pad_len + [1] * len(seq))
            else:
                input_ids.append(seq + [pad_id] * pad_len)
                attention_mask.append([1] * len(seq) + [0] * pad_len)
        return {"input_ids": input_ids, "attention_mask": attention_mask}


class _ScriptedLoopedMockModel:
    """Mock looped model that records generate kwargs and returns scripted completions."""

    def __init__(
        self,
        tokenizer: _SubtokenMockTokenizer,
        greedy_map: dict[tuple[int, str], str],
        sample_map: dict[tuple[int, str], list[str]],
        *,
        initial_loops: int = 3,
    ) -> None:
        self.config = _make_tml_mock_config(num_passes=initial_loops)
        self.tokenizer = tokenizer
        self.greedy_map = greedy_map
        self.sample_map = sample_map
        self.eval_called = False
        self.generate_calls: list[dict[str, Any]] = []
        self.observed_padding_sides: list[str] = []

    def eval(self) -> None:
        self.eval_called = True

    def generate(
        self,
        input_ids: list[list[int]],
        max_new_tokens: int,
        num_return_sequences: int = 1,
        do_sample: bool = False,
        **kwargs: Any,
    ) -> list[list[int]]:
        self.observed_padding_sides.append(self.tokenizer.padding_side)
        self.generate_calls.append(
            {
                "num_loops": get_num_loops(self),
                "batch_prompts": len(input_ids),
                "num_return_sequences": num_return_sequences,
                "do_sample": do_sample,
                "max_new_tokens": max_new_tokens,
                "kwargs": dict(kwargs),
            }
        )
        loops = get_num_loops(self)
        eos_id = self.tokenizer.eos_token_id
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else eos_id

        outputs: list[list[int]] = []
        for prompt_ids in input_ids:
            prompt_text = self.tokenizer.decode(prompt_ids, skip_special_tokens=True)
            key = (loops, prompt_text)
            if not do_sample:
                replies = [self.greedy_map[key]]
            else:
                replies = self.sample_map[key][:num_return_sequences]
            for reply in replies:
                gen_ids = self.tokenizer.encode(reply, add_special_tokens=False)
                # Append EOS and trailing PAD to verify trimming logic.
                outputs.append(list(prompt_ids) + gen_ids + [eos_id, pad_id])
        return outputs


def _build_synthetic_dataset() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for depth in (2, 4, 6, 8):
        for idx in range(2):
            gt = f"{chr(65 + depth)}{idx + 1}"
            rows.append(
                {
                    "id": f"nhop_d{depth:02d}_{idx:05d}",
                    "task": "nhop",
                    "depth": depth,
                    "prompt": f"PROMPT_D{depth}_{idx}",
                    "ground_truth": gt,
                    "intermediate_states": ["S0", gt],
                    "rg_entry": None,
                }
            )
    return rows


def test_eval_runner_zero_gpu_imports() -> None:
    code = (
        "import sys\n"
        "import src.eval_runner\n"
        "for mod in ('torch', 'unsloth', 'trl', 'transformers'):\n"
        "    assert mod not in sys.modules, f'Unexpected GPU import: {mod}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"


def test_compute_pass_at_k() -> None:
    assert compute_pass_at_k(4, 0, 1) == pytest.approx(0.0)
    assert compute_pass_at_k(4, 2, 1) == pytest.approx(0.5)
    assert compute_pass_at_k(4, 4, 1) == pytest.approx(1.0)

    assert compute_pass_at_k(4, 0, 4) == pytest.approx(0.0)
    assert compute_pass_at_k(4, 1, 4) == pytest.approx(1.0)
    assert compute_pass_at_k(4, 3, 4) == pytest.approx(1.0)
    assert compute_pass_at_k(4, 4, 4) == pytest.approx(1.0)

    # Unbiased estimator for n=6, c=2, k=3: 1 - C(4,3)/C(6,3) = 1 - 4/20 = 0.8
    assert compute_pass_at_k(6, 2, 3) == pytest.approx(1.0 - math.comb(4, 3) / math.comb(6, 3))

    with pytest.raises(ValueError):
        compute_pass_at_k(4, 0, 0)
    with pytest.raises(ValueError):
        compute_pass_at_k(2, 1, 4)
    with pytest.raises(ValueError):
        compute_pass_at_k(4, -1, 2)
    with pytest.raises(ValueError):
        compute_pass_at_k(4, 5, 2)


def test_exact_tokenizer_counting_and_padding_restore(tmp_path: Path) -> None:
    raw_tok = _SubtokenMockTokenizer(pad_token_id=None, padding_side="right")
    processor = SimpleNamespace(tokenizer=raw_tok)

    row = {
        "id": "nhop_d04_00000",
        "task": "nhop",
        "depth": 4,
        "prompt": "PROMPT_SINGLE",
        "ground_truth": "A1",
        "intermediate_states": ["S0", "A1"],
        "rg_entry": None,
    }
    # 3 whitespace words -> exact tokenizer returns 6 tokens (2 per word)
    reply_3_words = "Step one \\boxed{A1}"
    assert len(reply_3_words.split()) == 3
    assert len(raw_tok.encode(reply_3_words, add_special_tokens=False)) == 6

    greedy_map = {(3, "PROMPT_SINGLE"): reply_3_words}
    sample_map = {(3, "PROMPT_SINGLE"): [reply_3_words] * 4}
    model = _ScriptedLoopedMockModel(raw_tok, greedy_map, sample_map, initial_loops=3)

    cfg = EvalConfig(
        run_id="tok_check",
        eval_loops=[3],
        pass_k=4,
        batch_size=4,
        runs_root=str(tmp_path),
    )
    result = run_baseline_eval(model, processor, cfg, rows=[row], print_summary=False)

    assert raw_tok.pad_token_id == raw_tok.eos_token_id
    assert all(side == "left" for side in model.observed_padding_sides)
    assert raw_tok.padding_side == "right"  # restored

    metric = result["metrics"][0]
    assert metric["mean_tokens"] == pytest.approx(6.0)
    assert metric["p90_tokens"] == pytest.approx(6.0)
    assert metric["sample_mean_tokens"] == pytest.approx(6.0)
    assert metric["pass_at_1"] == pytest.approx(1.0)
    assert metric["pass_at_4"] == pytest.approx(1.0)
    assert metric["format_rate"] == pytest.approx(1.0)


def test_run_baseline_eval_pass1_pass4_and_jsonl_logging(tmp_path: Path) -> None:
    rows = _build_synthetic_dataset()
    tok = _SubtokenMockTokenizer(pad_token_id=0, padding_side="right")

    greedy_map: dict[tuple[int, str], str] = {}
    sample_map: dict[tuple[int, str], list[str]] = {}
    for L in (1, 3, 5):
        for row in rows:
            p = row["prompt"]
            gt = row["ground_truth"]
            idx = int(row["id"].split("_")[-1])
            if idx == 0:
                # Greedy correct (2 words = 4 tokens); samples: 1 correct, 1 wrong boxed, 2 unboxed
                greedy_map[(L, p)] = f"Ans \\boxed{{{gt}}}"
                sample_map[(L, p)] = [
                    f"Ans \\boxed{{{gt}}}",
                    "Ans \\boxed{ZZ}",
                    "No box here",
                    "Still no box",
                ]
            else:
                # Greedy unboxed (6 words = 12 tokens); samples: all wrong boxed (2) + unboxed (2)
                greedy_map[(L, p)] = "I could not finish the trace"
                sample_map[(L, p)] = [
                    "Bad \\boxed{XX}",
                    "Bad \\boxed{YY}",
                    "Oops",
                    "Nope",
                ]

    model = _ScriptedLoopedMockModel(tok, greedy_map, sample_map, initial_loops=3)
    cfg = EvalConfig(
        run_id="baseline_eval",
        eval_loops=[1, 3, 5],
        pass_k=4,
        batch_size=4,
        runs_root=str(tmp_path),
    )

    result = run_baseline_eval(
        model,
        tok,
        cfg,
        rows=rows,
        samples_per_depth=2,
        print_summary=False,
    )

    assert model.eval_called is True
    assert get_num_loops(model) == 3  # restored

    # Verify batching & transformers 5.x temperature rule
    for call in model.generate_calls:
        if not call["do_sample"]:
            assert "temperature" not in call["kwargs"]
            assert call["num_return_sequences"] == 1
        else:
            assert call["kwargs"]["temperature"] == pytest.approx(cfg.sample_temperature)
            assert call["num_return_sequences"] == 4
            assert call["batch_prompts"] * call["num_return_sequences"] <= 8

    metrics_rows = result["metrics"]
    assert len(metrics_rows) == 3 * 4  # 3 loop counts x 4 depths

    expected_std_p0 = float(np.std([1.0, 0.1, 0.0, 0.0]))
    expected_std_p1 = float(np.std([0.1, 0.1, 0.0, 0.0]))
    expected_mean_std = 0.5 * (expected_std_p0 + expected_std_p1)
    expected_p90_tok = float(np.percentile([4.0, 12.0], 90))

    for m in metrics_rows:
        assert m["pass_at_1"] == pytest.approx(0.5)
        assert m["pass_at_k"] == pytest.approx(0.5)
        assert m["pass_at_4"] == pytest.approx(0.5)
        assert m["format_rate"] == pytest.approx(0.5)
        assert m["sample_accuracy"] == pytest.approx(1.0 / 8.0)
        assert m["sample_format_rate"] == pytest.approx(4.0 / 8.0)
        assert m["mean_tokens"] == pytest.approx(8.0)
        assert m["p90_tokens"] == pytest.approx(expected_p90_tok)
        assert m["mean_group_reward_std"] == pytest.approx(expected_mean_std)
        assert m["nonzero_variance_rate"] == pytest.approx(1.0)
        assert m["latency_ms_per_problem"] >= 0.0
        assert m["peak_vram_gb"] == pytest.approx(0.0)

    # Verify Drive-first files on disk
    run_dir = tmp_path / "baseline_eval"
    assert (run_dir / "config.json").exists()
    assert (run_dir / "metrics.jsonl").exists()
    assert (run_dir / "samples.jsonl").exists()
    assert (run_dir / "summary.json").exists()

    disk_metrics = [
        json.loads(line)
        for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    disk_samples = [
        json.loads(line)
        for line in (run_dir / "samples.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(disk_metrics) == 12
    assert all(m["reasoning_effort"] == "low" for m in disk_metrics)
    assert len(disk_samples) == 24  # 3 loops x 4 depths x 2 samples/depth
    assert all(len(s["samples"]) == 4 for s in disk_samples)

    # Format rate is 0.5 < 0.80 -> RUN_SFT
    assert result["sft_gate"]["decision"] == "RUN_SFT"
    assert result["sft_gate"]["needs_sft"] is True
    assert "SFT Decision Gate" in result["summary_table"]

    # Resume must skip all already-completed (L, depth) pairs without duplicating rows
    calls_before = len(model.generate_calls)
    resumed = run_baseline_eval(
        model,
        tok,
        cfg,
        rows=rows,
        samples_per_depth=2,
        resume=True,
        print_summary=False,
    )
    assert len(model.generate_calls) == calls_before
    assert len(resumed["metrics"]) == 12

    # Smoke-test max_per_depth=1
    smoke_cfg = EvalConfig(
        run_id="baseline_eval_smoke",
        eval_loops=[3],
        pass_k=4,
        batch_size=4,
        runs_root=str(tmp_path),
    )
    smoke_res = run_baseline_eval(
        model,
        tok,
        smoke_cfg,
        rows=rows,
        max_per_depth=1,
        samples_per_depth=1,
        print_summary=False,
    )
    assert all(m["num_problems"] == 1 for m in smoke_res["metrics"])
    assert len(smoke_res["metrics"]) == 4


def test_cuda_empty_cache_called_between_loop_sweeps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty_cache_calls = 0
    reset_calls = 0

    def _empty_cache() -> None:
        nonlocal empty_cache_calls
        empty_cache_calls += 1

    def _reset_stats() -> None:
        nonlocal reset_calls
        reset_calls += 1

    class _NullCtx:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: Any) -> None:
            return None

    fake_cuda = SimpleNamespace(
        is_available=lambda: True,
        manual_seed_all=lambda _seed: None,
        synchronize=lambda: None,
        empty_cache=_empty_cache,
        reset_peak_memory_stats=_reset_stats,
        max_memory_allocated=lambda: int(18.5 * (1024 ** 3)),
    )
    fake_torch = SimpleNamespace(
        cuda=fake_cuda,
        manual_seed=lambda _seed: None,
        inference_mode=lambda: _NullCtx(),
        nn=SimpleNamespace(Module=type("_DummyModule", (), {})),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    rows = [
        {
            "id": "nhop_d04_00000",
            "task": "nhop",
            "depth": 4,
            "prompt": "P4",
            "ground_truth": "A1",
            "intermediate_states": ["S0", "A1"],
            "rg_entry": None,
        },
        {
            "id": "nhop_d08_00000",
            "task": "nhop",
            "depth": 8,
            "prompt": "P8",
            "ground_truth": "B2",
            "intermediate_states": ["S0", "B2"],
            "rg_entry": None,
        },
    ]
    tok = _SubtokenMockTokenizer(pad_token_id=0)
    greedy_map = {
        **{(L, "P4"): "\\boxed{A1}" for L in (1, 3, 5)},
        **{(L, "P8"): "\\boxed{B2}" for L in (1, 3, 5)},
    }
    sample_map = {
        **{(L, "P4"): ["\\boxed{A1}"] * 4 for L in (1, 3, 5)},
        **{(L, "P8"): ["\\boxed{B2}"] * 4 for L in (1, 3, 5)},
    }
    model = _ScriptedLoopedMockModel(tok, greedy_map, sample_map, initial_loops=3)

    cfg = EvalConfig(
        run_id="cuda_cache_test",
        eval_loops=[1, 3, 5],
        pass_k=4,
        batch_size=4,
        runs_root=str(tmp_path),
    )
    res = run_baseline_eval(model, tok, cfg, rows=rows, print_summary=False)

    assert empty_cache_calls == 6  # once after each (L, depth) group (3 loops x 2 depths)
    assert reset_calls == 6
    assert all(m["peak_vram_gb"] == pytest.approx(18.5) for m in res["metrics"])


def test_sft_gate_trigger_logic() -> None:
    def _row(loops: int, depth: int, pass4: float, fmt: float, n: int = 50) -> dict[str, Any]:
        return {
            "num_loops": loops,
            "depth": depth,
            "num_problems": n,
            "pass_k": 4,
            "pass_at_1": pass4 * 0.5,
            "pass_at_k": pass4,
            "format_rate": fmt,
            "mean_group_reward_std": 0.35,
            "mean_tokens": 40.0,
            "p90_tokens": 60.0,
            "latency_ms_per_problem": 120.0,
            "peak_vram_gb": 22.0,
        }

    # Exact threshold boundary (0.20, 0.80) -> SKIP_SFT; non-medium depths ignored.
    boundary_rows = [
        _row(3, 2, 0.0, 0.0),   # ignored (d=2)
        _row(3, 4, 0.20, 0.80),
        _row(3, 6, 0.20, 0.80),
        _row(3, 8, 0.20, 0.80),
        _row(3, 12, 0.0, 0.0),  # ignored (d=12)
    ]
    g_skip = evaluate_sft_gate(boundary_rows)
    assert g_skip["needs_sft"] is False
    assert g_skip["decision"] == "SKIP_SFT"
    assert g_skip["reference_loop"] == 3
    assert g_skip["medium_pass_at_k"] == pytest.approx(0.20)
    assert g_skip["medium_format_rate"] == pytest.approx(0.80)

    # Low pass@4 with high format rate -> RUN_SFT
    low_pak_rows = [_row(3, d, 0.15, 0.95) for d in (4, 6, 8)]
    g_low_pak = evaluate_sft_gate(low_pak_rows)
    assert g_low_pak["needs_sft"] is True
    assert g_low_pak["decision"] == "RUN_SFT"
    assert g_low_pak["passes_pass_at_k"] is False
    assert g_low_pak["passes_format_rate"] is True

    # High pass@4 with low format rate -> RUN_SFT
    low_fmt_rows = [_row(3, d, 0.60, 0.70) for d in (4, 6, 8)]
    g_low_fmt = evaluate_sft_gate(low_fmt_rows)
    assert g_low_fmt["needs_sft"] is True
    assert g_low_fmt["decision"] == "RUN_SFT"
    assert g_low_fmt["passes_pass_at_k"] is True
    assert g_low_fmt["passes_format_rate"] is False

    # Table formatter includes key headers & decision
    table = format_summary_table(low_fmt_rows, g_low_fmt)
    assert "Pass@4" in table
    assert "RUN_SFT" in table

    # Error handling
    with pytest.raises(ValueError, match="non-empty"):
        evaluate_sft_gate([])
    with pytest.raises(ValueError, match="medium_depths"):
        evaluate_sft_gate([_row(3, 2, 0.5, 1.0), _row(3, 12, 0.1, 0.9)])
    with pytest.raises(ValueError, match="reference_loops"):
        evaluate_sft_gate(low_pak_rows, reference_loops=5)


def test_baseline_eval_notebook_contract() -> None:
    nb_path = REPO_ROOT / "notebooks" / "02_baseline_eval.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) == 3

    cell1 = "".join(code_cells[0].get("source", []))
    cell2 = "".join(code_cells[1].get("source", []))
    cell3 = "".join(code_cells[2].get("source", []))
    full_source = "\n".join([cell1, cell2, cell3])

    # Cell 1: Drive mount, repo sync, data regen fallback, runs symlink, GPU stack
    assert "drive.mount" in cell1
    assert "git" in cell1 and "clone" in cell1 and "pull" in cell1
    assert "src.tasks" in cell1
    assert "symlink_to" in cell1 or "os.symlink" in cell1
    assert "unsloth" in cell1 and "transformers==5.24.0" in cell1

    # Cell 2: Fast 5-min calibration preset + baseline sweep across L=[1, 3, 5]
    assert "FAST_CALIBRATION = True" in cell2
    assert "SMOKE_TEST = False" in cell2
    assert "REASONING_EFFORT = \"low\"" in cell2
    assert "LOOP_COUNTS = [1, 3, 5]" in cell2
    assert "DEPTHS = [8, 12]" in cell2
    assert "EVAL_BATCH_SIZE = 4" in cell2
    assert "MAX_PROMPTS_PER_DEPTH = 4" in cell2
    assert "load_model_and_tokenizer" in cell2
    assert "run_baseline_eval" in cell2
    assert "format_kv_latency_check" in cell2
    assert "AUTO_SHUTDOWN = True" in cell2

    # Cell 3: Guarded auto-shutdown
    assert "if AUTO_SHUTDOWN:" in cell3
    assert "runtime.unassign()" in cell3

    for forbidden in ("FastLanguageModel", "dtype=", "fp16=", "bf16="):
        assert forbidden not in full_source, f"Forbidden token in notebook: {forbidden}"


def test_live_progress_logging(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    row = {
        "id": "nhop_d04_00000",
        "task": "nhop",
        "depth": 4,
        "prompt": "P_LIVE",
        "ground_truth": "A1",
        "intermediate_states": ["S0", "A1"],
        "rg_entry": None,
    }
    tok = _SubtokenMockTokenizer(pad_token_id=0)
    greedy_map = {(L, "P_LIVE"): "\\boxed{A1}" for L in (1, 3)}
    sample_map = {(L, "P_LIVE"): ["\\boxed{A1}"] * 4 for L in (1, 3)}
    model = _ScriptedLoopedMockModel(tok, greedy_map, sample_map, initial_loops=3)

    cfg = EvalConfig(
        run_id="live_log_test",
        eval_loops=[1, 3],
        pass_k=4,
        batch_size=4,
        runs_root=str(tmp_path),
    )
    run_baseline_eval(model, tok, cfg, rows=[row], print_summary=False, verbose=True)
    out = capsys.readouterr().out
    assert "[eval_runner] run_id=live_log_test" in out
    assert "has_chat_template=False" in out
    assert "eos_token_id=[2]" in out
    assert "[1/2] L=1 d= 4" in out
    assert "[2/2] L=3 d= 4" in out
    assert "pass@1=" in out
    assert "format_rate=" in out
    assert "mean_tokens=" in out
    assert "ms/tok=" in out


def test_chat_template_and_full_eos_token_id_list(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    tok = _SubtokenMockTokenizer(pad_token_id=0)
    tok.eos_token_id = 200006
    tok.chat_template = "FAKE_JINJA_TEMPLATE"

    def _apply_chat_template(
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        assert tokenize is False
        assert add_generation_prompt is True
        return f"CHAT_WRAPPED {messages[0]['content']}"

    tok.apply_chat_template = _apply_chat_template  # type: ignore[attr-defined]

    row = {
        "id": "nhop_d04_00000",
        "task": "nhop",
        "depth": 4,
        "prompt": "P_CHAT",
        "ground_truth": "A1",
        "intermediate_states": ["S0", "A1"],
        "rg_entry": None,
    }
    greedy_map = {(3, "CHAT_WRAPPED P_CHAT"): "\\boxed{A1}"}
    sample_map = {(3, "CHAT_WRAPPED P_CHAT"): ["\\boxed{A1}"] * 4}
    model = _ScriptedLoopedMockModel(tok, greedy_map, sample_map, initial_loops=3)
    model.generation_config = SimpleNamespace(eos_token_id=[200006, 199999])

    cfg = EvalConfig(
        run_id="chat_eos_test",
        eval_loops=[3],
        pass_k=4,
        batch_size=4,
        runs_root=str(tmp_path),
    )
    res = run_baseline_eval(
        model,
        tok,
        cfg,
        rows=[row],
        print_summary=False,
        verbose=True,
    )
    out = capsys.readouterr().out
    assert "has_chat_template=True" in out
    assert "use_chat_template=True" in out
    assert "reasoning_effort=low" in out
    assert "eos_token_id=[200006, 199999, 2]" in out
    assert res["metrics"][0]["pass_at_1"] == pytest.approx(1.0)
    assert res["metrics"][0]["reasoning_effort"] == "low"
    for call in model.generate_calls:
        assert call["kwargs"]["eos_token_id"] == [200006, 199999, 2]


def test_left_padded_batching_and_unpadded_token_counts(tmp_path: Path) -> None:
    tok = _SubtokenMockTokenizer(pad_token_id=None, padding_side="right")
    tok.vocab_size = 201088  # Inkling 2 vocab -> triggers 199999 pad fallback
    tok.eos_token_id = 200006
    tok._id_to_text[199999] = "<pad>"
    tok._id_to_text[200006] = "<eos>"

    # 5 prompts of deliberately different lengths to exercise left-padding alignment
    prompts = [
        "P0",
        "P1 extra words here",
        "P2 mid",
        "P3 one two three four five",
        "P4 tail prompt",
    ]
    rows = [
        {
            "id": f"nhop_d08_{i:05d}",
            "task": "nhop",
            "depth": 8,
            "prompt": p,
            "ground_truth": f"A{i}",
            "intermediate_states": ["S0", f"A{i}"],
            "rg_entry": None,
        }
        for i, p in enumerate(prompts)
    ]

    # Distinct reply lengths per prompt (2 tokens per whitespace word -> 2, 4, 6, 8, 10 tokens)
    replies = [
        "\\boxed{A0}",
        "go \\boxed{A1}",
        "step one \\boxed{A2}",
        "step one two \\boxed{A3}",
        "step one two three \\boxed{A4}",
    ]
    expected_tok_counts = [2, 4, 6, 8, 10]
    greedy_map = {(3, p): r for p, r in zip(prompts, replies)}
    sample_map = {(3, p): [r] * 4 for p, r in zip(prompts, replies)}

    model = _ScriptedLoopedMockModel(tok, greedy_map, sample_map, initial_loops=3)
    cfg = EvalConfig(
        run_id="left_pad_batch_test",
        eval_loops=[3],
        pass_k=4,
        batch_size=4,
        runs_root=str(tmp_path),
    )

    res = run_baseline_eval(
        model,
        tok,
        cfg,
        rows=rows,
        eval_batch_size=4,
        samples_per_depth=5,
        print_summary=False,
        verbose=False,
    )

    assert tok.pad_token_id == 199999
    assert tok.padding_side == "right"  # restored in finally
    assert all(side == "left" for side in model.observed_padding_sides)

    greedy_batches = [c["batch_prompts"] for c in model.generate_calls if not c["do_sample"]]
    sample_batches = [c["batch_prompts"] for c in model.generate_calls if c["do_sample"]]
    assert greedy_batches == [4, 1]
    assert sample_batches == [2, 2, 1]
    for c in model.generate_calls:
        if c["do_sample"]:
            assert c["batch_prompts"] * c["num_return_sequences"] <= 8

    # Verify exact per-prompt unpadded token counts (no left-pad or prompt-token leakage)
    sample_file = tmp_path / "left_pad_batch_test" / "samples.jsonl"
    saved_samples = [
        json.loads(line)
        for line in sample_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [s["greedy"]["token_count"] for s in saved_samples] == expected_tok_counts
    for s, exp_cnt in zip(saved_samples, expected_tok_counts):
        assert [item["token_count"] for item in s["samples"]] == [exp_cnt] * 4
    assert res["metrics"][0]["mean_tokens"] == pytest.approx(float(np.mean(expected_tok_counts)))


def test_reasoning_effort_forwarding_logging_and_fallback(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen_efforts: list[str | None] = []
    tok = _SubtokenMockTokenizer(pad_token_id=0)
    tok.chat_template = "TEMPLATE_WITH_EFFORT"

    def _apply_with_effort(
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        reasoning_effort: str | None = None,
    ) -> str:
        assert tokenize is False
        assert add_generation_prompt is True
        seen_efforts.append(reasoning_effort)
        return f"EFFORT_{reasoning_effort} {messages[0]['content']}"

    tok.apply_chat_template = _apply_with_effort  # type: ignore[attr-defined]

    row = {
        "id": "nhop_d08_00000",
        "task": "nhop",
        "depth": 8,
        "prompt": "P_EFFORT",
        "ground_truth": "A1",
        "intermediate_states": ["S0", "A1"],
        "rg_entry": None,
    }
    greedy_map = {(3, "EFFORT_low P_EFFORT"): "\\boxed{A1}"}
    sample_map = {(3, "EFFORT_low P_EFFORT"): ["\\boxed{A1}"] * 4}
    model = _ScriptedLoopedMockModel(tok, greedy_map, sample_map, initial_loops=3)

    cfg = EvalConfig(
        run_id="effort_test",
        eval_loops=[3],
        pass_k=4,
        runs_root=str(tmp_path),
    )
    res = run_baseline_eval(
        model,
        tok,
        cfg,
        rows=[row],
        reasoning_effort="low",
        print_summary=False,
        verbose=True,
    )
    out = capsys.readouterr().out
    assert seen_efforts == ["low"]
    assert "reasoning_effort=low" in out
    assert res["metrics"][0]["reasoning_effort"] == "low"

    disk_metrics = [
        json.loads(line)
        for line in (tmp_path / "effort_test" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert disk_metrics[0]["reasoning_effort"] == "low"


def test_eos_200010_explicitly_excluded(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    tok = _SubtokenMockTokenizer(pad_token_id=0)
    tok.eos_token_id = [200006, 200010]  # type: ignore[assignment]
    tok._id_to_text[200006] = "<eos>"
    tok._id_to_text[200010] = "<|end_message|>"

    row = {
        "id": "nhop_d08_00000",
        "task": "nhop",
        "depth": 8,
        "prompt": "P_EOS",
        "ground_truth": "A1",
        "intermediate_states": ["S0", "A1"],
        "rg_entry": None,
    }

    class _EndMessageMockModel(_ScriptedLoopedMockModel):
        def generate(
            self,
            input_ids: list[list[int]],
            max_new_tokens: int,
            num_return_sequences: int = 1,
            do_sample: bool = False,
            **kwargs: Any,
        ) -> list[list[int]]:
            self.observed_padding_sides.append(self.tokenizer.padding_side)
            self.generate_calls.append(
                {
                    "num_loops": get_num_loops(self),
                    "batch_prompts": len(input_ids),
                    "num_return_sequences": num_return_sequences,
                    "do_sample": do_sample,
                    "max_new_tokens": max_new_tokens,
                    "kwargs": dict(kwargs),
                }
            )
            # Emit 200010 (<|end_message|>) BEFORE final \boxed{A1} + 200006 (<|return|>)
            body_ids = self.tokenizer.encode("\\boxed{A1}", add_special_tokens=False)
            outputs: list[list[int]] = []
            for prompt_ids in input_ids:
                for _ in range(num_return_sequences):
                    outputs.append(list(prompt_ids) + [200010] + body_ids + [200006, 0])
            return outputs

    model = _EndMessageMockModel(tok, {}, {}, initial_loops=3)
    model.generation_config = SimpleNamespace(eos_token_id=[200006, 200010, 199999])
    model.config.text_config.eos_token_id = 200010

    cfg = EvalConfig(
        run_id="eos_exclude_test",
        eval_loops=[3],
        pass_k=4,
        runs_root=str(tmp_path),
    )
    res = run_baseline_eval(
        model,
        tok,
        cfg,
        rows=[row],
        print_summary=False,
        verbose=True,
    )
    out = capsys.readouterr().out
    assert "200010" not in out
    for call in model.generate_calls:
        eos_passed = call["kwargs"]["eos_token_id"]
        assert 200010 not in eos_passed
        assert eos_passed == [200006, 199999, 2]
    # Because 200010 was NOT treated as EOS, \boxed{A1} after it is preserved and scored!
    assert res["metrics"][0]["pass_at_1"] == pytest.approx(1.0)
    assert res["metrics"][0]["mean_tokens"] == pytest.approx(3.0)  # [200010] + 2 subtokens


def test_depths_filter_and_kv_latency_check(tmp_path: Path) -> None:
    rows = _build_synthetic_dataset()  # depths 2, 4, 6, 8
    tok = _SubtokenMockTokenizer(pad_token_id=0)
    greedy_map = {(L, r["prompt"]): f"\\boxed{{{r['ground_truth']}}}" for L in (1, 3, 5) for r in rows}
    sample_map = {(L, r["prompt"]): [f"\\boxed{{{r['ground_truth']}}}"] * 4 for L in (1, 3, 5) for r in rows}
    model = _ScriptedLoopedMockModel(tok, greedy_map, sample_map, initial_loops=3)

    cfg = EvalConfig(
        run_id="depth_filter_test",
        eval_loops=[1, 3, 5],
        pass_k=4,
        runs_root=str(tmp_path),
    )
    res = run_baseline_eval(
        model,
        tok,
        cfg,
        rows=rows,
        depths=[4, 8],
        print_summary=False,
        verbose=False,
    )
    assert sorted({m["depth"] for m in res["metrics"]}) == [4, 8]
    assert len(res["metrics"]) == 3 * 2

    pass_line = format_kv_latency_check(
        [
            {"num_loops": 1, "ms_per_token": 80.0},
            {"num_loops": 3, "ms_per_token": 140.0},
            {"num_loops": 5, "ms_per_token": 210.0},
        ],
        [1, 3, 5],
    )
    assert "PASS" in pass_line
    assert "L=1 80.0 ms/tok" in pass_line
    assert "L=3 140.0 ms/tok" in pass_line
    assert "L=5 210.0 ms/tok" in pass_line

    fail_line = format_kv_latency_check(
        [
            {"num_loops": 1, "ms_per_token": 150.0},
            {"num_loops": 3, "ms_per_token": 140.0},
            {"num_loops": 5, "ms_per_token": 210.0},
        ],
        [1, 3, 5],
    )
    assert "FAIL" in fail_line


def test_greedy_only_skips_sampled_generation(tmp_path: Path) -> None:
    rows = _build_synthetic_dataset()
    tok = _SubtokenMockTokenizer(pad_token_id=0)
    greedy_map = {(3, r["prompt"]): f"\\boxed{{{r['ground_truth']}}}" for r in rows}
    model = _ScriptedLoopedMockModel(tok, greedy_map, {}, initial_loops=3)

    cfg = EvalConfig(run_id="greedy_only_test", eval_loops=[3], pass_k=4, runs_root=str(tmp_path))
    res = run_baseline_eval(
        model,
        tok,
        cfg,
        rows=rows,
        depths=[4],
        greedy_only=True,
        print_summary=False,
        verbose=False,
    )
    assert len(model.generate_calls) == 1
    assert model.generate_calls[0]["do_sample"] is False
    row = res["metrics"][0]
    assert row["greedy_only"] is True
    assert row["pass_at_1"] == pytest.approx(1.0)
    assert row["pass_at_k"] == pytest.approx(1.0)
    assert row["sample_accuracy"] is None
    assert row["sample_format_rate"] is None
    assert row["sample_mean_tokens"] is None
    assert row["sample_p90_tokens"] is None
    assert row["sample_latency_ms_per_problem"] == 0.0
    assert row["mean_group_reward_std"] == 0.0
    assert row["nonzero_variance_rate"] == 0.0

    logged_samples = [
        json.loads(line)
        for line in res["paths"]["samples_path"].read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert logged_samples and all(s["samples"] == [] for s in logged_samples)


def test_discover_swap_heldout_suite_and_extrapolation(tmp_path: Path) -> None:
    from src.eval_runner import (
        discover_trained_adapters,
        load_or_swap_lora_adapter,
        run_heldout_eval_suite,
        run_loop_extrapolation_sweep,
    )

    runs_root = tmp_path / "runs"
    for rid, L in (("R0_nhop_L3_unconstrained", 3), ("R2_nhop_L3_squeezed", 3)):
        final_dir = runs_root / rid / "adapters" / "final"
        final_dir.mkdir(parents=True)
        (final_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
        (runs_root / rid / "config.json").write_text(
            json.dumps({"num_loops": L, "task": "nhop"}), encoding="utf-8"
        )
    # Fallback to step_0060 when adapters/final is missing
    step_dir = runs_root / "R1_nhop_L1_squeezed" / "adapters" / "step_0060"
    step_dir.mkdir(parents=True)
    (step_dir / "adapter_config.json").write_text("{}", encoding="utf-8")

    discovered = discover_trained_adapters(runs_root)
    assert [d["run_id"] for d in discovered] == [
        "R0_nhop_L3_unconstrained",
        "R1_nhop_L1_squeezed",
        "R2_nhop_L3_squeezed",
    ]
    r1_entry = next(d for d in discovered if d["run_id"] == "R1_nhop_L1_squeezed")
    assert r1_entry["num_loops"] == 1
    assert r1_entry["is_final"] is False

    # Build a PEFT-like mock model tracking adapter swap calls
    rows = [
        {"id": "d12_0", "task": "nhop", "depth": 12, "prompt": "P12", "ground_truth": "B8"},
        {"id": "d16_0", "task": "nhop", "depth": 16, "prompt": "P16", "ground_truth": "C4"},
    ]
    tok = _SubtokenMockTokenizer(pad_token_id=0)
    greedy_map = {
        (L, r["prompt"]): f"\\boxed{{{r['ground_truth']}}}"
        for L in (1, 3, 5, 7)
        for r in rows
    }
    model = _ScriptedLoopedMockModel(tok, greedy_map, {}, initial_loops=3)
    model.peft_config = {}
    model.active_adapter = None
    model.adapter_events = []

    def _load_adapter(path: str, adapter_name: str = "default", is_trainable: bool = False) -> None:
        model.peft_config[adapter_name] = path
        model.adapter_events.append(("load", adapter_name, path, is_trainable))

    def _set_adapter(adapter_name: str) -> None:
        model.active_adapter = adapter_name
        model.adapter_events.append(("set", adapter_name))

    def _delete_adapter(adapter_name: str) -> None:
        model.peft_config.pop(adapter_name, None)
        model.adapter_events.append(("delete", adapter_name))

    def _disable_layers() -> None:
        model.adapter_events.append(("disable",))

    def _enable_layers() -> None:
        model.adapter_events.append(("enable",))

    model.load_adapter = _load_adapter
    model.set_adapter = _set_adapter
    model.delete_adapter = _delete_adapter
    model.disable_adapter_layers = _disable_layers
    model.enable_adapter_layers = _enable_layers

    # Disabling adapter for base eval works cleanly
    load_or_swap_lora_adapter(model, None)
    assert ("disable",) in model.adapter_events

    specs = [
        {
            "eval_id": "base",
            "adapter_path": None,
            "eval_loops": [1, 3],
            "depths": [12],
            "task": "nhop",
            "rows": rows,
        },
        {
            "eval_id": "R2_nhop_L3_squeezed",
            "adapter_path": str(runs_root / "R2_nhop_L3_squeezed" / "adapters" / "final"),
            "eval_loops": [3],
            "depths": [12, 16],
            "task": "nhop",
            "rows": rows,
        },
    ]
    suite = run_heldout_eval_suite(
        model,
        tok,
        specs,
        runs_root=runs_root,
        eval_subdir="final_eval",
        greedy_only=True,
        eval_batch_size=2,
        max_per_depth=2,
        resume=False,
        verbose=False,
    )
    assert suite["summary_path"].exists()
    assert set(suite["runs"].keys()) == {"base", "R2_nhop_L3_squeezed"}
    assert len(suite["all_metrics"]) == 4  # base(L1,L3 x d12) + R2(L3 x d12,d16)

    extrap = run_loop_extrapolation_sweep(
        model,
        tok,
        runs_root / "R2_nhop_L3_squeezed" / "adapters" / "final",
        source_run_id="R2_nhop_L3_squeezed",
        eval_loops=(1, 3, 5, 7),
        depths=(12, 16),
        rows=rows,
        runs_root=runs_root,
        eval_subdir="final_eval",
        greedy_only=True,
        eval_batch_size=2,
        max_per_depth=2,
        resume=False,
        verbose=False,
    )
    assert len(extrap["metrics"]) == 8  # 4 loops x 2 depths
    assert sorted({m["num_loops"] for m in extrap["metrics"]}) == [1, 3, 5, 7]
    assert extrap["paths"]["metrics_path"].exists()


def test_load_or_swap_lora_adapter_supports_transformers_peft_mixin() -> None:
    from src.eval_runner import load_or_swap_lora_adapter

    class _MixinModel:
        def __init__(self) -> None:
            self.events: list[str] = []
            self.peft_config: dict[str, Any] = {}
            self.active_adapter: str | None = None

        def load_adapter(self, path: str, adapter_name: str, is_trainable: bool = False) -> None:
            self.peft_config[adapter_name] = path
            self.events.append(f"load:{adapter_name}")

        def set_adapter(self, adapter_name: str) -> None:
            self.active_adapter = adapter_name
            self.events.append(f"set:{adapter_name}")

        def disable_adapters(self) -> None:
            self.events.append("disable_adapters")

        def enable_adapters(self) -> None:
            self.events.append("enable_adapters")

    m = _MixinModel()
    load_or_swap_lora_adapter(m, "/tmp/fake_adapter", adapter_name="r2")
    load_or_swap_lora_adapter(m, None)
    load_or_swap_lora_adapter(m, "/tmp/fake_adapter2", adapter_name="r0")
    assert m.events == [
        "load:r2",
        "set:r2",
        "enable_adapters",
        "disable_adapters",
        "load:r0",
        "set:r0",
        "enable_adapters",
    ]

