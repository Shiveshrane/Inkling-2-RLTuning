"""Tests for RunConfig/EvalConfig, budget curriculum callbacks, and logging_utils."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from src.config import EvalConfig, RunConfig
from src.logging_utils import (
    REQUIRED_METRIC_KEYS,
    FixedPromptTracker,
    JsonlLogger,
    atomic_write_json,
    find_latest_adapter_checkpoint,
    log_metrics_step,
    prepare_run_dir,
    seed_everything,
)
from src.rewards import BudgetCurriculumCallback, BudgetScheduleReward


class _MockTokenizer:
    """Counts tokens by whitespace splitting."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(range(len(text.split())))


def test_run_config_zero_gpu_imports() -> None:
    code = (
        "import sys\n"
        "from src.config import RunConfig\n"
        "cfg = RunConfig()\n"
        "out = cfg.to_json()\n"
        "assert len(out) > 10\n"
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


def test_run_config_serialization_roundtrip(tmp_path: Path) -> None:
    cfg = RunConfig.from_preset("R2_nhop_L3_squeezed", seed=99)
    cfg_path = tmp_path / "config.json"
    cfg.save(cfg_path)
    loaded = RunConfig.load(cfg_path)
    assert loaded.to_dict() == cfg.to_dict()
    assert loaded.from_json(cfg.to_json()).to_dict() == cfg.to_dict()


def test_eval_config_serialization_roundtrip(tmp_path: Path) -> None:
    ecfg = EvalConfig(run_id="eval_r2", adapter_path="runs/R2/adapters/final", eval_loops=[1, 3, 5, 7])
    path = tmp_path / "eval_config.json"
    ecfg.save(path)
    assert EvalConfig.load(path).to_dict() == ecfg.to_dict()


def test_all_six_presets_valid() -> None:
    presets = RunConfig.preset_ids()
    assert presets == [
        "R0_nhop_L3_unconstrained",
        "R1_nhop_L1_squeezed",
        "R2_nhop_L3_squeezed",
        "R3_nhop_L5_squeezed",
        "R4_trackB_L1_squeezed",
        "R5_trackB_L3_squeezed",
    ]
    r0 = RunConfig.from_preset("R0_nhop_L3_unconstrained")
    assert r0.unconstrained is True
    assert r0.stage_for_step(0).lam == 0.0
    assert r0.stage_for_step(239).lam == 0.0

    r4 = RunConfig.from_preset("R4_trackB_L1_squeezed")
    assert r4.task == "countdown"
    assert r4.num_loops == 1

    with pytest.raises(ValueError):
        RunConfig.from_preset("R99_invalid")


def test_curriculum_stage_transitions() -> None:
    cfg = RunConfig.from_preset("R2_nhop_L3_squeezed")

    s0 = cfg.stage_for_step(0)
    s79 = cfg.stage_for_step(79)
    assert (s0.name, s0.budget_tokens, s0.lam, s0.max_completion_length) == ("Phase A", 180, 0.002, 384)
    assert s79 == s0

    s80 = cfg.stage_for_step(80)
    s159 = cfg.stage_for_step(159)
    assert (s80.name, s80.budget_tokens, s80.lam, s80.max_completion_length) == ("Phase B", 80, 0.005, 256)
    assert s159 == s80

    s160 = cfg.stage_for_step(160)
    s239 = cfg.stage_for_step(239)
    s500 = cfg.stage_for_step(500)
    assert (s160.name, s160.budget_tokens, s160.lam, s160.max_completion_length) == ("Phase C", 25, 0.010, 256)
    assert s239 == s160
    assert s500 == s160  # clamps to final stage

    with pytest.raises(ValueError):
        cfg.stage_for_step(-1)


def test_budget_callback_updates_reward_dynamically() -> None:
    cfg = RunConfig.from_preset("R3_nhop_L5_squeezed")
    reward_fn = BudgetScheduleReward(stages=cfg.budget_stages, tokenizer=_MockTokenizer())
    callback = BudgetCurriculumCallback(reward_fn)
    args = SimpleNamespace(max_completion_length=384)

    # 100-token correct completion:
    #   Phase A (budget=180, lam=0.002) => 1.0
    #   Phase B (budget=80,  lam=0.005) => 1.0 - 0.005 * 20 = 0.90
    #   Phase C (budget=25,  lam=0.010) => 1.0 - min(0.5, 0.010 * 75) = 0.50
    completion = " ".join(["tok"] * 99) + " \\boxed{B8}"

    callback.on_step_begin(args, SimpleNamespace(global_step=0), None)
    assert args.max_completion_length == 384
    r_a = reward_fn(completions=[completion], ground_truth=["B8"], task="nhop")[0]
    assert r_a == pytest.approx(1.0)

    callback.on_step_begin(args, SimpleNamespace(global_step=80), None)
    assert args.max_completion_length == 256
    r_b = reward_fn(completions=[completion], ground_truth=["B8"], task="nhop")[0]
    assert r_b == pytest.approx(0.90)

    callback.on_step_begin(args, SimpleNamespace(global_step=160), None)
    assert args.max_completion_length == 256
    r_c = reward_fn(completions=[completion], ground_truth=["B8"], task="nhop")[0]
    assert r_c == pytest.approx(0.50)

    # Chat-message completion format + completion_ids override
    chat_completion = [{"role": "assistant", "content": "Short \\boxed{B8}"}]
    r_ids = reward_fn(
        completions=[chat_completion],
        ground_truth=["B8"],
        task="nhop",
        completion_ids=[[1] * 45],  # excess=20 at lam=0.010 => 0.80
    )[0]
    assert r_ids == pytest.approx(0.80)


def test_logging_utils_helpers(tmp_path: Path) -> None:
    paths = prepare_run_dir("test_run", runs_root=tmp_path)
    assert paths["run_dir"].exists()
    assert paths["adapters_dir"].exists()

    # atomic_write_json
    atomic_write_json(paths["config_path"], {"run_id": "test_run", "seed": 42})
    assert paths["config_path"].exists()

    # JsonlLogger + log_metrics_step validation
    logger = JsonlLogger(paths["metrics_path"])
    bad_record = {"step": 20}
    with pytest.raises(ValueError):
        log_metrics_step(logger, bad_record)

    good_record = {k: 0 for k in REQUIRED_METRIC_KEYS}
    good_record.update({"step": 20, "phase": "Phase A", "mean_reward": 0.75})
    log_metrics_step(logger, good_record)
    rows = logger.read_all()
    assert len(rows) == 1
    assert rows[0]["phase"] == "Phase A"

    # find_latest_adapter_checkpoint
    assert find_latest_adapter_checkpoint(paths["adapters_dir"]) is None
    (paths["adapters_dir"] / "step_0040").mkdir()
    (paths["adapters_dir"] / "step_0120").mkdir()
    (paths["adapters_dir"] / "step_0080").mkdir()
    (paths["adapters_dir"] / "final").mkdir()
    latest = find_latest_adapter_checkpoint(paths["adapters_dir"])
    assert latest == (120, paths["adapters_dir"] / "step_0120")

    # FixedPromptTracker
    sample_logger = JsonlLogger(paths["samples_path"])
    tracker = FixedPromptTracker([{"id": "p0", "depth": 4, "ground_truth": "R4"}])
    tracker.log_traces(40, [{"raw_text": "\\boxed{R4}", "reward": 1.0}], sample_logger)
    logged_samples = sample_logger.read_all()
    assert len(logged_samples) == 1
    assert logged_samples[0]["step"] == 40
    assert logged_samples[0]["id"] == "p0"

    seed_everything(42)
