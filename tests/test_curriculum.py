"""Tests for RunConfig/EvalConfig, budget curriculum callbacks, and logging_utils."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from src.config import EvalConfig, RunConfig, compute_ramp_lam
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
        "R0_nhop_L1_unconstrained",
        "R0_nhop_L3_unconstrained",
        "R1_nhop_L1_squeezed",
        "R2_nhop_L3_squeezed",
        "R3_nhop_L5_squeezed",
        "R4_trackB_L1_squeezed",
        "R5_trackB_L3_squeezed",
    ]
    r0_l1 = RunConfig.from_preset("R0_nhop_L1_unconstrained")
    assert r0_l1.unconstrained is True
    assert r0_l1.num_loops == 1
    assert r0_l1.max_steps == 30
    assert r0_l1.save_steps == 15
    assert r0_l1.stage_for_step(0).lam == 0.0
    r0 = RunConfig.from_preset("R0_nhop_L3_unconstrained")
    assert r0.unconstrained is True
    assert r0.stage_for_step(0).lam == 0.0
    assert r0.stage_for_step(29).lam == 0.0
    assert r0.train_depths == [6, 8, 10, 12]
    assert r0.per_device_train_batch_size == 2
    assert r0.gradient_accumulation_steps == 2
    assert r0.lora_target_modules == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert r0.num_generations == 4
    assert r0.max_completion_length == 320
    assert r0.learning_rate == pytest.approx(4e-5)
    assert r0.beta == pytest.approx(0.01)
    assert r0.max_steps == 30
    assert r0.save_steps == 15
    assert r0.log_steps == 10
    assert r0.sample_log_steps == 30
    assert r0.eos_token_ids == [200006]

    r2 = RunConfig.from_preset("R2_nhop_L3_squeezed")
    assert r2.max_steps == 90
    assert r2.max_completion_length == 320

    r4 = RunConfig.from_preset("R4_trackB_L1_squeezed")
    assert r4.task == "countdown"
    assert r4.num_loops == 1
    assert r4.max_steps == 90
    assert r4.train_depths is None

    with pytest.raises(ValueError):
        RunConfig(eos_token_ids=[200006, 200010])

    with pytest.raises(ValueError):
        RunConfig.from_preset("R99_invalid")


def test_curriculum_stage_transitions() -> None:
    cfg = RunConfig.from_preset("R2_nhop_L3_squeezed")

    s0 = cfg.stage_for_step(0)
    s24 = cfg.stage_for_step(24)
    assert (s0.name, s0.budget_tokens, s0.max_completion_length) == ("Phase A", 160, 320)
    assert s0.lam == pytest.approx(compute_ramp_lam(160, 320))
    assert s24 == s0

    s25 = cfg.stage_for_step(25)
    s59 = cfg.stage_for_step(59)
    assert (s25.name, s25.budget_tokens, s25.max_completion_length) == ("Phase B", 80, 288)
    assert s25.lam == pytest.approx(compute_ramp_lam(80, 288))
    assert s59 == s25

    s60 = cfg.stage_for_step(60)
    s89 = cfg.stage_for_step(89)
    s500 = cfg.stage_for_step(500)
    assert (s60.name, s60.budget_tokens, s60.max_completion_length) == ("Phase C", 25, 224)
    assert s60.lam == pytest.approx(compute_ramp_lam(25, 224))
    assert s89 == s60
    assert s500 == s60  # clamps to final stage

    with pytest.raises(ValueError):
        cfg.stage_for_step(-1)


def test_budget_callback_updates_reward_dynamically() -> None:
    import numpy as np

    cfg = RunConfig.from_preset("R3_nhop_L5_squeezed")
    reward_fn = BudgetScheduleReward(stages=cfg.budget_stages, tokenizer=_MockTokenizer())
    mock_trainer = SimpleNamespace(
        max_completion_length=320,
        generation_config=SimpleNamespace(max_new_tokens=320),
    )
    callback = BudgetCurriculumCallback(reward_fn)
    callback.bind_trainer(mock_trainer)
    args = SimpleNamespace(max_completion_length=320)

    # 100-token correct completion across 25/35/30 schedule (160->80->25, cap 320->288->224):
    #   Phase A (budget=160, max_len=320) => 1.0
    #   Phase B (budget=80,  max_len=288) => 1.0 - (0.5 / 208) * 20
    #   Phase C (budget=25,  max_len=224) => 1.0 - (0.5 / 199) * 75
    completion = " ".join(["tok"] * 99) + " \\boxed{B8}"

    callback.on_step_begin(args, SimpleNamespace(global_step=0), None)
    assert args.max_completion_length == 320
    assert mock_trainer.max_completion_length == 320
    assert mock_trainer.generation_config.max_new_tokens == 320
    assert reward_fn.current_budget == 160
    r_a = reward_fn(completions=[completion], ground_truth=["B8"], task="nhop")[0]
    assert r_a == pytest.approx(1.0)

    callback.on_step_begin(args, SimpleNamespace(global_step=25), None)
    assert args.max_completion_length == 288
    assert mock_trainer.max_completion_length == 288
    assert mock_trainer.generation_config.max_new_tokens == 288
    assert reward_fn.current_budget == 80
    r_b = reward_fn(completions=[completion], ground_truth=["B8"], task="nhop")[0]
    assert r_b == pytest.approx(1.0 - compute_ramp_lam(80, 288) * 20)

    callback.on_step_begin(args, SimpleNamespace(global_step=60), None)
    assert args.max_completion_length == 224
    assert mock_trainer.max_completion_length == 224
    assert mock_trainer.generation_config.max_new_tokens == 224
    assert reward_fn.current_budget == 25
    r_c = reward_fn(completions=[completion], ground_truth=["B8"], task="nhop")[0]
    assert r_c == pytest.approx(1.0 - compute_ramp_lam(25, 224) * 75)

    # Regression: [180, 210, 250, 290]-token correct rollouts produce rwd_std > 0 in Phase A
    callback.on_step_begin(args, SimpleNamespace(global_step=10), None)
    rollout_rewards = reward_fn(
        completions=["\\boxed{B8}"] * 4,
        ground_truth=["B8"] * 4,
        task="nhop",
        completion_ids=[[1] * n for n in (180, 210, 250, 290)],
    )
    assert float(np.std(rollout_rewards)) > 0.0
    assert all(0.5 < r < 1.0 for r in rollout_rewards)

    # Chat-message completion format + completion_ids override
    callback.on_step_begin(args, SimpleNamespace(global_step=60), None)
    chat_completion = [{"role": "assistant", "content": "Short \\boxed{B8}"}]
    r_ids = reward_fn(
        completions=[chat_completion],
        ground_truth=["B8"],
        task="nhop",
        completion_ids=[[1] * 45],  # excess=20 at lam=0.5/(224-25)
    )[0]
    assert r_ids == pytest.approx(1.0 - compute_ramp_lam(25, 224) * 20)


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
