"""CPU unit tests for src/train_grpo.py and notebooks/03_train_grpo.ipynb."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from src.config import RunConfig, compute_ramp_lam
from src.logging_utils import REQUIRED_METRIC_KEYS, JsonlLogger, prepare_run_dir
from src.rewards import BudgetScheduleReward
from src.train_grpo import (
    GrpoTrainingMonitorCallback,
    build_grpo_config_kwargs,
    configure_tokenizer_and_generation_eos,
    discover_latest_checkpoint,
    find_latest_trainer_checkpoint,
    format_eyeball_audit_table,
    format_grpo_prompt,
    prepare_grpo_dataset_rows,
    resolve_grpo_eos_token_ids,
    restore_curriculum_for_step,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class _MockTokenizer:
    """Minimal chat-template tokenizer compatible with src.train_grpo CPU tests."""

    def __init__(self, *, vocab_size: int = 201000) -> None:
        self.chat_template = "{{ messages[0]['content'] }}"
        self.vocab_size = vocab_size
        self.eos_token_id: int | None = 200010  # intentionally polluted default
        self.pad_token_id: int | None = None
        self.pad_token: str | None = None
        self.padding_side = "right"
        self.last_template_calls: list[dict[str, Any]] = []

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        reasoning_effort: str = "medium",
    ) -> str:
        self.last_template_calls.append(
            {
                "messages": messages,
                "tokenize": tokenize,
                "add_generation_prompt": add_generation_prompt,
                "reasoning_effort": reasoning_effort,
            }
        )
        assert tokenize is False
        assert add_generation_prompt is True
        return f"<effort={reasoning_effort}>{messages[0]['content']}<gen>"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [10 + i for i in range(max(1, len(text.split())))]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "Reasoning \\boxed{B8}"

    def convert_ids_to_tokens(self, token_id: int) -> str:
        return f"<tok_{token_id}>"

    def __call__(self, texts: list[str], padding: bool = True, **kwargs: Any) -> dict[str, Any]:
        input_ids = [[1, 2, 3] for _ in texts]
        return {"input_ids": input_ids, "attention_mask": [[1, 1, 1] for _ in texts]}


class _MockModel:
    def __init__(self) -> None:
        self.generation_config = SimpleNamespace(eos_token_id=[200006, 200010], pad_token_id=None)
        self.config = SimpleNamespace(use_cache=False)
        self.training = True
        self.saved_dirs: list[Path] = []
        self.generate_calls = 0

    def eval(self) -> None:
        self.training = False

    def train(self) -> None:
        self.training = True

    def generate(self, input_ids: Any, **kwargs: Any) -> list[list[int]]:
        self.generate_calls += 1
        assert kwargs.get("eos_token_id") == [200006]
        assert kwargs.get("do_sample") is False
        batch_len = len(input_ids)
        return [[1, 2, 3, 50, 51, 52, 200006] for _ in range(batch_len)]

    def save_pretrained(self, path: str) -> None:
        target = Path(path)
        target.mkdir(parents=True, exist_ok=True)
        (target / "adapter_config.json").write_text("{}", encoding="utf-8")
        self.saved_dirs.append(target)


def test_zero_top_level_gpu_imports() -> None:
    code = (
        "import sys\n"
        "import src.config\n"
        "import src.rewards\n"
        "import src.train_grpo\n"
        "for mod in ('torch', 'unsloth', 'trl', 'transformers', 'peft'):\n"
        "    assert mod not in sys.modules, f'Unexpected top-level import: {mod}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"


def test_static_ast_guard_no_fastlanguagemodel_or_manual_precision() -> None:
    source = (REPO_ROOT / "src" / "train_grpo.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imported = [alias.name for alias in node.names]
            assert "FastLanguageModel" not in imported
        if isinstance(node, ast.Name):
            assert node.id != "FastLanguageModel"
        if isinstance(node, ast.Call):
            is_np_asarray = (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "asarray"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "np"
            )
            kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
            for forbidden in ("dtype", "fp16", "bf16"):
                if forbidden == "dtype" and is_np_asarray:
                    continue
                assert forbidden not in kw_names, f"Forbidden kwarg {forbidden} in src/train_grpo.py"


def test_eos_configuration_enforces_200006_and_excludes_200010() -> None:
    assert resolve_grpo_eos_token_ids() == [200006]
    assert resolve_grpo_eos_token_ids([200006, 200006]) == [200006]
    with pytest.raises(ValueError, match="200010"):
        resolve_grpo_eos_token_ids([200006, 200010])
    with pytest.raises(ValueError):
        resolve_grpo_eos_token_ids([])

    model = _MockModel()
    tok = _MockTokenizer()
    text_tok, eos_ids, pad_id = configure_tokenizer_and_generation_eos(model, tok)
    assert eos_ids == [200006]
    assert text_tok.eos_token_id == 200006
    assert model.generation_config.eos_token_id == [200006]
    assert 200010 not in model.generation_config.eos_token_id
    assert pad_id == 199999
    assert text_tok.pad_token_id == 199999
    assert text_tok.padding_side == "left"


def test_prompt_formatting_uses_reasoning_effort_low() -> None:
    tok = _MockTokenizer()
    row = {"id": "nhop_d06_00001", "prompt": "Start at A1."}
    formatted = format_grpo_prompt(row, tok, reasoning_effort="low")
    assert formatted == "<effort=low>Start at A1.<gen>"
    assert tok.last_template_calls[-1]["reasoning_effort"] == "low"
    assert tok.last_template_calls[-1]["add_generation_prompt"] is True
    assert tok.last_template_calls[-1]["tokenize"] is False


def test_dataset_depth_filtering_and_track_b_rg_entry_json() -> None:
    tok = _MockTokenizer()
    cfg_a = RunConfig(run_id="test_a", task="nhop", seed=123)
    assert cfg_a.train_depths == [6, 8, 10, 12]
    train_a, val_a = prepare_grpo_dataset_rows(cfg_a, tok)
    assert len(train_a) == 2000  # 500 each for d in {6, 8, 10, 12}
    assert {r["depth"] for r in train_a} == {6, 8, 10, 12}
    assert all(r["prompt"].startswith("<effort=low>") for r in train_a[:5])
    assert len(val_a) == 5
    assert [r["depth"] for r in val_a] == [6, 8, 10, 12, 6]

    # Verify Track B loads unfiltered and preserves rg_entry_json for algorithmic reward
    cfg_b = RunConfig.from_preset("R4_trackB_L1_squeezed")
    sample_b = [
        {
            "id": "countdown_n4_00000",
            "task": "countdown",
            "depth": 4,
            "prompt": "Make 105 from [4, 7, 12, 25]",
            "ground_truth": "25 * 4 + 12 - 7",
            "rg_entry": {"numbers": [4, 7, 12, 25], "target": 105},
        }
    ]
    train_b, val_b = prepare_grpo_dataset_rows(cfg_b, tok, train_rows=sample_b, val_rows=sample_b)
    assert len(train_b) == 1
    assert json.loads(train_b[0]["rg_entry_json"]) == {"numbers": [4, 7, 12, 25], "target": 105}
    reward_fn = BudgetScheduleReward(stages=cfg_b.budget_stages, tokenizer=tok)
    r = reward_fn(
        completions=["\\boxed{(25 * 4) + (12 - 7)}"],
        ground_truth=[train_b[0]["ground_truth"]],
        task=[train_b[0]["task"]],
        rg_entry_json=[train_b[0]["rg_entry_json"]],
        prompt_id=[train_b[0]["prompt_id"]],
    )
    assert r == [pytest.approx(1.0)]


def test_build_grpo_config_kwargs_a100_40gb_safe(tmp_path: Path) -> None:
    cfg = RunConfig.from_preset("R2_nhop_L3_squeezed")
    kwargs = build_grpo_config_kwargs(cfg, tmp_path / "ckpts", pad_token_id=199999)
    assert kwargs["per_device_train_batch_size"] == 2
    assert kwargs["gradient_accumulation_steps"] == 2
    assert kwargs["num_generations"] == 4
    assert kwargs["max_completion_length"] == 320
    assert kwargs["learning_rate"] == pytest.approx(5e-6)
    assert kwargs["beta"] == pytest.approx(0.04)
    assert kwargs["warmup_steps"] == 6
    assert "warmup_ratio" not in kwargs
    assert "max_prompt_length" not in kwargs
    assert kwargs["use_vllm"] is False
    assert kwargs["vllm_importance_sampling_correction"] is False
    assert kwargs["remove_unused_columns"] is False
    assert kwargs["generation_kwargs"]["eos_token_id"] == [200006]
    assert kwargs["generation_kwargs"]["pad_token_id"] == 199999
    for forbidden in ("dtype", "fp16", "bf16"):
        assert forbidden not in kwargs


def test_curriculum_restoration_on_resume() -> None:
    cfg = RunConfig.from_preset("R2_nhop_L3_squeezed")
    reward_fn = BudgetScheduleReward(
        stages=cfg.budget_stages,
        unconstrained=cfg.unconstrained,
        max_completion_length=None,
    )
    for step, expected_name, expected_budget, expected_max_len in (
        (0, "Phase A", 160, 320),
        (10, "Phase A", 160, 320),
        (30, "Phase B", 80, 256),
        (75, "Phase C", 25, 192),
        (119, "Phase C", 25, 192),
    ):
        stage = restore_curriculum_for_step(reward_fn, step)
        assert stage.name == expected_name
        assert reward_fn.current_budget == expected_budget
        assert reward_fn.current_max_completion_length == expected_max_len
        assert reward_fn.current_lam == pytest.approx(
            compute_ramp_lam(expected_budget, expected_max_len)
        )


def test_checkpoint_discovery_prefers_complete_trainer_ckpt(tmp_path: Path) -> None:
    paths = prepare_run_dir("ckpt_test", runs_root=tmp_path)
    run_dir = paths["run_dir"]
    assert discover_latest_checkpoint(run_dir) is None

    # Fallback to adapters/step_XXXX when no trainer checkpoint exists
    (paths["adapters_dir"] / "step_0030").mkdir()
    (paths["adapters_dir"] / "step_0060").mkdir()
    ckpt = discover_latest_checkpoint(run_dir)
    assert ckpt == {"kind": "adapter", "step": 60, "path": paths["adapters_dir"] / "step_0060"}

    # Incomplete checkpoint directory (missing trainer_state.json) must be ignored
    trainer_dir = run_dir / "trainer_checkpoints"
    (trainer_dir / "checkpoint-90").mkdir(parents=True)
    assert find_latest_trainer_checkpoint(trainer_dir) is None
    assert discover_latest_checkpoint(run_dir)["kind"] == "adapter"

    # Complete trainer checkpoint takes priority
    ckpt_10 = trainer_dir / "checkpoint-10"
    ckpt_10.mkdir(parents=True)
    (ckpt_10 / "trainer_state.json").write_text(json.dumps({"global_step": 10}), encoding="utf-8")
    ckpt_20 = trainer_dir / "checkpoint-20"
    ckpt_20.mkdir(parents=True)
    (ckpt_20 / "trainer_state.json").write_text(json.dumps({"global_step": 20}), encoding="utf-8")

    found = discover_latest_checkpoint(run_dir)
    assert found == {"kind": "trainer", "step": 20, "path": ckpt_20}


def test_monitor_callback_audit_metrics_samples_and_adapters(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = RunConfig(
        run_id="cb_test",
        max_steps=10,
        log_steps=10,
        sample_log_steps=10,
        save_steps=10,
        runs_root=str(tmp_path),
    )
    paths = prepare_run_dir(cfg.run_id, runs_root=tmp_path)
    tok = _MockTokenizer()
    model = _MockModel()
    val_rows = [
        {
            "prompt": f"<effort=low>Q{i}<gen>",
            "prompt_id": f"val_{i}",
            "ground_truth": "B8",
            "task": "nhop",
            "depth": 6,
            "rg_entry_json": "",
        }
        for i in range(5)
    ]
    reward_fn = BudgetScheduleReward(
        stages=cfg.budget_stages,
        tokenizer=tok,
        max_completion_length=cfg.max_completion_length,
        pad_token_id=199999,
        eos_token_ids=[200006],
    )
    cb = GrpoTrainingMonitorCallback(
        cfg=cfg,
        reward_fn=reward_fn,
        paths=paths,
        tokenizer=tok,
        text_tok=tok,
        val_rows=val_rows,
        eos_ids=[200006],
        pad_token_id=199999,
        verbose=True,
    )

    # Simulate Step 1 with 8 rollouts (< 10) to verify automatic supplementation to exact 10
    cb.on_step_begin(None, SimpleNamespace(global_step=0), None)
    reward_fn(
        completions=["\\boxed{B8}"] * 8,
        ground_truth=["B8"] * 8,
        task="nhop",
        prompt_id=[f"p_{i}" for i in range(8)],
        completion_ids=[[1] * (230 + i * 15) for i in range(8)],
    )
    cb.on_log(None, SimpleNamespace(global_step=1), None, logs={"loss": 0.123})
    cb.on_step_end(None, SimpleNamespace(global_step=1), None, model=model)

    assert len(cb.step1_audit_records) == 10
    assert (paths["run_dir"] / "step1_audit.json").exists()
    out = capsys.readouterr().out
    assert "Step-1 10-Sample Eyeball Audit" in out
    assert "p_0" in out and "val_0" in out
    assert "[step    1/10]" in out

    # Step 10 emits metrics.jsonl, 5 val samples in samples.jsonl, and adapters/step_0010/
    for step in range(2, 11):
        cb.on_step_begin(None, SimpleNamespace(global_step=step - 1), None)
        reward_fn(
            completions=["\\boxed{B8}", "\\boxed{Z9}", "no box", "\\boxed{B8}"],
            ground_truth=["B8"] * 4,
            task="nhop",
            prompt_id=[f"s{step}_{i}" for i in range(4)],
            completion_ids=[[1] * 250, [1] * 100, [1] * 80, [1] * 310],
        )
        cb.on_log(None, SimpleNamespace(global_step=step), None, logs={"loss": 0.05})
        cb.on_step_end(None, SimpleNamespace(global_step=step), None, model=model)

    step_out = capsys.readouterr().out
    assert "[step    2/10]" in step_out
    assert "[step   10/10]" in step_out

    metrics = JsonlLogger(paths["metrics_path"]).read_all()
    assert len(metrics) == 1
    m0 = metrics[0]
    for key in REQUIRED_METRIC_KEYS:
        assert key in m0
    assert m0["step"] == 10
    assert m0["current_budget"] == 160
    assert m0["reward_std"] > 0.0
    assert m0["loss"] is not None

    samples = JsonlLogger(paths["samples_path"]).read_all()
    assert len(samples) == 5
    assert all(s["step"] == 10 for s in samples)
    assert (paths["adapters_dir"] / "step_0010" / "adapter_config.json").exists()

    # Smoke-test formatter helper directly
    table = format_eyeball_audit_table(cb.step1_audit_records)
    assert "Summary (n=10)" in table


def test_notebook_03_train_grpo_structure() -> None:
    nb_path = REPO_ROOT / "notebooks" / "03_train_grpo.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_sources = "\n".join(
        "".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"] == "code"
    )
    for token in (
        "RUN_ID",
        "NUM_LOOPS",
        "TASK",
        "MAX_STEPS",
        "UNCONSTRAINED",
        "RESUME",
        "SMOKE_TEST",
        "AUTO_SHUTDOWN = True",
        "runtime.unassign()",
        "INKLING",
        "smoke_grpo_L3",
        "max_steps=10",
        "max_steps=12",
        "drive.mount",
        "run_grpo_training",
    ):
        assert token in code_sources, f"Missing {token!r} in notebooks/03_train_grpo.ipynb"
