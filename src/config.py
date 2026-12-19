"""Configuration dataclasses for inkling-latent-rl (CPU-safe, zero GPU imports)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import subprocess
from typing import Any


def get_git_commit() -> str:
    """Return short git HEAD hash, or 'unknown' if unavailable."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    commit = result.stdout.strip()
    return commit if result.returncode == 0 and commit else "unknown"


@dataclass
class BudgetStage:
    """Single stage of the progressive token-budget curriculum."""

    name: str
    start_step: int
    end_step: int
    budget_tokens: int
    lam: float
    max_completion_length: int

    def contains(self, step: int) -> bool:
        """Return True if step falls within [start_step, end_step]."""
        return self.start_step <= step <= self.end_step

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BudgetStage:
        return cls(**data)


def default_budget_curriculum(unconstrained: bool = False) -> list[BudgetStage]:
    """Return the default progressive GRPO budget schedule (AGENTS.md §4.2)."""
    if unconstrained:
        return [
            BudgetStage(
                name="Control",
                start_step=0,
                end_step=239,
                budget_tokens=384,
                lam=0.0,
                max_completion_length=384,
            )
        ]
    return [
        BudgetStage(
            name="Phase A",
            start_step=0,
            end_step=79,
            budget_tokens=180,
            lam=0.002,
            max_completion_length=384,
        ),
        BudgetStage(
            name="Phase B",
            start_step=80,
            end_step=159,
            budget_tokens=80,
            lam=0.005,
            max_completion_length=256,
        ),
        BudgetStage(
            name="Phase C",
            start_step=160,
            end_step=239,
            budget_tokens=25,
            lam=0.010,
            max_completion_length=256,
        ),
    ]


_PRESETS: dict[str, dict[str, Any]] = {
    "R0_nhop_L3_unconstrained": {
        "task": "nhop",
        "num_loops": 3,
        "unconstrained": True,
        "train_data_path": "data/track_a_train.jsonl",
        "val_data_path": "data/track_a_val.jsonl",
    },
    "R1_nhop_L1_squeezed": {
        "task": "nhop",
        "num_loops": 1,
        "unconstrained": False,
        "train_data_path": "data/track_a_train.jsonl",
        "val_data_path": "data/track_a_val.jsonl",
    },
    "R2_nhop_L3_squeezed": {
        "task": "nhop",
        "num_loops": 3,
        "unconstrained": False,
        "train_data_path": "data/track_a_train.jsonl",
        "val_data_path": "data/track_a_val.jsonl",
    },
    "R3_nhop_L5_squeezed": {
        "task": "nhop",
        "num_loops": 5,
        "unconstrained": False,
        "train_data_path": "data/track_a_train.jsonl",
        "val_data_path": "data/track_a_val.jsonl",
    },
    "R4_trackB_L1_squeezed": {
        "task": "countdown",
        "num_loops": 1,
        "unconstrained": False,
        "train_data_path": "data/track_b_train.jsonl",
        "val_data_path": "data/track_b_val.jsonl",
    },
    "R5_trackB_L3_squeezed": {
        "task": "countdown",
        "num_loops": 3,
        "unconstrained": False,
        "train_data_path": "data/track_b_train.jsonl",
        "val_data_path": "data/track_b_val.jsonl",
    },
}


@dataclass
class RunConfig:
    """Full configuration for a single RL training run (R0–R5)."""

    run_id: str = "R2_nhop_L3_squeezed"
    model_name: str = "thinkingmachines/TML-d24-varloop-research"
    task: str = "nhop"
    num_loops: int = 3
    unconstrained: bool = False
    seed: int = 42
    git_commit: str = field(default_factory=get_git_commit)

    # Paths
    train_data_path: str = "data/track_a_train.jsonl"
    val_data_path: str = "data/track_a_val.jsonl"
    runs_root: str = "runs"
    sft_init_adapter: str | None = None

    # QLoRA defaults (AGENTS.md §4.4)
    load_in_4bit: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    use_gradient_checkpointing: str = "unsloth"

    # GRPO defaults (AGENTS.md §4.4)
    num_generations: int = 4
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    max_completion_length: int = 384
    learning_rate: float = 5e-6
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.05
    beta: float = 0.02
    temperature: float = 0.8
    max_steps: int = 240
    save_steps: int = 40
    log_steps: int = 20
    sample_log_steps: int = 40
    num_fixed_val_samples: int = 5

    # Curriculum schedule
    budget_stages: list[BudgetStage] | None = None

    def __post_init__(self) -> None:
        if self.budget_stages is None:
            self.budget_stages = default_budget_curriculum(self.unconstrained)
        elif self.budget_stages and isinstance(self.budget_stages[0], dict):
            self.budget_stages = [
                BudgetStage.from_dict(stage) for stage in self.budget_stages  # type: ignore[arg-type]
            ]
        if not self.budget_stages:
            raise ValueError("budget_stages must contain at least one BudgetStage.")
        if self.num_loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {self.num_loops}.")

    def stage_for_step(self, step: int) -> BudgetStage:
        """Return the active BudgetStage for global training step."""
        if step < 0:
            raise ValueError(f"step must be >= 0, got {step}.")
        assert self.budget_stages is not None
        for stage in self.budget_stages:
            if stage.contains(step):
                return stage
        if step > self.budget_stages[-1].end_step:
            return self.budget_stages[-1]
        return self.budget_stages[0]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(self.to_json() + "\n", encoding="utf-8")
        return out_path

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunConfig:
        payload = dict(data)
        raw_stages = payload.get("budget_stages")
        if raw_stages is not None:
            payload["budget_stages"] = [
                stage if isinstance(stage, BudgetStage) else BudgetStage.from_dict(stage)
                for stage in raw_stages
            ]
        return cls(**payload)

    @classmethod
    def from_json(cls, text: str) -> RunConfig:
        return cls.from_dict(json.loads(text))

    @classmethod
    def load(cls, path: str | Path) -> RunConfig:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))

    @classmethod
    def from_preset(cls, run_id: str, **overrides: Any) -> RunConfig:
        """Construct a RunConfig from one of the 6 experimental matrix presets."""
        if run_id not in _PRESETS:
            valid = ", ".join(sorted(_PRESETS))
            raise ValueError(f"Unknown preset run_id {run_id!r}. Valid presets: {valid}")
        kwargs: dict[str, Any] = {"run_id": run_id, **_PRESETS[run_id], **overrides}
        return cls(**kwargs)

    @classmethod
    def preset_ids(cls) -> list[str]:
        return list(_PRESETS.keys())


@dataclass
class EvalConfig:
    """Configuration for held-out evaluation and loop-extrapolation sweeps."""

    run_id: str = "baseline_eval"
    model_name: str = "thinkingmachines/TML-d24-varloop-research"
    adapter_path: str | None = None
    task: str = "nhop"
    dataset_path: str = "data/track_a_val.jsonl"
    eval_loops: list[int] = field(default_factory=lambda: [1, 3, 5])
    pass_k: int = 4
    greedy_temperature: float = 0.0
    sample_temperature: float = 0.6
    max_new_tokens: int = 384
    batch_size: int = 4
    seed: int = 42
    runs_root: str = "runs"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(self.to_json() + "\n", encoding="utf-8")
        return out_path

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalConfig:
        return cls(**data)

    @classmethod
    def from_json(cls, text: str) -> EvalConfig:
        return cls.from_dict(json.loads(text))

    @classmethod
    def load(cls, path: str | Path) -> EvalConfig:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))
