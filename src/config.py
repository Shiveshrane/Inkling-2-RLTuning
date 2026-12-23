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


def compute_ramp_lam(budget_tokens: int, max_completion_length: int) -> float:
    """Return smooth non-saturating penalty slope ramping 1.0 -> 0.5 across (budget, max_len]."""
    return 0.5 / max(1, int(max_completion_length) - int(budget_tokens))


@dataclass
class BudgetStage:
    """Single stage of the progressive token-budget curriculum."""

    name: str
    start_step: int
    end_step: int
    budget_tokens: int
    lam: float | None = None
    max_completion_length: int = 320

    def contains(self, step: int) -> bool:
        """Return True if step falls within [start_step, end_step]."""
        return self.start_step <= step <= self.end_step

    def effective_lam(
        self,
        max_completion_length: int | None = None,
        unconstrained: bool = False,
    ) -> float:
        """Resolve effective slope: 0.0 if unconstrained, explicit lam, or dynamic ramp."""
        if unconstrained:
            return 0.0
        if self.lam is not None:
            return float(self.lam)
        max_len = (
            self.max_completion_length
            if max_completion_length is None
            else int(max_completion_length)
        )
        return compute_ramp_lam(self.budget_tokens, max_len)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BudgetStage:
        return cls(**data)


def default_budget_curriculum(
    unconstrained: bool = False,
    max_completion_length: int = 320,
) -> list[BudgetStage]:
    """Return the default 90-step (25/35/30) non-saturating GRPO budget schedule.

    Progressively tightens both target budget (160 -> 80 -> 25) and per-phase
    generation cap (320 -> 288 -> 224) to maintain positive within-group reward
    variance without clipping d=10/12 gradients at phase boundaries.
    """
    max_len = int(max_completion_length)
    if unconstrained:
        return [
            BudgetStage(
                name="Control",
                start_step=0,
                end_step=44,
                budget_tokens=max_len,
                lam=0.0,
                max_completion_length=max_len,
            )
        ]
    max_len_a = max_len
    max_len_b = min(max_len, 288)
    max_len_c = min(max_len, 224)
    return [
        BudgetStage(
            name="Phase A",
            start_step=0,
            end_step=24,
            budget_tokens=160,
            lam=compute_ramp_lam(160, max_len_a),
            max_completion_length=max_len_a,
        ),
        BudgetStage(
            name="Phase B",
            start_step=25,
            end_step=59,
            budget_tokens=80,
            lam=compute_ramp_lam(80, max_len_b),
            max_completion_length=max_len_b,
        ),
        BudgetStage(
            name="Phase C",
            start_step=60,
            end_step=89,
            budget_tokens=25,
            lam=compute_ramp_lam(25, max_len_c),
            max_completion_length=max_len_c,
        ),
    ]


_PRESETS: dict[str, dict[str, Any]] = {
    "R0_nhop_L1_unconstrained": {
        "task": "nhop",
        "num_loops": 1,
        "unconstrained": True,
        "max_steps": 45,
        "train_data_path": "data/track_a_train.jsonl",
        "val_data_path": "data/track_a_val.jsonl",
    },
    "R0_nhop_L3_unconstrained": {
        "task": "nhop",
        "num_loops": 3,
        "unconstrained": True,
        "max_steps": 45,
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

    # Paths & filtering
    train_data_path: str = "data/track_a_train.jsonl"
    val_data_path: str = "data/track_a_val.jsonl"
    runs_root: str = "runs"
    sft_init_adapter: str | None = None
    train_depths: list[int] | None = None

    # Prompt formatting & stop tokens
    reasoning_effort: str = "low"
    eos_token_ids: list[int] = field(default_factory=lambda: [200006])

    # QLoRA defaults (attention-only to avoid 128-expert MoE gradient offloading)
    load_in_4bit: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    lora_target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    use_gradient_checkpointing: str = "unsloth"

    # GRPO defaults (A100 40 GB fast & safe: 1 prompt x 4 generations per step)
    num_generations: int = 4
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 2
    max_completion_length: int = 320
    learning_rate: float = 4e-5
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.05
    beta: float = 0.01
    temperature: float = 0.8
    max_steps: int = 90
    save_steps: int = 30
    log_steps: int = 10
    sample_log_steps: int = 30
    num_fixed_val_samples: int = 5

    # Curriculum schedule
    budget_stages: list[BudgetStage] | None = None

    def __post_init__(self) -> None:
        if self.task == "nhop" and self.train_depths is None:
            self.train_depths = [6, 8, 10, 12]
        elif self.train_depths is not None:
            self.train_depths = [int(d) for d in self.train_depths]

        self.eos_token_ids = [int(tid) for tid in self.eos_token_ids]
        if 200010 in self.eos_token_ids:
            raise ValueError(
                "Token 200010 (<|end_message|>) must NOT be included in eos_token_ids."
            )
        if not self.eos_token_ids:
            raise ValueError("eos_token_ids must contain at least one EOS token ID.")

        if self.budget_stages is None:
            self.budget_stages = default_budget_curriculum(
                self.unconstrained,
                max_completion_length=self.max_completion_length,
            )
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
