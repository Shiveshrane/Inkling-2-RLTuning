"""Atomic JSONL logging, Drive path resolution, checkpoint helpers, and seeding."""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import re
import tempfile
from typing import Any, Sequence

DEFAULT_DRIVE_ROOT = Path("/content/drive/MyDrive/inkling_latent_rl")

REQUIRED_METRIC_KEYS: tuple[str, ...] = (
    "step",
    "phase",
    "budget_tokens",
    "lam",
    "mean_reward",
    "accuracy",
    "format_rate",
    "mean_tokens",
    "p90_tokens",
    "step_wall_sec",
    "peak_vram_gb",
)

_STEP_DIR_RE = re.compile(r"^step_(\d+)$")


def resolve_runs_root(runs_root: str | Path | None = None) -> Path:
    """Resolve the runs root directory (explicit -> env -> Drive if mounted -> local)."""
    if runs_root is not None:
        return Path(runs_root)
    env_dir = os.environ.get("INKLING_RUNS_DIR")
    if env_dir:
        return Path(env_dir)
    if DEFAULT_DRIVE_ROOT.parent.exists():
        return DEFAULT_DRIVE_ROOT / "runs"
    return Path("runs")


def prepare_run_dir(run_id: str, runs_root: str | Path | None = None) -> dict[str, Path]:
    """Create run directory layout and return canonical artifact paths."""
    root = resolve_runs_root(runs_root)
    run_dir = root / run_id
    adapters_dir = run_dir / "adapters"
    run_dir.mkdir(parents=True, exist_ok=True)
    adapters_dir.mkdir(parents=True, exist_ok=True)
    return {
        "run_dir": run_dir,
        "config_path": run_dir / "config.json",
        "metrics_path": run_dir / "metrics.jsonl",
        "samples_path": run_dir / "samples.jsonl",
        "adapters_dir": adapters_dir,
    }


def atomic_write_json(path: str | Path, data: dict[str, Any]) -> Path:
    """Atomically write JSON data via temp file + fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target


class JsonlLogger:
    """Append-only JSONL logger that flushes and fsyncs every record."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())

    def read_all(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        rows: list[dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    rows.append(json.loads(stripped))
        return rows


def log_metrics_step(logger: JsonlLogger, metrics: dict[str, Any]) -> None:
    """Validate required AGENTS.md §5 metric keys and append a JSONL record."""
    missing = [key for key in REQUIRED_METRIC_KEYS if key not in metrics]
    if missing:
        raise ValueError(f"Metrics record missing required keys: {missing}")
    logger.append(dict(metrics))


def find_latest_adapter_checkpoint(adapters_dir: str | Path) -> tuple[int, Path] | None:
    """Return (step, path) for the highest-numbered step_XXXX adapter directory."""
    root = Path(adapters_dir)
    if not root.exists():
        return None
    candidates: list[tuple[int, Path]] = []
    for entry in root.iterdir():
        if not entry.is_dir():
            continue
        match = _STEP_DIR_RE.match(entry.name)
        if match:
            candidates.append((int(match.group(1)), entry))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[-1]


class FixedPromptTracker:
    """Tracks generation traces for a fixed set of validation prompts across steps."""

    def __init__(self, prompts: Sequence[dict[str, Any]]) -> None:
        self.prompts = list(prompts)

    def log_traces(
        self,
        step: int,
        traces: Sequence[dict[str, Any]],
        logger: JsonlLogger,
    ) -> None:
        if len(traces) != len(self.prompts):
            raise ValueError(
                f"Expected {len(self.prompts)} traces, got {len(traces)}."
            )
        for prompt_row, trace in zip(self.prompts, traces):
            record: dict[str, Any] = {
                "step": step,
                "id": prompt_row.get("id"),
                "depth": prompt_row.get("depth"),
                "ground_truth": prompt_row.get("ground_truth"),
                **trace,
            }
            logger.append(record)


def seed_everything(seed: int) -> None:
    """Deterministically seed Python random, and lazily seed numpy/torch if installed."""
    random.seed(seed)
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ImportError:
        np = None
    if np is not None:
        np.random.seed(seed)
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        torch = None
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
