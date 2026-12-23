"""Stage 2 QLoRA GRPO training runner for inkling-latent-rl (A100 40 GB safe).

CPU-safe module: zero top-level imports of ``torch``, ``unsloth``, ``trl``,
``transformers``, or ``peft``. GPU libraries are lazy-imported inside functions
only, with ``unsloth`` always imported before ``transformers``/``trl``.

CLI usage:
    python -m src.train_grpo --run_id smoke_grpo_L3 --num_loops 3 --smoke_test
    python -m src.train_grpo --run_id R2_nhop_L3_squeezed --num_loops 3 --max_steps 180
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable, Sequence
from contextlib import nullcontext
import gc
import inspect
import json
import math
from pathlib import Path
import random
import re
import shutil
import time
from typing import Any

import numpy as np

from src.config import BudgetStage, RunConfig
from src.eval_runner import (
    _apply_chat_template_accepts_reasoning_effort,
    _clear_cuda_cache,
    _ensure_pad_token_id,
    _get_model_device,
    _get_torch,
    _is_cuda_available,
    _is_torch_module,
    _resolve_chat_template_owner,
    _to_id_list,
    _trim_generated_ids,
)
from src.logging_utils import (
    FixedPromptTracker,
    JsonlLogger,
    atomic_write_json,
    find_latest_adapter_checkpoint,
    log_metrics_step,
    prepare_run_dir,
    seed_everything,
)
from src.model_loader import (
    get_num_loops,
    get_text_tokenizer,
    load_model_from_config,
    set_num_loops,
)
from src.rewards import (
    BudgetCurriculumCallback,
    BudgetScheduleReward,
    _NoOpTrainerCallback,
    compute_reward,
    extract_boxed,
    verify_answer,
)
from src.tasks import load_jsonl

INKLING_EOS_TOKEN_ID: int = 200006
EXCLUDED_EOS_TOKEN_IDS: frozenset[int] = frozenset({200010})  # <|end_message|>
_TRAINER_CKPT_RE = re.compile(r"^checkpoint-(\d+)$")
_EYEBALL_AUDIT_COUNT: int = 10


def resolve_grpo_eos_token_ids(
    configured_eos_ids: Sequence[int] | None = None,
) -> list[int]:
    """Return validated GRPO EOS token IDs (default [200006]), rejecting 200010."""
    raw = [INKLING_EOS_TOKEN_ID] if configured_eos_ids is None else list(configured_eos_ids)
    eos_ids: list[int] = []
    for item in raw:
        if not isinstance(item, int) or isinstance(item, bool):
            raise ValueError(f"EOS token ID must be an int, got {item!r}.")
        if item in EXCLUDED_EOS_TOKEN_IDS:
            raise ValueError(
                f"Token {item} (<|end_message|>) is explicitly excluded from GRPO EOS tokens."
            )
        if item not in eos_ids:
            eos_ids.append(item)
    if not eos_ids:
        raise ValueError("GRPO eos_token_ids must be non-empty.")
    return eos_ids


def configure_tokenizer_and_generation_eos(
    model: Any,
    tokenizer: Any,
    eos_token_ids: Sequence[int] | None = None,
) -> tuple[Any, list[int], int]:
    """Configure tokenizer and model.generation_config EOS/pad IDs (never 200010)."""
    text_tok = get_text_tokenizer(tokenizer)
    eos_ids = resolve_grpo_eos_token_ids(eos_token_ids)
    pad_token_id = _ensure_pad_token_id(text_tok, eos_ids)

    if hasattr(text_tok, "padding_side"):
        try:
            text_tok.padding_side = "left"
        except (AttributeError, TypeError):
            pass

    if hasattr(text_tok, "eos_token_id"):
        try:
            text_tok.eos_token_id = eos_ids[0]
        except (AttributeError, TypeError):
            pass

    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None:
        try:
            gen_cfg.eos_token_id = list(eos_ids)
        except (AttributeError, TypeError):
            pass
        try:
            gen_cfg.pad_token_id = pad_token_id
        except (AttributeError, TypeError):
            pass

    return text_tok, eos_ids, pad_token_id


def format_grpo_prompt(
    row: dict[str, Any],
    tokenizer: Any,
    text_tok: Any | None = None,
    *,
    reasoning_effort: str = "low",
) -> str:
    """Format a dataset row with Inkling chat template and reasoning_effort='low'."""
    prompt = str(row["prompt"])
    tok = get_text_tokenizer(tokenizer) if text_tok is None else text_tok
    owner = _resolve_chat_template_owner(tokenizer, tok)
    if owner is None:
        raise RuntimeError(
            "Tokenizer/processor must provide a non-empty chat_template for GRPO formatting."
        )

    messages = [{"role": "user", "content": prompt}]
    base_kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
    }
    if reasoning_effort and _apply_chat_template_accepts_reasoning_effort(
        owner.apply_chat_template
    ):
        try:
            return str(
                owner.apply_chat_template(
                    messages,
                    reasoning_effort=reasoning_effort,
                    **base_kwargs,
                )
            )
        except TypeError:
            pass
    return str(owner.apply_chat_template(messages, **base_kwargs))


def _select_fixed_val_rows(
    val_rows: Sequence[dict[str, Any]],
    *,
    count: int,
    depths: Sequence[int] | None,
) -> list[dict[str, Any]]:
    """Deterministically select `count` validation rows (round-robin across depths when set)."""
    if count <= 0:
        return []
    if not val_rows:
        return []

    if depths:
        depth_order = [int(d) for d in depths]
        by_depth: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for row in val_rows:
            d = int(row.get("depth", 0))
            if d in depth_order:
                by_depth[d].append(row)

        selected: list[dict[str, Any]] = []
        idx = 0
        while len(selected) < count:
            added_any = False
            for d in depth_order:
                bucket = by_depth.get(d, [])
                if idx < len(bucket):
                    selected.append(bucket[idx])
                    added_any = True
                    if len(selected) >= count:
                        break
            if not added_any:
                break
            idx += 1
        if selected:
            return selected

    return list(val_rows[:count])


def prepare_grpo_dataset_rows(
    cfg: RunConfig,
    tokenizer: Any,
    *,
    train_rows: Sequence[dict[str, Any]] | None = None,
    val_rows: Sequence[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load, depth-filter, deterministically shuffle, and chat-format GRPO datasets."""
    raw_train = list(train_rows) if train_rows is not None else load_jsonl(cfg.train_data_path)
    raw_val = list(val_rows) if val_rows is not None else load_jsonl(cfg.val_data_path)

    if cfg.train_depths is not None:
        allowed_depths = {int(d) for d in cfg.train_depths}
        filtered_train = [
            row for row in raw_train if int(row.get("depth", -1)) in allowed_depths
        ]
        if not filtered_train:
            available = sorted({int(row.get("depth", -1)) for row in raw_train})
            raise ValueError(
                f"No training rows matched train_depths={sorted(allowed_depths)} "
                f"(available depths: {available})."
            )
    else:
        filtered_train = list(raw_train)

    if not filtered_train:
        raise ValueError("Training dataset is empty after filtering.")

    rng = random.Random(cfg.seed)
    rng.shuffle(filtered_train)

    text_tok = get_text_tokenizer(tokenizer)

    def _to_grpo_row(row: dict[str, Any]) -> dict[str, Any]:
        rg_entry = row.get("rg_entry")
        return {
            "prompt": format_grpo_prompt(
                row,
                tokenizer,
                text_tok,
                reasoning_effort=cfg.reasoning_effort,
            ),
            "raw_prompt": str(row["prompt"]),
            "prompt_id": str(row.get("id", "")),
            "ground_truth": str(row["ground_truth"]),
            "task": str(row.get("task", cfg.task)),
            "depth": int(row.get("depth", 0)),
            "rg_entry_json": json.dumps(rg_entry) if rg_entry is not None else "",
        }

    formatted_train = [_to_grpo_row(row) for row in filtered_train]
    selected_val = _select_fixed_val_rows(
        raw_val,
        count=cfg.num_fixed_val_samples,
        depths=cfg.train_depths,
    )
    formatted_val = [_to_grpo_row(row) for row in selected_val]
    return formatted_train, formatted_val


def find_latest_trainer_checkpoint(
    trainer_ckpt_dir: str | Path,
) -> tuple[int, Path] | None:
    """Return (global_step, path) for the latest complete HF Trainer checkpoint dir."""
    root = Path(trainer_ckpt_dir)
    if not root.exists():
        return None
    candidates: list[tuple[int, Path]] = []
    for entry in root.iterdir():
        if not entry.is_dir():
            continue
        match = _TRAINER_CKPT_RE.match(entry.name)
        if not match:
            continue
        state_file = entry / "trainer_state.json"
        if not state_file.exists():
            continue
        step = int(match.group(1))
        try:
            state_data = json.loads(state_file.read_text(encoding="utf-8"))
            if "global_step" in state_data:
                step = int(state_data["global_step"])
        except (OSError, ValueError, TypeError):
            pass
        candidates.append((step, entry))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[-1]


def discover_latest_checkpoint(run_dir: str | Path) -> dict[str, Any] | None:
    """Discover latest resumable checkpoint on Drive (trainer checkpoint preferred)."""
    root = Path(run_dir)
    trainer_ckpt = find_latest_trainer_checkpoint(root / "trainer_checkpoints")
    if trainer_ckpt is not None:
        step, path = trainer_ckpt
        return {"kind": "trainer", "step": step, "path": path}
    adapter_ckpt = find_latest_adapter_checkpoint(root / "adapters")
    if adapter_ckpt is not None:
        step, path = adapter_ckpt
        return {"kind": "adapter", "step": step, "path": path}
    return None


def restore_curriculum_for_step(
    reward_fn: BudgetScheduleReward,
    step: int,
) -> BudgetStage:
    """Restore reward_fn's active BudgetStage for a resumed global_step."""
    return reward_fn.update_step(int(step))


def _filter_kwargs_for_callable(
    fn: Callable[..., Any],
    kwargs: dict[str, Any],
) -> dict[str, Any]:
    """Filter kwargs to parameters accepted by `fn` unless it accepts **kwargs."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return dict(kwargs)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return dict(kwargs)
    allowed = set(sig.parameters.keys())
    return {k: v for k, v in kwargs.items() if k in allowed}


def build_grpo_config_kwargs(
    cfg: RunConfig,
    output_dir: str | Path,
    *,
    eos_token_ids: Sequence[int] | None = None,
    pad_token_id: int | None = None,
) -> dict[str, Any]:
    """Build A100 40 GB safe GRPOConfig kwargs (never passes dtype/fp16/bf16)."""
    eos_ids = resolve_grpo_eos_token_ids(
        cfg.eos_token_ids if eos_token_ids is None else eos_token_ids
    )
    gen_kwargs: dict[str, Any] = {"eos_token_id": list(eos_ids)}
    if pad_token_id is not None:
        gen_kwargs["pad_token_id"] = int(pad_token_id)

    warmup_steps = (
        max(1, int(round(float(cfg.warmup_ratio) * int(cfg.max_steps))))
        if float(cfg.warmup_ratio) > 0.0 and int(cfg.max_steps) > 0
        else 0
    )

    kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "per_device_train_batch_size": int(cfg.per_device_train_batch_size),
        "gradient_accumulation_steps": int(cfg.gradient_accumulation_steps),
        "num_generations": int(cfg.num_generations),
        "max_completion_length": int(cfg.max_completion_length),
        "learning_rate": float(cfg.learning_rate),
        "lr_scheduler_type": str(cfg.lr_scheduler_type),
        "warmup_steps": warmup_steps,
        "beta": float(cfg.beta),
        "temperature": float(cfg.temperature),
        "max_steps": int(cfg.max_steps),
        "save_strategy": "steps",
        "save_steps": int(cfg.save_steps),
        "save_total_limit": 2,
        "logging_steps": 1,
        "report_to": "none",
        "seed": int(cfg.seed),
        "data_seed": int(cfg.seed),
        "remove_unused_columns": False,
        "use_vllm": False,
        "vllm_importance_sampling_correction": False,
        "optim": "paged_adamw_8bit",
        "generation_kwargs": gen_kwargs,
    }

    global_batch = int(cfg.per_device_train_batch_size) * int(cfg.gradient_accumulation_steps)
    num_gen = int(cfg.num_generations)
    if num_gen > 0 and global_batch % num_gen != 0:
        kwargs["generation_batch_size"] = math.lcm(
            int(cfg.per_device_train_batch_size), num_gen
        )

    return kwargs


def compute_group_reward_std(rewards: Sequence[float], group_size: int) -> float:
    """Compute mean within-group reward std, falling back to overall std if short."""
    if not rewards:
        return 0.0
    arr = np.asarray(rewards, dtype=np.float64)
    g = int(group_size)
    if g <= 1 or len(arr) < g:
        return float(np.std(arr))
    full_groups = len(arr) // g
    stds = [float(np.std(arr[i * g : (i + 1) * g])) for i in range(full_groups)]
    return float(np.mean(stds))


def format_eyeball_audit_table(
    records: Sequence[dict[str, Any]],
    *,
    max_text_chars: int = 90,
) -> str:
    """Render the Step-1 10-sample eyeball audit table."""
    header = (
        f"{'#':>2} | {'prompt_id':<16} | {'pred':<10} | {'gt':<10} | "
        f"{'toks':>4} | {'rwd':>5} | raw_text"
    )
    sep = "-" * min(140, len(header) + max_text_chars)
    lines = ["=== Step-1 10-Sample Eyeball Audit ===", header, sep]
    for idx, rec in enumerate(records, start=1):
        prompt_id = str(rec.get("prompt_id") or "")[:16]
        pred = str(rec.get("extracted_pred", rec.get("pred")))[:10]
        gt = str(rec.get("ground_truth") or "")[:10]
        toks = int(rec.get("token_count", 0))
        rwd = float(rec.get("reward", 0.0))
        raw = str(rec.get("raw_text") or "").replace("\r", "\\r").replace("\n", "\\n")
        if len(raw) > max_text_chars:
            raw = raw[: max_text_chars - 3] + "..."
        lines.append(
            f"{idx:>2} | {prompt_id:<16} | {pred:<10} | {gt:<10} | "
            f"{toks:>4} | {rwd:>5.3f} | {raw}"
        )

    if records:
        rwds = [float(r.get("reward", 0.0)) for r in records]
        accs = [1.0 if r.get("correct") else 0.0 for r in records]
        fmts = [1.0 if r.get("has_box") else 0.0 for r in records]
        toks_arr = [float(r.get("token_count", 0)) for r in records]
        lines.append(
            f"Summary (n={len(records)}): acc={np.mean(accs):.1%} | "
            f"boxed={np.mean(fmts):.1%} | mean_toks={np.mean(toks_arr):.1f} | "
            f"mean_rwd={np.mean(rwds):.3f} | rwd_std={np.std(rwds):.3f}"
        )
    return "\n".join(lines)


def _generate_greedy_single(
    model: Any,
    text_tok: Any,
    formatted_prompts: Sequence[str],
    *,
    max_new_tokens: int,
    eos_ids: list[int],
    pad_token_id: int | None,
) -> list[tuple[str, int]]:
    """Generate greedy completions in batches of up to 6 (single call for 5 val / 6 audit prompts)."""
    torch_mod = _get_torch()
    use_cuda = _is_cuda_available(torch_mod)
    use_torch = _is_torch_module(model, torch_mod)
    device = _get_model_device(model) if use_torch else None
    eos_set = set(eos_ids)

    was_training = bool(getattr(model, "training", False))
    orig_padding_side = getattr(text_tok, "padding_side", None)
    model_cfg = getattr(model, "config", None)
    orig_use_cache = getattr(model_cfg, "use_cache", None) if model_cfg is not None else None

    if hasattr(text_tok, "padding_side"):
        try:
            text_tok.padding_side = "left"
        except (AttributeError, TypeError):
            pass
    if model_cfg is not None and orig_use_cache is not None:
        try:
            model_cfg.use_cache = True
        except (AttributeError, TypeError):
            pass

    eval_fn = getattr(model, "eval", None)
    if callable(eval_fn):
        eval_fn()

    outputs: list[tuple[str, int]] = []
    ctx = torch_mod.inference_mode() if torch_mod is not None else nullcontext()
    batch_size = 6
    try:
        with ctx:
            for start in range(0, len(formatted_prompts), batch_size):
                batch_prompts = list(formatted_prompts[start : start + batch_size])
                tok_kwargs: dict[str, Any] = {"padding": True}
                if use_torch:
                    tok_kwargs["return_tensors"] = "pt"
                encoded = text_tok(batch_prompts, **tok_kwargs)
                input_ids = encoded["input_ids"]
                attention_mask = encoded.get("attention_mask")
                if use_torch and device is not None:
                    input_ids = input_ids.to(device)
                    if attention_mask is not None:
                        attention_mask = attention_mask.to(device)

                if hasattr(input_ids, "shape"):
                    prompt_len = int(input_ids.shape[1])
                else:
                    prompt_len = len(input_ids[0]) if input_ids else 0

                gen_kwargs: dict[str, Any] = {
                    "input_ids": input_ids,
                    "max_new_tokens": int(max_new_tokens),
                    "do_sample": False,
                    "num_return_sequences": 1,
                    "eos_token_id": list(eos_ids),
                }
                if attention_mask is not None:
                    gen_kwargs["attention_mask"] = attention_mask
                if pad_token_id is not None:
                    gen_kwargs["pad_token_id"] = int(pad_token_id)

                if use_cuda:
                    torch_mod.cuda.synchronize()
                out_ids = model.generate(**gen_kwargs)
                if use_cuda:
                    torch_mod.cuda.synchronize()

                for row_idx in range(len(batch_prompts)):
                    full_seq = _to_id_list(out_ids[row_idx])
                    gen_ids = _trim_generated_ids(
                        full_seq[prompt_len:],
                        eos_ids=eos_set,
                        pad_token_id=pad_token_id,
                    )
                    decoded = str(text_tok.decode(gen_ids, skip_special_tokens=True))
                    outputs.append((decoded, len(gen_ids)))
    finally:
        if hasattr(text_tok, "padding_side"):
            try:
                text_tok.padding_side = orig_padding_side
            except (AttributeError, TypeError):
                pass
        if model_cfg is not None and orig_use_cache is not None:
            try:
                model_cfg.use_cache = orig_use_cache
            except (AttributeError, TypeError):
                pass
        train_fn = getattr(model, "train", None)
        if was_training and callable(train_fn):
            train_fn()
        _clear_cuda_cache(torch_mod)

    return outputs


def generate_fixed_val_traces(
    model: Any,
    tokenizer: Any,
    text_tok: Any,
    val_rows: Sequence[dict[str, Any]],
    *,
    max_new_tokens: int,
    eos_ids: list[int],
    pad_token_id: int | None,
    budget_tokens: int,
    lam: float,
    reasoning_effort: str = "low",
) -> list[dict[str, Any]]:
    """Generate and score greedy transcripts on the fixed validation prompts."""
    if not val_rows:
        return []
    tok = get_text_tokenizer(tokenizer) if text_tok is None else text_tok
    prompts = [str(row["prompt"]) for row in val_rows]
    generations = _generate_greedy_single(
        model,
        tok,
        prompts,
        max_new_tokens=max_new_tokens,
        eos_ids=eos_ids,
        pad_token_id=pad_token_id,
    )
    traces: list[dict[str, Any]] = []
    for row, (text, tok_count) in zip(val_rows, generations):
        task = str(row.get("task", "nhop"))
        gt = str(row["ground_truth"])
        rg_raw = row.get("rg_entry_json")
        rg_entry = json.loads(rg_raw) if isinstance(rg_raw, str) and rg_raw else row.get("rg_entry")
        reward, info = compute_reward(
            text=text,
            ground_truth=gt,
            token_count=tok_count,
            budget_tokens=budget_tokens,
            lam=lam,
            task=task,
            rg_entry=rg_entry,
        )
        traces.append(
            {
                "raw_text": text,
                "extracted_pred": info["pred"],
                "has_box": info["has_box"],
                "correct": info["correct"],
                "token_count": tok_count,
                "reward": reward,
                "budget_tokens": int(budget_tokens),
                "lam": float(lam),
            }
        )
    return traces


def _get_peak_vram_gib() -> float:
    torch_mod = _get_torch()
    if not _is_cuda_available(torch_mod):
        return 0.0
    max_alloc = getattr(torch_mod.cuda, "max_memory_allocated", None)
    if callable(max_alloc):
        return float(max_alloc() / (1024 ** 3))
    return 0.0


def _save_lora_adapter(model: Any, target_dir: Path) -> Path:
    """Save LoRA adapter weights ONLY (never merged base weights)."""
    target_dir.mkdir(parents=True, exist_ok=True)
    save_fn = getattr(model, "save_pretrained", None)
    if not callable(save_fn):
        raise RuntimeError(
            f"Model {type(model).__name__} does not expose save_pretrained()."
        )
    save_fn(str(target_dir))
    return target_dir


class GrpoTrainingMonitorCallback(_NoOpTrainerCallback):
    """Logs metrics.jsonl, Step-1 10-sample audit, fixed val samples, and LoRA adapters."""

    def __init__(
        self,
        *,
        cfg: RunConfig,
        reward_fn: BudgetScheduleReward,
        paths: dict[str, Path],
        tokenizer: Any,
        text_tok: Any,
        val_rows: Sequence[dict[str, Any]],
        eos_ids: list[int],
        pad_token_id: int | None,
        resumed_from_step: int = 0,
        verbose: bool = True,
    ) -> None:
        self.cfg = cfg
        self.reward_fn = reward_fn
        self.paths = paths
        self.tokenizer = tokenizer
        self.text_tok = text_tok
        self.val_rows = list(val_rows)
        self.eos_ids = list(eos_ids)
        self.pad_token_id = pad_token_id
        self.resumed_from_step = int(resumed_from_step)
        self.verbose = bool(verbose)

        self.metrics_logger = JsonlLogger(paths["metrics_path"])
        self.samples_logger = JsonlLogger(paths["samples_path"])
        tracker_prompts = [
            {
                "id": r.get("prompt_id", r.get("id")),
                "depth": r.get("depth"),
                "ground_truth": r.get("ground_truth"),
            }
            for r in self.val_rows
        ]
        self.val_tracker = FixedPromptTracker(tracker_prompts)

        self._step_t0: float | None = None
        self._window_step_secs: list[float] = []
        self._all_step_secs: list[float] = []
        self._window_rollouts: list[dict[str, Any]] = []
        self._window_losses: list[float] = []
        self._last_loss: float | None = None
        self._last_logged_step: int | None = None
        self._last_saved_step: int | None = None
        self._last_sampled_step: int | None = None
        self._did_step1_audit: bool = self.resumed_from_step >= 1
        self.step1_audit_records: list[dict[str, Any]] = []
        self.last_metrics: dict[str, Any] | None = None

    def _run_step1_audit(self, model: Any, rollouts: Sequence[dict[str, Any]]) -> None:
        records: list[dict[str, Any]] = []
        for rec in list(rollouts)[:_EYEBALL_AUDIT_COUNT]:
            records.append(
                {
                    "prompt_id": rec.get("prompt_id"),
                    "extracted_pred": rec.get("pred"),
                    "ground_truth": rec.get("ground_truth"),
                    "token_count": int(rec.get("token_count", 0)),
                    "reward": float(rec.get("reward", 0.0)),
                    "correct": bool(rec.get("correct", False)),
                    "has_box": bool(rec.get("has_box", False)),
                    "raw_text": str(rec.get("raw_text") or ""),
                }
            )

        needed = _EYEBALL_AUDIT_COUNT - len(records)
        if needed > 0 and model is not None and self.val_rows:
            supplement_rows = [
                self.val_rows[i % len(self.val_rows)] for i in range(needed)
            ]
            sup_traces = generate_fixed_val_traces(
                model,
                self.tokenizer,
                self.text_tok,
                supplement_rows,
                max_new_tokens=self.reward_fn.current_max_completion_length,
                eos_ids=self.eos_ids,
                pad_token_id=self.pad_token_id,
                budget_tokens=self.reward_fn.current_budget,
                lam=self.reward_fn.current_lam,
                reasoning_effort=self.cfg.reasoning_effort,
            )
            for row, trace in zip(supplement_rows, sup_traces):
                records.append(
                    {
                        "prompt_id": row.get("prompt_id", row.get("id")),
                        "extracted_pred": trace["extracted_pred"],
                        "ground_truth": row.get("ground_truth"),
                        "token_count": int(trace["token_count"]),
                        "reward": float(trace["reward"]),
                        "correct": bool(trace["correct"]),
                        "has_box": bool(trace["has_box"]),
                        "raw_text": str(trace["raw_text"]),
                    }
                )

        self.step1_audit_records = records
        audit_path = self.paths["run_dir"] / "step1_audit.json"
        atomic_write_json(audit_path, {"step": 1, "records": records})
        table = format_eyeball_audit_table(records)
        if self.verbose:
            print(table, flush=True)
        self._did_step1_audit = True

    def _emit_metrics(self, step: int) -> None:
        rollouts = self._window_rollouts
        if rollouts:
            rwds = np.asarray([float(r["reward"]) for r in rollouts], dtype=np.float64)
            accs = np.asarray([1.0 if r["correct"] else 0.0 for r in rollouts], dtype=np.float64)
            fmts = np.asarray([1.0 if r["has_box"] else 0.0 for r in rollouts], dtype=np.float64)
            toks = np.asarray([float(r["token_count"]) for r in rollouts], dtype=np.float64)
            mean_reward = float(np.mean(rwds))
            overall_reward_std = float(np.std(rwds))
            reward_std = compute_group_reward_std(rwds.tolist(), self.cfg.num_generations)
            accuracy = float(np.mean(accs))
            format_rate = float(np.mean(fmts))
            mean_tokens = float(np.mean(toks))
            p90_tokens = float(np.percentile(toks, 90))
        else:
            mean_reward = 0.0
            overall_reward_std = 0.0
            reward_std = 0.0
            accuracy = 0.0
            format_rate = 0.0
            mean_tokens = 0.0
            p90_tokens = 0.0

        sec_per_step = (
            float(np.mean(self._window_step_secs))
            if self._window_step_secs
            else 0.0
        )
        loss_val: float | None = (
            float(np.mean(self._window_losses))
            if self._window_losses
            else self._last_loss
        )
        peak_vram_gib = _get_peak_vram_gib()
        stage = self.reward_fn.current_stage
        lam = self.reward_fn.current_lam

        record: dict[str, Any] = {
            "step": int(step),
            "phase": stage.name,
            "budget_tokens": int(stage.budget_tokens),
            "current_budget": int(stage.budget_tokens),
            "lam": float(lam),
            "loss": loss_val,
            "mean_reward": mean_reward,
            "reward_std": reward_std,
            "overall_reward_std": overall_reward_std,
            "accuracy": accuracy,
            "format_rate": format_rate,
            "mean_tokens": mean_tokens,
            "p90_tokens": p90_tokens,
            "step_wall_sec": sec_per_step,
            "sec_per_step": sec_per_step,
            "peak_vram_gb": peak_vram_gib,
            "peak_vram_gib": peak_vram_gib,
            "num_loops": int(self.cfg.num_loops),
            "num_rollouts": len(rollouts),
        }
        log_metrics_step(self.metrics_logger, record)
        self.last_metrics = record
        self._last_logged_step = int(step)

        if self.verbose:
            loss_str = f"{loss_val:.4f}" if loss_val is not None else "n/a"
            print(
                f"[step {step:>4}/{self.cfg.max_steps}] {stage.name} "
                f"budget={stage.budget_tokens} lam={lam:.5f} | "
                f"loss={loss_str} rwd={mean_reward:.3f} rwd_std={reward_std:.3f} "
                f"acc={accuracy:.1%} fmt={format_rate:.1%} "
                f"tok={mean_tokens:.1f} (p90={p90_tokens:.1f}) | "
                f"{sec_per_step:.1f}s/step vram={peak_vram_gib:.2f}GiB",
                flush=True,
            )

        self._window_step_secs = []
        self._window_rollouts = []
        self._window_losses = []

    def _emit_val_samples(self, model: Any, step: int) -> None:
        if model is None or not self.val_rows:
            return
        traces = generate_fixed_val_traces(
            model,
            self.tokenizer,
            self.text_tok,
            self.val_rows,
            max_new_tokens=self.reward_fn.current_max_completion_length,
            eos_ids=self.eos_ids,
            pad_token_id=self.pad_token_id,
            budget_tokens=self.reward_fn.current_budget,
            lam=self.reward_fn.current_lam,
            reasoning_effort=self.cfg.reasoning_effort,
        )
        self.val_tracker.log_traces(step, traces, self.samples_logger)
        self._last_sampled_step = int(step)
        if self.verbose:
            val_acc = np.mean([1.0 if t["correct"] else 0.0 for t in traces])
            val_tok = np.mean([float(t["token_count"]) for t in traces])
            print(
                f"[step {step:>4}] Saved {len(traces)} fixed val transcripts "
                f"(val_acc={val_acc:.1%}, val_mean_tok={val_tok:.1f})",
                flush=True,
            )

    def _save_adapter_if_due(self, model: Any, step: int) -> None:
        if model is None or step <= 0 or self._last_saved_step == step:
            return
        save_dir = self.paths["adapters_dir"] / f"step_{step:04d}"
        _save_lora_adapter(model, save_dir)
        self._last_saved_step = int(step)
        if self.verbose:
            print(f"[step {step:>4}] Saved LoRA adapter -> {save_dir}", flush=True)

    def on_step_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        self._step_t0 = time.perf_counter()
        return control

    def on_log(
        self,
        args: Any,
        state: Any,
        control: Any,
        logs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        if logs and "loss" in logs and logs["loss"] is not None:
            try:
                loss_val = float(logs["loss"])
                if math.isfinite(loss_val):
                    self._last_loss = loss_val
                    self._window_losses.append(loss_val)
            except (TypeError, ValueError):
                pass
        return control

    def on_step_end(
        self,
        args: Any,
        state: Any,
        control: Any,
        model: Any = None,
        **kwargs: Any,
    ) -> Any:
        step = int(getattr(state, "global_step", 0))
        elapsed = 0.0
        if self._step_t0 is not None:
            elapsed = time.perf_counter() - self._step_t0
            self._window_step_secs.append(elapsed)
            self._all_step_secs.append(elapsed)
            self._step_t0 = None

        fresh = self.reward_fn.consume_history()
        if fresh:
            self._window_rollouts.extend(fresh)

        if not self._did_step1_audit and step >= 1:
            self._run_step1_audit(model, fresh)

        will_emit_metrics = (
            step > 0 and self.cfg.log_steps > 0 and step % self.cfg.log_steps == 0
        )
        if will_emit_metrics:
            self._emit_metrics(step)
        elif self.verbose and step > 0:
            stage = self.reward_fn.current_stage
            peak_vram_gib = _get_peak_vram_gib()
            if fresh:
                rwds = [float(r["reward"]) for r in fresh]
                r_mean = float(np.mean(rwds))
                r_std = compute_group_reward_std(rwds, self.cfg.num_generations)
                acc = float(np.mean([1.0 if r["correct"] else 0.0 for r in fresh]))
                toks = float(np.mean([float(r["token_count"]) for r in fresh]))
            else:
                r_mean = r_std = acc = toks = 0.0
            print(
                f"[step {step:>4}/{self.cfg.max_steps}] {stage.name} "
                f"wall={elapsed:.1f}s | rwd={r_mean:.3f} rwd_std={r_std:.3f} "
                f"acc={acc:.1%} tok={toks:.1f} | vram={peak_vram_gib:.2f}GiB",
                flush=True,
            )

        if (
            step > 0
            and self.cfg.sample_log_steps > 0
            and step % self.cfg.sample_log_steps == 0
        ):
            self._emit_val_samples(model, step)

        if step > 0 and self.cfg.save_steps > 0 and step % self.cfg.save_steps == 0:
            self._save_adapter_if_due(model, step)

        return control

    def on_train_end(
        self,
        args: Any,
        state: Any,
        control: Any,
        model: Any = None,
        **kwargs: Any,
    ) -> Any:
        step = int(getattr(state, "global_step", 0))
        fresh = self.reward_fn.consume_history()
        if fresh:
            self._window_rollouts.extend(fresh)
        if step > 0 and self._last_logged_step != step and (
            self._window_rollouts or self._window_step_secs
        ):
            self._emit_metrics(step)
        return control

    @property
    def mean_sec_per_step(self) -> float:
        if not self._all_step_secs:
            return 0.0
        return float(np.mean(self._all_step_secs))


def _wrap_as_hf_callback(cb: Any) -> Any:
    """Wrap a pure-Python callback as a transformers.TrainerCallback subclass lazily."""
    from transformers import TrainerCallback  # type: ignore[import-not-found]

    class _WrappedCallback(TrainerCallback):
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            return self._inner.on_train_begin(args, state, control, **kwargs)

        def on_step_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            return self._inner.on_step_begin(args, state, control, **kwargs)

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            return self._inner.on_step_end(args, state, control, **kwargs)

        def on_log(self, args: Any, state: Any, control: Any, logs: Any = None, **kwargs: Any) -> Any:
            return self._inner.on_log(args, state, control, logs=logs, **kwargs)

        def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            return self._inner.on_save(args, state, control, **kwargs)

        def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            return self._inner.on_train_end(args, state, control, **kwargs)

    return _WrappedCallback(cb)


def _load_adapter_weights_for_resume(model: Any, adapter_path: Path) -> Any:
    """Load LoRA adapter weights for fallback resume when no Trainer checkpoint exists."""
    load_adapter = getattr(model, "load_adapter", None)
    set_adapter = getattr(model, "set_adapter", None)
    if callable(load_adapter):
        load_adapter(str(adapter_path), adapter_name="default", is_trainable=True)
        if callable(set_adapter):
            set_adapter("default")
        return model
    from peft import PeftModel  # type: ignore[import-not-found]

    return PeftModel.from_pretrained(model, str(adapter_path), is_trainable=True)


def run_grpo_training(
    cfg: RunConfig,
    *,
    resume: bool = False,
    model: Any | None = None,
    tokenizer: Any | None = None,
    train_rows: Sequence[dict[str, Any]] | None = None,
    val_rows: Sequence[dict[str, Any]] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run Stage 2 QLoRA GRPO training (with Drive checkpointing, audit, and resume)."""
    seed_everything(cfg.seed)
    paths = prepare_run_dir(cfg.run_id, runs_root=cfg.runs_root)
    trainer_ckpt_dir = paths["run_dir"] / "trainer_checkpoints"
    audit_path = paths["run_dir"] / "step1_audit.json"

    checkpoint_info: dict[str, Any] | None = None
    resumed_from_step = 0

    if not resume:
        for stale in (paths["metrics_path"], paths["samples_path"], audit_path):
            if stale.exists():
                stale.unlink()
        if trainer_ckpt_dir.exists():
            shutil.rmtree(trainer_ckpt_dir)
    else:
        checkpoint_info = discover_latest_checkpoint(paths["run_dir"])
        if checkpoint_info is None:
            raise FileNotFoundError(
                f"resume=True requested for run_id={cfg.run_id!r}, "
                f"but no checkpoint found under {paths['run_dir']}."
            )
        resumed_from_step = int(checkpoint_info["step"])

    trainer_ckpt_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(paths["config_path"], cfg.to_dict())

    if model is None or tokenizer is None:
        # Prompts (~180 tok) + completions (<=320 tok) stay under ~550 tokens;
        # max_seq_length=1024 frees extra VRAM for Unsloth's 16-bit MoE expert cache.
        model, tokenizer = load_model_from_config(cfg, apply_lora=True, max_seq_length=1024)

    if checkpoint_info is not None and checkpoint_info["kind"] == "adapter":
        model = _load_adapter_weights_for_resume(model, checkpoint_info["path"])
        if verbose:
            print(
                f"[train_grpo] Loaded fallback LoRA adapter from {checkpoint_info['path']} "
                f"(step={resumed_from_step})",
                flush=True,
            )

    set_num_loops(model, cfg.num_loops)
    active_loops = get_num_loops(model)
    if active_loops != cfg.num_loops:
        raise RuntimeError(
            f"Loop count verification failed: expected {cfg.num_loops}, got {active_loops}."
        )

    text_tok, eos_ids, pad_token_id = configure_tokenizer_and_generation_eos(
        model, tokenizer, cfg.eos_token_ids
    )

    formatted_train, formatted_val = prepare_grpo_dataset_rows(
        cfg,
        tokenizer,
        train_rows=train_rows,
        val_rows=val_rows,
    )

    reward_fn = BudgetScheduleReward(
        stages=cfg.budget_stages or [],
        tokenizer=text_tok,
        initial_step=resumed_from_step,
        unconstrained=cfg.unconstrained,
        max_completion_length=None,
        pad_token_id=pad_token_id,
        eos_token_ids=eos_ids,
    )
    active_stage = restore_curriculum_for_step(reward_fn, resumed_from_step)

    if verbose:
        print(
            f"[train_grpo] run_id={cfg.run_id} | task={cfg.task} | L={active_loops} | "
            f"unconstrained={cfg.unconstrained} | resume={resume} (step={resumed_from_step}) | "
            f"max_steps={cfg.max_steps} | bs={cfg.per_device_train_batch_size}x{cfg.gradient_accumulation_steps} "
            f"(G={cfg.num_generations}) | lora={cfg.lora_target_modules} | "
            f"train_n={len(formatted_train)} | val_n={len(formatted_val)} | "
            f"depths={cfg.train_depths} | stage={active_stage.name} "
            f"(budget={active_stage.budget_tokens}, max_len={active_stage.max_completion_length}, "
            f"lam={reward_fn.current_lam:.5f}) | "
            f"eos={eos_ids} | pad={pad_token_id}",
            flush=True,
        )

    curriculum_cb = BudgetCurriculumCallback(reward_fn)
    monitor_cb = GrpoTrainingMonitorCallback(
        cfg=cfg,
        reward_fn=reward_fn,
        paths=paths,
        tokenizer=tokenizer,
        text_tok=text_tok,
        val_rows=formatted_val,
        eos_ids=eos_ids,
        pad_token_id=pad_token_id,
        resumed_from_step=resumed_from_step,
        verbose=verbose,
    )

    final_step = resumed_from_step
    if resumed_from_step < cfg.max_steps:
        from datasets import Dataset  # type: ignore[import-not-found]
        from trl import GRPOConfig, GRPOTrainer  # type: ignore[import-not-found]

        train_dataset = Dataset.from_list(formatted_train)
        grpo_kwargs = _filter_kwargs_for_callable(
            GRPOConfig,
            build_grpo_config_kwargs(
                cfg,
                trainer_ckpt_dir,
                eos_token_ids=eos_ids,
                pad_token_id=pad_token_id,
            ),
        )
        grpo_args = GRPOConfig(**grpo_kwargs)

        trainer_kwargs = _filter_kwargs_for_callable(
            GRPOTrainer.__init__,
            {
                "model": model,
                "processing_class": text_tok,
                "reward_funcs": [reward_fn],
                "args": grpo_args,
                "train_dataset": train_dataset,
                "callbacks": [
                    _wrap_as_hf_callback(curriculum_cb),
                    _wrap_as_hf_callback(monitor_cb),
                ],
            },
        )
        trainer = GRPOTrainer(**trainer_kwargs)
        curriculum_cb.bind_trainer(trainer)

        resume_arg: str | None = None
        if checkpoint_info is not None and checkpoint_info["kind"] == "trainer":
            resume_arg = str(checkpoint_info["path"])
            if verbose:
                print(
                    f"[train_grpo] Resuming GRPOTrainer from {resume_arg} "
                    f"(global_step={resumed_from_step}, phase={active_stage.name}, "
                    f"budget={active_stage.budget_tokens}, lam={reward_fn.current_lam:.5f})",
                    flush=True,
                )

        trainer.train(resume_from_checkpoint=resume_arg)
        final_step = int(getattr(getattr(trainer, "state", None), "global_step", cfg.max_steps))
    elif verbose:
        print(
            f"[train_grpo] Already at step {resumed_from_step} >= max_steps={cfg.max_steps}; "
            "skipping trainer.train().",
            flush=True,
        )

    final_loops = get_num_loops(model)
    if final_loops != cfg.num_loops:
        raise RuntimeError(
            f"Loop count drifted during training: expected {cfg.num_loops}, got {final_loops}."
        )

    final_adapter_dir = paths["adapters_dir"] / "final"
    _save_lora_adapter(model, final_adapter_dir)
    peak_vram_gib = _get_peak_vram_gib()
    if verbose:
        print(
            f"[train_grpo] Done. final_step={final_step} | "
            f"mean_sec_per_step={monitor_cb.mean_sec_per_step:.2f} | "
            f"peak_vram_gib={peak_vram_gib:.2f} | final_adapter={final_adapter_dir}",
            flush=True,
        )

    gc.collect()
    return {
        "paths": paths,
        "resumed_from_step": resumed_from_step,
        "final_step": final_step,
        "checkpoint_used": str(checkpoint_info["path"]) if checkpoint_info else None,
        "last_metrics": monitor_cb.last_metrics,
        "mean_sec_per_step": monitor_cb.mean_sec_per_step,
        "peak_vram_gib": peak_vram_gib,
        "step1_audit_records": monitor_cb.step1_audit_records,
    }


def _parse_int_list(raw: str | None) -> list[int] | None:
    if raw is None or not raw.strip():
        return None
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Stage 2 QLoRA GRPO training for inkling-latent-rl."
    )
    parser.add_argument("--run_id", type=str, default="R2_nhop_L3_squeezed")
    parser.add_argument("--num_loops", type=int, default=3)
    parser.add_argument("--task", type=str, choices=("nhop", "countdown"), default="nhop")
    parser.add_argument("--max_steps", type=int, default=90)
    parser.add_argument("--save_steps", type=int, default=15)
    parser.add_argument("--log_steps", type=int, default=10)
    parser.add_argument("--sample_log_steps", type=int, default=30)
    parser.add_argument("--unconstrained", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke_test", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs_root", type=str, default="runs")
    parser.add_argument(
        "--train_depths",
        type=str,
        default=None,
        help="Comma-separated Track A depths (default: 6,8,10,12 for nhop).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_cli_parser().parse_args(argv)
    train_data_path = (
        "data/track_a_train.jsonl" if args.task == "nhop" else "data/track_b_train.jsonl"
    )
    val_data_path = (
        "data/track_a_val.jsonl" if args.task == "nhop" else "data/track_b_val.jsonl"
    )

    if args.smoke_test:
        max_steps = 10
        save_steps = 10
        log_steps = 5
        sample_log_steps = 10
    else:
        max_steps = args.max_steps
        save_steps = args.save_steps
        log_steps = args.log_steps
        sample_log_steps = args.sample_log_steps

    parsed_depths = _parse_int_list(args.train_depths)
    cfg = RunConfig(
        run_id=args.run_id,
        task=args.task,
        num_loops=args.num_loops,
        unconstrained=args.unconstrained,
        seed=args.seed,
        train_data_path=train_data_path,
        val_data_path=val_data_path,
        runs_root=args.runs_root,
        train_depths=parsed_depths if args.task == "nhop" else None,
        max_steps=max_steps,
        save_steps=save_steps,
        log_steps=log_steps,
        sample_log_steps=sample_log_steps,
    )
    run_grpo_training(cfg, resume=args.resume)


if __name__ == "__main__":
    main()
