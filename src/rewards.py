"""Boxed extraction, Track A/B verifiers, anti-collapse reward, and curriculum hook."""

from __future__ import annotations

import ast
from collections import Counter
from fractions import Fraction
import json
import re
from typing import Any, Sequence

from src.config import BudgetStage, compute_ramp_lam

_LATEX_WRAPPER_RE = re.compile(r"\\(?:text|mathrm|mathbf|textbf)\{([^{}]*)\}")
_BOXED_TOKEN = r"\boxed{"


def extract_boxed(text: str) -> str | None:
    """Return the LAST balanced \\boxed{...} content, stripped, or None."""
    if not isinstance(text, str) or not text:
        return None

    last_content: str | None = None
    search_start = 0

    while True:
        idx = text.find(_BOXED_TOKEN, search_start)
        if idx == -1:
            break
        brace_start = idx + len(_BOXED_TOKEN) - 1  # points to '{'
        depth = 0
        pos = brace_start
        while pos < len(text):
            ch = text[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[brace_start + 1 : pos].strip()
                    if candidate:
                        last_content = candidate
                    search_start = pos + 1
                    break
            pos += 1
        else:
            # Unclosed \boxed{ — stop searching further
            break

    return last_content


def strip_latex_wrappers(text: str) -> str:
    """Strip surrounding $ delimiters and unwrap common LaTeX text wrappers."""
    cleaned = text.strip()
    if len(cleaned) >= 2 and cleaned[0] == "$" and cleaned[-1] == "$":
        cleaned = cleaned[1:-1].strip()
    while True:
        updated = _LATEX_WRAPPER_RE.sub(r"\1", cleaned)
        if updated == cleaned:
            break
        cleaned = updated
    return cleaned.strip()


def verify_nhop(pred: str, ground_truth: str) -> bool:
    """Exact node-ID verifier for Track A (N-hop pointer chasing)."""
    if not isinstance(pred, str) or not isinstance(ground_truth, str):
        return False
    return strip_latex_wrappers(pred) == ground_truth.strip()


def _normalize_countdown_expr(expr: str) -> str:
    """Normalize LaTeX/Unicode arithmetic operators into standard Python syntax."""
    normalized = strip_latex_wrappers(expr)
    replacements = (
        ("\\times", "*"),
        ("\\cdot", "*"),
        ("\\div", "/"),
        ("×", "*"),
        ("÷", "/"),
        ("−", "-"),
        ("\\left(", "("),
        ("\\right)", ")"),
        ("\\left[", "("),
        ("\\right]", ")"),
    )
    for old, new in replacements:
        normalized = normalized.replace(old, new)
    return normalized.strip()


def _eval_countdown_ast(node: ast.AST, used_numbers: list[int]) -> Fraction:
    """Safely evaluate a restricted arithmetic AST using exact Fraction math."""
    if isinstance(node, ast.Expression):
        return _eval_countdown_ast(node.body, used_numbers)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, int):
            raise ValueError(f"Only integer literals are allowed, got {node.value!r}")
        used_numbers.append(node.value)
        return Fraction(node.value)

    if isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, (ast.UAdd, ast.USub)):
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        # Handle reasoning-gym / SymPy reordered forms like "-16 + 48 + ..."
        val = _eval_countdown_ast(node.operand, used_numbers)
        return val if isinstance(node.op, ast.UAdd) else -val

    if isinstance(node, ast.BinOp):
        left = _eval_countdown_ast(node.left, used_numbers)
        right = _eval_countdown_ast(node.right, used_numbers)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise ZeroDivisionError("Division by zero in Countdown expression.")
            return left / right
        raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")

    raise ValueError(f"Disallowed AST node: {type(node).__name__}")


def verify_countdown(pred: str, rg_entry: dict[str, Any]) -> bool:
    """Safe algorithmic verifier for Track B (Countdown).

    Checks:
      1. Expression contains no '=' sign.
      2. Parses strictly to arithmetic AST (+, -, *, /, unary +/-, integer literals).
      3. Uses the exact multiset of source numbers in rg_entry['numbers'].
      4. Evaluates exactly to rg_entry['target'] via rational (Fraction) arithmetic.
    """
    if not isinstance(pred, str) or not isinstance(rg_entry, dict):
        return False
    source_numbers = rg_entry.get("numbers")
    target = rg_entry.get("target")
    if source_numbers is None or target is None:
        return False

    expr = _normalize_countdown_expr(pred)
    if not expr or "=" in expr:
        return False

    try:
        tree = ast.parse(expr, mode="eval")
        used_numbers: list[int] = []
        value = _eval_countdown_ast(tree, used_numbers)
    except (SyntaxError, ValueError, ZeroDivisionError, RecursionError):
        return False

    if Counter(used_numbers) != Counter(int(x) for x in source_numbers):
        return False
    return value == Fraction(int(target))


def verify_countdown_with_rg(pred: str, rg_entry: dict[str, Any]) -> float:
    """Cross-check helper wrapping reasoning-gym's native Countdown score_answer."""
    import reasoning_gym

    expr = _normalize_countdown_expr(pred)
    dataset = reasoning_gym.create_dataset("countdown", size=1, seed=0)
    entry = {"metadata": {"numbers": rg_entry["numbers"], "target": rg_entry["target"]}}
    return float(dataset.score_answer(answer=expr, entry=entry))


def verify_answer(
    pred: str,
    task: str,
    ground_truth: str,
    rg_entry: dict[str, Any] | None = None,
) -> bool:
    """Dispatch answer verification based on task type."""
    if task == "nhop":
        return verify_nhop(pred, ground_truth)
    if task == "countdown":
        if rg_entry is None:
            raise ValueError("rg_entry is required for countdown verification.")
        return verify_countdown(pred, rg_entry)
    raise ValueError(f"Unknown task {task!r}.")


def count_tokens(
    text: str,
    tokenizer: Any | None = None,
    token_ids: Sequence[int] | None = None,
) -> int:
    """Count completion tokens using token_ids or the active model tokenizer."""
    if token_ids is not None:
        return len(token_ids)
    if tokenizer is None:
        raise ValueError(
            "Either token_ids or tokenizer must be provided to count_tokens()."
        )
    encoded = tokenizer.encode(text, add_special_tokens=False)
    return len(encoded)


def compute_reward(
    text: str,
    ground_truth: str,
    token_count: int,
    budget_tokens: int,
    lam: float,
    task: str = "nhop",
    rg_entry: dict[str, Any] | None = None,
) -> tuple[float, dict[str, Any]]:
    """Exact anti-collapse piecewise reward (AGENTS.md §4.2).

    - No valid \\boxed{} extracted:                reward = 0.0
    - Valid \\boxed{} extracted, wrong answer:     reward = 0.1
    - Correct answer:
          excess  = max(0, token_count - budget_tokens)
          penalty = min(0.5, lam * excess)
          reward  = 1.0 - penalty                 # strictly in [0.5, 1.0]
    """
    pred = extract_boxed(text)
    if pred is None:
        return 0.0, {
            "pred": None,
            "correct": False,
            "has_box": False,
            "token_count": token_count,
            "penalty": 0.0,
        }

    correct = verify_answer(
        pred=pred,
        task=task,
        ground_truth=ground_truth,
        rg_entry=rg_entry,
    )
    if not correct:
        return 0.1, {
            "pred": pred,
            "correct": False,
            "has_box": True,
            "token_count": token_count,
            "penalty": 0.0,
        }

    excess = max(0, token_count - budget_tokens)
    penalty = min(0.5, lam * excess)
    reward = 1.0 - penalty
    return reward, {
        "pred": pred,
        "correct": True,
        "has_box": True,
        "token_count": token_count,
        "penalty": penalty,
    }


def _completion_to_text(completion: Any) -> str:
    """Extract raw string from either a string completion or TRL chat message list."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict) and "content" in last:
            return str(last["content"])
        return str(last)
    return str(completion)


def _trim_completion_ids(
    token_ids: Sequence[int],
    *,
    eos_token_ids: set[int] | None = None,
    pad_token_id: int | None = None,
) -> list[int]:
    """Trim completion IDs at the first EOS token and strip leading/trailing pad tokens."""
    trimmed: list[int] = []
    for raw_id in token_ids:
        tid = int(raw_id)
        if eos_token_ids is not None and tid in eos_token_ids:
            break
        trimmed.append(tid)
    if pad_token_id is not None:
        while trimmed and trimmed[0] == pad_token_id:
            trimmed.pop(0)
        while trimmed and trimmed[-1] == pad_token_id:
            trimmed.pop()
    return trimmed


class BudgetScheduleReward:
    """Stateful TRL-compatible GRPO reward callable updated by BudgetCurriculumCallback."""

    __name__ = "BudgetScheduleReward"

    def __init__(
        self,
        stages: Sequence[BudgetStage],
        tokenizer: Any | None = None,
        initial_step: int = 0,
        *,
        unconstrained: bool = False,
        max_completion_length: int | None = None,
        pad_token_id: int | None = None,
        eos_token_ids: Sequence[int] | set[int] | None = None,
    ) -> None:
        if not stages:
            raise ValueError("BudgetScheduleReward requires at least one BudgetStage.")
        self.stages: list[BudgetStage] = list(stages)
        self.tokenizer = tokenizer
        self.unconstrained: bool = bool(unconstrained)
        self.max_completion_length: int | None = (
            int(max_completion_length) if max_completion_length is not None else None
        )
        self.pad_token_id: int | None = (
            int(pad_token_id) if pad_token_id is not None else None
        )
        self.eos_token_ids: set[int] | None = (
            {int(x) for x in eos_token_ids} if eos_token_ids is not None else None
        )
        self.current_step: int = int(initial_step)
        self.current_stage: BudgetStage = self._resolve_stage(self.current_step)
        self.last_infos: list[dict[str, Any]] = []
        self._history: list[dict[str, Any]] = []

    def _resolve_stage(self, step: int) -> BudgetStage:
        if step < 0:
            raise ValueError(f"step must be >= 0, got {step}.")
        for stage in self.stages:
            if stage.contains(step):
                return stage
        if step > self.stages[-1].end_step:
            return self.stages[-1]
        return self.stages[0]

    def resolve_lam(self, stage: BudgetStage | None = None) -> float:
        """Return effective penalty slope for a stage (dynamic ramp when unconstrained=False)."""
        active = self.current_stage if stage is None else stage
        if self.unconstrained:
            return 0.0
        max_len = (
            self.max_completion_length
            if self.max_completion_length is not None
            else active.max_completion_length
        )
        if active.lam is None:
            return compute_ramp_lam(active.budget_tokens, max_len)
        default_stage_slope = compute_ramp_lam(
            active.budget_tokens, active.max_completion_length
        )
        if (
            self.max_completion_length is not None
            and abs(float(active.lam) - default_stage_slope) < 1e-12
        ):
            return compute_ramp_lam(active.budget_tokens, max_len)
        return float(active.lam)

    @property
    def current_budget(self) -> int:
        return int(self.current_stage.budget_tokens)

    @property
    def current_lam(self) -> float:
        return self.resolve_lam(self.current_stage)

    @property
    def current_phase(self) -> str:
        return self.current_stage.name

    @property
    def current_max_completion_length(self) -> int:
        if self.max_completion_length is not None:
            return self.max_completion_length
        return int(self.current_stage.max_completion_length)

    def update_step(self, step: int) -> BudgetStage:
        """Advance curriculum state to the stage matching global_step."""
        self.current_step = int(step)
        self.current_stage = self._resolve_stage(self.current_step)
        return self.current_stage

    def consume_history(self) -> list[dict[str, Any]]:
        """Return and clear rollout records accumulated since the previous call."""
        records = self._history
        self._history = []
        return records

    def __call__(
        self,
        completions: Sequence[Any],
        ground_truth: Sequence[str],
        task: Sequence[str] | str = "nhop",
        rg_entry: Sequence[dict[str, Any] | None] | None = None,
        rg_entry_json: Sequence[str | None] | None = None,
        prompt_id: Sequence[str | None] | None = None,
        completion_ids: Sequence[Sequence[int]] | None = None,
        **kwargs: Any,
    ) -> list[float]:
        n = len(completions)
        if len(ground_truth) != n:
            raise ValueError(
                f"ground_truth length ({len(ground_truth)}) != completions length ({n})."
            )
        tasks = [task] * n if isinstance(task, str) else list(task)
        if rg_entry is not None:
            entries: list[dict[str, Any] | None] = list(rg_entry)
        elif rg_entry_json is not None:
            entries = [
                json.loads(raw) if raw else None for raw in rg_entry_json
            ]
        else:
            entries = [None] * n
        prompt_ids: list[str | None] = (
            list(prompt_id) if prompt_id is not None else [None] * n
        )

        stage = self.current_stage
        budget_tokens = int(stage.budget_tokens)
        lam = self.resolve_lam(stage)

        rewards: list[float] = []
        infos: list[dict[str, Any]] = []
        for idx in range(n):
            text = _completion_to_text(completions[idx])
            tok_ids: Sequence[int] | None = None
            if completion_ids is not None:
                raw_ids = completion_ids[idx]
                if self.eos_token_ids is not None or self.pad_token_id is not None:
                    tok_ids = _trim_completion_ids(
                        raw_ids,
                        eos_token_ids=self.eos_token_ids,
                        pad_token_id=self.pad_token_id,
                    )
                else:
                    tok_ids = raw_ids
            tok_count = count_tokens(text, tokenizer=self.tokenizer, token_ids=tok_ids)
            reward, info = compute_reward(
                text=text,
                ground_truth=ground_truth[idx],
                token_count=tok_count,
                budget_tokens=budget_tokens,
                lam=lam,
                task=tasks[idx],
                rg_entry=entries[idx],
            )
            enriched = {
                **info,
                "reward": reward,
                "ground_truth": ground_truth[idx],
                "prompt_id": prompt_ids[idx],
                "raw_text": text,
                "budget_tokens": budget_tokens,
                "lam": lam,
                "phase": stage.name,
            }
            rewards.append(reward)
            infos.append(enriched)

        self.last_infos = infos
        self._history.extend(infos)
        return rewards


class _NoOpTrainerCallback:
    """Pure-Python TrainerCallback-compatible base class (zero top-level transformers import)."""

    def on_init_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        return control

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        return control

    def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        return control

    def on_epoch_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        return control

    def on_epoch_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        return control

    def on_step_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        return control

    def on_substep_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        return control

    def on_pre_optimizer_step(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        return control

    def on_optimizer_step(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        return control

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        return control

    def on_evaluate(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        return control

    def on_predict(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        return control

    def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        return control

    def on_log(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        return control

    def on_prediction_step(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        return control


class BudgetCurriculumCallback(_NoOpTrainerCallback):
    """Callback that keeps BudgetScheduleReward and GRPOTrainer generation caps in sync."""

    def __init__(self, reward_fn: BudgetScheduleReward, trainer: Any | None = None) -> None:
        self.reward_fn = reward_fn
        self._trainer: Any | None = trainer

    def bind_trainer(self, trainer: Any) -> None:
        """Bind the active GRPOTrainer so phase max_completion_length caps apply to generation."""
        self._trainer = trainer

    def _sync(self, args: Any, state: Any) -> None:
        step = int(getattr(state, "global_step", 0))
        stage = self.reward_fn.update_step(step)
        stage_max_len = int(stage.max_completion_length)
        if args is not None and hasattr(args, "max_completion_length"):
            args.max_completion_length = stage_max_len
        self.reward_fn.max_completion_length = stage_max_len
        if self._trainer is not None:
            if hasattr(self._trainer, "max_completion_length"):
                self._trainer.max_completion_length = stage_max_len
            gen_cfg = getattr(self._trainer, "generation_config", None)
            if gen_cfg is not None and hasattr(gen_cfg, "max_new_tokens"):
                gen_cfg.max_new_tokens = stage_max_len

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        self._sync(args, state)
        return control

    def on_step_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        self._sync(args, state)
        return control
