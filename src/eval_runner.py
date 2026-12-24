"""Zero-shot and post-RL evaluation runner for inkling-latent-rl.

CPU-safe module: zero top-level imports of ``torch``, ``unsloth``, ``trl``,
or ``transformers``. GPU libraries are lazy-imported inside helper functions.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from contextlib import nullcontext
import gc
import inspect
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from src.config import EvalConfig
from src.logging_utils import (
    JsonlLogger,
    atomic_write_json,
    find_latest_adapter_checkpoint,
    prepare_run_dir,
    seed_everything,
)
from src.model_loader import get_num_loops, get_text_tokenizer, set_num_loops
from src.rewards import compute_reward, extract_boxed, verify_answer
from src.tasks import load_jsonl

INKLING_PAD_TOKEN_ID: int = 199999
EXCLUDED_EOS_TOKEN_IDS: frozenset[int] = frozenset({200010})  # <|end_message|>
MAX_CONCURRENT_SAMPLE_SEQUENCES: int = 8


def _get_torch() -> Any | None:
    """Lazily import torch if available, returning None otherwise."""
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return None
    return torch


def _is_cuda_available(torch_mod: Any | None) -> bool:
    if torch_mod is None:
        return False
    cuda = getattr(torch_mod, "cuda", None)
    is_avail = getattr(cuda, "is_available", None)
    if not callable(is_avail):
        return False
    return bool(is_avail())


def _is_torch_module(model: Any, torch_mod: Any | None) -> bool:
    if torch_mod is None:
        return False
    nn_mod = getattr(torch_mod, "nn", None)
    module_cls = getattr(nn_mod, "Module", None)
    if module_cls is None:
        return False
    return isinstance(model, module_cls)


def _get_model_device(model: Any) -> Any | None:
    device = getattr(model, "device", None)
    if device is not None:
        return device
    params_fn = getattr(model, "parameters", None)
    if callable(params_fn):
        try:
            first = next(iter(params_fn()))
            return getattr(first, "device", None)
        except StopIteration:
            return None
    return None


def _resolve_eos_token_ids(tokenizer: Any, text_tok: Any, model: Any) -> list[int]:
    """Collect EOS token IDs from tokenizer, processor, and configs, excluding 200010."""
    candidates: list[Any] = [
        getattr(text_tok, "eos_token_id", None),
        getattr(tokenizer, "eos_token_id", None),
    ]
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None:
        candidates.append(getattr(gen_cfg, "eos_token_id", None))
    model_cfg = getattr(model, "config", None)
    if model_cfg is not None:
        candidates.append(getattr(model_cfg, "eos_token_id", None))
        text_cfg = getattr(model_cfg, "text_config", None)
        if text_cfg is not None:
            candidates.append(getattr(text_cfg, "eos_token_id", None))

    eos_ids: list[int] = []
    for raw in candidates:
        if isinstance(raw, int) and not isinstance(raw, bool):
            if raw not in EXCLUDED_EOS_TOKEN_IDS and raw not in eos_ids:
                eos_ids.append(raw)
        elif isinstance(raw, (list, tuple)):
            for item in raw:
                if (
                    isinstance(item, int)
                    and not isinstance(item, bool)
                    and item not in EXCLUDED_EOS_TOKEN_IDS
                    and item not in eos_ids
                ):
                    eos_ids.append(item)
    return eos_ids


def _resolve_chat_template_owner(tokenizer: Any, text_tok: Any) -> Any | None:
    """Return whichever of text_tok or outer processor carries a non-empty chat_template."""
    for candidate in (text_tok, tokenizer):
        if candidate is None:
            continue
        if getattr(candidate, "chat_template", None) and callable(
            getattr(candidate, "apply_chat_template", None)
        ):
            return candidate
    return None


def _ensure_pad_token_id(text_tok: Any, eos_ids: list[int]) -> int:
    """Return pad_token_id, falling back to 199999 (if in vocab) or first EOS token ID."""
    pad_id = getattr(text_tok, "pad_token_id", None)
    if isinstance(pad_id, int) and not isinstance(pad_id, bool):
        return pad_id

    vocab_size = getattr(text_tok, "vocab_size", None)
    has_inkling_pad = (
        INKLING_PAD_TOKEN_ID in eos_ids
        or (isinstance(vocab_size, int) and not isinstance(vocab_size, bool) and vocab_size > INKLING_PAD_TOKEN_ID)
    )
    if has_inkling_pad:
        fallback_id = INKLING_PAD_TOKEN_ID
    elif eos_ids:
        fallback_id = eos_ids[0]
    else:
        fallback_id = INKLING_PAD_TOKEN_ID

    try:
        text_tok.pad_token_id = fallback_id
    except (AttributeError, TypeError):
        pass
    if getattr(text_tok, "pad_token", None) is None:
        pad_tok: Any = None
        convert_fn = getattr(text_tok, "convert_ids_to_tokens", None)
        if callable(convert_fn):
            try:
                pad_tok = convert_fn(fallback_id)
            except Exception:
                pad_tok = None
        if pad_tok is None and eos_ids and fallback_id == eos_ids[0]:
            pad_tok = getattr(text_tok, "eos_token", None)
        if pad_tok is not None:
            try:
                text_tok.pad_token = pad_tok
            except (AttributeError, TypeError):
                pass
    return fallback_id


def _apply_chat_template_accepts_reasoning_effort(apply_fn: Any) -> bool:
    """Return True if apply_chat_template accepts reasoning_effort or **kwargs."""
    try:
        sig = inspect.signature(apply_fn)
    except (TypeError, ValueError):
        return True
    for name, param in sig.parameters.items():
        if name == "reasoning_effort":
            return True
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False


def _format_prompt(
    row: dict[str, Any],
    tokenizer: Any,
    text_tok: Any,
    use_chat_template: bool,
    reasoning_effort: str | None = "low",
) -> str:
    prompt = str(row["prompt"])
    if use_chat_template:
        owner = _resolve_chat_template_owner(tokenizer, text_tok)
        if owner is not None:
            messages = [{"role": "user", "content": prompt}]
            base_kwargs: dict[str, Any] = {
                "tokenize": False,
                "add_generation_prompt": True,
            }
            if reasoning_effort is not None and _apply_chat_template_accepts_reasoning_effort(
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
    return prompt


def _to_id_list(seq: Any) -> list[int]:
    detach = getattr(seq, "detach", None)
    if callable(detach):
        seq = detach()
    cpu = getattr(seq, "cpu", None)
    if callable(cpu):
        seq = cpu()
    tolist = getattr(seq, "tolist", None)
    if callable(tolist):
        return [int(x) for x in tolist()]
    return [int(x) for x in seq]


def _trim_generated_ids(
    token_ids: list[int],
    eos_ids: set[int],
    pad_token_id: int | None,
) -> list[int]:
    trimmed: list[int] = []
    for tok_id in token_ids:
        if tok_id in eos_ids:
            break
        trimmed.append(tok_id)
    if pad_token_id is not None:
        while trimmed and trimmed[0] == pad_token_id:
            trimmed.pop(0)
        while trimmed and trimmed[-1] == pad_token_id:
            trimmed.pop()
    return trimmed


def _clear_cuda_cache(torch_mod: Any | None) -> None:
    gc.collect()
    if _is_cuda_available(torch_mod):
        empty_cache = getattr(torch_mod.cuda, "empty_cache", None)
        if callable(empty_cache):
            empty_cache()


def compute_pass_at_k(num_samples: int, num_correct: int, k: int) -> float:
    """Compute the unbiased pass@k estimator (Chen et al., 2021)."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}.")
    if num_samples < k:
        raise ValueError(
            f"num_samples ({num_samples}) must be >= k ({k})."
        )
    if num_correct < 0 or num_correct > num_samples:
        raise ValueError(
            f"num_correct ({num_correct}) must be in [0, {num_samples}]."
        )
    if num_correct == 0:
        return 0.0
    if num_samples - num_correct < k:
        return 1.0
    return float(1.0 - math.comb(num_samples - num_correct, k) / math.comb(num_samples, k))


def evaluate_sft_gate(
    metrics_rows: Sequence[dict[str, Any]],
    *,
    medium_depths: Sequence[int] = (4, 6, 8),
    min_pass_at_k: float = 0.20,
    min_format_rate: float = 0.80,
    reference_loops: int | None = None,
) -> dict[str, Any]:
    """Evaluate the Phase 3 SFT cold-start decision gate on medium depths.

    Skips SFT iff at the reference loop count, problem-weighted ``pass@k`` >=
    ``min_pass_at_k`` AND ``format_rate`` >= ``min_format_rate`` across
    ``medium_depths`` (default ``d in {4, 6, 8}``).
    """
    if not metrics_rows:
        raise ValueError("metrics_rows must be non-empty to evaluate SFT gate.")

    medium_set = {int(d) for d in medium_depths}
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in metrics_rows:
        depth = int(row["depth"])
        if depth in medium_set:
            grouped[int(row["num_loops"])].append(row)

    if not grouped:
        raise ValueError(
            f"No metric rows matched medium_depths={sorted(medium_set)}."
        )

    per_loop: dict[str, dict[str, Any]] = {}
    for loops in sorted(grouped):
        subset = grouped[loops]
        total_n = sum(int(r.get("num_problems", 1)) for r in subset)
        if total_n <= 0:
            raise ValueError(f"Non-positive problem count for num_loops={loops}.")

        def _wavg(key: str) -> float:
            return float(
                sum(float(r.get(key, 0.0)) * int(r.get("num_problems", 1)) for r in subset)
                / total_n
            )

        pass_at_k = _wavg("pass_at_k")
        format_rate = _wavg("format_rate")
        pass_at_1 = _wavg("pass_at_1")
        reward_std = _wavg("mean_group_reward_std")

        passes_pak = pass_at_k >= min_pass_at_k
        passes_fmt = format_rate >= min_format_rate
        needs_sft = not (passes_pak and passes_fmt)

        per_loop[str(loops)] = {
            "num_loops": loops,
            "num_problems": total_n,
            "medium_pass_at_1": pass_at_1,
            "medium_pass_at_k": pass_at_k,
            "medium_format_rate": format_rate,
            "medium_reward_std": reward_std,
            "passes_pass_at_k": passes_pak,
            "passes_format_rate": passes_fmt,
            "needs_sft": needs_sft,
        }

    available_loops = sorted(grouped.keys())
    if reference_loops is not None:
        if reference_loops not in grouped:
            raise ValueError(
                f"reference_loops={reference_loops} not present in metrics "
                f"(available: {available_loops})."
            )
        ref_loop = int(reference_loops)
    elif 3 in grouped:
        ref_loop = 3
    else:
        ref_loop = max(available_loops)

    ref_stats = per_loop[str(ref_loop)]
    passes_pak = bool(ref_stats["passes_pass_at_k"])
    passes_fmt = bool(ref_stats["passes_format_rate"])
    needs_sft = bool(ref_stats["needs_sft"])
    decision = "RUN_SFT" if needs_sft else "SKIP_SFT"

    if not needs_sft:
        reason = (
            f"At L={ref_loop}, medium-depth pass@k={ref_stats['medium_pass_at_k']:.1%} "
            f">= {min_pass_at_k:.0%} and format_rate={ref_stats['medium_format_rate']:.1%} "
            f">= {min_format_rate:.0%}."
        )
    else:
        reasons: list[str] = []
        if not passes_pak:
            reasons.append(
                f"pass@k={ref_stats['medium_pass_at_k']:.1%} < {min_pass_at_k:.0%}"
            )
        if not passes_fmt:
            reasons.append(
                f"format_rate={ref_stats['medium_format_rate']:.1%} < {min_format_rate:.0%}"
            )
        reason = f"At L={ref_loop}, medium-depth " + " and ".join(reasons) + "."

    return {
        "reference_loop": ref_loop,
        "medium_depths": sorted(medium_set),
        "min_pass_at_k": min_pass_at_k,
        "min_format_rate": min_format_rate,
        "medium_pass_at_k": ref_stats["medium_pass_at_k"],
        "medium_format_rate": ref_stats["medium_format_rate"],
        "medium_reward_std": ref_stats["medium_reward_std"],
        "passes_pass_at_k": passes_pak,
        "passes_format_rate": passes_fmt,
        "needs_sft": needs_sft,
        "decision": decision,
        "reason": reason,
        "per_loop": per_loop,
    }


def format_summary_table(
    metrics_rows: Sequence[dict[str, Any]],
    gate_result: dict[str, Any] | None = None,
) -> str:
    """Render an aligned calibration table plus optional SFT decision gate summary."""
    pass_k = int(metrics_rows[0].get("pass_k", 4)) if metrics_rows else 4
    pass_k_col = f"Pass@{pass_k}"

    header = (
        f"{'L':>2} | {'Depth':>5} | {'N':>4} | {'Pass@1':>7} | {pass_k_col:>7} | "
        f"{'Boxed%':>7} | {'MeanTok':>7} | {'P90Tok':>6} | {'ms/prob':>8} | "
        f"{'RwdStd':>6} | {'VRAM(GiB)':>9}"
    )
    sep = "-" * len(header)
    lines = [header, sep]

    sorted_rows = sorted(
        metrics_rows, key=lambda r: (int(r["num_loops"]), int(r["depth"]))
    )
    for row in sorted_rows:
        lines.append(
            f"{int(row['num_loops']):>2} | "
            f"{int(row['depth']):>5} | "
            f"{int(row.get('num_problems', 0)):>4} | "
            f"{100.0 * float(row.get('pass_at_1', 0.0)):>6.1f}% | "
            f"{100.0 * float(row.get('pass_at_k', 0.0)):>6.1f}% | "
            f"{100.0 * float(row.get('format_rate', 0.0)):>6.1f}% | "
            f"{float(row.get('mean_tokens', 0.0)):>7.1f} | "
            f"{float(row.get('p90_tokens', 0.0)):>6.1f} | "
            f"{float(row.get('latency_ms_per_problem', 0.0)):>8.1f} | "
            f"{float(row.get('mean_group_reward_std', 0.0)):>6.3f} | "
            f"{float(row.get('peak_vram_gb', 0.0)):>9.2f}"
        )

    if gate_result is not None:
        depths_str = ", ".join(str(d) for d in gate_result["medium_depths"])
        lines.append("")
        lines.append(f"=== SFT Decision Gate (d in {{{depths_str}}}) ===")
        for key in sorted(gate_result["per_loop"], key=lambda k: int(k)):
            stats = gate_result["per_loop"][key]
            status = "RUN_SFT" if stats["needs_sft"] else "SKIP_SFT"
            lines.append(
                f"  L={stats['num_loops']}: {pass_k_col}={100.0 * stats['medium_pass_at_k']:.1f}%, "
                f"format_rate={100.0 * stats['medium_format_rate']:.1f}%, "
                f"reward_std={stats['medium_reward_std']:.3f} -> {status}"
            )
        lines.append(
            f"Decision (ref L={gate_result['reference_loop']}): "
            f"{gate_result['decision']} — {gate_result['reason']}"
        )

    return "\n".join(lines)


def format_kv_latency_check(
    metrics_rows: Sequence[dict[str, Any]],
    loop_counts: Sequence[int] = (1, 3, 5),
) -> str:
    """Format a 1-line KV-cache decode latency comparison across loop counts."""
    by_loop: dict[int, list[float]] = defaultdict(list)
    for row in metrics_rows:
        if "num_loops" in row and "ms_per_token" in row:
            by_loop[int(row["num_loops"])].append(float(row["ms_per_token"]))

    ordered_loops = [int(L) for L in loop_counts]
    means: dict[int, float] = {
        L: float(np.mean(by_loop[L])) for L in ordered_loops if by_loop.get(L)
    }
    parts = [
        f"L={L} {means[L]:.1f} ms/tok" if L in means else f"L={L} N/A"
        for L in ordered_loops
    ]
    expr = " < ".join(f"ms/tok(L={L})" for L in ordered_loops)
    if all(L in means for L in ordered_loops) and len(ordered_loops) >= 2:
        is_monotonic = all(
            means[ordered_loops[i]] < means[ordered_loops[i + 1]]
            for i in range(len(ordered_loops) - 1)
        )
        verdict = "PASS" if is_monotonic else "FAIL"
    else:
        verdict = "INCOMPLETE"
    return f"KV-cache decode latency: {' | '.join(parts)} | {expr}: {verdict}"


def _generate_grouped(
    model: Any,
    text_tok: Any,
    prompts: Sequence[str],
    *,
    prompt_batch_size: int,
    num_return_sequences: int,
    do_sample: bool,
    temperature: float,
    max_new_tokens: int,
    eos_ids: list[int],
    pad_token_id: int | None,
    torch_mod: Any | None,
    use_torch: bool,
    use_cuda: bool,
) -> tuple[list[list[str]], list[list[int]], float]:
    """Run batched generation and return (texts_per_prompt, token_counts_per_prompt, elapsed_ms)."""
    eos_set = set(eos_ids)
    device = _get_model_device(model) if use_torch else None
    has_padding_side = hasattr(text_tok, "padding_side")
    orig_padding_side = getattr(text_tok, "padding_side", None)
    if has_padding_side:
        try:
            text_tok.padding_side = "left"
        except (AttributeError, TypeError):
            has_padding_side = False

    all_texts: list[list[str]] = []
    all_tok_counts: list[list[int]] = []
    total_ms = 0.0

    ctx = torch_mod.inference_mode() if torch_mod is not None else nullcontext()
    try:
        with ctx:
            for start in range(0, len(prompts), prompt_batch_size):
                batch_prompts = list(prompts[start : start + prompt_batch_size])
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
                    "max_new_tokens": max_new_tokens,
                    "num_return_sequences": num_return_sequences,
                    "do_sample": do_sample,
                }
                if attention_mask is not None:
                    gen_kwargs["attention_mask"] = attention_mask
                if eos_ids:
                    gen_kwargs["eos_token_id"] = list(eos_ids)
                if pad_token_id is not None:
                    gen_kwargs["pad_token_id"] = pad_token_id
                if do_sample:
                    # Omit temperature when do_sample=False for transformers 5.x compatibility.
                    gen_kwargs["temperature"] = temperature

                if use_cuda:
                    torch_mod.cuda.synchronize()
                t0 = time.perf_counter()
                output_ids = model.generate(**gen_kwargs)
                if use_cuda:
                    torch_mod.cuda.synchronize()
                total_ms += (time.perf_counter() - t0) * 1000.0

                expected = len(batch_prompts) * num_return_sequences
                if len(output_ids) != expected:
                    raise RuntimeError(
                        f"model.generate returned {len(output_ids)} sequences, "
                        f"expected {expected} ({len(batch_prompts)} x {num_return_sequences})."
                    )

                for p_idx in range(len(batch_prompts)):
                    seq_texts: list[str] = []
                    seq_counts: list[int] = []
                    base = p_idx * num_return_sequences
                    for r_idx in range(num_return_sequences):
                        full_seq = _to_id_list(output_ids[base + r_idx])
                        gen_ids = _trim_generated_ids(
                            full_seq[prompt_len:],
                            eos_ids=eos_set,
                            pad_token_id=pad_token_id,
                        )
                        decoded = str(text_tok.decode(gen_ids, skip_special_tokens=True))
                        exact_count = len(gen_ids)
                        seq_texts.append(decoded)
                        seq_counts.append(exact_count)
                    all_texts.append(seq_texts)
                    all_tok_counts.append(seq_counts)
    finally:
        if has_padding_side:
            try:
                text_tok.padding_side = orig_padding_side
            except (AttributeError, TypeError):
                pass

    return all_texts, all_tok_counts, total_ms


def evaluate_depth_group(
    model: Any,
    tokenizer: Any,
    rows: Sequence[dict[str, Any]],
    *,
    num_loops: int,
    config: EvalConfig,
    samples_per_depth: int = 3,
    use_chat_template: bool = True,
    eval_batch_size: int = 4,
    reasoning_effort: str | None = "low",
    greedy_only: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate a single (num_loops, depth) group for pass@1, pass@k, tokens, latency, VRAM."""
    if not rows:
        raise ValueError("evaluate_depth_group received an empty rows sequence.")
    if eval_batch_size < 1:
        raise ValueError(f"eval_batch_size must be >= 1, got {eval_batch_size}.")

    torch_mod = _get_torch()
    use_cuda = _is_cuda_available(torch_mod)
    use_torch = _is_torch_module(model, torch_mod)

    text_tok = get_text_tokenizer(tokenizer)
    eos_ids = _resolve_eos_token_ids(tokenizer, text_tok, model)
    pad_token_id = _ensure_pad_token_id(text_tok, eos_ids)

    set_num_loops(model, num_loops)
    depth = int(rows[0]["depth"])
    task = str(rows[0].get("task", config.task))
    prompts = [
        _format_prompt(
            row,
            tokenizer,
            text_tok,
            use_chat_template,
            reasoning_effort=reasoning_effort,
        )
        for row in rows
    ]

    if use_cuda:
        reset_stats = getattr(torch_mod.cuda, "reset_peak_memory_stats", None)
        if callable(reset_stats):
            reset_stats()

    # Greedy pass@1 (batched up to eval_batch_size prompts per generate call)
    greedy_batch_size = max(1, int(eval_batch_size))
    greedy_texts, greedy_counts, greedy_ms = _generate_grouped(
        model,
        text_tok,
        prompts,
        prompt_batch_size=greedy_batch_size,
        num_return_sequences=1,
        do_sample=False,
        temperature=config.greedy_temperature,
        max_new_tokens=config.max_new_tokens,
        eos_ids=eos_ids,
        pad_token_id=pad_token_id,
        torch_mod=torch_mod,
        use_torch=use_torch,
        use_cuda=use_cuda,
    )

    pass_k = int(config.pass_k)
    if greedy_only:
        sample_texts: list[list[str]] = [[] for _ in rows]
        sample_counts: list[list[int]] = [[] for _ in rows]
        sample_ms = 0.0
    else:
        # Sampled pass@k (24 GB L4-safe: cap concurrent sequences so batch_prompts * k <= 8)
        sample_prompt_batch_size = max(
            1,
            min(greedy_batch_size, MAX_CONCURRENT_SAMPLE_SEQUENCES // max(1, pass_k)),
        )
        sample_texts, sample_counts, sample_ms = _generate_grouped(
            model,
            text_tok,
            prompts,
            prompt_batch_size=sample_prompt_batch_size,
            num_return_sequences=pass_k,
            do_sample=True,
            temperature=config.sample_temperature,
            max_new_tokens=config.max_new_tokens,
            eos_ids=eos_ids,
            pad_token_id=pad_token_id,
            torch_mod=torch_mod,
            use_torch=use_torch,
            use_cuda=use_cuda,
        )

    if use_cuda:
        max_alloc = getattr(torch_mod.cuda, "max_memory_allocated", None)
        peak_vram_gb = float(max_alloc() / (1024 ** 3)) if callable(max_alloc) else 0.0
    else:
        peak_vram_gb = 0.0

    greedy_correct: list[bool] = []
    greedy_has_box: list[bool] = []
    greedy_tok_list: list[int] = []

    sample_pass_k_list: list[float] = []
    all_sample_correct: list[bool] = []
    all_sample_has_box: list[bool] = []
    all_sample_tok_list: list[int] = []
    group_reward_stds: list[float] = []
    sample_records: list[dict[str, Any]] = []

    for idx, row in enumerate(rows):
        row_task = str(row.get("task", task))
        gt = str(row["ground_truth"])
        rg_entry = row.get("rg_entry")

        g_text = greedy_texts[idx][0]
        g_toks = greedy_counts[idx][0]
        g_pred = extract_boxed(g_text)
        g_box = g_pred is not None
        g_ok = bool(g_box and verify_answer(g_pred, row_task, gt, rg_entry=rg_entry))
        g_reward, _ = compute_reward(
            g_text,
            gt,
            g_toks,
            budget_tokens=config.max_new_tokens,
            lam=0.0,
            task=row_task,
            rg_entry=rg_entry,
        )
        greedy_correct.append(g_ok)
        greedy_has_box.append(g_box)
        greedy_tok_list.append(g_toks)

        s_details: list[dict[str, Any]] = []
        s_rewards: list[float] = []
        num_s_correct = 0
        for s_text, s_toks in zip(sample_texts[idx], sample_counts[idx]):
            s_pred = extract_boxed(s_text)
            s_box = s_pred is not None
            s_ok = bool(s_box and verify_answer(s_pred, row_task, gt, rg_entry=rg_entry))
            s_reward, _ = compute_reward(
                s_text,
                gt,
                s_toks,
                budget_tokens=config.max_new_tokens,
                lam=0.0,
                task=row_task,
                rg_entry=rg_entry,
            )
            if s_ok:
                num_s_correct += 1
            all_sample_correct.append(s_ok)
            all_sample_has_box.append(s_box)
            all_sample_tok_list.append(s_toks)
            s_rewards.append(s_reward)
            s_details.append(
                {
                    "raw_text": s_text,
                    "extracted_pred": s_pred,
                    "has_box": s_box,
                    "correct": s_ok,
                    "token_count": s_toks,
                    "reward": s_reward,
                }
            )

        if greedy_only:
            pak = float(g_ok)
            r_std = 0.0
        else:
            pak = compute_pass_at_k(len(sample_texts[idx]), num_s_correct, pass_k)
            r_std = float(np.std(np.asarray(s_rewards, dtype=np.float64)))
        sample_pass_k_list.append(pak)
        group_reward_stds.append(r_std)

        if idx < samples_per_depth:
            sample_records.append(
                {
                    "run_id": config.run_id,
                    "num_loops": num_loops,
                    "depth": depth,
                    "task": row_task,
                    "id": row.get("id"),
                    "prompt": row["prompt"],
                    "ground_truth": gt,
                    "pass_at_1": float(g_ok),
                    "pass_at_k": pak,
                    "group_reward_std": r_std,
                    "greedy": {
                        "raw_text": g_text,
                        "extracted_pred": g_pred,
                        "has_box": g_box,
                        "correct": g_ok,
                        "token_count": g_toks,
                        "reward": g_reward,
                    },
                    "samples": s_details,
                }
            )

    n = len(rows)
    greedy_tok_arr = np.asarray(greedy_tok_list, dtype=np.float64)
    std_arr = np.asarray(group_reward_stds, dtype=np.float64)

    pass_at_1_val = float(np.mean(greedy_correct))
    if greedy_only:
        pass_at_k_val = pass_at_1_val
        sample_acc_val: float | None = None
        sample_fmt_val: float | None = None
        sample_mean_tok_val: float | None = None
        sample_p90_tok_val: float | None = None
        sample_lat_ms_val = 0.0
        mean_group_std_val = 0.0
        nonzero_var_val = 0.0
    else:
        sample_tok_arr = np.asarray(all_sample_tok_list, dtype=np.float64)
        pass_at_k_val = float(np.mean(sample_pass_k_list))
        sample_acc_val = float(np.mean(all_sample_correct))
        sample_fmt_val = float(np.mean(all_sample_has_box))
        sample_mean_tok_val = float(np.mean(sample_tok_arr))
        sample_p90_tok_val = float(np.percentile(sample_tok_arr, 90))
        sample_lat_ms_val = float(sample_ms / n)
        mean_group_std_val = float(np.mean(std_arr))
        nonzero_var_val = float(np.mean(std_arr > 0.0))

    mean_tokens_val = float(np.mean(greedy_tok_arr))
    latency_ms_per_prob = float(greedy_ms / n)
    ms_per_token = float(latency_ms_per_prob / mean_tokens_val) if mean_tokens_val > 0.0 else 0.0
    metrics_row: dict[str, Any] = {
        "run_id": config.run_id,
        "model_name": config.model_name,
        "task": task,
        "num_loops": num_loops,
        "depth": depth,
        "num_problems": n,
        "pass_k": pass_k,
        "pass_at_1": pass_at_1_val,
        "pass_at_k": pass_at_k_val,
        "format_rate": float(np.mean(greedy_has_box)),
        "sample_accuracy": sample_acc_val,
        "sample_format_rate": sample_fmt_val,
        "mean_tokens": mean_tokens_val,
        "p90_tokens": float(np.percentile(greedy_tok_arr, 90)),
        "sample_mean_tokens": sample_mean_tok_val,
        "sample_p90_tokens": sample_p90_tok_val,
        "latency_ms_per_problem": latency_ms_per_prob,
        "ms_per_token": ms_per_token,
        "sample_latency_ms_per_problem": sample_lat_ms_val,
        "mean_group_reward_std": mean_group_std_val,
        "nonzero_variance_rate": nonzero_var_val,
        "peak_vram_gb": peak_vram_gb,
        "reasoning_effort": reasoning_effort,
        "greedy_only": bool(greedy_only),
    }
    if pass_k == 4:
        metrics_row["pass_at_4"] = pass_at_k_val

    return metrics_row, sample_records


def run_baseline_eval(
    model: Any,
    tokenizer: Any,
    config: EvalConfig | None = None,
    *,
    rows: Sequence[dict[str, Any]] | None = None,
    depths: Sequence[int] | None = None,
    max_per_depth: int | None = None,
    samples_per_depth: int = 3,
    use_chat_template: bool = True,
    eval_batch_size: int = 4,
    reasoning_effort: str | None = "low",
    greedy_only: bool = False,
    resume: bool = False,
    print_summary: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run zero-shot baseline sweep across ``config.eval_loops`` and depths.

    Streams metrics and sample transcripts atomically to ``runs/<run_id>/``,
    clears CUDA cache between ``(L, depth)`` groups, restores the model's
    initial loop count, and evaluates the Phase 3 SFT decision gate.
    """
    cfg = config if config is not None else EvalConfig()
    if eval_batch_size < 1:
        raise ValueError(f"eval_batch_size must be >= 1, got {eval_batch_size}.")
    seed_everything(cfg.seed)

    paths = prepare_run_dir(cfg.run_id, runs_root=cfg.runs_root)
    atomic_write_json(paths["config_path"], cfg.to_dict())

    dataset_rows = list(rows) if rows is not None else load_jsonl(cfg.dataset_path)
    grouped_rows: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in dataset_rows:
        grouped_rows[int(row["depth"])].append(row)

    selected_depths = sorted(grouped_rows.keys())
    if depths is not None:
        requested = {int(d) for d in depths}
        selected_depths = [d for d in selected_depths if d in requested]
        if not selected_depths:
            raise ValueError(
                f"No dataset rows matched requested depths={sorted(requested)} "
                f"(available: {sorted(grouped_rows.keys())})."
            )
    if max_per_depth is not None:
        if max_per_depth < 1:
            raise ValueError(f"max_per_depth must be >= 1, got {max_per_depth}.")
        for d in selected_depths:
            grouped_rows[d] = grouped_rows[d][:max_per_depth]

    metrics_logger = JsonlLogger(paths["metrics_path"])
    samples_logger = JsonlLogger(paths["samples_path"])

    completed_pairs: set[tuple[int, int]] = set()
    all_metrics: list[dict[str, Any]] = []
    if resume and paths["metrics_path"].exists():
        all_metrics = metrics_logger.read_all()
        completed_pairs = {
            (int(r["num_loops"]), int(r["depth"])) for r in all_metrics
        }
    elif not resume:
        if paths["metrics_path"].exists():
            paths["metrics_path"].unlink()
        if paths["samples_path"].exists():
            paths["samples_path"].unlink()

    torch_mod = _get_torch()
    initial_loops = get_num_loops(model)
    eval_fn = getattr(model, "eval", None)
    if callable(eval_fn):
        eval_fn()

    text_tok = get_text_tokenizer(tokenizer)
    has_chat_template = _resolve_chat_template_owner(tokenizer, text_tok) is not None
    eos_ids = _resolve_eos_token_ids(tokenizer, text_tok, model)
    total_groups = len(cfg.eval_loops) * len(selected_depths)
    done_groups = 0
    sweep_t0 = time.perf_counter()

    if verbose:
        print(
            f"[eval_runner] run_id={cfg.run_id} | loops={list(cfg.eval_loops)} | "
            f"depths={selected_depths} | groups={total_groups} | "
            f"eval_batch_size={eval_batch_size} | "
            f"has_chat_template={has_chat_template} | "
            f"use_chat_template={use_chat_template} | "
            f"reasoning_effort={reasoning_effort} | "
            f"eos_token_id={eos_ids}",
            flush=True,
        )

    try:
        for num_loops in cfg.eval_loops:
            L = int(num_loops)
            set_num_loops(model, L)
            for depth in selected_depths:
                done_groups += 1
                if (L, depth) in completed_pairs:
                    if verbose:
                        print(
                            f"[{done_groups}/{total_groups}] L={L} d={depth:>2} | skipped (already in metrics.jsonl)",
                            flush=True,
                        )
                    continue
                metric_row, sample_records = evaluate_depth_group(
                    model,
                    tokenizer,
                    grouped_rows[depth],
                    num_loops=L,
                    config=cfg,
                    samples_per_depth=samples_per_depth,
                    use_chat_template=use_chat_template,
                    eval_batch_size=eval_batch_size,
                    reasoning_effort=reasoning_effort,
                    greedy_only=greedy_only,
                )
                metrics_logger.append(metric_row)
                for sample_row in sample_records:
                    samples_logger.append(sample_row)
                all_metrics.append(metric_row)
                completed_pairs.add((L, depth))

                if verbose:
                    elapsed_min = (time.perf_counter() - sweep_t0) / 60.0
                    print(
                        f"[{done_groups}/{total_groups}] L={L} d={depth:>2} "
                        f"(n={metric_row['num_problems']}) | "
                        f"pass@1={metric_row['pass_at_1']:.1%} "
                        f"pass@{cfg.pass_k}={metric_row['pass_at_k']:.1%} "
                        f"format_rate={metric_row['format_rate']:.1%} "
                        f"mean_tokens={metric_row['mean_tokens']:.1f} "
                        f"ms/tok={metric_row['ms_per_token']:.1f} "
                        f"ms/prob={metric_row['latency_ms_per_problem']:.0f} "
                        f"rwd_std={metric_row['mean_group_reward_std']:.3f} "
                        f"vram={metric_row['peak_vram_gb']:.2f}GiB "
                        f"({elapsed_min:.1f}m elapsed)",
                        flush=True,
                    )

                _clear_cuda_cache(torch_mod)
    finally:
        set_num_loops(model, initial_loops)

    gate_result: dict[str, Any] | None = None
    if all_metrics:
        try:
            gate_result = evaluate_sft_gate(all_metrics)
        except ValueError:
            gate_result = None

    kv_latency_check = format_kv_latency_check(all_metrics, cfg.eval_loops)
    summary_table = format_summary_table(all_metrics, gate_result)
    summary_payload: dict[str, Any] = {
        "config": cfg.to_dict(),
        "metrics": all_metrics,
        "sft_gate": gate_result,
        "kv_latency_check": kv_latency_check,
    }
    atomic_write_json(paths["run_dir"] / "summary.json", summary_payload)

    if print_summary:
        print(summary_table)

    return {
        "paths": paths,
        "metrics": all_metrics,
        "sft_gate": gate_result,
        "summary_table": summary_table,
        "kv_latency_check": kv_latency_check,
    }


DEFAULT_MATRIX_RUN_IDS: tuple[str, ...] = (
    "R0_nhop_L1_unconstrained",
    "R0_nhop_L3_unconstrained",
    "R1_nhop_L1_squeezed",
    "R2_nhop_L3_squeezed",
    "R3_nhop_L5_squeezed",
    "R4_trackB_L1_squeezed",
    "R5_trackB_L3_squeezed",
)


def load_or_swap_lora_adapter(
    model: Any,
    adapter_path: str | Path | None,
    adapter_name: str = "eval",
) -> Any:
    """Attach, swap, or temporarily disable a LoRA adapter on a single base model.

    Avoids reloading 20 GB base weights between evaluation/probe runs.
    """
    if adapter_path is None:
        disable_layers = getattr(model, "disable_adapter_layers", None)
        if callable(disable_layers):
            disable_layers()
            return model
        disable_adapters = getattr(model, "disable_adapters", None)
        if callable(disable_adapters):
            disable_adapters()
            return model
        disable_fn = getattr(model, "disable_adapter", None)
        if callable(disable_fn):
            ctx = disable_fn()
            if hasattr(ctx, "__enter__"):
                ctx.__enter__()
            return model
        return model

    adapter_dir = str(adapter_path)
    load_adapter = getattr(model, "load_adapter", None)
    set_adapter = getattr(model, "set_adapter", None)
    if callable(load_adapter) and callable(set_adapter):
        peft_cfg = getattr(model, "peft_config", None)
        delete_adapter = getattr(model, "delete_adapter", None)
        if isinstance(peft_cfg, dict) and adapter_name in peft_cfg and callable(delete_adapter):
            if getattr(model, "active_adapter", None) == adapter_name:
                other_names = [k for k in peft_cfg.keys() if k != adapter_name]
                if other_names:
                    set_adapter(other_names[0])
            try:
                delete_adapter(adapter_name)
            except Exception:
                pass
        load_adapter(adapter_dir, adapter_name=adapter_name, is_trainable=False)
        set_adapter(adapter_name)
        enable_layers = getattr(model, "enable_adapter_layers", None)
        if callable(enable_layers):
            enable_layers()
        enable_adapters = getattr(model, "enable_adapters", None)
        if callable(enable_adapters):
            enable_adapters()
        return model

    from peft import PeftModel  # type: ignore[import-not-found]

    peft_model = PeftModel.from_pretrained(
        model,
        adapter_dir,
        adapter_name=adapter_name,
        is_trainable=False,
    )
    enable_layers = getattr(peft_model, "enable_adapter_layers", None)
    if callable(enable_layers):
        enable_layers()
    return peft_model


def discover_trained_adapters(
    runs_root: str | Path,
    candidate_run_ids: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Discover completed LoRA adapters under ``runs_root/<run_id>/adapters/``."""
    root = Path(runs_root)
    candidates = list(DEFAULT_MATRIX_RUN_IDS if candidate_run_ids is None else candidate_run_ids)
    discovered: list[dict[str, Any]] = []

    for run_id in candidates:
        run_dir = root / run_id
        adapters_dir = run_dir / "adapters"
        if not adapters_dir.exists():
            continue

        final_dir = adapters_dir / "final"
        chosen_path: Path | None = None
        if final_dir.exists() and any(final_dir.iterdir()):
            chosen_path = final_dir
        else:
            latest = find_latest_adapter_checkpoint(adapters_dir)
            if latest is not None:
                chosen_path = latest[1]
        if chosen_path is None:
            continue

        cfg_data: dict[str, Any] = {}
        cfg_path = run_dir / "config.json"
        if cfg_path.exists():
            try:
                cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                cfg_data = {}

        num_loops = cfg_data.get("num_loops")
        if not isinstance(num_loops, int) or isinstance(num_loops, bool):
            if "_L1_" in run_id:
                num_loops = 1
            elif "_L5_" in run_id:
                num_loops = 5
            else:
                num_loops = 3

        task = str(cfg_data.get("task") or ("countdown" if "trackB" in run_id else "nhop"))
        discovered.append(
            {
                "run_id": run_id,
                "adapter_path": str(chosen_path),
                "num_loops": int(num_loops),
                "task": task,
                "is_final": chosen_path == final_dir,
            }
        )

    return discovered


def run_heldout_eval_suite(
    model: Any,
    tokenizer: Any,
    specs: Sequence[dict[str, Any]],
    *,
    runs_root: str | Path = "runs",
    eval_subdir: str = "final_eval",
    greedy_only: bool = True,
    eval_batch_size: int = 8,
    max_per_depth: int | None = 50,
    max_new_tokens: int = 320,
    reasoning_effort: str | None = "low",
    samples_per_depth: int = 3,
    resume: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Evaluate base and/or LoRA-adapted runs on held-out splits using one loaded base model."""
    torch_mod = _get_torch()
    suite_root = Path(runs_root) / eval_subdir
    suite_root.mkdir(parents=True, exist_ok=True)
    active_model = model
    results: dict[str, Any] = {}
    combined_metrics: list[dict[str, Any]] = []

    for idx, spec in enumerate(specs):
        eval_id = str(spec["eval_id"])
        adapter_path = spec.get("adapter_path")
        eval_loops = [int(x) for x in spec["eval_loops"]]
        depths = spec.get("depths")
        task = str(spec.get("task", "nhop"))
        dataset_path = str(
            spec.get(
                "dataset_path",
                "data/track_a_test.jsonl" if task == "nhop" else "data/track_b_test.jsonl",
            )
        )
        rows = spec.get("rows")

        if verbose:
            print(
                f"\n[heldout_suite {idx + 1}/{len(specs)}] {eval_id} | "
                f"adapter={adapter_path or '<base>'} | loops={eval_loops} | "
                f"task={task} | depths={depths or 'all'} | greedy_only={greedy_only}",
                flush=True,
            )

        active_model = load_or_swap_lora_adapter(
            active_model,
            adapter_path,
            adapter_name=f"eval_{idx}",
        )
        eval_cfg = EvalConfig(
            run_id=eval_id,
            model_name=str(spec.get("model_name", EvalConfig().model_name)),
            adapter_path=str(adapter_path) if adapter_path is not None else None,
            task=task,
            dataset_path=dataset_path,
            eval_loops=eval_loops,
            max_new_tokens=int(spec.get("max_new_tokens", max_new_tokens)),
            batch_size=int(eval_batch_size),
            seed=int(spec.get("seed", 42)),
            runs_root=str(suite_root),
        )
        res = run_baseline_eval(
            active_model,
            tokenizer,
            eval_cfg,
            rows=rows,
            depths=depths,
            max_per_depth=spec.get("max_per_depth", max_per_depth),
            samples_per_depth=samples_per_depth,
            eval_batch_size=eval_batch_size,
            reasoning_effort=reasoning_effort,
            greedy_only=greedy_only,
            resume=resume,
            print_summary=verbose,
            verbose=verbose,
        )
        results[eval_id] = {
            "eval_id": eval_id,
            "adapter_path": eval_cfg.adapter_path,
            "eval_loops": eval_loops,
            "task": task,
            "metrics_path": str(res["paths"]["metrics_path"]),
            "num_rows": len(res["metrics"]),
            "metrics": res["metrics"],
        }
        combined_metrics.extend(res["metrics"])
        _clear_cuda_cache(torch_mod)

    summary_path = suite_root / "suite_summary.json"
    atomic_write_json(
        summary_path,
        {
            "eval_root": str(suite_root),
            "greedy_only": bool(greedy_only),
            "max_per_depth": max_per_depth,
            "max_new_tokens": int(max_new_tokens),
            "runs": results,
            "all_metrics": combined_metrics,
        },
    )
    return {
        "model": active_model,
        "suite_root": suite_root,
        "summary_path": summary_path,
        "runs": results,
        "all_metrics": combined_metrics,
    }


def run_loop_extrapolation_sweep(
    model: Any,
    tokenizer: Any,
    adapter_path: str | Path,
    *,
    source_run_id: str = "R2_nhop_L3_squeezed",
    eval_loops: Sequence[int] = (1, 3, 5, 7),
    depths: Sequence[int] = (12, 16),
    dataset_path: str = "data/track_a_test.jsonl",
    rows: Sequence[dict[str, Any]] | None = None,
    runs_root: str | Path = "runs",
    eval_subdir: str = "final_eval",
    greedy_only: bool = True,
    eval_batch_size: int = 8,
    max_per_depth: int | None = 50,
    max_new_tokens: int = 320,
    reasoning_effort: str | None = "low",
    samples_per_depth: int = 3,
    resume: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Evaluate a trained adapter zero-shot across test-time loop counts (e.g. L=1,3,5,7)."""
    suite_root = Path(runs_root) / eval_subdir
    suite_root.mkdir(parents=True, exist_ok=True)
    eval_id = f"extrapolation_{source_run_id}"
    active_model = load_or_swap_lora_adapter(
        model,
        adapter_path,
        adapter_name="extrapolation",
    )
    eval_cfg = EvalConfig(
        run_id=eval_id,
        adapter_path=str(adapter_path),
        task="nhop",
        dataset_path=dataset_path,
        eval_loops=[int(L) for L in eval_loops],
        max_new_tokens=int(max_new_tokens),
        batch_size=int(eval_batch_size),
        runs_root=str(suite_root),
    )
    res = run_baseline_eval(
        active_model,
        tokenizer,
        eval_cfg,
        rows=rows,
        depths=[int(d) for d in depths],
        max_per_depth=max_per_depth,
        samples_per_depth=samples_per_depth,
        eval_batch_size=eval_batch_size,
        reasoning_effort=reasoning_effort,
        greedy_only=greedy_only,
        resume=resume,
        print_summary=verbose,
        verbose=verbose,
    )
    return {
        "model": active_model,
        "eval_id": eval_id,
        "source_run_id": source_run_id,
        "paths": res["paths"],
        "metrics": res["metrics"],
        "kv_latency_check": res["kv_latency_check"],
    }
