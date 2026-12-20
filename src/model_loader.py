"""Unsloth FastModel loader and verified loop-count wrapper for Inkling 2.

CPU-safe module: zero top-level imports of ``torch``, ``unsloth``, ``trl``,
or ``transformers``. GPU libraries are lazy-imported inside functions only.

Verified loop-count schema from ``thinkingmachines/TML-d24-varloop-research``
``config.json``::

    {
      "architectures": ["Inkling2LoopForConditionalGeneration"],
      "model_type": "inkling2_loop",
      "text_config": {
        "model_type": "inkling2_loop_text",
        "num_hidden_layers": 24,
        "loop_config": {
          "core_start": 6,
          "core_end": 18,
          "num_passes": 3,
          "gate_rank": 64,
          "is_varloop": true
        }
      }
    }
"""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass
import inspect
import math
import time
from typing import Any

from src.config import RunConfig

DEFAULT_MODEL_NAME = "thinkingmachines/TML-d24-varloop-research"
ATTENTION_LORA_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
)
DEFAULT_LORA_TARGET_MODULES: tuple[str, ...] = ATTENTION_LORA_TARGET_MODULES
_MLP_LORA_MODULE_NAMES: frozenset[str] = frozenset(
    {"gate_proj", "up_proj", "down_proj", "w1", "w2", "w3"}
)

_WRAPPER_ATTRS: tuple[str, ...] = ("base_model", "model", "language_model", "text_model")


@dataclass
class _LoopTarget:
    path: str
    container: Any
    key_or_attr: str
    is_mapping: bool
    is_varloop: bool | None = None

    def read(self) -> Any:
        if self.is_mapping:
            return self.container[self.key_or_attr]
        return getattr(self.container, self.key_or_attr)


def _is_valid_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _collect_candidate_models(model: Any) -> list[tuple[str, Any]]:
    """Traverse wrapper layers and submodules, deduplicating by object id."""
    seen: set[int] = set()
    candidates: list[tuple[str, Any]] = []
    queue: list[tuple[str, Any]] = [("model", model)]

    while queue:
        path, obj = queue.pop(0)
        if obj is None:
            continue
        obj_id = id(obj)
        if obj_id in seen:
            continue
        seen.add(obj_id)
        candidates.append((path, obj))

        get_base = getattr(obj, "get_base_model", None)
        if callable(get_base):
            try:
                base = get_base()
            except Exception:
                base = None
            if base is not None and id(base) not in seen:
                queue.append((f"{path}.get_base_model()", base))

        for attr in _WRAPPER_ATTRS:
            child = getattr(obj, attr, None)
            if child is not None and id(child) not in seen:
                queue.append((f"{path}.{attr}", child))

        named_modules = getattr(obj, "named_modules", None)
        if callable(named_modules):
            try:
                module_iter = list(named_modules())
            except Exception:
                module_iter = []
            for mod_name, mod in module_iter:
                if mod is None or id(mod) in seen:
                    continue
                mod_path = f"{path}.{mod_name}" if mod_name else path
                seen.add(id(mod))
                candidates.append((mod_path, mod))

    return candidates


def _collect_candidate_configs(model: Any) -> list[tuple[str, Any]]:
    """Collect text_config (first) and config objects across candidate modules."""
    seen: set[int] = set()
    configs: list[tuple[str, Any]] = []
    for path, mod in _collect_candidate_models(model):
        cfg = getattr(mod, "config", None)
        if cfg is None:
            continue
        text_cfg = getattr(cfg, "text_config", None)
        if text_cfg is not None and id(text_cfg) not in seen:
            seen.add(id(text_cfg))
            configs.append((f"{path}.config.text_config", text_cfg))
        if id(cfg) not in seen:
            seen.add(id(cfg))
            configs.append((f"{path}.config", cfg))
    return configs


def _extract_keys(obj: Any) -> list[str]:
    if obj is None:
        return []
    if isinstance(obj, Mapping):
        return sorted(str(k) for k in obj.keys())
    to_dict = getattr(obj, "to_dict", None)
    if callable(to_dict):
        try:
            data = to_dict()
            if isinstance(data, Mapping):
                return sorted(str(k) for k in data.keys())
        except Exception:
            pass
    try:
        return sorted(str(k) for k in vars(obj).keys() if not str(k).startswith("_"))
    except TypeError:
        return []


def _describe_model_configs(model: Any) -> str:
    """Format model class and available config/text_config keys for loud errors."""
    model_cls = type(model).__name__
    cfg_summaries: list[str] = []
    for path, cfg in _collect_candidate_configs(model):
        keys = _extract_keys(cfg)
        cfg_summaries.append(f"{path}={keys}")
    if not cfg_summaries:
        return f"model_class={model_cls}, configs=<none>"
    return f"model_class={model_cls}, configs=[{'; '.join(cfg_summaries)}]"


def _add_loop_config_target(
    targets: list[_LoopTarget],
    seen: set[tuple[int, str]],
    owner_path: str,
    loop_cfg: Any,
) -> None:
    if isinstance(loop_cfg, Mapping) and "num_passes" in loop_cfg:
        key = (id(loop_cfg), "num_passes")
        if key not in seen:
            seen.add(key)
            is_varloop = loop_cfg.get("is_varloop")
            targets.append(
                _LoopTarget(
                    path=f"{owner_path}.loop_config['num_passes']",
                    container=loop_cfg,
                    key_or_attr="num_passes",
                    is_mapping=True,
                    is_varloop=is_varloop if isinstance(is_varloop, bool) else None,
                )
            )
    elif loop_cfg is not None and not isinstance(loop_cfg, Mapping) and hasattr(loop_cfg, "num_passes"):
        key = (id(loop_cfg), "num_passes")
        if key not in seen:
            seen.add(key)
            is_varloop = getattr(loop_cfg, "is_varloop", None)
            targets.append(
                _LoopTarget(
                    path=f"{owner_path}.loop_config.num_passes",
                    container=loop_cfg,
                    key_or_attr="num_passes",
                    is_mapping=False,
                    is_varloop=is_varloop if isinstance(is_varloop, bool) else None,
                )
            )


def _extract_loop_targets(model: Any) -> list[_LoopTarget]:
    """Find all verified loop-count targets in mutation order.

    ``loop_config`` entries come before ``loop_num_passes`` / ``num_passes`` so
    any read-only ``@property`` delegating to ``loop_config`` stays synchronized.
    """
    targets: list[_LoopTarget] = []
    seen: set[tuple[int, str]] = set()

    configs = _collect_candidate_configs(model)
    modules = _collect_candidate_models(model)

    # 1 & 2. config.loop_config["num_passes"] / config.loop_config.num_passes
    for cfg_path, cfg in configs:
        loop_cfg = getattr(cfg, "loop_config", None)
        if loop_cfg is not None:
            _add_loop_config_target(targets, seen, cfg_path, loop_cfg)

    # 3. config.loop_num_passes
    for cfg_path, cfg in configs:
        if hasattr(cfg, "loop_num_passes"):
            val = getattr(cfg, "loop_num_passes")
            if _is_valid_int(val):
                key = (id(cfg), "loop_num_passes")
                if key not in seen:
                    seen.add(key)
                    targets.append(
                        _LoopTarget(
                            path=f"{cfg_path}.loop_num_passes",
                            container=cfg,
                            key_or_attr="loop_num_passes",
                            is_mapping=False,
                        )
                    )

    # 4. Loop-bearing submodule attributes
    for mod_path, mod in modules:
        mod_cfg = getattr(mod, "config", None)
        is_loop_bearing = (
            hasattr(mod, "loop_config")
            or hasattr(mod, "loop_num_passes")
            or hasattr(mod, "core_start")
            or hasattr(mod, "loop_layer_index_start")
            or (
                mod_cfg is not None
                and (hasattr(mod_cfg, "loop_config") or hasattr(mod_cfg, "loop_num_passes"))
            )
        )
        if not is_loop_bearing:
            continue

        mod_loop_cfg = getattr(mod, "loop_config", None)
        if mod_loop_cfg is not None:
            _add_loop_config_target(targets, seen, mod_path, mod_loop_cfg)

        for attr in ("loop_num_passes", "num_passes"):
            if hasattr(mod, attr):
                val = getattr(mod, attr)
                if _is_valid_int(val):
                    key = (id(mod), attr)
                    if key not in seen:
                        seen.add(key)
                        targets.append(
                            _LoopTarget(
                                path=f"{mod_path}.{attr}",
                                container=mod,
                                key_or_attr=attr,
                                is_mapping=False,
                            )
                        )

    return targets


def get_num_loops(model: Any) -> int:
    """Return the active verified loop count across all model loop targets.

    Raises ``RuntimeError`` loudly if no loop-count attribute is found, if any
    value is invalid, or if targets disagree.
    """
    targets = _extract_loop_targets(model)
    if not targets:
        raise RuntimeError(
            "Could not find any loop-count configuration attribute on model. "
            f"Inspected: {_describe_model_configs(model)}"
        )

    readings: list[tuple[str, Any]] = [(t.path, t.read()) for t in targets]
    invalid = [(path, val) for path, val in readings if not _is_valid_int(val) or val < 1]
    if invalid:
        raise RuntimeError(
            f"Invalid loop-count value(s) detected: {invalid}. "
            f"Inspected: {_describe_model_configs(model)}"
        )

    unique_values = {int(val) for _, val in readings}
    if len(unique_values) > 1:
        details = ", ".join(f"{path}={val}" for path, val in readings)
        raise RuntimeError(
            f"Inconsistent loop-count values across model targets: {details}. "
            f"Inspected: {_describe_model_configs(model)}"
        )

    return next(iter(unique_values))


def set_num_loops(model: Any, num_loops: int) -> int:
    """Set the active loop count across all verified model loop targets.

    Validates ``num_loops``, respects ``is_varloop=False``, mutates all targets
    in dependency order, and verifies the update took effect via read-back.
    """
    if not _is_valid_int(num_loops) or num_loops < 1:
        raise ValueError(
            f"num_loops must be a positive int (not bool), got {num_loops!r}."
        )

    targets = _extract_loop_targets(model)
    if not targets:
        raise RuntimeError(
            "Could not find any loop-count configuration attribute to update. "
            f"Inspected: {_describe_model_configs(model)}"
        )

    for target in targets:
        if target.is_varloop is False:
            current_val = target.read()
            if num_loops != current_val:
                raise RuntimeError(
                    f"Cannot change num_loops from {current_val} to {num_loops}: "
                    f"{target.path} belongs to a fixed-loop checkpoint (is_varloop=False)."
                )

    for target in targets:
        if target.is_mapping:
            if not isinstance(target.container, MutableMapping):
                raise RuntimeError(
                    f"Loop-count mapping at {target.path} is read-only "
                    f"({type(target.container).__name__})."
                )
            try:
                target.container[target.key_or_attr] = num_loops
            except TypeError as exc:
                raise RuntimeError(
                    f"Failed to update read-only loop-count mapping at {target.path}: {exc}"
                ) from exc
        else:
            if target.read() == num_loops:
                # Skip read-only @property attributes already synced via loop_config.
                continue
            try:
                setattr(target.container, target.key_or_attr, num_loops)
            except (AttributeError, TypeError) as exc:
                raise RuntimeError(
                    f"Failed to set loop-count attribute at {target.path}: {exc}"
                ) from exc

    actual = get_num_loops(model)
    if actual != num_loops:
        raise RuntimeError(
            f"Setting num_loops={num_loops} was ineffective; read back {actual}. "
            f"Inspected: {_describe_model_configs(model)}"
        )
    return actual


def inspect_loop_attributes(model: Any) -> dict[str, Any]:
    """Return a JSON-serializable diagnostic summary of model loop attributes."""
    configs = _collect_candidate_configs(model)
    config_keys: list[str] = []
    text_config_keys: list[str] = []
    loop_config_snapshot: dict[str, Any] | None = None

    for path, cfg in configs:
        keys = _extract_keys(cfg)
        if path.endswith(".text_config") and not text_config_keys:
            text_config_keys = keys
        elif path.endswith(".config") and not config_keys:
            config_keys = keys

        loop_cfg = getattr(cfg, "loop_config", None)
        if loop_cfg is not None and loop_config_snapshot is None:
            if isinstance(loop_cfg, Mapping):
                loop_config_snapshot = {str(k): v for k, v in loop_cfg.items()}
            else:
                loop_config_snapshot = {
                    k: getattr(loop_cfg, k) for k in _extract_keys(loop_cfg)
                }

    targets = _extract_loop_targets(model)
    target_summaries = [
        {
            "path": t.path,
            "value": t.read(),
            "is_mapping": t.is_mapping,
            "is_varloop": t.is_varloop,
        }
        for t in targets
    ]

    current_loops: int | None
    try:
        current_loops = get_num_loops(model)
    except RuntimeError:
        current_loops = None

    return {
        "model_class": type(model).__name__,
        "config_keys": config_keys,
        "text_config_keys": text_config_keys,
        "loop_config": loop_config_snapshot,
        "targets": target_summaries,
        "current_num_loops": current_loops,
    }


def get_text_tokenizer(tokenizer_or_processor: Any) -> Any:
    """Extract the text tokenizer from a multimodal processor if present."""
    inner = getattr(tokenizer_or_processor, "tokenizer", None)
    if inner is not None:
        return inner
    return tokenizer_or_processor


def load_model_and_tokenizer(
    model_name: str = DEFAULT_MODEL_NAME,
    *,
    max_seq_length: int = 2048,
    load_in_4bit: bool = True,
    full_finetuning: bool = False,
    num_loops: int | None = None,
    apply_lora: bool = False,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.0,
    use_gradient_checkpointing: str = "unsloth",
    lora_target_modules: Sequence[str] = DEFAULT_LORA_TARGET_MODULES,
    seed: int = 42,
) -> tuple[Any, Any]:
    """Load Inkling 2 via Unsloth ``FastModel`` with 4-bit QLoRA rules.

    Per AGENTS.md:
    - Uses ``from unsloth import FastModel`` (never ``FastLanguageModel``).
    - Never passes ``dtype``, ``fp16``, ``bf16``, or guessed loop kwargs.
    """
    from unsloth import FastModel  # type: ignore[import-not-found]

    model, tokenizer = FastModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        load_in_4bit=load_in_4bit,
        full_finetuning=full_finetuning,
    )

    if apply_lora:
        target_list = list(lora_target_modules)
        finetune_mlp = any(mod in _MLP_LORA_MODULE_NAMES for mod in target_list)
        model = FastModel.get_peft_model(
            model,
            r=lora_r,
            target_modules=target_list,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            finetune_vision_layers=False,
            finetune_language_layers=True,
            finetune_attention_modules=True,
            finetune_mlp_modules=finetune_mlp,
            use_gradient_checkpointing=use_gradient_checkpointing,
            random_state=seed,
        )

    if num_loops is not None:
        set_num_loops(model, num_loops)

    return model, tokenizer


def load_model_from_config(
    cfg: RunConfig,
    *,
    apply_lora: bool = True,
    max_seq_length: int = 2048,
) -> tuple[Any, Any]:
    """Convenience loader consuming a :class:`src.config.RunConfig`."""
    return load_model_and_tokenizer(
        model_name=cfg.model_name,
        max_seq_length=max_seq_length,
        load_in_4bit=cfg.load_in_4bit,
        full_finetuning=False,
        num_loops=cfg.num_loops,
        apply_lora=apply_lora,
        lora_r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        lora_target_modules=cfg.lora_target_modules,
        use_gradient_checkpointing=cfg.use_gradient_checkpointing,
        seed=cfg.seed,
    )


def _to_float32_numpy(output: Any) -> Any:
    import numpy as np

    logits = getattr(output, "logits", None)
    if logits is None:
        if isinstance(output, tuple) and output:
            logits = output[0]
        else:
            logits = output

    detach = getattr(logits, "detach", None)
    if callable(detach):
        logits = detach()
    to_float = getattr(logits, "float", None)
    if callable(to_float):
        logits = to_float()
    to_cpu = getattr(logits, "cpu", None)
    if callable(to_cpu):
        logits = to_cpu()
    to_numpy = getattr(logits, "numpy", None)
    if callable(to_numpy):
        return np.asarray(to_numpy(), dtype=np.float32)
    return np.asarray(logits, dtype=np.float32)


def _build_forward_kwargs(
    model: Any,
    input_ids: Any,
    attention_mask: Any | None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"input_ids": input_ids}
    forward_fn = getattr(model, "forward", model)
    try:
        params = inspect.signature(forward_fn).parameters
        accepts_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
    except (TypeError, ValueError):
        params = {}
        accepts_var_kw = True

    if attention_mask is not None and (accepts_var_kw or "attention_mask" in params):
        kwargs["attention_mask"] = attention_mask
    if accepts_var_kw or "use_cache" in params:
        kwargs["use_cache"] = False
    return kwargs


def verify_loop_scaling(
    model: Any,
    input_ids: Any,
    *,
    attention_mask: Any | None = None,
    loop_counts: Sequence[int] = (1, 3, 5),
    num_runs: int = 10,
    warmup_runs: int = 2,
    max_vram_gib: float = 45.0,
) -> dict[str, Any]:
    """Benchmark forward latency, logit divergence, and peak VRAM across loop counts.

    Works on A100 GPUs (with CUDA sync + peak memory tracking) and on CPU with
    NumPy or mock models. Restores the model's initial loop count before returning.
    """
    import numpy as np

    loop_list = [int(L) for L in loop_counts]
    if len(loop_list) < 2:
        raise ValueError(f"loop_counts must contain at least 2 entries, got {loop_list}.")
    if num_runs < 1:
        raise ValueError(f"num_runs must be >= 1, got {num_runs}.")
    if warmup_runs < 0:
        raise ValueError(f"warmup_runs must be >= 0, got {warmup_runs}.")

    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        torch = None

    use_cuda = bool(torch is not None and torch.cuda.is_available())
    initial_loops = get_num_loops(model)

    eval_fn = getattr(model, "eval", None)
    if callable(eval_fn):
        eval_fn()

    forward_kwargs = _build_forward_kwargs(model, input_ids, attention_mask)

    latencies_ms: dict[str, dict[str, float]] = {}
    captured_logits: dict[int, Any] = {}

    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    try:
        for L in loop_list:
            set_num_loops(model, L)
            if get_num_loops(model) != L:
                raise RuntimeError(f"Loop count verification failed for L={L}.")

            run_times_ms: list[float] = []
            logits_arr: Any = None

            def _run_once() -> Any:
                if use_cuda:
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = model(**forward_kwargs)
                if use_cuda:
                    torch.cuda.synchronize()
                t1 = time.perf_counter()
                return out, (t1 - t0) * 1000.0

            if torch is not None:
                ctx = torch.inference_mode()
            else:
                ctx = None

            if ctx is not None:
                with ctx:
                    for _ in range(warmup_runs):
                        _run_once()
                    for idx in range(num_runs):
                        out, elapsed_ms = _run_once()
                        run_times_ms.append(elapsed_ms)
                        if idx == 0:
                            logits_arr = _to_float32_numpy(out)
            else:
                for _ in range(warmup_runs):
                    _run_once()
                for idx in range(num_runs):
                    out, elapsed_ms = _run_once()
                    run_times_ms.append(elapsed_ms)
                    if idx == 0:
                        logits_arr = _to_float32_numpy(out)

            arr = np.asarray(run_times_ms, dtype=np.float64)
            latencies_ms[str(L)] = {
                "mean_ms": float(np.mean(arr)),
                "median_ms": float(np.median(arr)),
                "min_ms": float(np.min(arr)),
                "max_ms": float(np.max(arr)),
                "std_ms": float(np.std(arr)),
            }
            captured_logits[L] = logits_arr
    finally:
        set_num_loops(model, initial_loops)

    # Assert strict monotonic mean latency across loop_counts
    latency_strictly_increasing = True
    for prev_l, curr_l in zip(loop_list, loop_list[1:]):
        prev_ms = latencies_ms[str(prev_l)]["mean_ms"]
        curr_ms = latencies_ms[str(curr_l)]["mean_ms"]
        if not (prev_ms < curr_ms):
            latency_strictly_increasing = False
            raise RuntimeError(
                f"Expected mean latency to strictly increase with loop count, "
                f"but L={prev_l} ({prev_ms:.4f} ms) >= L={curr_l} ({curr_ms:.4f} ms)."
            )

    # Assert all pairwise logits differ
    logit_diffs: dict[str, dict[str, float]] = {}
    logits_all_differ = True
    for i, la in enumerate(loop_list):
        for lb in loop_list[i + 1 :]:
            diff = np.abs(captured_logits[la] - captured_logits[lb])
            max_abs_diff = float(np.max(diff))
            mean_abs_diff = float(np.mean(diff))
            pair_key = f"{la}_vs_{lb}"
            logit_diffs[pair_key] = {
                "max_abs_diff": max_abs_diff,
                "mean_abs_diff": mean_abs_diff,
            }
            if not math.isfinite(max_abs_diff) or max_abs_diff <= 0.0:
                logits_all_differ = False
                raise RuntimeError(
                    f"Output logits did not differ between L={la} and L={lb} "
                    f"(max_abs_diff={max_abs_diff})."
                )

    # Check peak VRAM
    if use_cuda:
        peak_vram_gib = float(torch.cuda.max_memory_allocated() / (1024 ** 3))
    else:
        peak_vram_gib = 0.0

    vram_within_limit = peak_vram_gib < max_vram_gib
    if not vram_within_limit:
        raise RuntimeError(
            f"Peak VRAM {peak_vram_gib:.2f} GiB exceeded limit of {max_vram_gib:.2f} GiB."
        )

    return {
        "loop_counts": loop_list,
        "num_runs": num_runs,
        "warmup_runs": warmup_runs,
        "latencies_ms": latencies_ms,
        "logit_diffs": logit_diffs,
        "peak_vram_gib": peak_vram_gib,
        "max_vram_gib": max_vram_gib,
        "latency_strictly_increasing": latency_strictly_increasing,
        "logits_all_differ": logits_all_differ,
        "vram_within_limit": vram_within_limit,
    }
