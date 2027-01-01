"""Residual-stream loop-pass extraction and factored linear probes for Track A.

CPU-safe module: zero top-level imports of ``torch``, ``unsloth``, ``trl``,
``transformers``, or ``peft``. GPU libraries are lazy-imported inside functions.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
import json
from pathlib import Path
import random
import re
import time
from typing import Any

import numpy as np

from src.eval_runner import (
    _clear_cuda_cache,
    _ensure_pad_token_id,
    _format_prompt,
    _get_model_device,
    _get_torch,
    _is_torch_module,
    _resolve_eos_token_ids,
    load_or_swap_lora_adapter,
)
from src.logging_utils import atomic_write_json
from src.model_loader import (
    _collect_candidate_configs,
    _collect_candidate_models,
    get_num_loops,
    get_text_tokenizer,
    set_num_loops,
)
from src.rewards import extract_boxed
from src.tasks import generate_nhop_sample

DIGIT_CLASSES: tuple[str, ...] = tuple("123456789")
LETTER_CLASSES: tuple[str, ...] = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
DIGIT_TO_IDX: dict[str, int] = {ch: i for i, ch in enumerate(DIGIT_CLASSES)}
LETTER_TO_IDX: dict[str, int] = {ch: i for i, ch in enumerate(LETTER_CLASSES)}


def generate_probe_dataset(
    depth: int = 6,
    num_samples: int = 400,
    seed: int = 5000,
    num_distractor_edges: int = 6,
) -> list[dict[str, Any]]:
    """Generate deterministic unseen Track A probe prompts (disjoint from train/val/test/sft)."""
    if depth < 1:
        raise ValueError(f"depth must be >= 1, got {depth}.")
    if num_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}.")
    rng = random.Random(seed)
    return [
        generate_nhop_sample(
            depth=depth,
            rng=rng,
            sample_id=f"probe_d{depth:02d}_{idx:05d}",
            num_distractor_edges=num_distractor_edges,
        )
        for idx in range(num_samples)
    ]


def _extract_core_bounds(model: Any) -> tuple[int, int] | None:
    """Locate (core_start, core_end) from loop_config across wrapped configs/modules."""
    for _, cfg in _collect_candidate_configs(model):
        loop_cfg = getattr(cfg, "loop_config", None)
        if isinstance(loop_cfg, Mapping) and "core_start" in loop_cfg and "core_end" in loop_cfg:
            return int(loop_cfg["core_start"]), int(loop_cfg["core_end"])
        if loop_cfg is not None and hasattr(loop_cfg, "core_start") and hasattr(loop_cfg, "core_end"):
            return int(getattr(loop_cfg, "core_start")), int(getattr(loop_cfg, "core_end"))

    for _, mod in _collect_candidate_models(model):
        if hasattr(mod, "core_start") and hasattr(mod, "core_end"):
            return int(getattr(mod, "core_start")), int(getattr(mod, "core_end"))
        loop_cfg = getattr(mod, "loop_config", None)
        if isinstance(loop_cfg, Mapping) and "core_start" in loop_cfg and "core_end" in loop_cfg:
            return int(loop_cfg["core_start"]), int(loop_cfg["core_end"])
        if loop_cfg is not None and hasattr(loop_cfg, "core_start") and hasattr(loop_cfg, "core_end"):
            return int(getattr(loop_cfg, "core_start")), int(getattr(loop_cfg, "core_end"))
    return None


def _is_layer_sequence(obj: Any) -> bool:
    if obj is None or isinstance(obj, (str, bytes, Mapping)):
        return False
    try:
        length = len(obj)
    except TypeError:
        return False
    if length < 1:
        return False
    try:
        _ = obj[0]
    except Exception:
        return False
    return True


def _find_decoder_layers(model: Any) -> tuple[str, Any] | None:
    """Find the decoder transformer layer sequence across wrapper/PEFT layers."""
    candidates = _collect_candidate_models(model)
    best: tuple[str, Any] | None = None
    for path, mod in candidates:
        for attr in ("layers", "h", "blocks"):
            seq = getattr(mod, attr, None)
            if _is_layer_sequence(seq):
                if best is None:
                    best = (f"{path}.{attr}", seq)
                elif "language" in path or "text" in path:
                    if len(seq) >= len(best[1]) or ("language" not in best[0] and "text" not in best[0]):
                        best = (f"{path}.{attr}", seq)
                elif len(seq) > len(best[1]):
                    best = (f"{path}.{attr}", seq)
    return best


def find_loop_core_exit_module(model: Any) -> tuple[Any, int]:
    """Return ``(core_exit_module, core_exit_layer_idx)`` for ``layers[core_end - 1]``.

    Raises ``RuntimeError`` loudly if ``loop_config`` or decoder ``layers`` cannot
    be found or if ``core_end`` is out of bounds.
    """
    bounds = _extract_core_bounds(model)
    if bounds is None:
        mod_names = [p for p, _ in _collect_candidate_models(model)[:20]]
        raise RuntimeError(
            "Could not find loop_config (core_start, core_end) on model. "
            f"Inspected modules (first 20): {mod_names}"
        )
    core_start, core_end = bounds
    layer_info = _find_decoder_layers(model)
    if layer_info is None:
        mod_names = [p for p, _ in _collect_candidate_models(model)[:20]]
        raise RuntimeError(
            f"Found loop_config core_start={core_start}, core_end={core_end} "
            f"but could not locate decoder layers sequence. Modules (first 20): {mod_names}"
        )
    layer_path, layers = layer_info
    exit_idx = core_end - 1
    if exit_idx < 0 or exit_idx >= len(layers):
        raise RuntimeError(
            f"Loop core_end={core_end} (exit_idx={exit_idx}) is out of bounds for "
            f"{layer_path} (len={len(layers)})."
        )
    return layers[exit_idx], exit_idx


def find_loop_core_mid_module(model: Any) -> tuple[Any, int] | None:
    """Return ``(block2_exit_module, idx)`` at midpoint of core (e.g. layer 11 for 6..18)."""
    bounds = _extract_core_bounds(model)
    if bounds is None:
        return None
    core_start, core_end = bounds
    if core_end - core_start < 2:
        return None
    layer_info = _find_decoder_layers(model)
    if layer_info is None:
        return None
    _, layers = layer_info
    mid_idx = core_start + (core_end - core_start) // 2 - 1
    if mid_idx < 0 or mid_idx >= len(layers) or mid_idx == core_end - 1:
        return None
    return layers[mid_idx], mid_idx


def _extract_last_token_float32_numpy(output: Any) -> np.ndarray:
    """Extract last-token hidden states as float32 numpy array of shape (batch, hidden_dim)."""
    hidden = output[0] if isinstance(output, (tuple, list)) and output else output
    if hasattr(hidden, "detach"):
        hidden = hidden.detach()
    if hasattr(hidden, "float"):
        hidden = hidden.float()
    if hasattr(hidden, "cpu"):
        hidden = hidden.cpu()
    if hasattr(hidden, "numpy"):
        arr = np.asarray(hidden.numpy(), dtype=np.float32)
    else:
        arr = np.asarray(hidden, dtype=np.float32)

    if arr.ndim == 3:
        return np.asarray(arr[:, -1, :], dtype=np.float32)
    if arr.ndim == 2:
        return np.asarray(arr, dtype=np.float32)
    raise RuntimeError(
        f"Unexpected hidden state shape from loop core exit hook: {arr.shape}."
    )


def extract_loop_residuals(
    model: Any,
    tokenizer: Any,
    rows: Sequence[dict[str, Any]],
    *,
    num_loops: int,
    batch_size: int = 8,
    reasoning_effort: str = "low",
    use_chat_template: bool = True,
) -> dict[str, Any]:
    """Capture last-prompt-token residual states after every loop pass ``l=1..num_loops``."""
    if not rows:
        raise ValueError("extract_loop_residuals received empty rows.")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")

    target_module, layer_idx = find_loop_core_exit_module(model)
    register_hook = getattr(target_module, "register_forward_hook", None)
    if not callable(register_hook):
        raise RuntimeError(
            f"Loop core exit module {type(target_module).__name__} (layer {layer_idx}) "
            "does not support register_forward_hook()."
        )

    torch_mod = _get_torch()
    use_torch = _is_torch_module(model, torch_mod)
    device = _get_model_device(model) if use_torch else None
    text_tok = get_text_tokenizer(tokenizer)
    eos_ids = _resolve_eos_token_ids(tokenizer, text_tok, model)
    _ensure_pad_token_id(text_tok, eos_ids)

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

    initial_loops = get_num_loops(model)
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
            model_cfg.use_cache = False
        except (AttributeError, TypeError):
            pass

    eval_fn = getattr(model, "eval", None)
    if callable(eval_fn):
        eval_fn()

    batch_passes: list[np.ndarray] = []
    block2_passes: list[np.ndarray] = []

    def _hook(_module: Any, _inputs: Any, output: Any) -> None:
        batch_passes.append(_extract_last_token_float32_numpy(output))

    def _hook_b2(_module: Any, _inputs: Any, output: Any) -> None:
        block2_passes.append(_extract_last_token_float32_numpy(output))

    collected_batches: list[np.ndarray] = []
    collected_b2_batches: list[np.ndarray] = []
    b2_valid = True
    b2_layer_idx: int | None = None
    b2_handle: Any | None = None

    mid_info = find_loop_core_mid_module(model)
    if mid_info is not None:
        b2_mod, b2_idx = mid_info
        b2_reg = getattr(b2_mod, "register_forward_hook", None)
        if callable(b2_reg):
            b2_layer_idx = b2_idx
            b2_handle = b2_reg(_hook_b2)
        else:
            b2_valid = False
    else:
        b2_valid = False

    handle = register_hook(_hook)
    ctx = torch_mod.inference_mode() if torch_mod is not None else nullcontext()

    try:
        set_num_loops(model, int(num_loops))
        with ctx:
            for start in range(0, len(prompts), batch_size):
                batch_prompts = prompts[start : start + batch_size]
                batch_passes.clear()
                block2_passes.clear()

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

                fwd_kwargs: dict[str, Any] = {"input_ids": input_ids}
                if attention_mask is not None:
                    fwd_kwargs["attention_mask"] = attention_mask
                fwd_kwargs["use_cache"] = False
                model(**fwd_kwargs)

                if len(batch_passes) != int(num_loops):
                    raise RuntimeError(
                        f"Loop core exit hook (layer {layer_idx}) fired {len(batch_passes)} "
                        f"times for batch starting at {start}, expected num_loops={num_loops}."
                    )
                # (num_loops, batch, hidden_dim) -> (batch, num_loops, hidden_dim)
                stacked = np.stack(batch_passes, axis=1)
                collected_batches.append(stacked)
                if b2_valid and len(block2_passes) == int(num_loops):
                    collected_b2_batches.append(np.stack(block2_passes, axis=1))
                else:
                    b2_valid = False
    finally:
        handle.remove()
        if b2_handle is not None:
            b2_handle.remove()
        set_num_loops(model, initial_loops)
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

    activations = np.concatenate(collected_batches, axis=0).astype(np.float32, copy=False)
    depth = int(rows[0].get("depth", len(rows[0].get("intermediate_states", [])) - 1))
    result: dict[str, Any] = {
        "activations": activations,
        "num_loops": int(num_loops),
        "depth": depth,
        "ids": [str(r.get("id", f"idx_{i}")) for i, r in enumerate(rows)],
        "intermediate_states": [list(r.get("intermediate_states", [])) for r in rows],
        "core_exit_layer_idx": int(layer_idx),
    }
    if b2_valid and collected_b2_batches:
        result["block2_activations"] = np.concatenate(collected_b2_batches, axis=0).astype(
            np.float32, copy=False
        )
        result["core_mid_layer_idx"] = int(b2_layer_idx) if b2_layer_idx is not None else -1
    return result


def save_probe_activations(
    output_dir: str | Path,
    tag: str,
    payload: Mapping[str, Any],
) -> tuple[Path, Path]:
    """Persist extracted residual states as float16 compressed .npz plus JSON metadata."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"{tag}_activations.npz"
    meta_path = out_dir / f"{tag}_meta.json"

    arr = np.asarray(payload["activations"], dtype=np.float16)
    arrays: dict[str, np.ndarray] = {"activations": arr}
    if payload.get("block2_activations") is not None:
        arrays["block2_activations"] = np.asarray(payload["block2_activations"], dtype=np.float16)
    np.savez_compressed(npz_path, **arrays)

    meta = {
        "tag": tag,
        "num_loops": int(payload["num_loops"]),
        "depth": int(payload["depth"]),
        "ids": list(payload["ids"]),
        "intermediate_states": [list(s) for s in payload["intermediate_states"]],
        "core_exit_layer_idx": int(payload.get("core_exit_layer_idx", -1)),
        "core_mid_layer_idx": payload.get("core_mid_layer_idx"),
        "has_block2_activations": "block2_activations" in arrays,
        "shape": list(arr.shape),
        "dtype": "float16",
    }
    atomic_write_json(meta_path, meta)
    return npz_path, meta_path


def load_probe_activations(output_dir: str | Path, tag: str) -> dict[str, Any]:
    """Load saved float16 compressed probe activations back as float32 + metadata."""
    out_dir = Path(output_dir)
    npz_path = out_dir / f"{tag}_activations.npz"
    meta_path = out_dir / f"{tag}_meta.json"
    with np.load(npz_path) as data:
        activations = np.asarray(data["activations"], dtype=np.float32)
        block2_activations = (
            np.asarray(data["block2_activations"], dtype=np.float32)
            if "block2_activations" in data.files
            else None
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    out: dict[str, Any] = {
        **meta,
        "activations": activations,
    }
    if block2_activations is not None:
        out["block2_activations"] = block2_activations
    return out


def _standardize_and_project(
    X_train: np.ndarray,
    X_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Standardize on train split and apply exact orthogonal thin SVD when H > N.

    For L2-regularized linear classifiers (LogisticRegression), rotating standardized
    features into the row space of X_train via thin SVD ``X_train = U S V^T`` is
    mathematically exact (``||V^T w||_2^2 == ||w||_2^2``) with zero test leakage and
    reduces high-dimensional hidden states (e.g. 2304 -> 300) for ~100x faster CV.
    """
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    X_tr = np.asarray(scaler.fit_transform(X_train), dtype=np.float64)
    X_te = np.asarray(scaler.transform(X_test), dtype=np.float64)
    n_train, hidden_dim = X_tr.shape
    if hidden_dim > n_train and n_train >= 2:
        U, S, Vt = np.linalg.svd(X_tr, full_matrices=False)
        Z_tr = U * S
        Z_te = X_te @ Vt.T
        return Z_tr, Z_te
    return X_tr, X_te


def _fit_predict_factor_probe(
    Z_train: np.ndarray,
    y_train: np.ndarray,
    Z_test: np.ndarray,
    *,
    c_grid: Sequence[float],
    seed: int,
    solver: str = "ridge",
) -> tuple[np.ndarray, float]:
    """Fit an L2-regularized linear probe on pre-standardized orthogonal features.

    Default ``solver="ridge"`` uses closed-form ``RidgeClassifierCV`` with exact
    leave-one-out cross-validation across 6 orders of magnitude of L2 penalty
    (``alphas``), running in ~10 ms/hop with zero iterative convergence stalls.
    ``solver="logistic"`` runs L2 ``LogisticRegression`` with 3-fold CV.
    """
    unique_classes = np.unique(y_train)
    if len(unique_classes) < 2:
        pred = np.full(len(Z_test), unique_classes[0], dtype=y_train.dtype)
        return pred, float(c_grid[0])

    if solver == "ridge":
        from sklearn.linear_model import RidgeClassifierCV

        alphas = tuple(
            sorted({float(a) for a in (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)})
        )
        clf = RidgeClassifierCV(alphas=alphas)
        clf.fit(Z_train, y_train)
        best_alpha = float(clf.alpha_)
        return clf.predict(Z_test), float(1.0 / best_alpha)

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score

    counts = Counter(y_train.tolist())
    min_count = min(counts.values())
    if len(c_grid) > 1 and min_count >= 3:
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
        best_c = float(c_grid[0])
        best_score = -1.0
        for c_val in c_grid:
            clf = LogisticRegression(C=float(c_val), max_iter=200, tol=1e-2, random_state=seed)
            score = float(np.mean(cross_val_score(clf, Z_train, y_train, cv=cv, scoring="accuracy")))
            if score > best_score:
                best_score = score
                best_c = float(c_val)
    else:
        best_c = 0.1 if 0.1 in c_grid else float(c_grid[0])

    model = LogisticRegression(C=best_c, max_iter=200, tol=1e-2, random_state=seed)
    model.fit(Z_train, y_train)
    return model.predict(Z_test), best_c


def train_factored_hop_probes(
    activations: np.ndarray,
    intermediate_states: Sequence[Sequence[str]],
    *,
    test_size: float = 0.25,
    seed: int = 42,
    c_grid: Sequence[float] = (0.01, 0.1, 1.0),
    solver: str = "ridge",
) -> dict[str, Any]:
    """Train factored digit (1-9) and letter (A-Z) L2 probes for every (loop, hop)."""
    arr = np.asarray(activations, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected activations shape (N, L, H), got {arr.shape}.")
    n_samples, num_loops, _hidden_dim = arr.shape
    if len(intermediate_states) != n_samples:
        raise ValueError(
            f"intermediate_states length ({len(intermediate_states)}) != N ({n_samples})."
        )
    if n_samples < 4:
        raise ValueError(f"Need at least 4 samples to split train/test probes, got {n_samples}.")

    num_hops = len(intermediate_states[0])
    if num_hops < 2 or any(len(seq) != num_hops for seq in intermediate_states):
        raise ValueError("All intermediate_states entries must share the same length >= 2.")

    letters = np.empty((n_samples, num_hops), dtype=np.int64)
    digits = np.empty((n_samples, num_hops), dtype=np.int64)
    for i, seq in enumerate(intermediate_states):
        for k, node in enumerate(seq):
            token = str(node).strip()
            if len(token) != 2 or token[0] not in LETTER_TO_IDX or token[1] not in DIGIT_TO_IDX:
                raise ValueError(
                    f"Expected 2-character node ID in A1-Z9 at sample={i}, hop={k}, got {token!r}."
                )
            letters[i, k] = LETTER_TO_IDX[token[0]]
            digits[i, k] = DIGIT_TO_IDX[token[1]]

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_samples)
    n_test = max(1, int(round(n_samples * float(test_size))))
    n_train = n_samples - n_test
    if n_train < 2:
        raise ValueError(f"Train split too small (n_train={n_train}) for n={n_samples}, test_size={test_size}.")
    test_idx = perm[:n_test]
    train_idx = perm[n_test:]

    digit_acc: list[list[float]] = []
    letter_acc: list[list[float]] = []
    joint_acc: list[list[float]] = []
    selected_c: list[list[dict[str, float]]] = []

    for l_idx in range(num_loops):
        Z_train, Z_test = _standardize_and_project(
            arr[train_idx, l_idx, :],
            arr[test_idx, l_idx, :],
        )
        d_row: list[float] = []
        l_row: list[float] = []
        j_row: list[float] = []
        c_row: list[dict[str, float]] = []
        for k in range(num_hops):
            y_d_train, y_d_test = digits[train_idx, k], digits[test_idx, k]
            y_l_train, y_l_test = letters[train_idx, k], letters[test_idx, k]

            pred_d, best_cd = _fit_predict_factor_probe(
                Z_train, y_d_train, Z_test, c_grid=c_grid, seed=seed, solver=solver
            )
            pred_l, best_cl = _fit_predict_factor_probe(
                Z_train, y_l_train, Z_test, c_grid=c_grid, seed=seed, solver=solver
            )
            ok_d = pred_d == y_d_test
            ok_l = pred_l == y_l_test
            d_row.append(float(np.mean(ok_d)))
            l_row.append(float(np.mean(ok_l)))
            j_row.append(float(np.mean(ok_d & ok_l)))
            c_row.append({"digit": best_cd, "letter": best_cl})

        digit_acc.append(d_row)
        letter_acc.append(l_row)
        joint_acc.append(j_row)
        selected_c.append(c_row)

    depth = num_hops - 1
    return {
        "num_loops": int(num_loops),
        "depth": int(depth),
        "num_train": int(n_train),
        "num_test": int(n_test),
        "hop_labels": [f"s_{k}" for k in range(num_hops)],
        "loop_labels": [f"Loop {l + 1}" for l in range(num_loops)],
        "digit_acc": digit_acc,
        "letter_acc": letter_acc,
        "joint_acc": joint_acc,
        "chance_digit": float(1.0 / len(DIGIT_CLASSES)),
        "chance_letter": float(1.0 / len(LETTER_CLASSES)),
        "chance_joint": float(1.0 / (len(DIGIT_CLASSES) * len(LETTER_CLASSES))),
        "selected_c": selected_c,
        "solver": solver,
    }


def _print_probe_table(tag: str, probe_res: Mapping[str, Any], label: str = "Block 3 (core exit)") -> None:
    hops = list(probe_res["hop_labels"])
    loops = list(probe_res["loop_labels"])
    d_mat = probe_res["digit_acc"]
    l_mat = probe_res["letter_acc"]
    hdr = " | ".join(f"{h:>5}" for h in hops)
    print(
        f"\n[probes] {tag} — {label} "
        f"(digit chance={100.0 * float(probe_res['chance_digit']):.1f}%, "
        f"letter chance={100.0 * float(probe_res['chance_letter']):.1f}%):",
        flush=True,
    )
    print(f"  Digit%   | {hdr}", flush=True)
    for l_name, row in zip(loops, d_mat):
        vals = " | ".join(f"{100.0 * float(v):5.1f}" for v in row)
        print(f"  {l_name:<8} | {vals}", flush=True)
    print(f"  Letter%  | {hdr}", flush=True)
    for l_name, row in zip(loops, l_mat):
        vals = " | ".join(f"{100.0 * float(v):5.1f}" for v in row)
        print(f"  {l_name:<8} | {vals}", flush=True)


def fit_saved_probe_activations(
    runs_root: str | Path = "runs",
    probe_subdir: str = "final_eval/probes",
    *,
    tags: Sequence[str] | None = None,
    seed: int = 42,
    test_size: float = 0.25,
    c_grid: Sequence[float] = (0.01, 0.1, 1.0),
    fit_block2: bool = True,
    resume: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Fit factored linear probes purely on CPU from saved ``*_activations.npz`` files."""
    probe_root = Path(runs_root) / probe_subdir
    if not probe_root.exists():
        return {"probe_root": probe_root, "summary_path": None, "results": {}}

    if tags is None:
        discovered_tags = sorted(
            p.name[: -len("_activations.npz")]
            for p in probe_root.glob("*_activations.npz")
            if (probe_root / f"{p.name[: -len('_activations.npz')]}_meta.json").exists()
        )
    else:
        discovered_tags = list(tags)

    if not discovered_tags:
        return {"probe_root": probe_root, "summary_path": None, "results": {}}

    suite_results: dict[str, Any] = {}
    depth_val: int | None = None
    num_samples_val: int | None = None

    for idx, tag in enumerate(discovered_tags):
        res_path = probe_root / f"{tag}_probe_results.json"
        if resume and res_path.exists():
            probe_res = json.loads(res_path.read_text(encoding="utf-8"))
            suite_results[tag] = probe_res
            depth_val = int(probe_res.get("depth", depth_val or 0))
            num_samples_val = int(probe_res.get("num_train", 0)) + int(probe_res.get("num_test", 0))
            if verbose:
                print(f"[probes-cpu {idx + 1}/{len(discovered_tags)}] {tag}: loaded cached {res_path.name}", flush=True)
                _print_probe_table(tag, probe_res)
            continue

        t_start = time.perf_counter()
        payload = load_probe_activations(probe_root, tag)
        depth_val = int(payload["depth"])
        num_samples_val = int(payload["activations"].shape[0])
        if verbose:
            print(
                f"[probes-cpu {idx + 1}/{len(discovered_tags)}] {tag}: "
                f"loaded shape={tuple(payload['activations'].shape)} — fitting closed-form Ridge LOOCV probes...",
                flush=True,
            )

        probe_res = train_factored_hop_probes(
            payload["activations"],
            payload["intermediate_states"],
            test_size=test_size,
            seed=seed,
            c_grid=c_grid,
        )
        probe_res["tag"] = tag
        probe_res["core_exit_layer_idx"] = int(payload.get("core_exit_layer_idx", -1))

        if fit_block2 and payload.get("block2_activations") is not None:
            b2_res = train_factored_hop_probes(
                payload["block2_activations"],
                payload["intermediate_states"],
                test_size=test_size,
                seed=seed,
                c_grid=c_grid,
            )
            b2_res["core_mid_layer_idx"] = payload.get("core_mid_layer_idx")
            probe_res["block2"] = b2_res

        atomic_write_json(res_path, probe_res)
        suite_results[tag] = probe_res

        if verbose:
            dt = time.perf_counter() - t_start
            print(f"[probes-cpu {idx + 1}/{len(discovered_tags)}] {tag}: done in {dt:.2f}s", flush=True)
            _print_probe_table(tag, probe_res, label=f"Block 3 (layer {probe_res['core_exit_layer_idx']})")
            if "block2" in probe_res:
                b2_idx = probe_res["block2"].get("core_mid_layer_idx")
                _print_probe_table(tag, probe_res["block2"], label=f"Block 2 (layer {b2_idx})")

    summary_path = probe_root / "probe_summary.json"
    atomic_write_json(
        summary_path,
        {
            "probe_root": str(probe_root),
            "depth": int(depth_val) if depth_val is not None else -1,
            "num_samples": int(num_samples_val) if num_samples_val is not None else 0,
            "seed": int(seed),
            "results": suite_results,
        },
    )
    return {
        "probe_root": probe_root,
        "summary_path": summary_path,
        "results": suite_results,
    }


def run_probe_suite(
    model: Any,
    tokenizer: Any,
    run_specs: Sequence[Mapping[str, Any]],
    *,
    runs_root: str | Path = "runs",
    probe_subdir: str = "final_eval/probes",
    depth: int = 6,
    num_samples: int = 400,
    seed: int = 5000,
    batch_size: int = 8,
    reasoning_effort: str = "low",
    extract_only: bool = False,
    resume: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Extract loop residuals on GPU and optionally train factored hop probes."""
    probe_root = Path(runs_root) / probe_subdir
    probe_root.mkdir(parents=True, exist_ok=True)
    rows = generate_probe_dataset(depth=depth, num_samples=num_samples, seed=seed)

    active_model = model
    suite_results: dict[str, Any] = {}
    extracted_tags: list[str] = []

    for idx, spec in enumerate(run_specs):
        tag = str(spec["tag"])
        adapter_path = spec.get("adapter_path")
        num_loops = int(spec["num_loops"])
        npz_path = probe_root / f"{tag}_activations.npz"
        meta_path = probe_root / f"{tag}_meta.json"
        res_path = probe_root / f"{tag}_probe_results.json"

        if resume and npz_path.exists() and meta_path.exists():
            if verbose:
                print(
                    f"[probes {idx + 1}/{len(run_specs)}] {tag}: cached activations found at {npz_path}",
                    flush=True,
                )
            payload = None if extract_only else load_probe_activations(probe_root, tag)
        else:
            if verbose:
                print(
                    f"[probes {idx + 1}/{len(run_specs)}] {tag}: extracting L={num_loops} residuals "
                    f"(d={depth}, n={num_samples}, adapter={adapter_path or '<base>'})",
                    flush=True,
                )
            active_model = load_or_swap_lora_adapter(
                active_model,
                adapter_path,
                adapter_name=f"probe_{idx}",
            )
            payload = extract_loop_residuals(
                active_model,
                tokenizer,
                rows,
                num_loops=num_loops,
                batch_size=batch_size,
                reasoning_effort=reasoning_effort,
            )
            save_probe_activations(probe_root, tag, payload)

        extracted_tags.append(tag)
        if extract_only:
            continue

        assert payload is not None
        probe_res = train_factored_hop_probes(
            payload["activations"],
            payload["intermediate_states"],
            seed=42,
        )
        probe_res["tag"] = tag
        probe_res["adapter_path"] = str(adapter_path) if adapter_path is not None else None
        probe_res["core_exit_layer_idx"] = int(payload.get("core_exit_layer_idx", -1))
        if payload.get("block2_activations") is not None:
            b2_res = train_factored_hop_probes(
                payload["block2_activations"],
                payload["intermediate_states"],
                seed=42,
            )
            b2_res["core_mid_layer_idx"] = payload.get("core_mid_layer_idx")
            probe_res["block2"] = b2_res
        atomic_write_json(res_path, probe_res)
        suite_results[tag] = probe_res

        if verbose:
            final_d = [round(x, 3) for x in probe_res["digit_acc"][-1]]
            print(
                f"[probes] {tag}: final-loop digit_acc={final_d} (chance={probe_res['chance_digit']:.3f})",
                flush=True,
            )

    if extract_only:
        return {
            "model": active_model,
            "probe_root": probe_root,
            "summary_path": None,
            "extracted_tags": extracted_tags,
            "results": {},
        }

    summary_path = probe_root / "probe_summary.json"
    atomic_write_json(
        summary_path,
        {
            "probe_root": str(probe_root),
            "depth": int(depth),
            "num_samples": int(num_samples),
            "seed": int(seed),
            "results": suite_results,
        },
    )
    return {
        "model": active_model,
        "probe_root": probe_root,
        "summary_path": summary_path,
        "extracted_tags": extracted_tags,
        "results": suite_results,
    }


# ---------------------------------------------------------------------------
# Decode-position probing (probing hidden states right before each emitted hop)
# ---------------------------------------------------------------------------

def _search_hop_char_starts(
    text: str,
    states: Sequence[str],
    *,
    start_cursor: int = 0,
) -> list[int] | None:
    """Find sequential word-bounded character start offsets for ``states`` in ``text``."""
    cursor = start_cursor
    starts: list[int] = []
    for node in states:
        pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(str(node).strip())}(?![A-Za-z0-9])")
        match = pat.search(text, cursor)
        if match is None:
            return None
        starts.append(match.start())
        cursor = match.end()
    return starts


def locate_hop_pre_emission_positions(
    completion_ids: Sequence[int],
    intermediate_states: Sequence[str],
    text_tok: Any,
    prompt_len: int,
) -> list[int] | None:
    """Return absolute token indices right BEFORE each hop ``s_1..s_d`` is revealed.

    Given ``intermediate_states = [s_0, s_1, ..., s_d]`` and generated ``completion_ids``,
    returns ``positions`` of length ``d`` where ``positions[k]`` is the exact token index
    in ``prompt_ids + completion_ids`` immediately preceding the first token that reveals
    any character of ``s_{k+1}`` (strictly zero leakage of ``s_{k+1}``).
    Returns ``None`` if ``s_1..s_d`` do not appear sequentially in the completion.
    """
    comp = [int(t) for t in completion_ids]
    if not comp or len(intermediate_states) < 2 or prompt_len < 1:
        return None

    prefixes: list[str] = [
        str(text_tok.decode(comp[: j + 1], skip_special_tokens=False))
        for j in range(len(comp))
    ]
    full_text = prefixes[-1]
    if not full_text:
        return None

    s0 = str(intermediate_states[0]).strip()
    targets = [str(s).strip() for s in intermediate_states[1:]]

    # Prefer matching s_1..s_d after the first occurrence of start node s_0 when feasible.
    char_starts: list[int] | None = None
    m0 = re.search(rf"(?<![A-Za-z0-9]){re.escape(s0)}(?![A-Za-z0-9])", full_text)
    if m0 is not None:
        char_starts = _search_hop_char_starts(full_text, targets, start_cursor=m0.end())
    if char_starts is None:
        char_starts = _search_hop_char_starts(full_text, targets, start_cursor=0)
    if char_starts is None:
        return None

    positions: list[int] = []
    for c_start in char_starts:
        tok_idx: int | None = None
        for j, pref in enumerate(prefixes):
            if len(pref) > c_start:
                tok_idx = j
                break
        if tok_idx is None:
            return None
        if tok_idx > 0 and len(prefixes[tok_idx - 1]) > c_start:
            return None
        abs_pos = int(prompt_len + tok_idx - 1)
        if abs_pos < 0:
            return None
        positions.append(abs_pos)
    return positions


def _strip_completion_after_eos_or_pad(
    token_ids: Sequence[int],
    eos_ids: Sequence[int],
    pad_id: int | None,
) -> list[int]:
    """Trim generated completion IDs cleanly at first EOS (inclusive) or trailing pad."""
    eos_set = {int(x) for x in eos_ids}
    out: list[int] = []
    for raw in token_ids:
        tid = int(raw)
        if pad_id is not None and tid == int(pad_id) and tid not in eos_set:
            break
        out.append(tid)
        if tid in eos_set:
            break
    return out


def generate_decode_probe_traces(
    model: Any,
    tokenizer: Any,
    rows: Sequence[dict[str, Any]],
    *,
    num_loops: int = 3,
    batch_size: int = 8,
    max_new_tokens: int = 192,
    reasoning_effort: str = "low",
    use_chat_template: bool = True,
    require_correct: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Generate greedy CoTs and align exact pre-emission token indices for every hop."""
    if not rows:
        raise ValueError("generate_decode_probe_traces received empty rows.")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")

    torch_mod = _get_torch()
    use_torch = _is_torch_module(model, torch_mod)
    device = _get_model_device(model) if use_torch else None
    text_tok = get_text_tokenizer(tokenizer)
    eos_ids = _resolve_eos_token_ids(tokenizer, text_tok, model)
    pad_id = _ensure_pad_token_id(text_tok, eos_ids)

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

    initial_loops = get_num_loops(model)
    was_training = bool(getattr(model, "training", False))
    orig_padding_side = getattr(text_tok, "padding_side", None)
    if hasattr(text_tok, "padding_side"):
        try:
            text_tok.padding_side = "left"
        except (AttributeError, TypeError):
            pass
    eval_fn = getattr(model, "eval", None)
    if callable(eval_fn):
        eval_fn()

    traces: list[dict[str, Any]] = []
    num_correct = 0
    num_aligned = 0
    total_tokens = 0
    t0 = time.perf_counter()
    ctx = torch_mod.inference_mode() if torch_mod is not None else nullcontext()

    try:
        set_num_loops(model, int(num_loops))
        with ctx:
            n_batches = (len(rows) + batch_size - 1) // batch_size
            for b_idx, start in enumerate(range(0, len(rows), batch_size)):
                batch_rows = rows[start : start + batch_size]
                batch_prompts = prompts[start : start + batch_size]

                tok_kwargs: dict[str, Any] = {"padding": True}
                if use_torch:
                    tok_kwargs["return_tensors"] = "pt"
                encoded = text_tok(batch_prompts, **tok_kwargs)
                input_ids = encoded["input_ids"]
                attention_mask = encoded.get("attention_mask")
                padded_prompt_len = (
                    int(input_ids.shape[1]) if hasattr(input_ids, "shape") else len(input_ids[0])
                )

                if use_torch and device is not None:
                    input_ids = input_ids.to(device)
                    if attention_mask is not None:
                        attention_mask = attention_mask.to(device)

                gen_kwargs: dict[str, Any] = {
                    "input_ids": input_ids,
                    "max_new_tokens": int(max_new_tokens),
                    "do_sample": False,
                    "pad_token_id": pad_id,
                }
                if attention_mask is not None:
                    gen_kwargs["attention_mask"] = attention_mask
                if eos_ids:
                    gen_kwargs["eos_token_id"] = eos_ids if len(eos_ids) > 1 else eos_ids[0]

                generated = model.generate(**gen_kwargs)

                for i, row in enumerate(batch_rows):
                    if hasattr(input_ids, "tolist"):
                        p_row = input_ids[i].tolist()
                        m_row = attention_mask[i].tolist() if attention_mask is not None else [1] * len(p_row)
                    else:
                        p_row = list(input_ids[i])
                        m_row = list(attention_mask[i]) if attention_mask is not None else [1] * len(p_row)
                    prompt_ids = [int(tid) for tid, m in zip(p_row, m_row) if int(m) != 0]

                    full_row = generated[i].tolist() if hasattr(generated, "tolist") else list(generated[i])
                    raw_comp = full_row[padded_prompt_len:]
                    comp_ids = _strip_completion_after_eos_or_pad(raw_comp, eos_ids, pad_id)
                    total_tokens += len(comp_ids)

                    comp_text = str(text_tok.decode(comp_ids, skip_special_tokens=True))
                    pred = extract_boxed(comp_text)
                    gt = str(row["ground_truth"]).strip()
                    is_correct = pred is not None and pred.strip() == gt
                    if is_correct:
                        num_correct += 1

                    if require_correct and not is_correct:
                        continue

                    hop_positions = locate_hop_pre_emission_positions(
                        comp_ids,
                        row["intermediate_states"],
                        text_tok,
                        prompt_len=len(prompt_ids),
                    )
                    if hop_positions is None:
                        continue

                    num_aligned += 1
                    traces.append(
                        {
                            "id": str(row.get("id", f"idx_{start + i}")),
                            "depth": int(row["depth"]),
                            "ground_truth": gt,
                            "extracted_pred": pred,
                            "correct": bool(is_correct),
                            "intermediate_states": list(row["intermediate_states"]),
                            "prompt_len": len(prompt_ids),
                            "completion_len": len(comp_ids),
                            "full_input_ids": prompt_ids + comp_ids,
                            "hop_positions": hop_positions,
                            "completion_text": comp_text,
                        }
                    )

                if verbose:
                    seen = start + len(batch_rows)
                    elapsed_m = (time.perf_counter() - t0) / 60.0
                    print(
                        f"[decode_gen {b_idx + 1}/{n_batches}] seen={seen}/{len(rows)} "
                        f"correct={num_correct}/{seen} aligned={num_aligned}/{seen} "
                        f"mean_tok={total_tokens / seen:.1f} ({elapsed_m:.1f}m elapsed)",
                        flush=True,
                    )
                _clear_cuda_cache(torch_mod)
    finally:
        set_num_loops(model, initial_loops)
        if hasattr(text_tok, "padding_side"):
            try:
                text_tok.padding_side = orig_padding_side
            except (AttributeError, TypeError):
                pass
        train_fn = getattr(model, "train", None)
        if was_training and callable(train_fn):
            train_fn()
        _clear_cuda_cache(torch_mod)

    return {
        "num_prompts": len(rows),
        "num_correct": int(num_correct),
        "num_aligned": int(num_aligned),
        "mean_tokens": float(total_tokens / len(rows)),
        "depth": int(rows[0]["depth"]),
        "num_loops": int(num_loops),
        "traces": traces,
    }


def _gather_positions_float32_numpy(
    output: Any,
    batch_positions: Sequence[Sequence[int]],
) -> np.ndarray:
    """Gather per-example token positions from hook output -> (batch, num_pos, hidden_dim)."""
    hidden = output[0] if isinstance(output, (tuple, list)) and output else output
    if hasattr(hidden, "detach"):
        hidden = hidden.detach()
    if hasattr(hidden, "float"):
        hidden = hidden.float()
    if hasattr(hidden, "cpu"):
        hidden = hidden.cpu()
    arr = np.asarray(hidden.numpy() if hasattr(hidden, "numpy") else hidden, dtype=np.float32)
    if arr.ndim != 3:
        raise RuntimeError(f"Expected 3D hidden state (B, T, H), got {arr.shape}.")
    gathered = [arr[b, list(pos_list), :] for b, pos_list in enumerate(batch_positions)]
    return np.stack(gathered, axis=0).astype(np.float32, copy=False)


def extract_decode_position_residuals(
    model: Any,
    tokenizer: Any,
    traces: Sequence[Mapping[str, Any]],
    *,
    num_loops: int = 3,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Extract teacher-forced loop residuals at every hop pre-emission token position.

    Uses right-padding with ``use_cache=False`` so absolute hop positions remain exact
    without shifting. Returns activations of shape ``(N, L, D, H)``.
    """
    if not traces:
        raise ValueError("extract_decode_position_residuals received empty traces.")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")

    target_module, layer_idx = find_loop_core_exit_module(model)
    register_hook = getattr(target_module, "register_forward_hook", None)
    if not callable(register_hook):
        raise RuntimeError(
            f"Loop core exit module {type(target_module).__name__} (layer {layer_idx}) "
            "does not support register_forward_hook()."
        )

    torch_mod = _get_torch()
    use_torch = _is_torch_module(model, torch_mod)
    device = _get_model_device(model) if use_torch else None
    text_tok = get_text_tokenizer(tokenizer)
    eos_ids = _resolve_eos_token_ids(tokenizer, text_tok, model)
    pad_id = _ensure_pad_token_id(text_tok, eos_ids)

    initial_loops = get_num_loops(model)
    was_training = bool(getattr(model, "training", False))
    model_cfg = getattr(model, "config", None)
    orig_use_cache = getattr(model_cfg, "use_cache", None) if model_cfg is not None else None
    if model_cfg is not None and orig_use_cache is not None:
        try:
            model_cfg.use_cache = False
        except (AttributeError, TypeError):
            pass
    eval_fn = getattr(model, "eval", None)
    if callable(eval_fn):
        eval_fn()

    batch_passes: list[np.ndarray] = []
    block2_passes: list[np.ndarray] = []
    active_positions: list[list[int]] = []

    def _hook(_module: Any, _inputs: Any, output: Any) -> None:
        batch_passes.append(_gather_positions_float32_numpy(output, active_positions))

    def _hook_b2(_module: Any, _inputs: Any, output: Any) -> None:
        block2_passes.append(_gather_positions_float32_numpy(output, active_positions))

    collected_batches: list[np.ndarray] = []
    collected_b2_batches: list[np.ndarray] = []
    b2_valid = True
    b2_layer_idx: int | None = None
    b2_handle: Any | None = None

    mid_info = find_loop_core_mid_module(model)
    if mid_info is not None:
        b2_mod, b2_idx = mid_info
        b2_reg = getattr(b2_mod, "register_forward_hook", None)
        if callable(b2_reg):
            b2_layer_idx = b2_idx
            b2_handle = b2_reg(_hook_b2)
        else:
            b2_valid = False
    else:
        b2_valid = False

    handle = register_hook(_hook)
    ctx = torch_mod.inference_mode() if torch_mod is not None else nullcontext()

    try:
        set_num_loops(model, int(num_loops))
        with ctx:
            for start in range(0, len(traces), batch_size):
                batch = traces[start : start + batch_size]
                seqs = [list(t["full_input_ids"]) for t in batch]
                active_positions = [list(t["hop_positions"]) for t in batch]
                max_len = max(len(s) for s in seqs)

                # Right-pad so every real token index 0..len(s)-1 stays unshifted.
                padded_ids = [s + [int(pad_id)] * (max_len - len(s)) for s in seqs]
                padded_mask = [[1] * len(s) + [0] * (max_len - len(s)) for s in seqs]

                if use_torch and torch_mod is not None:
                    input_ids: Any = torch_mod.tensor(padded_ids, dtype=torch_mod.long)
                    attention_mask: Any = torch_mod.tensor(padded_mask, dtype=torch_mod.long)
                    if device is not None:
                        input_ids = input_ids.to(device)
                        attention_mask = attention_mask.to(device)
                else:
                    input_ids = padded_ids
                    attention_mask = padded_mask

                batch_passes.clear()
                block2_passes.clear()
                model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)

                if len(batch_passes) != int(num_loops):
                    raise RuntimeError(
                        f"Decode probe exit hook (layer {layer_idx}) fired {len(batch_passes)} "
                        f"times for batch starting at {start}, expected num_loops={num_loops}."
                    )
                # (L, B, D, H) -> (B, L, D, H)
                collected_batches.append(np.stack(batch_passes, axis=1))
                if b2_valid and len(block2_passes) == int(num_loops):
                    collected_b2_batches.append(np.stack(block2_passes, axis=1))
                else:
                    b2_valid = False
    finally:
        handle.remove()
        if b2_handle is not None:
            b2_handle.remove()
        set_num_loops(model, initial_loops)
        if model_cfg is not None and orig_use_cache is not None:
            try:
                model_cfg.use_cache = orig_use_cache
            except (AttributeError, TypeError):
                pass
        train_fn = getattr(model, "train", None)
        if was_training and callable(train_fn):
            train_fn()
        _clear_cuda_cache(torch_mod)

    activations = np.concatenate(collected_batches, axis=0).astype(np.float32, copy=False)
    depth = int(traces[0]["depth"])
    result: dict[str, Any] = {
        "activations": activations,
        "num_loops": int(num_loops),
        "depth": depth,
        "ids": [str(t["id"]) for t in traces],
        "intermediate_states": [list(t["intermediate_states"]) for t in traces],
        "hop_positions": [list(t["hop_positions"]) for t in traces],
        "core_exit_layer_idx": int(layer_idx),
    }
    if b2_valid and collected_b2_batches:
        result["block2_activations"] = np.concatenate(collected_b2_batches, axis=0).astype(
            np.float32, copy=False
        )
        result["core_mid_layer_idx"] = int(b2_layer_idx) if b2_layer_idx is not None else -1
    return result


def save_decode_probe_activations(
    output_dir: str | Path,
    tag: str,
    payload: Mapping[str, Any],
) -> tuple[Path, Path]:
    """Persist 4D (N, L, D, H) decode-position residuals as float16 compressed .npz + JSON."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"{tag}_decode_activations.npz"
    meta_path = out_dir / f"{tag}_decode_meta.json"

    arr = np.asarray(payload["activations"], dtype=np.float16)
    arrays: dict[str, np.ndarray] = {"activations": arr}
    if payload.get("block2_activations") is not None:
        arrays["block2_activations"] = np.asarray(payload["block2_activations"], dtype=np.float16)
    np.savez_compressed(npz_path, **arrays)

    meta = {
        "tag": tag,
        "num_loops": int(payload["num_loops"]),
        "depth": int(payload["depth"]),
        "ids": list(payload["ids"]),
        "intermediate_states": [list(s) for s in payload["intermediate_states"]],
        "hop_positions": [list(p) for p in payload.get("hop_positions", [])],
        "core_exit_layer_idx": int(payload.get("core_exit_layer_idx", -1)),
        "core_mid_layer_idx": payload.get("core_mid_layer_idx"),
        "has_block2_activations": "block2_activations" in arrays,
        "shape": list(arr.shape),
        "dtype": "float16",
    }
    atomic_write_json(meta_path, meta)
    return npz_path, meta_path


def load_decode_probe_activations(output_dir: str | Path, tag: str) -> dict[str, Any]:
    """Load saved float16 4D (N, L, D, H) decode-position activations back as float32."""
    out_dir = Path(output_dir)
    npz_path = out_dir / f"{tag}_decode_activations.npz"
    meta_path = out_dir / f"{tag}_decode_meta.json"
    with np.load(npz_path) as data:
        activations = np.asarray(data["activations"], dtype=np.float32)
        block2_activations = (
            np.asarray(data["block2_activations"], dtype=np.float32)
            if "block2_activations" in data.files
            else None
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    out: dict[str, Any] = {**meta, "activations": activations}
    if block2_activations is not None:
        out["block2_activations"] = block2_activations
    return out


def train_decode_position_probes(
    activations: np.ndarray,
    intermediate_states: Sequence[Sequence[str]],
    *,
    test_size: float = 0.25,
    seed: int = 42,
    c_grid: Sequence[float] = (0.01, 0.1, 1.0),
    solver: str = "ridge",
) -> dict[str, Any]:
    """Train prompt-split decode-position probes for current, +1 hop, +2 lookahead, and final.

    ``activations`` has shape ``(N, L, D, H)`` where position ``k`` (``0..D-1``) is the
    hidden state immediately BEFORE hop ``s_{k+1}`` is emitted.
    """
    arr = np.asarray(activations, dtype=np.float32)
    if arr.ndim != 4:
        raise ValueError(f"Expected 4D decode activations (N, L, D, H), got {arr.shape}.")
    n_prompts, num_loops, depth, hidden_dim = arr.shape
    if len(intermediate_states) != n_prompts:
        raise ValueError(
            f"intermediate_states length ({len(intermediate_states)}) != N ({n_prompts})."
        )
    if n_prompts < 4:
        raise ValueError(f"Need at least 4 prompts for decode probes, got {n_prompts}.")
    if depth < 2:
        raise ValueError(f"Expected depth >= 2, got {depth}.")
    if any(len(seq) != depth + 1 for seq in intermediate_states):
        raise ValueError(f"Every intermediate_states entry must have length depth + 1 = {depth + 1}.")

    letters = np.empty((n_prompts, depth + 1), dtype=np.int64)
    digits = np.empty((n_prompts, depth + 1), dtype=np.int64)
    for i, seq in enumerate(intermediate_states):
        for k, node in enumerate(seq):
            token = str(node).strip()
            if len(token) != 2 or token[0] not in LETTER_TO_IDX or token[1] not in DIGIT_TO_IDX:
                raise ValueError(f"Invalid node ID {token!r} at sample={i}, hop={k}.")
            letters[i, k] = LETTER_TO_IDX[token[0]]
            digits[i, k] = DIGIT_TO_IDX[token[1]]

    # Strict prompt-level 75/25 split (zero leakage across hops of the same graph).
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_prompts)
    n_test = max(1, int(round(n_prompts * float(test_size))))
    n_train = n_prompts - n_test
    if n_train < 2:
        raise ValueError(f"Train split too small (n_train={n_train}).")
    test_idx = perm[:n_test]
    train_idx = perm[n_test:]

    # Interior positions where s_k (current), s_{k+1} (+1 next), and s_{k+2} (+2 lookahead) all exist.
    interior_ks = list(range(1, depth - 1)) if depth >= 3 else [0]
    # Early positions where final state s_D is at least 3 hops away (or >=2 for small depth).
    final_ks = list(range(0, max(1, depth - 2)))

    pooled_targets = ("current_s_k", "next_1hop", "lookahead_2hop", "final_s_d")
    pooled_digit: dict[str, list[float]] = {t: [] for t in pooled_targets}
    pooled_letter: dict[str, list[float]] = {t: [] for t in pooled_targets}

    per_hop_next_digit: list[list[float]] = []
    per_hop_next_letter: list[list[float]] = []
    per_hop_look2_digit: list[list[float]] = []
    per_hop_look2_letter: list[list[float]] = []

    for l_idx in range(num_loops):
        # 1) Pooled interior positions (current_s_k, next_1hop, lookahead_2hop)
        X_tr_int = arr[train_idx, l_idx, :, :][:, interior_ks, :].reshape(-1, hidden_dim)
        X_te_int = arr[test_idx, l_idx, :, :][:, interior_ks, :].reshape(-1, hidden_dim)
        Z_tr_int, Z_te_int = _standardize_and_project(X_tr_int, X_te_int)

        offset_specs = [
            ("current_s_k", [k for k in interior_ks]),
            ("next_1hop", [k + 1 for k in interior_ks]),
            ("lookahead_2hop", [k + 2 for k in interior_ks]),
        ]
        for name, target_ks in offset_specs:
            yd_tr = digits[train_idx][:, target_ks].reshape(-1)
            yd_te = digits[test_idx][:, target_ks].reshape(-1)
            yl_tr = letters[train_idx][:, target_ks].reshape(-1)
            yl_te = letters[test_idx][:, target_ks].reshape(-1)

            pd, _ = _fit_predict_factor_probe(Z_tr_int, yd_tr, Z_te_int, c_grid=c_grid, seed=seed, solver=solver)
            pl, _ = _fit_predict_factor_probe(Z_tr_int, yl_tr, Z_te_int, c_grid=c_grid, seed=seed, solver=solver)
            pooled_digit[name].append(float(np.mean(pd == yd_te)))
            pooled_letter[name].append(float(np.mean(pl == yl_te)))

        # 2) Pooled final target s_D from early decode positions (k <= depth - 3)
        X_tr_fin = arr[train_idx, l_idx, :, :][:, final_ks, :].reshape(-1, hidden_dim)
        X_te_fin = arr[test_idx, l_idx, :, :][:, final_ks, :].reshape(-1, hidden_dim)
        Z_tr_fin, Z_te_fin = _standardize_and_project(X_tr_fin, X_te_fin)
        yd_tr_f = np.repeat(digits[train_idx, depth], len(final_ks))
        yd_te_f = np.repeat(digits[test_idx, depth], len(final_ks))
        yl_tr_f = np.repeat(letters[train_idx, depth], len(final_ks))
        yl_te_f = np.repeat(letters[test_idx, depth], len(final_ks))
        pd_f, _ = _fit_predict_factor_probe(Z_tr_fin, yd_tr_f, Z_te_fin, c_grid=c_grid, seed=seed, solver=solver)
        pl_f, _ = _fit_predict_factor_probe(Z_tr_fin, yl_tr_f, Z_te_fin, c_grid=c_grid, seed=seed, solver=solver)
        pooled_digit["final_s_d"].append(float(np.mean(pd_f == yd_te_f)))
        pooled_letter["final_s_d"].append(float(np.mean(pl_f == yl_te_f)))

        # 3) Per-hop position breakdown (k = 0..depth-1)
        row_n_d: list[float] = []
        row_n_l: list[float] = []
        row_2_d: list[float] = []
        row_2_l: list[float] = []
        for k in range(depth):
            Z_tr_k, Z_te_k = _standardize_and_project(
                arr[train_idx, l_idx, k, :],
                arr[test_idx, l_idx, k, :],
            )
            pd1, _ = _fit_predict_factor_probe(
                Z_tr_k, digits[train_idx, k + 1], Z_te_k, c_grid=c_grid, seed=seed, solver=solver
            )
            pl1, _ = _fit_predict_factor_probe(
                Z_tr_k, letters[train_idx, k + 1], Z_te_k, c_grid=c_grid, seed=seed, solver=solver
            )
            row_n_d.append(float(np.mean(pd1 == digits[test_idx, k + 1])))
            row_n_l.append(float(np.mean(pl1 == letters[test_idx, k + 1])))

            if k + 2 <= depth:
                pd2, _ = _fit_predict_factor_probe(
                    Z_tr_k, digits[train_idx, k + 2], Z_te_k, c_grid=c_grid, seed=seed, solver=solver
                )
                pl2, _ = _fit_predict_factor_probe(
                    Z_tr_k, letters[train_idx, k + 2], Z_te_k, c_grid=c_grid, seed=seed, solver=solver
                )
                row_2_d.append(float(np.mean(pd2 == digits[test_idx, k + 2])))
                row_2_l.append(float(np.mean(pl2 == letters[test_idx, k + 2])))

        per_hop_next_digit.append(row_n_d)
        per_hop_next_letter.append(row_n_l)
        per_hop_look2_digit.append(row_2_d)
        per_hop_look2_letter.append(row_2_l)

    return {
        "num_loops": int(num_loops),
        "depth": int(depth),
        "num_prompts_train": int(n_train),
        "num_prompts_test": int(n_test),
        "interior_positions": interior_ks,
        "final_positions": final_ks,
        "loop_labels": [f"Loop {l + 1}" for l in range(num_loops)],
        "pooled_digit": pooled_digit,
        "pooled_letter": pooled_letter,
        "per_hop_next_digit": per_hop_next_digit,
        "per_hop_next_letter": per_hop_next_letter,
        "per_hop_lookahead2_digit": per_hop_look2_digit,
        "per_hop_lookahead2_letter": per_hop_look2_letter,
        "chance_digit": float(1.0 / len(DIGIT_CLASSES)),
        "chance_letter": float(1.0 / len(LETTER_CLASSES)),
        "solver": solver,
    }


def _print_decode_probe_table(tag: str, res: Mapping[str, Any], label: str) -> None:
    loops = list(res["loop_labels"])
    cols = [
        ("current_s_k", "Curr s_k"),
        ("next_1hop", "+1 s_{k+1}"),
        ("lookahead_2hop", "+2 s_{k+2}"),
        ("final_s_d", f"Final s_{res['depth']}"),
    ]
    hdr = " | ".join(f"{title:>10}" for _, title in cols)
    print(
        f"\n[decode-probes] {tag} — {label} "
        f"(prompts train/test={res['num_prompts_train']}/{res['num_prompts_test']}, "
        f"digit chance={100.0 * float(res['chance_digit']):.1f}%, "
        f"letter chance={100.0 * float(res['chance_letter']):.1f}%):",
        flush=True,
    )
    print(f"  Digit%   | {hdr}", flush=True)
    for l_idx, l_name in enumerate(loops):
        vals = " | ".join(f"{100.0 * float(res['pooled_digit'][k][l_idx]):10.1f}" for k, _ in cols)
        print(f"  {l_name:<8} | {vals}", flush=True)
    print(f"  Letter%  | {hdr}", flush=True)
    for l_idx, l_name in enumerate(loops):
        vals = " | ".join(f"{100.0 * float(res['pooled_letter'][k][l_idx]):10.1f}" for k, _ in cols)
        print(f"  {l_name:<8} | {vals}", flush=True)


def fit_saved_decode_probes(
    runs_root: str | Path = "runs",
    probe_subdir: str = "final_eval/decode_probes",
    *,
    tags: Sequence[str] | None = None,
    seed: int = 42,
    test_size: float = 0.25,
    fit_block2: bool = True,
    resume: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Fit decode-position Ridge LOOCV probes on Free CPU from saved 4D ``.npz`` files."""
    probe_root = Path(runs_root) / probe_subdir
    if not probe_root.exists():
        return {"probe_root": probe_root, "summary_path": None, "results": {}}

    if tags is None:
        discovered_tags = sorted(
            p.name[: -len("_decode_activations.npz")]
            for p in probe_root.glob("*_decode_activations.npz")
            if (probe_root / f"{p.name[: -len('_decode_activations.npz')]}_decode_meta.json").exists()
        )
    else:
        discovered_tags = list(tags)

    if not discovered_tags:
        return {"probe_root": probe_root, "summary_path": None, "results": {}}

    suite_results: dict[str, Any] = {}
    depth_val: int | None = None
    num_traces_val: int | None = None

    for idx, tag in enumerate(discovered_tags):
        res_path = probe_root / f"{tag}_decode_probe_results.json"
        if resume and res_path.exists():
            res = json.loads(res_path.read_text(encoding="utf-8"))
            suite_results[tag] = res
            depth_val = int(res.get("depth", depth_val or 0))
            num_traces_val = int(res.get("num_prompts_train", 0)) + int(res.get("num_prompts_test", 0))
            if verbose:
                print(f"[decode-probes-cpu {idx + 1}/{len(discovered_tags)}] {tag}: loaded cached {res_path.name}", flush=True)
                _print_decode_probe_table(tag, res, label=f"Block 3 (layer {res.get('core_exit_layer_idx', -1)})")
            continue

        t_start = time.perf_counter()
        payload = load_decode_probe_activations(probe_root, tag)
        depth_val = int(payload["depth"])
        num_traces_val = int(payload["activations"].shape[0])
        if verbose:
            print(
                f"[decode-probes-cpu {idx + 1}/{len(discovered_tags)}] {tag}: "
                f"loaded shape={tuple(payload['activations'].shape)} — fitting Ridge LOOCV decode probes...",
                flush=True,
            )

        res = train_decode_position_probes(
            payload["activations"],
            payload["intermediate_states"],
            test_size=test_size,
            seed=seed,
        )
        res["tag"] = tag
        res["core_exit_layer_idx"] = int(payload.get("core_exit_layer_idx", -1))

        if fit_block2 and payload.get("block2_activations") is not None:
            b2_res = train_decode_position_probes(
                payload["block2_activations"],
                payload["intermediate_states"],
                test_size=test_size,
                seed=seed,
            )
            b2_res["core_mid_layer_idx"] = payload.get("core_mid_layer_idx")
            res["block2"] = b2_res

        atomic_write_json(res_path, res)
        suite_results[tag] = res

        if verbose:
            dt = time.perf_counter() - t_start
            print(f"[decode-probes-cpu {idx + 1}/{len(discovered_tags)}] {tag}: done in {dt:.2f}s", flush=True)
            _print_decode_probe_table(tag, res, label=f"Block 3 (layer {res['core_exit_layer_idx']})")
            if "block2" in res:
                b2_idx = res["block2"].get("core_mid_layer_idx")
                _print_decode_probe_table(tag, res["block2"], label=f"Block 2 (layer {b2_idx})")

    summary_path = probe_root / "decode_probe_summary.json"
    atomic_write_json(
        summary_path,
        {
            "probe_root": str(probe_root),
            "depth": int(depth_val) if depth_val is not None else -1,
            "num_traces": int(num_traces_val) if num_traces_val is not None else 0,
            "seed": int(seed),
            "results": suite_results,
        },
    )
    return {
        "probe_root": probe_root,
        "summary_path": summary_path,
        "results": suite_results,
    }


def run_decode_probe_suite(
    model: Any,
    tokenizer: Any,
    *,
    generator_spec: Mapping[str, Any],
    extract_specs: Sequence[Mapping[str, Any]],
    runs_root: str | Path = "runs",
    probe_subdir: str = "final_eval/decode_probes",
    depth: int = 6,
    num_samples: int = 160,
    seed: int = 6000,
    batch_size: int = 8,
    max_new_tokens: int = 192,
    reasoning_effort: str = "low",
    extract_only: bool = True,
    resume: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Generate traces with ``generator_spec`` (e.g. R2) and extract teacher-forced decode states."""
    probe_root = Path(runs_root) / probe_subdir
    probe_root.mkdir(parents=True, exist_ok=True)
    traces_path = probe_root / "traces.json"

    active_model = model
    if resume and traces_path.exists():
        trace_bundle = json.loads(traces_path.read_text(encoding="utf-8"))
        if verbose:
            print(
                f"[decode_probes] Loaded {len(trace_bundle['traces'])} cached aligned traces from {traces_path}",
                flush=True,
            )
    else:
        rows = generate_probe_dataset(depth=depth, num_samples=num_samples, seed=seed)
        gen_tag = str(generator_spec["tag"])
        gen_adapter = generator_spec.get("adapter_path")
        gen_loops = int(generator_spec["num_loops"])
        if verbose:
            print(
                f"[decode_probes] Generating {num_samples} d={depth} traces with {gen_tag} (L={gen_loops})...",
                flush=True,
            )
        active_model = load_or_swap_lora_adapter(
            active_model,
            gen_adapter,
            adapter_name="decode_gen",
        )
        trace_bundle = generate_decode_probe_traces(
            active_model,
            tokenizer,
            rows,
            num_loops=gen_loops,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            reasoning_effort=reasoning_effort,
            require_correct=True,
            verbose=verbose,
        )
        trace_bundle["generator_tag"] = gen_tag
        trace_bundle["seed"] = int(seed)
        atomic_write_json(traces_path, trace_bundle)
        if verbose:
            print(
                f"[decode_probes] Saved {trace_bundle['num_aligned']}/{trace_bundle['num_prompts']} "
                f"aligned traces -> {traces_path}",
                flush=True,
            )

    traces = trace_bundle["traces"]
    if not traces:
        raise RuntimeError(
            f"Zero aligned decode traces found in {traces_path}; cannot extract decode activations."
        )

    extracted_tags: list[str] = []
    for idx, spec in enumerate(extract_specs):
        tag = str(spec["tag"])
        adapter_path = spec.get("adapter_path")
        num_loops = int(spec["num_loops"])
        npz_path = probe_root / f"{tag}_decode_activations.npz"
        meta_path = probe_root / f"{tag}_decode_meta.json"

        if resume and npz_path.exists() and meta_path.exists():
            if verbose:
                print(
                    f"[decode_extract {idx + 1}/{len(extract_specs)}] {tag}: cached -> {npz_path}",
                    flush=True,
                )
            extracted_tags.append(tag)
            continue

        if verbose:
            print(
                f"[decode_extract {idx + 1}/{len(extract_specs)}] {tag}: teacher-forced extraction "
                f"(L={num_loops}, traces={len(traces)}, adapter={adapter_path or '<base>'})",
                flush=True,
            )
        active_model = load_or_swap_lora_adapter(
            active_model,
            adapter_path,
            adapter_name=f"decode_ext_{idx}",
        )
        payload = extract_decode_position_residuals(
            active_model,
            tokenizer,
            traces,
            num_loops=num_loops,
            batch_size=batch_size,
        )
        save_decode_probe_activations(probe_root, tag, payload)
        extracted_tags.append(tag)

    if extract_only:
        return {
            "model": active_model,
            "probe_root": probe_root,
            "traces_path": traces_path,
            "extracted_tags": extracted_tags,
            "summary_path": None,
            "results": {},
        }

    fitted = fit_saved_decode_probes(
        runs_root=runs_root,
        probe_subdir=probe_subdir,
        tags=extracted_tags,
        fit_block2=True,
        resume=False,
        verbose=verbose,
    )
    return {
        "model": active_model,
        "probe_root": probe_root,
        "traces_path": traces_path,
        "extracted_tags": extracted_tags,
        "summary_path": fitted["summary_path"],
        "results": fitted["results"],
    }
