"""CPU-only unit tests for src/probes.py."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.probes import (
    LETTER_TO_IDX,
    DIGIT_TO_IDX,
    extract_loop_residuals,
    find_loop_core_exit_module,
    fit_saved_probe_activations,
    generate_probe_dataset,
    load_probe_activations,
    run_probe_suite,
    save_probe_activations,
    train_factored_hop_probes,
)


class _MockHandle:
    def __init__(self, hooks: list[Any], fn: Any) -> None:
        self._hooks = hooks
        self._fn = fn

    def remove(self) -> None:
        if self._fn in self._hooks:
            self._hooks.remove(self._fn)


class _MockLayer:
    def __init__(self, idx: int, hidden_dim: int = 16) -> None:
        self.idx = idx
        self.hidden_dim = hidden_dim
        self._hooks: list[Any] = []

    def register_forward_hook(self, fn: Any) -> _MockHandle:
        self._hooks.append(fn)
        return _MockHandle(self._hooks, fn)

    def forward_pass(self, batch_size: int, seq_len: int, pass_idx: int) -> np.ndarray:
        out = np.full((batch_size, seq_len, self.hidden_dim), float(pass_idx + 1), dtype=np.float32)
        out[:, -1, 0] = float(pass_idx + 100)  # distinct last-token signature
        for fn in list(self._hooks):
            fn(self, (), (out,))
        return out


class _MockLoopedModel:
    def __init__(
        self,
        *,
        num_layers: int = 24,
        core_start: int = 6,
        core_end: int = 18,
        num_passes: int = 3,
        hidden_dim: int = 16,
        override_hook_calls: int | None = None,
    ) -> None:
        self.config = SimpleNamespace(
            use_cache=True,
            text_config=SimpleNamespace(
                loop_config={
                    "core_start": core_start,
                    "core_end": core_end,
                    "num_passes": num_passes,
                    "is_varloop": True,
                }
            ),
        )
        self.layers = [_MockLayer(i, hidden_dim=hidden_dim) for i in range(num_layers)]
        self.training = False
        self.override_hook_calls = override_hook_calls
        self._core_end = core_end
        self.seen_padding_sides: list[str] = []

    def eval(self) -> None:
        self.training = False

    def __call__(self, input_ids: Any, attention_mask: Any = None, use_cache: bool = False) -> dict[str, Any]:
        assert use_cache is False
        batch_size = len(input_ids)
        seq_len = len(input_ids[0])
        n_passes = (
            self.override_hook_calls
            if self.override_hook_calls is not None
            else int(self.config.text_config.loop_config["num_passes"])
        )
        exit_layer = self.layers[self._core_end - 1]
        mid_layer = self.layers[11]
        last = None
        for p in range(n_passes):
            mid_layer.forward_pass(batch_size, seq_len, p)
            last = exit_layer.forward_pass(batch_size, seq_len, p)
        return {"hidden_states": last}


class _MockTokenizer:
    def __init__(self) -> None:
        self.eos_token_id = 200006
        self.pad_token_id = 199999
        self.padding_side = "right"
        self.chat_template = "{{ messages[0]['content'] }}"

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        reasoning_effort: str = "low",
    ) -> str:
        return f"<{reasoning_effort}>{messages[0]['content']}"

    def __call__(self, texts: list[str], padding: bool = True, **kwargs: Any) -> dict[str, Any]:
        assert self.padding_side == "left"
        lengths = [len(t.split()) for t in texts]
        max_len = max(lengths)
        input_ids = [[self.pad_token_id] * (max_len - n) + list(range(1, n + 1)) for n in lengths]
        attention_mask = [[0] * (max_len - n) + [1] * n for n in lengths]
        return {"input_ids": input_ids, "attention_mask": attention_mask}


def test_probes_zero_top_level_gpu_imports() -> None:
    code = (
        "import sys\n"
        "import src.probes\n"
        "for mod in ('torch', 'unsloth', 'trl', 'transformers', 'peft'):\n"
        "    assert mod not in sys.modules, f'Unexpected top-level import: {mod}'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr: {proc.stderr}"


def test_generate_probe_dataset_deterministic_and_disjoint() -> None:
    rows_a = generate_probe_dataset(depth=6, num_samples=20, seed=5000)
    rows_b = generate_probe_dataset(depth=6, num_samples=20, seed=5000)
    assert rows_a == rows_b
    assert len(rows_a) == 20
    assert all(len(r["intermediate_states"]) == 7 for r in rows_a)
    assert all(r["depth"] == 6 for r in rows_a)


def test_find_extract_save_and_load_loop_residuals(tmp_path: Path) -> None:
    model = _MockLoopedModel(num_layers=24, core_start=6, core_end=18, num_passes=3, hidden_dim=12)
    exit_mod, exit_idx = find_loop_core_exit_module(model)
    assert exit_idx == 17
    assert exit_mod is model.layers[17]

    with pytest.raises(RuntimeError, match="loop_config"):
        find_loop_core_exit_module(SimpleNamespace(layers=[]))

    rows = generate_probe_dataset(depth=4, num_samples=5, seed=5001)
    tok = _MockTokenizer()
    payload = extract_loop_residuals(model, tok, rows, num_loops=4, batch_size=2)
    assert payload["activations"].shape == (5, 4, 12)
    assert payload["block2_activations"].shape == (5, 4, 12)
    assert payload["core_exit_layer_idx"] == 17
    assert payload["core_mid_layer_idx"] == 11
    # Last-token signature per loop pass
    assert np.allclose(payload["activations"][:, :, 0], np.array([[100, 101, 102, 103]] * 5))
    # Original state restored
    assert model.config.text_config.loop_config["num_passes"] == 3
    assert tok.padding_side == "right"
    assert model.config.use_cache is True

    # Round-trip float16 compressed save/load
    npz_path, meta_path = save_probe_activations(tmp_path, "test_tag", payload)
    assert npz_path.exists() and meta_path.exists()
    loaded = load_probe_activations(tmp_path, "test_tag")
    assert loaded["activations"].dtype == np.float32
    assert loaded["activations"].shape == (5, 4, 12)
    assert loaded["block2_activations"].shape == (5, 4, 12)
    assert np.allclose(loaded["activations"], payload["activations"], atol=0.1)

    # Loud error when hook call count mismatches num_loops
    bad_model = _MockLoopedModel(num_passes=3, override_hook_calls=2)
    with pytest.raises(RuntimeError, match="expected num_loops=3"):
        extract_loop_residuals(bad_model, tok, rows[:2], num_loops=3, batch_size=2)


def test_train_factored_hop_probes_signal_vs_noise() -> None:
    rng = np.random.default_rng(123)
    letters = list("ABCDEF")
    digits = list("123456")
    n_samples = 180
    num_loops = 3
    hidden_dim = 40

    intermediate_states: list[list[str]] = []
    activations = rng.normal(0.0, 0.5, size=(n_samples, num_loops, hidden_dim)).astype(np.float32)
    for i in range(n_samples):
        s0 = f"{letters[i % len(letters)]}{digits[i % len(digits)]}"
        s1 = f"{letters[(i // 3) % len(letters)]}{digits[(i // 2) % len(digits)]}"
        s2 = f"{letters[(i + 2) % len(letters)]}{digits[(i + 1) % len(digits)]}"
        intermediate_states.append([s0, s1, s2])
        # Inject strong linear signal for s_1 ONLY in final loop (Loop 3, idx=2)
        activations[i, 2, LETTER_TO_IDX[s1[0]]] += 6.0
        activations[i, 2, 26 + DIGIT_TO_IDX[s1[1]]] += 6.0

    res = train_factored_hop_probes(activations, intermediate_states, test_size=0.25, seed=42)
    assert res["num_loops"] == 3
    assert res["depth"] == 2
    assert res["hop_labels"] == ["s_0", "s_1", "s_2"]
    assert res["loop_labels"] == ["Loop 1", "Loop 2", "Loop 3"]
    # Signal hop s_1 on Loop 3 should be near 100%, while noise Loop 1 stays low
    assert res["digit_acc"][2][1] >= 0.90
    assert res["letter_acc"][2][1] >= 0.90
    assert res["joint_acc"][2][1] >= 0.85
    assert res["digit_acc"][0][1] < 0.45
    assert res["letter_acc"][0][1] < 0.45


def test_run_probe_suite_end_to_end_and_cache_resume(tmp_path: Path) -> None:
    model = _MockLoopedModel(num_passes=3, hidden_dim=12)
    tok = _MockTokenizer()
    specs = [{"tag": "R2_nhop_L3_squeezed", "adapter_path": None, "num_loops": 3}]

    res1 = run_probe_suite(
        model,
        tok,
        specs,
        runs_root=tmp_path,
        depth=2,
        num_samples=16,
        batch_size=8,
        resume=True,
        verbose=False,
    )
    assert res1["summary_path"].exists()
    assert (res1["probe_root"] / "R2_nhop_L3_squeezed_activations.npz").exists()
    assert (res1["probe_root"] / "R2_nhop_L3_squeezed_probe_results.json").exists()

    # Second run with resume=True loads cached .npz even if model hook would fail
    broken_model = _MockLoopedModel(num_passes=3, override_hook_calls=1)
    res2 = run_probe_suite(
        broken_model,
        tok,
        specs,
        runs_root=tmp_path,
        depth=2,
        num_samples=16,
        batch_size=8,
        resume=True,
        verbose=False,
    )
    assert "R2_nhop_L3_squeezed" in res2["results"]


def test_extract_only_and_fit_saved_probe_activations_cpu(tmp_path: Path) -> None:
    model = _MockLoopedModel(num_passes=3, hidden_dim=64)
    tok = _MockTokenizer()
    specs = [
        {"tag": "base_L3", "adapter_path": None, "num_loops": 3},
        {"tag": "R2_nhop_L3_squeezed", "adapter_path": None, "num_loops": 3},
    ]

    ext = run_probe_suite(
        model,
        tok,
        specs,
        runs_root=tmp_path,
        depth=2,
        num_samples=20,
        batch_size=8,
        extract_only=True,
        resume=True,
        verbose=False,
    )
    assert ext["summary_path"] is None
    assert ext["extracted_tags"] == ["base_L3", "R2_nhop_L3_squeezed"]
    assert not (ext["probe_root"] / "probe_summary.json").exists()

    fitted = fit_saved_probe_activations(
        runs_root=tmp_path,
        fit_block2=True,
        resume=False,
        verbose=False,
    )
    assert fitted["summary_path"] is not None and fitted["summary_path"].exists()
    assert set(fitted["results"].keys()) == {"base_L3", "R2_nhop_L3_squeezed"}
    assert "block2" in fitted["results"]["R2_nhop_L3_squeezed"]


def test_locate_hop_pre_emission_positions_zero_leakage() -> None:
    from src.probes import locate_hop_pre_emission_positions

    # Subword-style tokenizer where nodes split across 2 tokens ("D", "2")
    vocab = [
        "Start ", "K", "7", ". hop1 ", "D", "2", ", 2 ", "O", "6",
        ", 3 ", "U", "3", ". \\boxed{U3}",
    ]

    class _SubwordTok:
        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "".join(vocab[i] for i in ids)

    comp_ids = list(range(len(vocab)))
    states = ["K7", "D2", "O6", "U3"]
    prompt_len = 50
    pos = locate_hop_pre_emission_positions(comp_ids, states, _SubwordTok(), prompt_len=prompt_len)
    # "D" is at comp idx 4 -> pre-emission is 50 + 4 - 1 = 53 (token ". hop1 ")
    # "O" is at comp idx 7 -> pre-emission is 50 + 7 - 1 = 56 (token ", 2 ")
    # "U" is at comp idx 10 -> pre-emission is 50 + 10 - 1 = 59 (token ", 3 ")
    assert pos == [53, 56, 59]


def test_decode_position_probes_signal_vs_lookahead_and_suite(tmp_path: Path) -> None:
    from src.probes import (
        fit_saved_decode_probes,
        load_decode_probe_activations,
        run_decode_probe_suite,
        train_decode_position_probes,
    )

    # 1) Synthetic signal test: strong +1 hop signal in Loop 3, zero +2 lookahead signal
    rng = np.random.default_rng(7)
    letters = list("ABCDEFGH")
    digits = list("12345678")
    n_prompts, num_loops, depth, hidden_dim = 80, 3, 4, 48
    acts = rng.normal(0.0, 0.5, size=(n_prompts, num_loops, depth, hidden_dim)).astype(np.float32)
    states_list: list[list[str]] = []
    for i in range(n_prompts):
        seq = [
            f"{letters[int(rng.integers(0, len(letters)))]}{digits[int(rng.integers(0, len(digits)))]}"
            for _ in range(depth + 1)
        ]
        states_list.append(seq)
        for k in range(depth):
            nxt = seq[k + 1]
            # Inject strong +1 hop signal ONLY in Loop 3 (idx 2)
            acts[i, 2, k, LETTER_TO_IDX[nxt[0]]] += 7.0
            acts[i, 2, k, 26 + DIGIT_TO_IDX[nxt[1]]] += 7.0

    res = train_decode_position_probes(acts, states_list, test_size=0.25, seed=42)
    assert res["pooled_digit"]["next_1hop"][2] >= 0.90
    assert res["pooled_letter"]["next_1hop"][2] >= 0.90
    assert res["pooled_digit"]["next_1hop"][0] < 0.40
    assert res["pooled_digit"]["lookahead_2hop"][2] < 0.40

    # 2) End-to-end mock decode probe suite (generate -> extract -> CPU fit)
    class _DecodeMockTok:
        def __init__(self) -> None:
            self.eos_token_id = 200006
            self.pad_token_id = 199999
            self.padding_side = "right"
            self.chat_template = "{{ messages[0]['content'] }}"
            self.id_to_str: dict[int, str] = {199999: "", 200006: ""}
            self.str_to_id: dict[str, int] = {}

        def _intern(self, tok: str) -> int:
            if tok not in self.str_to_id:
                tid = 10 + len(self.str_to_id)
                self.str_to_id[tok] = tid
                self.id_to_str[tid] = tok
            return self.str_to_id[tok]

        def apply_chat_template(
            self, messages: list[dict[str, str]], *, tokenize: bool = False,
            add_generation_prompt: bool = True, reasoning_effort: str = "low",
        ) -> str:
            return messages[0]["content"]

        def __call__(self, texts: list[str], padding: bool = True, **kwargs: Any) -> dict[str, Any]:
            encoded = [[self._intern(w + " ") for w in t.split()] for t in texts]
            max_len = max(len(x) for x in encoded)
            input_ids = [[self.pad_token_id] * (max_len - len(x)) + x for x in encoded]
            mask = [[0] * (max_len - len(x)) + [1] * len(x) for x in encoded]
            return {"input_ids": input_ids, "attention_mask": mask}

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "".join(self.id_to_str.get(int(i), "") for i in ids)

    tok = _DecodeMockTok()
    probe_rows = generate_probe_dataset(depth=4, num_samples=16, seed=6001)
    row_by_prompt = {" ".join(r["prompt"].split()): r for r in probe_rows}

    class _DecodeMockModel(_MockLoopedModel):
        def generate(self, input_ids: Any, attention_mask: Any = None, **kwargs: Any) -> list[list[int]]:
            outs: list[list[int]] = []
            for p_ids in input_ids:
                prompt_text = " ".join(tok.decode(p_ids).split())
                matched = row_by_prompt[prompt_text]
                st = matched["intermediate_states"]
                comp_words = (
                    ["Start", st[0]]
                    + [tok_w for idx, s in enumerate(st[1:], 1) for tok_w in (f"hop{idx}", s)]
                    + [f"\\boxed{{{st[-1]}}}"]
                )
                comp_ids = [tok._intern(w + " ") for w in comp_words] + [tok.eos_token_id]
                outs.append(list(p_ids) + comp_ids)
            return outs

    model = _DecodeMockModel(num_passes=3, hidden_dim=16)
    ext = run_decode_probe_suite(
        model,
        tok,
        generator_spec={"tag": "R2_nhop_L3_squeezed", "adapter_path": None, "num_loops": 3},
        extract_specs=[
            {"tag": "R2_nhop_L3_squeezed", "adapter_path": None, "num_loops": 3},
            {"tag": "base_L3", "adapter_path": None, "num_loops": 3},
        ],
        runs_root=tmp_path,
        depth=4,
        num_samples=16,
        seed=6001,
        batch_size=8,
        extract_only=True,
        resume=True,
        verbose=False,
    )
    assert ext["traces_path"].exists()
    assert ext["extracted_tags"] == ["R2_nhop_L3_squeezed", "base_L3"]
    loaded = load_decode_probe_activations(ext["probe_root"], "R2_nhop_L3_squeezed")
    assert loaded["activations"].shape == (16, 3, 4, 16)
    assert loaded["block2_activations"].shape == (16, 3, 4, 16)

    fitted = fit_saved_decode_probes(runs_root=tmp_path, fit_block2=True, resume=False, verbose=False)
    assert fitted["summary_path"] is not None and fitted["summary_path"].exists()
    assert set(fitted["results"].keys()) == {"R2_nhop_L3_squeezed", "base_L3"}
    assert "block2" in fitted["results"]["R2_nhop_L3_squeezed"]
