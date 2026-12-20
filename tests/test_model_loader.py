"""CPU-safe unit tests for src/model_loader.py and notebooks/02_verify_loops.ipynb."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import sys
import time
from types import MappingProxyType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.config import RunConfig
from src.model_loader import (
    DEFAULT_LORA_TARGET_MODULES,
    DEFAULT_MODEL_NAME,
    get_num_loops,
    get_text_tokenizer,
    inspect_loop_attributes,
    load_model_and_tokenizer,
    load_model_from_config,
    set_num_loops,
    verify_loop_scaling,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_tml_config_dict(
    num_passes: int = 3,
    is_varloop: bool = True,
    freeze_loop_config: bool = False,
) -> dict[str, Any]:
    loop_cfg: Any = {
        "core_start": 6,
        "core_end": 18,
        "num_passes": num_passes,
        "gate_rank": 64,
        "is_varloop": is_varloop,
    }
    if freeze_loop_config:
        loop_cfg = MappingProxyType(loop_cfg)

    return {
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "model_type": "inkling2_loop",
        "eos_token_id": 200006,
        "text_config": {
            "model_type": "inkling2_loop_text",
            "hidden_size": 2304,
            "num_hidden_layers": 24,
            "vocab_size": 201024,
            "loop_config": loop_cfg,
        },
        "vision_config": {
            "model_type": "inkling2_vision",
            "hidden_size": 1024,
        },
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "NVFP4",
        },
    }


def _make_tml_mock_model(
    num_passes: int = 3,
    is_varloop: bool = True,
    freeze_loop_config: bool = False,
) -> SimpleNamespace:
    raw = _make_tml_config_dict(
        num_passes=num_passes,
        is_varloop=is_varloop,
        freeze_loop_config=freeze_loop_config,
    )
    text_cfg = SimpleNamespace(**raw["text_config"])
    root_cfg = SimpleNamespace(
        architectures=raw["architectures"],
        model_type=raw["model_type"],
        eos_token_id=raw["eos_token_id"],
        text_config=text_cfg,
        vision_config=SimpleNamespace(**raw["vision_config"]),
        quantization_config=raw["quantization_config"],
    )
    return SimpleNamespace(config=root_cfg)


def test_model_loader_zero_gpu_imports() -> None:
    code = (
        "import sys\n"
        "import src.model_loader\n"
        "for mod in ('torch', 'unsloth', 'trl', 'transformers'):\n"
        "    assert mod not in sys.modules, f'Unexpected GPU import: {mod}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"


def test_set_and_get_num_loops_exact_config_json() -> None:
    model = _make_tml_mock_model(num_passes=3, is_varloop=True)
    assert get_num_loops(model) == 3

    for target in (1, 3, 5):
        actual = set_num_loops(model, target)
        assert actual == target
        assert get_num_loops(model) == target
        assert model.config.text_config.loop_config["num_passes"] == target

    info = inspect_loop_attributes(model)
    assert info["current_num_loops"] == 5
    assert "text_config" in info["config_keys"]
    assert "loop_config" in info["text_config_keys"]
    assert info["loop_config"]["core_start"] == 6
    assert info["loop_config"]["core_end"] == 18
    assert info["loop_config"]["num_passes"] == 5
    assert info["loop_config"]["is_varloop"] is True
    assert len(info["targets"]) == 1
    assert json.dumps(info)  # JSON-serializable


def test_set_and_get_num_loops_peft_and_synced_attrs() -> None:
    class _DelegatingTextConfig:
        def __init__(self) -> None:
            self.loop_config = {
                "core_start": 6,
                "core_end": 18,
                "num_passes": 3,
                "gate_rank": 64,
                "is_varloop": True,
            }

        @property
        def loop_num_passes(self) -> int:
            # Read-only property backed by loop_config["num_passes"]
            return self.loop_config["num_passes"]

    class _LanguageModel:
        def __init__(self, text_cfg: _DelegatingTextConfig) -> None:
            self.config = text_cfg
            self.num_passes = 3  # cached attribute on loop-bearing module

    class _WritableRootConfig:
        def __init__(self, text_cfg: _DelegatingTextConfig) -> None:
            self.text_config = text_cfg
            self.loop_num_passes = 3

    class _PeftWrapper:
        def __init__(self, base: Any) -> None:
            self._base = base

        def get_base_model(self) -> Any:
            return self._base

        def named_modules(self) -> list[tuple[str, Any]]:
            return [("", self), ("base_model.language_model", self._base.language_model)]

    text_cfg = _DelegatingTextConfig()
    lang_model = _LanguageModel(text_cfg)
    base_model = SimpleNamespace(
        config=_WritableRootConfig(text_cfg),
        language_model=lang_model,
    )
    peft_model = _PeftWrapper(base_model)

    assert get_num_loops(peft_model) == 3
    assert set_num_loops(peft_model, 5) == 5
    assert text_cfg.loop_config["num_passes"] == 5
    assert text_cfg.loop_num_passes == 5
    assert base_model.config.loop_num_passes == 5
    assert lang_model.num_passes == 5
    assert get_num_loops(peft_model) == 5


def test_loud_failure_on_missing_or_invalid_configs() -> None:
    # No config attribute
    with pytest.raises(RuntimeError, match="configs=<none>"):
        get_num_loops(SimpleNamespace())

    # Empty config
    with pytest.raises(RuntimeError, match="model.config"):
        set_num_loops(SimpleNamespace(config=SimpleNamespace(foo=1, bar=2)), 3)

    # text_config without loop_config (prints keys loudly)
    no_loop_model = SimpleNamespace(
        config=SimpleNamespace(
            text_config=SimpleNamespace(hidden_size=2304, num_hidden_layers=24)
        )
    )
    with pytest.raises(RuntimeError, match="hidden_size"):
        set_num_loops(no_loop_model, 3)

    # Inconsistent loop_config["num_passes"] vs loop_num_passes
    inconsistent = SimpleNamespace(
        config=SimpleNamespace(
            text_config=SimpleNamespace(
                loop_config={"num_passes": 3, "is_varloop": True},
                loop_num_passes=5,
            )
        )
    )
    with pytest.raises(RuntimeError, match="Inconsistent loop-count values"):
        get_num_loops(inconsistent)


def test_loud_failure_on_fixed_varloop_false() -> None:
    model = _make_tml_mock_model(num_passes=3, is_varloop=False)
    assert set_num_loops(model, 3) == 3
    with pytest.raises(RuntimeError, match="is_varloop=False"):
        set_num_loops(model, 5)


def test_loud_failure_on_readonly_or_ineffective_mutation() -> None:
    frozen_model = _make_tml_mock_model(num_passes=3, is_varloop=True, freeze_loop_config=True)
    with pytest.raises(RuntimeError, match="read-only"):
        set_num_loops(frozen_model, 5)

    class _NoOpConfig:
        def __init__(self) -> None:
            self._val = 3

        @property
        def loop_num_passes(self) -> int:
            return self._val

        @loop_num_passes.setter
        def loop_num_passes(self, _value: int) -> None:
            # Silent no-op setter must trigger loud RuntimeError
            pass

    noop_model = SimpleNamespace(config=SimpleNamespace(text_config=_NoOpConfig()))
    with pytest.raises(RuntimeError, match="ineffective"):
        set_num_loops(noop_model, 5)


@pytest.mark.parametrize("bad_value", [0, -2, True, False, 2.5, "3"])
def test_invalid_num_loops_values(bad_value: Any) -> None:
    model = _make_tml_mock_model(num_passes=3, is_varloop=True)
    with pytest.raises(ValueError):
        set_num_loops(model, bad_value)


def test_load_model_and_tokenizer_uses_fastmodel_strict_rules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: dict[str, list[dict[str, Any]]] = {"from_pretrained": [], "get_peft_model": []}

    class _FakeFastModel:
        @staticmethod
        def from_pretrained(**kwargs: Any) -> tuple[Any, Any]:
            calls["from_pretrained"].append(kwargs)
            model = _make_tml_mock_model(num_passes=3, is_varloop=True)
            processor = SimpleNamespace(tokenizer=SimpleNamespace(name="fake_tok"))
            return model, processor

        @staticmethod
        def get_peft_model(model: Any, **kwargs: Any) -> Any:
            calls["get_peft_model"].append(kwargs)
            return model

    fake_unsloth = SimpleNamespace(FastModel=_FakeFastModel)
    monkeypatch.setitem(sys.modules, "unsloth", fake_unsloth)

    model, proc = load_model_and_tokenizer(num_loops=5, apply_lora=True)
    assert get_num_loops(model) == 5
    assert get_text_tokenizer(proc).name == "fake_tok"
    assert get_text_tokenizer(SimpleNamespace(name="plain_tok")).name == "plain_tok"

    fp_kwargs = calls["from_pretrained"][0]
    assert fp_kwargs == {
        "model_name": DEFAULT_MODEL_NAME,
        "max_seq_length": 2048,
        "load_in_4bit": True,
        "full_finetuning": False,
    }
    for forbidden in ("dtype", "fp16", "bf16", "num_loops"):
        assert forbidden not in fp_kwargs

    peft_kwargs = calls["get_peft_model"][0]
    assert peft_kwargs["r"] == 16
    assert peft_kwargs["lora_alpha"] == 32
    assert peft_kwargs["lora_dropout"] == 0.0
    assert peft_kwargs["target_modules"] == list(DEFAULT_LORA_TARGET_MODULES)
    assert peft_kwargs["target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert peft_kwargs["finetune_vision_layers"] is False
    assert peft_kwargs["finetune_language_layers"] is True
    assert peft_kwargs["finetune_mlp_modules"] is False

    # Also test load_model_from_config
    cfg = RunConfig.from_preset("R1_nhop_L1_squeezed")
    model2, _ = load_model_from_config(cfg, apply_lora=True, max_seq_length=1024)
    assert get_num_loops(model2) == 1
    assert calls["from_pretrained"][1]["max_seq_length"] == 1024
    assert calls["get_peft_model"][1]["target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert calls["get_peft_model"][1]["finetune_mlp_modules"] is False

    # Static source & AST guard: no FastLanguageModel, no dtype/fp16/bf16 kwargs
    src_path = REPO_ROOT / "src" / "model_loader.py"
    source = src_path.read_text(encoding="utf-8")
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
                assert forbidden not in kw_names, f"Forbidden kwarg {forbidden} found"


class _ScalingMockModel:
    def __init__(self, *, constant_logits: bool = False, invert_latency: bool = False) -> None:
        self.config = _make_tml_mock_model(num_passes=3, is_varloop=True).config
        self.constant_logits = constant_logits
        self.invert_latency = invert_latency
        self.eval_called = False

    def eval(self) -> None:
        self.eval_called = True

    def forward(self, input_ids: Any, attention_mask: Any = None, use_cache: bool = False) -> Any:
        del input_ids, attention_mask, use_cache
        loops = get_num_loops(self)
        delay_sec = (0.006 - 0.001 * loops) if self.invert_latency else (0.001 * loops)
        time.sleep(max(0.0, delay_sec))
        scale = 1.0 if self.constant_logits else float(loops)
        logits = np.array([[[scale, scale * 0.5, -scale]]], dtype=np.float32)
        return SimpleNamespace(logits=logits)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)


def test_verify_loop_scaling_success_and_failures() -> None:
    dummy_ids = np.array([[1, 2, 3]], dtype=np.int64)
    dummy_mask = np.ones_like(dummy_ids)

    ok_model = _ScalingMockModel()
    summary = verify_loop_scaling(
        ok_model,
        dummy_ids,
        attention_mask=dummy_mask,
        loop_counts=(1, 3, 5),
        num_runs=3,
        warmup_runs=1,
        max_vram_gib=45.0,
    )
    assert ok_model.eval_called is True
    assert get_num_loops(ok_model) == 3  # restored
    assert summary["latency_strictly_increasing"] is True
    assert summary["logits_all_differ"] is True
    assert summary["vram_within_limit"] is True
    assert (
        summary["latencies_ms"]["1"]["mean_ms"]
        < summary["latencies_ms"]["3"]["mean_ms"]
        < summary["latencies_ms"]["5"]["mean_ms"]
    )
    assert summary["logit_diffs"]["1_vs_3"]["max_abs_diff"] > 0.0
    assert summary["logit_diffs"]["1_vs_5"]["max_abs_diff"] > 0.0
    assert summary["logit_diffs"]["3_vs_5"]["max_abs_diff"] > 0.0
    assert json.dumps(summary)

    # Identical logits across L -> RuntimeError
    flat_logits_model = _ScalingMockModel(constant_logits=True)
    with pytest.raises(RuntimeError, match="logits did not differ"):
        verify_loop_scaling(
            flat_logits_model,
            dummy_ids,
            loop_counts=(1, 3, 5),
            num_runs=2,
            warmup_runs=0,
        )
    assert get_num_loops(flat_logits_model) == 3

    # Non-monotonic latency -> RuntimeError
    inverted_model = _ScalingMockModel(invert_latency=True)
    with pytest.raises(RuntimeError, match="strictly increase"):
        verify_loop_scaling(
            inverted_model,
            dummy_ids,
            loop_counts=(1, 3, 5),
            num_runs=2,
            warmup_runs=0,
        )
    assert get_num_loops(inverted_model) == 3


def test_verify_loops_notebook_contract() -> None:
    nb_path = REPO_ROOT / "notebooks" / "02_verify_loops.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list) and len(nb["cells"]) >= 5

    full_source = "\n".join(
        "".join(cell.get("source", []))
        for cell in nb["cells"]
        if cell.get("cell_type") == "code"
    )
    assert "drive.mount" in full_source
    assert "load_model_and_tokenizer" in full_source
    assert "verify_loop_scaling" in full_source
    assert "AUTO_SHUTDOWN = True" in full_source
    assert "MAX_VRAM_GIB = 45.0" in full_source

    for forbidden in ("FastLanguageModel", "dtype=", "fp16=", "bf16="):
        assert forbidden not in full_source, f"Forbidden token in notebook: {forbidden}"

    assert "lat[1] < lat[3] < lat[5]" in full_source
    assert "peak_vram_gib < MAX_VRAM_GIB" in full_source

    final_cell_src = "".join(nb["cells"][-1].get("source", []))
    assert "if AUTO_SHUTDOWN:" in final_cell_src
    assert "runtime.unassign()" in final_cell_src
