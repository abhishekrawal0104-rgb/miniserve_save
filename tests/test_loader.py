"""Weight loading: explicit name mapping, strict errors, sharding, dtype and revision pinning."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM

from miniserve.models.args import ModelArgs
from miniserve.models.loader import (
    WeightLoadError,
    expected_weight_shapes,
    load_model,
    resolve_model_dir,
)


def _copy(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    return dst


def _edit_weights(model_dir: Path, edit) -> None:
    path = model_dir / "model.safetensors"
    tensors = dict(load_file(path))
    edit(tensors)
    save_file(tensors, path, metadata={"format": "pt"})


def test_expected_names_match_hf_checkpoint(tiny_llama_dir: Path, tiny_qwen2_dir: Path) -> None:
    for d in (tiny_llama_dir, tiny_qwen2_dir):
        args = ModelArgs.from_hf_config(json.loads((d / "config.json").read_text()))
        ckpt = load_file(d / "model.safetensors")
        expected = expected_weight_shapes(args)
        assert set(expected) == set(ckpt)
        assert all(tuple(ckpt[k].shape) == v for k, v in expected.items())


def test_missing_and_unexpected_keys_are_all_reported(tiny_llama_dir: Path, tmp_path: Path) -> None:
    d = _copy(tiny_llama_dir, tmp_path / "m")

    def edit(t: dict) -> None:
        del t["model.layers.1.mlp.up_proj.weight"]
        del t["model.norm.weight"]
        t["model.layers.0.self_attn.extra.weight"] = torch.zeros(2)

    _edit_weights(d, edit)
    with pytest.raises(WeightLoadError) as err:
        load_model(d, dtype=torch.float32, device="cpu")
    msg = str(err.value)
    assert "model.layers.1.mlp.up_proj.weight" in msg
    assert "model.norm.weight" in msg
    assert "model.layers.0.self_attn.extra.weight" in msg


def test_shape_mismatch_is_reported(tiny_llama_dir: Path, tmp_path: Path) -> None:
    d = _copy(tiny_llama_dir, tmp_path / "m")
    _edit_weights(d, lambda t: t.update({"model.norm.weight": torch.ones(63)}))
    with pytest.raises(WeightLoadError, match=r"model\.norm\.weight.*63"):
        load_model(d, dtype=torch.float32, device="cpu")


def test_old_rotary_inv_freq_buffers_are_ignored(tiny_llama_dir: Path, tmp_path: Path) -> None:
    d = _copy(tiny_llama_dir, tmp_path / "m")
    _edit_weights(
        d, lambda t: t.update({"model.layers.0.self_attn.rotary_emb.inv_freq": torch.ones(8)})
    )
    load_model(d, dtype=torch.float32, device="cpu")


def test_tied_checkpoint_with_equal_lm_head_loads(tiny_qwen2_dir: Path, tmp_path: Path) -> None:
    d = _copy(tiny_qwen2_dir, tmp_path / "m")
    _edit_weights(d, lambda t: t.update({"lm_head.weight": t["model.embed_tokens.weight"].clone()}))
    model = load_model(d, dtype=torch.float32, device="cpu")
    assert model.lm_head.weight is model.model.embed_tokens.weight


def test_tied_checkpoint_with_different_lm_head_raises(
    tiny_qwen2_dir: Path, tmp_path: Path
) -> None:
    d = _copy(tiny_qwen2_dir, tmp_path / "m")
    _edit_weights(d, lambda t: t.update({"lm_head.weight": torch.zeros(512, 64)}))
    with pytest.raises(WeightLoadError, match="lm_head"):
        load_model(d, dtype=torch.float32, device="cpu")


def test_sharded_checkpoint_loads_identically(tiny_qwen2_dir: Path, tmp_path: Path) -> None:
    sharded = tmp_path / "sharded"
    AutoModelForCausalLM.from_pretrained(tiny_qwen2_dir).save_pretrained(
        sharded, max_shard_size="50KB"
    )
    assert (sharded / "model.safetensors.index.json").is_file()
    assert len(list(sharded.glob("*.safetensors"))) > 1
    a = load_model(tiny_qwen2_dir, dtype=torch.float32, device="cpu").state_dict()
    b = load_model(sharded, dtype=torch.float32, device="cpu").state_dict()
    assert a.keys() == b.keys()
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_weights_are_loaded_not_random(tiny_llama_dir: Path) -> None:
    ckpt = load_file(tiny_llama_dir / "model.safetensors")
    model = load_model(tiny_llama_dir, dtype=torch.float32, device="cpu")
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, ckpt[name], rtol=0, atol=0)


def test_dtype_cast(tiny_llama_dir: Path) -> None:
    model = load_model(tiny_llama_dir, dtype="float16", device="cpu")
    assert {p.dtype for p in model.parameters()} == {torch.float16}


def test_unknown_dtype_raises(tiny_llama_dir: Path) -> None:
    with pytest.raises(ValueError, match="dtype"):
        load_model(tiny_llama_dir, dtype="int8", device="cpu")


def test_no_weight_files_raises(tiny_llama_dir: Path, tmp_path: Path) -> None:
    d = tmp_path / "empty"
    d.mkdir()
    shutil.copy(tiny_llama_dir / "config.json", d / "config.json")
    with pytest.raises(WeightLoadError, match="safetensors"):
        load_model(d, dtype=torch.float32, device="cpu")


def test_local_dir_resolves_to_itself(tiny_llama_dir: Path) -> None:
    assert resolve_model_dir(str(tiny_llama_dir), revision=None) == tiny_llama_dir


def test_local_dir_with_revision_raises(tiny_llama_dir: Path) -> None:
    with pytest.raises(ValueError, match="revision"):
        resolve_model_dir(str(tiny_llama_dir), revision="abc")


def test_hub_id_without_revision_raises() -> None:
    with pytest.raises(ValueError, match="pinned revision"):
        resolve_model_dir("Qwen/Qwen2.5-0.5B-Instruct", revision=None)
