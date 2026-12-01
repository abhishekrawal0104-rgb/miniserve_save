"""Load safetensors checkpoints into ``LlamaLikeModel`` with an explicit, strict name mapping.

- Hub ids must come with a pinned revision (ARCHITECTURE §4); local directories are used as-is.
- The token is read from the ``HF_TOKEN`` environment variable only (CLAUDE.md).
- Every expected tensor name is listed by ``expected_weight_shapes``; missing keys, unexpected
  keys and shape mismatches are collected and raised together, never skipped.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import torch
from safetensors.torch import load_file

from miniserve.models.args import ModelArgs
from miniserve.models.llama_like import LlamaLikeModel
from miniserve.models.registry import get_model_class

logger = logging.getLogger(__name__)

DTYPES: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}
# Old checkpoints saved RoPE frequency buffers; they are recomputed, so these are ignored.
_IGNORED_SUFFIXES = ("rotary_emb.inv_freq",)


class WeightLoadError(RuntimeError):
    """The checkpoint's tensors do not match what the model expects."""


def resolve_model_dir(model: str, revision: str | None) -> Path:
    """A local directory, or a Hub snapshot downloaded at a pinned revision."""
    local = Path(model)
    if local.is_dir():
        if revision is not None:
            raise ValueError(f"revision {revision!r} given for local directory {local}")
        return local
    if not revision:
        raise ValueError(
            f"{model!r} is not a local directory; a Hub id needs a pinned revision "
            "(commit hash) for reproducibility"
        )
    from huggingface_hub import snapshot_download

    path = snapshot_download(
        repo_id=model,
        revision=revision,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"],  # + tokenizer
        token=os.environ.get("HF_TOKEN"),
    )
    logger.info("resolved %s@%s to %s", model, revision, path)
    return Path(path)


def read_hf_config(model_dir: Path) -> dict:
    return json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))


def expected_weight_shapes(args: ModelArgs) -> dict[str, tuple[int, ...]]:
    """Every tensor name in a Hugging Face Llama/Qwen2 checkpoint, with its shape."""
    h, i, d = args.hidden_size, args.intermediate_size, args.head_dim
    q_out, kv_out = args.num_heads * d, args.num_kv_heads * d
    shapes: dict[str, tuple[int, ...]] = {"model.embed_tokens.weight": (args.vocab_size, h)}
    for n in range(args.num_layers):
        p = f"model.layers.{n}."
        layer = {
            "input_layernorm.weight": (h,),
            "post_attention_layernorm.weight": (h,),
            "self_attn.q_proj.weight": (q_out, h),
            "self_attn.k_proj.weight": (kv_out, h),
            "self_attn.v_proj.weight": (kv_out, h),
            "self_attn.o_proj.weight": (h, q_out),
            "mlp.gate_proj.weight": (i, h),
            "mlp.up_proj.weight": (i, h),
            "mlp.down_proj.weight": (h, i),
        }
        if args.qkv_bias:
            layer |= {
                "self_attn.q_proj.bias": (q_out,),
                "self_attn.k_proj.bias": (kv_out,),
                "self_attn.v_proj.bias": (kv_out,),
            }
        if args.o_bias:
            layer["self_attn.o_proj.bias"] = (h,)
        if args.mlp_bias:
            layer |= {
                "mlp.gate_proj.bias": (i,),
                "mlp.up_proj.bias": (i,),
                "mlp.down_proj.bias": (h,),
            }
        shapes |= {p + k: v for k, v in layer.items()}
    shapes["model.norm.weight"] = (h,)
    if not args.tie_word_embeddings:
        shapes["lm_head.weight"] = (args.vocab_size, h)
    return shapes


def read_checkpoint(model_dir: Path) -> dict[str, torch.Tensor]:
    """All tensors from single-file or sharded safetensors (via the index file when present)."""
    model_dir = Path(model_dir)
    index = model_dir / "model.safetensors.index.json"
    if index.is_file():
        files = sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
        paths = [model_dir / f for f in files]
    else:
        paths = sorted(model_dir.glob("*.safetensors"))
    if not paths:
        raise WeightLoadError(f"no *.safetensors files in {model_dir}")
    tensors: dict[str, torch.Tensor] = {}
    for path in paths:
        tensors.update(load_file(path))
    return tensors


def map_checkpoint(ckpt: dict[str, torch.Tensor], args: ModelArgs) -> dict[str, torch.Tensor]:
    """Check names and shapes against ``expected_weight_shapes``; raise listing every problem."""
    expected = expected_weight_shapes(args)
    ckpt = dict(ckpt)
    for name in [k for k in ckpt if k.endswith(_IGNORED_SUFFIXES)]:
        logger.info("ignoring %s (RoPE frequencies are recomputed)", name)
        del ckpt[name]
    if args.tie_word_embeddings and "lm_head.weight" in ckpt:
        extra = ckpt.pop("lm_head.weight")
        if not torch.equal(extra, ckpt.get("model.embed_tokens.weight", extra)):
            raise WeightLoadError(
                "config ties lm_head to the embedding, but the checkpoint's lm_head.weight "
                "differs from model.embed_tokens.weight"
            )

    problems = [f"missing: {k}" for k in sorted(expected.keys() - ckpt.keys())]
    problems += [f"unexpected: {k}" for k in sorted(ckpt.keys() - expected.keys())]
    problems += [
        f"shape: {k} expected {expected[k]}, got {tuple(ckpt[k].shape)}"
        for k in sorted(expected.keys() & ckpt.keys())
        if tuple(ckpt[k].shape) != expected[k]
    ]
    if problems:
        raise WeightLoadError("checkpoint does not match the model:\n  " + "\n  ".join(problems))
    return ckpt


def load_model(
    model_dir: str | Path,
    *,
    dtype: torch.dtype | str,
    device: torch.device | str,
) -> LlamaLikeModel:
    """Build the model from ``config.json`` and load its safetensors weights."""
    torch_dtype = _to_dtype(dtype)
    model_dir = Path(model_dir)
    args = ModelArgs.from_hf_config(read_hf_config(model_dir))
    model_cls = get_model_class(args.architecture)

    with torch.device("meta"):  # no memory and no random init for weights we overwrite
        model = model_cls(args)
    model = model.to_empty(device=device).to(torch_dtype)
    model.tie_weights()  # to_empty creates new Parameters, which breaks the tie

    weights = map_checkpoint(read_checkpoint(model_dir), args)
    if args.tie_word_embeddings:
        weights["lm_head.weight"] = weights["model.embed_tokens.weight"]
    model.load_state_dict(weights, strict=True)
    logger.info(
        "loaded %s (%s) from %s as %s on %s", args.architecture, model_dir.name, model_dir,
        torch_dtype, device,
    )
    return model


def _to_dtype(dtype: torch.dtype | str) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        if dtype not in DTYPES.values():
            raise ValueError(f"unsupported dtype {dtype}; expected one of {list(DTYPES)}")
        return dtype
    if dtype not in DTYPES:
        raise ValueError(f"unsupported dtype {dtype!r}; expected one of {list(DTYPES)}")
    return DTYPES[dtype]
