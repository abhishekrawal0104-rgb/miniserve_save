"""Maps a checkpoint's ``architectures`` entry to the MiniServe implementation."""

from __future__ import annotations

from torch import nn

from miniserve.models.args import supported_architecture_names, unsupported_architecture_error
from miniserve.models.llama_like import LlamaLikeModel

_REGISTRY: dict[str, type[nn.Module]] = {
    "LlamaForCausalLM": LlamaLikeModel,
    "Qwen2ForCausalLM": LlamaLikeModel,
}
assert sorted(_REGISTRY) == supported_architecture_names()


def supported_architectures() -> list[str]:
    return sorted(_REGISTRY)


def get_model_class(architecture: str) -> type[nn.Module]:
    """The implementation class, or ``UnsupportedModelError`` naming what is supported."""
    try:
        return _REGISTRY[architecture]
    except KeyError:
        raise unsupported_architecture_error(architecture) from None
