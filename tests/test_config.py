"""Tests for miniserve.config: dataclass defaults, YAML round-trip and strict validation."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from miniserve.config import (
    ConfigError,
    EngineConfig,
    QuantConfig,
    SchedulerConfig,
    SpecConfig,
    from_dict,
    load_yaml,
    save_yaml,
    to_dict,
)


def _write(path: Path, data: dict) -> Path:
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_defaults_are_valid() -> None:
    cfg = EngineConfig(model="tiny")
    assert cfg.block_size == 16
    assert cfg.scheduler.policy == "fcfs"
    assert cfg.scheduler.preemption == "recompute"
    assert cfg.spec.enabled is False
    assert cfg.quant.method == "none"


def test_yaml_round_trip_is_identical(tmp_path: Path) -> None:
    cfg = EngineConfig(
        model="Qwen/Qwen2.5-0.5B-Instruct",
        revision="abc123",
        dtype="float32",
        device="cpu",
        kv_budget_bytes=1 << 20,
        scheduler=SchedulerConfig(max_num_seqs=4, max_num_batched_tokens=32),
        spec=SpecConfig(enabled=True, draft_model="draft", num_speculative_tokens=3),
        quant=QuantConfig(method="int8"),
    )
    path = tmp_path / "engine.yaml"
    save_yaml(cfg, path)
    assert load_yaml(path, EngineConfig) == cfg


def test_partial_yaml_fills_defaults(tmp_path: Path) -> None:
    path = _write(tmp_path / "c.yaml", {"model": "m", "scheduler": {"max_num_seqs": 8}})
    cfg = load_yaml(path, EngineConfig)
    assert cfg.scheduler.max_num_seqs == 8
    assert cfg.scheduler.max_num_batched_tokens == SchedulerConfig().max_num_batched_tokens


def test_unknown_top_level_key_is_error(tmp_path: Path) -> None:
    path = _write(tmp_path / "c.yaml", {"model": "m", "blocksize": 16})
    with pytest.raises(ConfigError, match="blocksize"):
        load_yaml(path, EngineConfig)


def test_unknown_nested_key_reports_full_path() -> None:
    with pytest.raises(ConfigError, match=r"scheduler\.max_seqs"):
        from_dict(EngineConfig, {"model": "m", "scheduler": {"max_seqs": 4}})


def test_missing_required_field_is_error() -> None:
    with pytest.raises(ConfigError, match="model"):
        from_dict(EngineConfig, {})


@pytest.mark.parametrize(
    ("data", "where"),
    [
        ({"model": "m", "block_size": "16"}, "block_size"),
        ({"model": "m", "block_size": True}, "block_size"),  # bool is not an int here
        ({"model": "m", "kv_fraction": "high"}, "kv_fraction"),
        ({"model": "m", "scheduler": {"chunked_prefill": "yes"}}, "scheduler.chunked_prefill"),
        ({"model": "m", "scheduler": 5}, "scheduler"),
        ({"model": 3}, "model"),
    ],
)
def test_wrong_type_is_error(data: dict, where: str) -> None:
    with pytest.raises(ConfigError, match=where.replace(".", r"\.")):
        from_dict(EngineConfig, data)


@pytest.mark.parametrize(
    ("data", "where"),
    [
        ({"model": "m", "block_size": 0}, "block_size"),
        ({"model": "m", "dtype": "fp16"}, "dtype"),
        ({"model": "m", "device": "tpu"}, "device"),
        ({"model": "m", "kv_fraction": 1.5}, "kv_fraction"),
        ({"model": "m", "kv_budget_bytes": 0}, "kv_budget_bytes"),
        ({"model": "m", "attention_backend": "flash"}, "attention_backend"),
        ({"model": "m", "scheduler": {"policy": "round_robin"}}, "scheduler.policy"),
        ({"model": "m", "scheduler": {"preemption": "swap"}}, "scheduler.preemption"),
        ({"model": "m", "scheduler": {"watermark": 1.0}}, "scheduler.watermark"),
        (
            {"model": "m", "scheduler": {"max_num_seqs": 64, "max_num_batched_tokens": 32}},
            "scheduler.max_num_batched_tokens",
        ),
        ({"model": "m", "spec": {"enabled": True}}, "spec.draft_model"),
        ({"model": "m", "spec": {"num_speculative_tokens": 0}}, "spec.num_speculative_tokens"),
        ({"model": "m", "quant": {"method": "int3"}}, "quant.method"),
    ],
)
def test_invalid_value_is_error(data: dict, where: str) -> None:
    with pytest.raises(ConfigError, match=where.replace(".", r"\.")):
        from_dict(EngineConfig, data)


def test_int_is_accepted_for_float_field() -> None:
    cfg = from_dict(EngineConfig, {"model": "m", "kv_fraction": 1})
    assert cfg.kv_fraction == 1.0
    assert isinstance(cfg.kv_fraction, float)


def test_direct_construction_is_validated() -> None:
    with pytest.raises(ConfigError, match="block_size"):
        EngineConfig(model="m", block_size=-1)


def test_to_dict_is_plain_yaml_types() -> None:
    d = to_dict(EngineConfig(model="m"))
    assert isinstance(d["scheduler"], dict)
    assert yaml.safe_load(yaml.safe_dump(d)) == d


def test_load_rejects_non_mapping_yaml(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("- just\n- a list\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="mapping"):
        load_yaml(path, EngineConfig)


def test_list_and_dict_fields() -> None:
    from dataclasses import dataclass, field

    @dataclass
    class Holder:
        langs: list[str] = field(default_factory=list)
        mix: dict[str, float] = field(default_factory=dict)

        def validate(self, prefix: str = "") -> None:
            pass

    h = from_dict(Holder, {"langs": ["eng_Latn", "hin_Deva"], "mix": {"eng_Latn": 1}})
    assert h.langs == ["eng_Latn", "hin_Deva"]
    assert h.mix == {"eng_Latn": 1.0} and isinstance(h.mix["eng_Latn"], float)
    with pytest.raises(ConfigError, match=r"langs\[1\]"):
        from_dict(Holder, {"langs": ["a", 3]})
    with pytest.raises(ConfigError, match=r"mix\.x"):
        from_dict(Holder, {"mix": {"x": "high"}})
    with pytest.raises(ConfigError, match="langs"):
        from_dict(Holder, {"langs": "eng_Latn"})
