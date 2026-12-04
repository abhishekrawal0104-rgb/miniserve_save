"""Run an experiment config end to end.

    python -m miniserve.bench.run --config configs/experiments/<name>.yaml [--resume RUN_DIR]

Steps: load and validate the config -> build the system (MiniServe engine, HF ``generate`` or
vLLM, per ``system:``) -> create or resume the run folder (run.json records the dtype, backend,
KV blocks, data source and revision actually used) -> load data, build documents and requests ->
offline and/or online runs -> summary.json.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import yaml

from miniserve.attention.validation import validation_status
from miniserve.bench.data import ENGLISH, SOURCES, load_parallel
from miniserve.bench.experiment import ExperimentConfig
from miniserve.bench.offline import run_offline, run_timed_offline, warm_up, write_summary
from miniserve.bench.online import run_online
from miniserve.bench.records import TaggedWriter
from miniserve.bench.workloads import build_documents, build_online_workload, build_requests
from miniserve.config import load_yaml
from miniserve.engine import LLMEngine
from miniserve.utils.runs import JsonlWriter, Run, create_run, resume_run

logger = logging.getLogger(__name__)


def _tokenizer(model_dir: Path):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    return lambda text: tok(text, add_special_tokens=False)["input_ids"]


def _open_run(cfg: ExperimentConfig, args: argparse.Namespace) -> Run:
    if args.resume:
        return resume_run(args.resume)
    return create_run(
        cfg.name, cfg, seed=cfg.workload.seed, dtype=cfg.engine.dtype,
        attention_backend="pending", results_root=args.results_root,
    )


def _build_system(cfg: ExperimentConfig):
    if cfg.system == "hf":
        from miniserve.bench.hf_baseline import HFRunner

        return HFRunner(cfg.engine)
    if cfg.system == "vllm":
        from miniserve.bench.vllm_crosscheck import VLLMRunner  # needs the vLLM environment

        return VLLMRunner(cfg.engine)
    return LLMEngine.from_config(cfg.engine)


def expected_backend(backend: str, kernel: str) -> str | None:
    """The name an engine must report for engine.attention_backend / attention_kernel."""
    if backend == "reference":
        return "paged_reference"
    if backend == "paged_batched":
        return "paged_batched" if kernel == "default" else f"paged_batched_{kernel}"
    return None


def _system_meta(system, cfg: ExperimentConfig) -> dict:
    if isinstance(system, LLMEngine):  # what actually runs, not what was asked
        requested = cfg.engine.attention_backend
        if system.attention_backend != expected_backend(requested, cfg.engine.attention_kernel):
            raise RuntimeError(
                f"attention backend requested {requested!r} but the engine runs "
                f"{system.attention_backend!r}; refusing to record a mislabelled run"
            )
        passed, status = validation_status(system.attention_backend, cfg.engine.dtype)
        if not passed:
            logger.warning("attention backend %s in %s has not passed its GPU gate: %s",
                           system.attention_backend, cfg.engine.dtype, status)
        return {"attention_backend": system.attention_backend,
                "attention_backend_requested": requested,
                "attention_validation": {"passed": passed, "status": status},
                "attention_kernel_requested": cfg.engine.attention_kernel,
                "num_blocks": system.num_blocks}
    return system.meta()


def run_experiment(cfg: ExperimentConfig, args: argparse.Namespace) -> Path:
    engine = _build_system(cfg)
    run = _open_run(cfg, args)
    src = SOURCES[cfg.data.source]
    items = load_parallel(cfg.data.source, cfg.data.split, cfg.data.langs,
                          data_dir=args.data_dir, download=not args.no_download,
                          normalization=cfg.data.normalization)
    docs, grouping = build_documents(items, cfg.data.p, cfg.data.q, max_docs=cfg.data.n_docs)
    if len(docs) < cfg.data.n_docs:
        raise ValueError(f"only {len(docs)} documents available, config asks for "
                         f"{cfg.data.n_docs}")
    run.update_meta(
        system=cfg.system,
        **_system_meta(engine, cfg),
        block_size=cfg.engine.block_size,
        data_source=cfg.data.source,
        data_repo=src.repo_id,
        data_revision=src.revision,
        data_split=cfg.data.split,
        data_normalization=cfg.data.normalization,
        grouping=grouping,
        n_docs=len(docs),
    )
    tokenize = _tokenizer(engine.model_dir)
    by_id = {it.item_id: it for it in items}
    requests = {lang: build_requests(docs, by_id, lang, tokenize) for lang in cfg.data.langs}

    w = cfg.workload
    offline_modes = [m for m in w.modes if m != "online"]
    if offline_modes and not isinstance(engine, LLMEngine):
        work = [item for lang in cfg.data.langs for item in requests[lang]]
        run_timed_offline(work, run=run, modes=offline_modes, repeats=w.repeats,
                          warmup=w.warmup, system=cfg.system, now=engine.now, one=engine.one,
                          batch=getattr(engine, "batch", None), wave=getattr(engine, "wave", None),
                          batch_sizes=w.batch_sizes)
    elif offline_modes:
        work = [item for lang in cfg.data.langs for item in requests[lang]]
        run_offline(engine, work, run=run, modes=offline_modes, repeats=w.repeats,
                    warmup=w.warmup, system=cfg.system, batch_sizes=w.batch_sizes)
    if "online" in w.modes:
        mix = w.online.mix or {lang: 1.0 for lang in cfg.data.langs}
        warm_up(engine, [r for rs in requests.values() for r in rs][: w.warmup])
        for rep in range(w.repeats):
            workload = build_online_workload(
                requests, mix=mix, n_requests=w.online.n_requests,
                rate_per_s=w.online.rate_per_s, clients_per_lang=w.online.clients_per_lang,
                seed=w.seed + rep,
            )
            with JsonlWriter(run.path / "steps.jsonl") as steps:
                engine.step_trace = TaggedWriter(steps, {"mode": "online", "repeat": rep})
                run_online(engine, workload, run=run, repeat=rep)
                engine.step_trace = None
        write_summary(run)
    run.finish()
    logger.info("finished %s", run.path)
    return run.path


def run_tokenizer_experiment(config_path: str, args: argparse.Namespace) -> Path:
    from miniserve.bench.tokenizer_tax import TokenizerStudyConfig, run_tokenizer_study

    cfg = load_yaml(config_path, TokenizerStudyConfig)
    if args.resume:
        run = resume_run(args.resume)
    else:  # CPU only: no model, so no dtype or attention backend
        run = create_run(cfg.name, cfg, seed=cfg.seed, dtype="n/a", attention_backend="n/a",
                         results_root=args.results_root)
    only = args.tokenizers.split(",") if args.tokenizers else None
    run_tokenizer_study(cfg, run, data_dir=args.data_dir, download=not args.no_download,
                        only=only)
    run.finish()
    logger.info("finished %s", run.path)
    return run.path


def main(argv: list[str] | None = None) -> Path:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    parser = argparse.ArgumentParser(description="Run a MiniServe experiment config")
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", help="existing run folder to continue")
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--no-download", action="store_true",
                        help="use only files already under --data-dir")
    parser.add_argument("--tokenizers",
                        help="tokenizer study only: comma-separated subset to run now")
    args = parser.parse_args(argv)
    with open(args.config, encoding="utf-8") as fh:
        study = (yaml.safe_load(fh) or {}).get("study")
    if study == "tokenizer_tax":
        return run_tokenizer_experiment(args.config, args)
    if study is not None:
        raise SystemExit(f"unknown study {study!r}")
    if args.tokenizers:
        raise SystemExit("--tokenizers applies to tokenizer studies only")
    cfg = load_yaml(args.config, ExperimentConfig)
    if ENGLISH not in cfg.data.langs:
        logger.info("English is loaded anyway: EEW is defined on the English side")
    return run_experiment(cfg, args)


if __name__ == "__main__":
    main()
