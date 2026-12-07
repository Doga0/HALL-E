"""Command-line entry point. Runs the generate and/or score stage for every model in the config.

generate: question -> answers (GenerationRecord, `<output>.generations.jsonl`)   [needs the LLM]
score:    answers  -> metrics (Record, `<output>`)                               [LLM only if needed]
all:      both, scoring each model right after generating with it (default)
export:   features JSONL -> CSV (`<output>.csv`); also done automatically after scoring
"""

import argparse
import gc
import logging
import os
from collections import defaultdict

import torch

from halle.config import RunConfig, log_run, new_run_id
from halle.data import DATASETS
from halle.export import export_csv
from halle.generation import generate_dataset
from halle.models.hf_models import HuggingfaceModel
from halle.models.nli_models import EntailmentDeberta
from halle.schema import GenerationRecord, read_records
from halle.scores import MODEL, SAMPLES, get_metrics, required_inputs
from halle.scoring import score_generations

logger = logging.getLogger(__name__)

STAGES = ("all", "generate", "score", "export")


def init_model(model_name, quantization=None, max_new_tokens=256):
    return HuggingfaceModel(model_name, quantization=quantization, max_new_tokens=max_new_tokens)


def _release(llm_wrapper):
    del llm_wrapper
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_generations(config: RunConfig):
    """GenerationRecords of `config.generations_file` selected by the config, grouped by model."""
    path = config.generations_file
    if not os.path.exists(path):
        raise FileNotFoundError(f"No generations file {path}; run the generate stage first.")
    by_model = defaultdict(list)
    for gen in read_records(path, GenerationRecord):
        if gen.model not in config.models or gen.dataset not in config.datasets:
            continue
        if config.num_samples and gen.sample_index >= config.num_samples:
            continue
        by_model[gen.model].append(gen)
    return by_model


def create_dataset(config: RunConfig, stage: str = "all"):
    """Runs `stage` ('all', 'generate', 'score' or 'export') for every model / dataset in `config`."""
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}, got {stage!r}.")
    if stage == "export":
        write_csv(config)
        return
    config.check_runnable()
    metrics = get_metrics(config.metrics)  # validates names before loading any model

    for path in (config.output, config.generations_file):
        if os.path.dirname(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)

    generate, score = stage in ("all", "generate"), stage in ("all", "score")
    needs = required_inputs(metrics)
    needs_llm_for_scoring = bool(needs & {MODEL})
    existing = load_generations(config) if stage == "score" else {}

    run_id = new_run_id()
    log_run(config, run_id, stage)
    logger.info("Run %s [%s] (config logged to %s)", run_id, stage, config.runs_file)

    entailment_model = None
    if (
        score
        and SAMPLES in needs
        and (
            config.num_generations > 0
            if generate
            else any(g.sampled_responses for gens in existing.values() for g in gens)
        )
    ):
        logger.info("Loading entailment model")
        entailment_model = EntailmentDeberta()

    model_names = config.models if generate else [m for m in config.models if m in existing]
    for model_name in model_names:
        llm_wrapper = None
        if generate or needs_llm_for_scoring:
            logger.info("Loading model %s", model_name)
            llm_wrapper = init_model(model_name, quantization=config.quantization, max_new_tokens=config.max_new_tokens)

        if generate:
            for dataset_name in config.datasets:
                logger.info("Generating: %s + %s", model_name, dataset_name)
                generate_dataset(
                    llm_wrapper,
                    dataset_name,
                    config.generations_file,
                    num_generations=config.num_generations,
                    num_samples=config.num_samples,
                    resume=config.resume,
                    seed=config.seed,
                    run_id=run_id,
                )

        if score:
            gens = load_generations(config)[model_name] if generate else existing[model_name]
            score_generations(
                gens,
                metrics,
                config.output,
                llm_wrapper=llm_wrapper if needs_llm_for_scoring else None,
                entailment_model=entailment_model,
                layer_num=config.layer,
                resume=config.resume,
                run_id=run_id,
            )

        if llm_wrapper is not None:
            logger.info("Releasing %s from memory", model_name)
            _release(llm_wrapper)

    outputs = ([config.generations_file] if generate else []) + ([config.output] if score else [])
    if score and config.csv and os.path.exists(config.output):
        write_csv(config)
        outputs.append(config.csv_file)
    logger.info("Done. Output: %s", ", ".join(outputs))


def write_csv(config: RunConfig) -> None:
    n = export_csv(config.output, config.csv_file)
    logger.info("Wrote %d rows to %s", n, config.csv_file)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Settings come from --config (if given); flags override them.",
    )
    parser.add_argument(
        "--stage",
        choices=STAGES,
        default="all",
        help="generate: answers only; score: metrics from saved answers; all: both (default); "
        "export: features JSONL -> CSV only.",
    )
    parser.add_argument("--config", help="YAML config file (see configs/example.yaml).")
    # All overrides default to None so that only flags given explicitly override the config.
    parser.add_argument(
        "--models", nargs="+", help="Models to test (required): Hugging Face IDs or local paths of chat models."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        help=f"Built-in datasets ({', '.join(DATASETS)}) and/or your own question files (.jsonl, .json, .csv).",
    )
    parser.add_argument("--num-samples", type=int, help="Questions per dataset (0 = all).")
    parser.add_argument("--num-generations", type=int, help="Sampled answers for semantic entropy.")
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--layer", type=int, help="Layer used for svd_score / attn_eig.")
    parser.add_argument("--quantization", choices=["4bit", "8bit"])
    parser.add_argument("--metrics", nargs="+", help="Metrics to compute (default: all).")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output", help="Features JSONL file (score stage).")
    parser.add_argument("--generations", help="Answers JSONL file (default: <output>.generations.jsonl).")
    parser.add_argument(
        "--no-resume",
        dest="resume",
        action="store_const",
        const=False,
        help="Don't skip samples already in the output file.",
    )
    parser.add_argument(
        "--no-csv", dest="csv", action="store_const", const=False, help="Don't write the CSV copy of the features."
    )
    parser.add_argument("--list-metrics", action="store_true", help="List available metrics and exit.")
    parser.add_argument("--list-datasets", action="store_true", help="List available datasets and exit.")
    parser.add_argument("--print-config", action="store_true", help="Print the resolved config and exit.")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args(argv)


def build_config(args) -> RunConfig:
    overrides = {
        k: getattr(args, k)
        for k in (
            "models",
            "datasets",
            "num_samples",
            "num_generations",
            "max_new_tokens",
            "layer",
            "quantization",
            "metrics",
            "seed",
            "output",
            "generations",
            "resume",
            "csv",
        )
    }
    if args.config:
        return RunConfig.from_yaml(args.config, **overrides)
    return RunConfig(**{k: v for k, v in overrides.items() if v is not None})


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.list_metrics:
        for m in get_metrics():
            print(f"{m.name:<24} requires={sorted(m.requires)!s:<24} {m.description}")
        return
    if args.list_datasets:
        for name, loader in DATASETS.items():
            print(f"{name:<16} {(loader.__doc__ or '').strip()}")
        print("\nOr pass your own question file (.jsonl, .json, .csv); see the README.")
        return
    try:
        config = build_config(args)
        if args.print_config:
            print(config.to_yaml(), end="")
            return
        if args.stage == "export":  # only converts an existing file
            write_csv(config)
            return
        config.check_runnable()
    except (ValueError, FileNotFoundError) as e:  # user errors: short message instead of a traceback
        raise SystemExit(f"error: {e}") from None
    create_dataset(config, args.stage)


if __name__ == "__main__":
    main()
