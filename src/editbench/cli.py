import argparse
import sys
from pathlib import Path

from .config import experiment_config, method_config, path_from, yaml_file
from .datasets import file_digest, load_samples
from .evaluation import score_run
from .report import compare_runs
from .runner import edit_one, run_method


def parser():
    cli = argparse.ArgumentParser(prog="editbench")
    commands = cli.add_subparsers(dest="command", required=True)

    edit = commands.add_parser("edit", help="Edit a single image")
    edit.add_argument("--config", required=True)
    edit.add_argument("--image", required=True, type=Path)
    edit.add_argument("--source", required=True)
    edit.add_argument("--target", required=True)
    edit.add_argument("--blend-words", default="")
    edit.add_argument("--seed", type=int)
    edit.add_argument("--output", type=Path, default=Path("edited.png"))

    bench = commands.add_parser("bench", help="Run methods on a fixed dataset manifest")
    bench.add_argument("--config", required=True)
    bench.add_argument("--output", type=Path)
    bench.add_argument(
        "--limit", type=int, help="Use the first N sorted IDs for a smoke run"
    )
    bench.add_argument("--skip-evaluation", action="store_true")
    bench.add_argument(
        "--methods", nargs="+", help="Select run names from the experiment"
    )

    score = commands.add_parser("score", help="Score existing run directories")
    score.add_argument("runs", nargs="+", type=Path)
    score.add_argument(
        "--config", required=True, help="YAML containing the evaluation settings"
    )

    compare = commands.add_parser("compare", help="Build a paired comparison report")
    compare.add_argument("runs", nargs="+", type=Path)
    compare.add_argument("--output", type=Path, default=Path("runs/comparison"))
    return cli


def _score(runs, config):
    evaluator = None
    success = True
    for run in runs:
        score, evaluator = score_run(run, config, evaluator)
        records = score["samples"]
        scored = sum("metrics" in row for row in records.values())
        print(f"Scored {scored}/{len(records)} available outputs · {run}", flush=True)
        success &= bool(records) and scored == len(records)
    return success


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "edit":
            config = method_config(args.config)
            if args.seed is not None:
                config["seed"] = args.seed
            image = args.image.resolve()
            if not image.is_file():
                raise FileNotFoundError(image)
            edit_one(
                config,
                {
                    "id": "single",
                    "image": str(image),
                    "image_sha256": file_digest(image),
                    "source_prompt": args.source,
                    "target_prompt": args.target,
                    "category": "single",
                    "blend_words": args.blend_words,
                },
                args.output,
            )
            print(args.output.resolve())
        elif args.command == "bench":
            dataset, methods, configured_output, evaluation = experiment_config(
                args.config
            )
            output = (args.output or Path(configured_output)).resolve()
            samples = load_samples(dataset, args.limit)
            if args.methods:
                unknown = set(args.methods) - {config["name"] for config in methods}
                if unknown:
                    raise ValueError(
                        f"Unknown runs in the experiment: {', '.join(sorted(unknown))}"
                    )
                methods = [
                    config for config in methods if config["name"] in args.methods
                ]
            runs = []
            success = True
            for config in methods:
                run = output / config["name"]
                rows = run_method(run, config, dataset["type"], samples)
                success &= all(row["status"] == "ok" for row in rows.values())
                runs.append(run)
            if evaluation and not args.skip_evaluation:
                try:
                    success &= _score(runs, evaluation)
                except (
                    ImportError,
                    KeyError,
                    OSError,
                    RuntimeError,
                    TypeError,
                    ValueError,
                ) as error:
                    print(f"Evaluation failed: {error}", file=sys.stderr)
                    success = False
            compare_runs(runs, output / "report")
            print(f"Report · {output / 'report' / 'index.html'}")
            return 0 if success else 1
        elif args.command == "score":
            config, base = yaml_file(args.config)
            for key in ("upstream", "clip_checkpoint"):
                if config.get(key):
                    config[key] = path_from(config[key], base)
            return 0 if _score(args.runs, config) else 1
        else:
            compare_runs(args.runs, args.output)
            print(f"Report · {args.output.resolve() / 'index.html'}")
        return 0
    except (
        ImportError,
        KeyError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        print(f"editbench: {error}", file=sys.stderr)
        return 1
