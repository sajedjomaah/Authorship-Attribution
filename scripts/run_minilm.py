"""Print a planned run by default. Training and final test evaluation require separate explicit flags."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.minilm_experiments import experiment_configuration, run_training, evaluate_test_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", choices=["guardian_A", "guardian_B", "reuters"], default="reuters")
    parser.add_argument("--mode", choices=["frozen", "partial", "full"], default="frozen")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-root", type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--train", action="store_true")
    action.add_argument("--evaluate-test", type=Path, metavar="RUN_DIRECTORY")
    parser.add_argument("--frozen-cache", action="store_true")
    for name, kind in [("encoder-lr", float), ("head-lr", float), ("max-epochs", int),
                       ("accumulation", int), ("patience", int)]:
        parser.add_argument("--" + name, type=kind)
    args = parser.parse_args()
    if args.evaluate_test:
        print(json.dumps(evaluate_test_run(ROOT, args.evaluate_test), indent=2))
        return
    config, output = experiment_configuration(ROOT, args.protocol, args.mode, args.seed, args.output_root)
    overrides = {key: getattr(args, key) for key in ["encoder_lr", "head_lr", "max_epochs", "accumulation", "patience"]
                 if getattr(args, key) is not None}
    if not args.train:
        print(json.dumps({**config, **overrides, "output_directory": str(output), "action": "plan_only_no_training"}, indent=2))
        return
    run_training(ROOT, args.protocol, args.mode, args.seed, args.output_root, args.frozen_cache, **overrides)


if __name__ == "__main__":
    main()
