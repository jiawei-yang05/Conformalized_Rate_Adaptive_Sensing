import argparse
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coras.paper import configuration


def main():
    parser = argparse.ArgumentParser(description="Run the saved splits for one paper configuration.")
    parser.add_argument("config", choices=("fashion_main", "fashion_cal1000", "fashion_c002",
                                           "m4raw_main", "fastmri_main"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, action="append", help="Select specific paper seeds.")
    args, options = parser.parse_known_args()
    config = configuration(args.config)
    prefix, key = {
        "fashion": (["run_fashion_paper.py", "--config", args.config], "--seed"),
        "m4raw": (["mri/run_m4raw_paper.py"], "--slice-split-seed"),
        "fastmri": (["mri/fastmri/run_fastmri_paper.py"], "--seed"),
    }[config["dataset"]]
    seeds = [r["seed"] if isinstance(r, dict) else r for r in config["runs"]]
    if args.seed and not set(args.seed) <= set(seeds):
        parser.error("Use seeds from the selected paper configuration")
    for seed in seeds:
        if args.seed and seed not in args.seed:
            continue
        command = [sys.executable, str(Path(__file__).resolve().parent / prefix[0]),
                   *prefix[1:], *options, key, str(seed), "--output", str(args.output / str(seed))]
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
