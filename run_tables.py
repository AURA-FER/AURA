import argparse
import subprocess
import sys
from pathlib import Path

from tables import jobs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables", type=int, nargs="+", choices=[1, 2, 3, 5, 6], default=[1, 2, 3, 5, 6])
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--output", default="runs")
    args = parser.parse_args()
    for table in args.tables:
        for protocol, variant, options, setting in jobs(table):
            for seed in args.seeds:
                folder = Path(args.output) / protocol / variant / setting / f"seed_{seed}"
                if (folder / "metrics.json").exists():
                    continue
                subprocess.run([sys.executable, "train.py", "--config", f"configs/{protocol}.yaml", "--variant", variant,
                                "--seed", str(seed), "--output", args.output, *options], check=True)


if __name__ == "__main__":
    main()
