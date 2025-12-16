#!/usr/bin/env python3
"""Run a series of experiments for systematic comparison."""

import subprocess
import sys
from datetime import datetime


EXPERIMENTS = [
    # Baseline: no kin selection
    {
        "name": "baseline_no_kin",
        "kin_mode": "none",
        "kin_coef": 0.0,
    },
    # Kin selection with different coefficients
    {
        "name": "kin_tags_0.25",
        "kin_mode": "tags",
        "kin_coef": 0.25,
    },
    {
        "name": "kin_tags_0.5",
        "kin_mode": "tags",
        "kin_coef": 0.5,
    },
    {
        "name": "kin_tags_0.75",
        "kin_mode": "tags",
        "kin_coef": 0.75,
    },
    {
        "name": "kin_tags_1.0",
        "kin_mode": "tags",
        "kin_coef": 1.0,
    },
]


def run_experiment(
    name: str,
    kin_mode: str,
    kin_coef: float,
    n_envs: int = 1024,
    total_timesteps: int = 10_000_000,
    use_wandb: bool = True,
    log_dir: str = "logs",
):
    """Run a single experiment."""
    print(f"\n{'='*60}")
    print(f"  Running: {name}")
    print(f"  Kin Mode: {kin_mode}, Kin Coef: {kin_coef}")
    print(f"{'='*60}\n")

    cmd = [
        sys.executable,
        "scripts/train.py",
        "--n_envs", str(n_envs),
        "--total_timesteps", str(total_timesteps),
        "--kin_mode", kin_mode,
        "--kin_coef", str(kin_coef),
        "--run_name", name,
        "--log_dir", log_dir,
    ]

    if use_wandb:
        cmd.append("--wandb")

    result = subprocess.run(cmd)

    if result.returncode != 0:
        print(f"WARNING: Experiment {name} failed with code {result.returncode}")
        return False

    return True


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Run experiment suite")
    parser.add_argument("--n_envs", type=int, default=1024)
    parser.add_argument("--total_timesteps", type=int, default=100_000_000)
    parser.add_argument("--wandb", action="store_true", help="Enable W&B")
    parser.add_argument("--log_dir", type=str, default="logs", help="Directory for log files")
    parser.add_argument("--experiments", nargs="+", default=None,
                        help="Run specific experiments by name")
    args = parser.parse_args()

    print("=" * 60)
    print("  Altruism MARL - Experiment Suite")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    # Filter experiments if specified
    experiments = EXPERIMENTS
    if args.experiments:
        experiments = [e for e in EXPERIMENTS if e["name"] in args.experiments]

    print(f"\nRunning {len(experiments)} experiments:")
    for exp in experiments:
        print(f"  - {exp['name']}: {exp['kin_mode']} (coef={exp['kin_coef']})")

    # Run experiments
    results = {}
    for exp in experiments:
        success = run_experiment(
            name=exp["name"],
            kin_mode=exp["kin_mode"],
            kin_coef=exp["kin_coef"],
            n_envs=args.n_envs,
            total_timesteps=args.total_timesteps,
            use_wandb=args.wandb,
            log_dir=args.log_dir,
        )
        results[exp["name"]] = success

    # Summary
    print("\n" + "=" * 60)
    print("  Experiment Suite Complete")
    print(f"  Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    print("\nResults:")
    for name, success in results.items():
        status = "SUCCESS" if success else "FAILED"
        print(f"  {name}: {status}")

    # Run analysis
    print("\nRunning analysis...")
    subprocess.run([sys.executable, "scripts/analyze.py"])


if __name__ == "__main__":
    main()
