#!/usr/bin/env python3
"""Analyze training results and generate reports."""

import argparse
import json
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np


def load_metrics(metrics_file: str) -> dict:
    """Load metrics from NPZ file."""
    data = np.load(metrics_file, allow_pickle=True)
    return {key: data[key] for key in data.files}


def load_all_runs(results_dir: str) -> dict[str, dict]:
    """Load all run metrics from a directory."""
    results_path = Path(results_dir)
    runs = {}

    for metrics_file in results_path.glob("*_metrics.npz"):
        run_name = metrics_file.stem.replace("_metrics", "")
        runs[run_name] = load_metrics(str(metrics_file))

        # Load eval if exists
        eval_file = results_path / f"{run_name}_eval.npz"
        if eval_file.exists():
            eval_data = np.load(str(eval_file), allow_pickle=True)
            runs[run_name]["eval"] = {key: eval_data[key] for key in eval_data.files}

    return runs


def smooth(data: np.ndarray, window: int = 10) -> np.ndarray:
    """Smooth data with moving average."""
    if len(data) < window:
        return data
    kernel = np.ones(window) / window
    return np.convolve(data, kernel, mode="valid")


def plot_training_curves(runs: dict[str, dict], output_dir: str, smooth_window: int = 10):
    """Plot training curves for all runs."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Colors for different runs
    colors = plt.cm.tab10(np.linspace(0, 1, len(runs)))

    # 1. Episode Return
    fig, ax = plt.subplots(figsize=(12, 6))
    for (name, data), color in zip(runs.items(), colors):
        returns = data["episode_return"]
        smoothed = smooth(returns, smooth_window)
        ax.plot(smoothed, label=name, color=color, linewidth=2)
        ax.fill_between(
            range(len(smoothed)),
            smooth(returns, smooth_window) * 0.9,
            smooth(returns, smooth_window) * 1.1,
            alpha=0.2,
            color=color,
        )
    ax.set_xlabel("Update", fontsize=12)
    ax.set_ylabel("Episode Return", fontsize=12)
    ax.set_title("Training Progress: Episode Return", fontsize=14)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path / "episode_return.png", dpi=150)
    plt.close()

    # 2. Altruism Metrics
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for (name, data), color in zip(runs.items(), colors):
        shares = smooth(data["total_shares"], smooth_window)
        sacrifices = smooth(data["total_sacrifices"], smooth_window)
        axes[0].plot(shares, label=name, color=color, linewidth=2)
        axes[1].plot(sacrifices, label=name, color=color, linewidth=2)

    axes[0].set_xlabel("Update")
    axes[0].set_ylabel("Total Shares")
    axes[0].set_title("Sharing Behavior")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel("Update")
    axes[1].set_ylabel("Total Sacrifices")
    axes[1].set_title("Sacrifice Behavior")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path / "altruism_metrics.png", dpi=150)
    plt.close()

    # 3. Policy Metrics
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for (name, data), color in zip(runs.items(), colors):
        axes[0, 0].plot(smooth(data["policy_loss"], smooth_window), label=name, color=color)
        axes[0, 1].plot(smooth(data["value_loss"], smooth_window), label=name, color=color)
        axes[1, 0].plot(smooth(data["entropy"], smooth_window), label=name, color=color)
        axes[1, 1].plot(smooth(data["approx_kl"], smooth_window), label=name, color=color)

    axes[0, 0].set_title("Policy Loss")
    axes[0, 0].set_xlabel("Update")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].set_title("Value Loss")
    axes[0, 1].set_xlabel("Update")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].set_title("Policy Entropy")
    axes[1, 0].set_xlabel("Update")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].set_title("Approx KL Divergence")
    axes[1, 1].set_xlabel("Update")
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path / "policy_metrics.png", dpi=150)
    plt.close()

    print(f"Plots saved to {output_path}/")


def generate_comparison_table(runs: dict[str, dict]) -> str:
    """Generate a markdown comparison table."""
    lines = [
        "| Run | Kin Mode | Kin Coef | Final Return | Altruism Rate | Survival Rate | SPS |",
        "|-----|----------|----------|--------------|---------------|---------------|-----|",
    ]

    for name, data in runs.items():
        kin_mode = str(data.get("kin_mode", "unknown"))
        kin_coef = float(data.get("kin_coef", 0))
        final_return = float(data["episode_return"][-1])
        sps = float(data.get("steps_per_second", 0))

        # Get eval metrics if available
        if "eval" in data:
            altruism_rate = float(data["eval"]["altruism_rate"]) * 100
            survival_rate = float(data["eval"]["survival_rate"]) * 100
        else:
            altruism_rate = 0
            survival_rate = 0

        lines.append(
            f"| {name} | {kin_mode} | {kin_coef:.2f} | {final_return:.1f} | "
            f"{altruism_rate:.1f}% | {survival_rate:.1f}% | {sps:,.0f} |"
        )

    return "\n".join(lines)


def generate_report(runs: dict[str, dict], output_file: str):
    """Generate a markdown report."""
    report = []

    report.append("# Emergence of Altruism: Training Report\n")
    report.append(f"Generated from {len(runs)} training run(s)\n")

    # Summary table
    report.append("## Results Summary\n")
    report.append(generate_comparison_table(runs))
    report.append("\n")

    # Per-run details
    report.append("## Detailed Results\n")

    for name, data in runs.items():
        report.append(f"### {name}\n")

        # Config
        report.append("**Configuration:**")
        report.append(f"- Seed: {data.get('seed', 'N/A')}")
        report.append(f"- Environments: {data.get('n_envs', 'N/A')}")
        report.append(f"- Agents: {data.get('n_agents', 'N/A')}")
        report.append(f"- Total Timesteps: {data.get('total_timesteps', 'N/A'):,}")
        report.append(f"- Kin Mode: {data.get('kin_mode', 'N/A')}")
        report.append(f"- Kin Coefficient: {data.get('kin_coef', 'N/A')}")
        report.append("")

        # Training stats
        returns = data["episode_return"]
        report.append("**Training Statistics:**")
        report.append(f"- Initial Return: {returns[0]:.2f}")
        report.append(f"- Final Return: {returns[-1]:.2f}")
        report.append(f"- Max Return: {returns.max():.2f}")
        report.append(f"- Training Time: {data.get('train_time', 0):.1f}s")
        report.append(f"- Steps/Second: {data.get('steps_per_second', 0):,.0f}")
        report.append("")

        # Altruism stats
        shares = data["total_shares"]
        sacrifices = data["total_sacrifices"]
        report.append("**Altruism Statistics:**")
        report.append(f"- Final Shares: {shares[-1]:.1f}")
        report.append(f"- Final Sacrifices: {sacrifices[-1]:.1f}")
        report.append(f"- Total Altruistic Actions: {shares[-1] + sacrifices[-1]:.1f}")
        report.append("")

        # Eval metrics
        if "eval" in data:
            eval_data = data["eval"]
            report.append("**Evaluation (10 episodes):**")
            report.append(f"- Episode Return: {float(eval_data['episode_return']):.2f}")
            report.append(f"- Altruism Rate: {float(eval_data['altruism_rate'])*100:.2f}%")
            report.append(f"- Survival Rate: {float(eval_data['survival_rate'])*100:.2f}%")
            report.append("")

        report.append("---\n")

    # Write report
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(report))
    print(f"Report saved to {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Analyze training results")
    parser.add_argument(
        "--results_dir",
        type=str,
        default="checkpoints/results",
        help="Directory containing result files",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="reports",
        help="Output directory for plots and report",
    )
    parser.add_argument(
        "--smooth",
        type=int,
        default=10,
        help="Smoothing window for plots",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  Altruism MARL - Results Analysis")
    print("=" * 60)

    # Load all runs
    print(f"\nLoading results from {args.results_dir}...")
    runs = load_all_runs(args.results_dir)

    if not runs:
        print("No results found!")
        return

    print(f"Found {len(runs)} run(s): {list(runs.keys())}")

    # Generate plots
    print("\nGenerating plots...")
    plot_training_curves(runs, args.output_dir, args.smooth)

    # Generate report
    print("\nGenerating report...")
    generate_report(runs, f"{args.output_dir}/report.md")

    # Print summary
    print("\n" + "=" * 60)
    print("  Summary")
    print("=" * 60)
    print(generate_comparison_table(runs))

    print(f"\nAll outputs saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
