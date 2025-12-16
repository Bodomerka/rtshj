#!/usr/bin/env python3
"""Visualize training results with kin_help vs nonkin_help analysis."""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse


def load_summaries(results_dir: Path) -> dict:
    """Load all summary JSON files from results directory."""
    summaries = {}
    for f in results_dir.glob("*_summary.json"):
        with open(f) as fp:
            data = json.load(fp)
            summaries[data["run_name"]] = data
    return summaries


def plot_kin_vs_nonkin_comparison(summaries: dict, output_dir: Path):
    """Create bar chart comparing kin help vs non-kin help."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Filter runs with kin selection
    kin_runs = {k: v for k, v in summaries.items() if v["config"]["kin_mode"] == "tags"}
    baseline_runs = {k: v for k, v in summaries.items() if v["config"]["kin_mode"] == "none"}

    # 1. Kin Help vs Non-Kin Help (absolute)
    ax = axes[0]
    runs = list(kin_runs.keys())
    kin_help = [kin_runs[r]["final_metrics"]["kin_help"] for r in runs]
    nonkin_help = [kin_runs[r]["final_metrics"]["nonkin_help"] for r in runs]

    x = np.arange(len(runs))
    width = 0.35
    ax.bar(x - width/2, kin_help, width, label='Kin Help', color='#2ecc71')
    ax.bar(x + width/2, nonkin_help, width, label='Non-Kin Help', color='#e74c3c')
    ax.set_xlabel('Run')
    ax.set_ylabel('Help Count')
    ax.set_title('Kin Help vs Non-Kin Help')
    ax.set_xticks(x)
    ax.set_xticklabels(runs, rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    # 2. Kin Preference Percentage
    ax = axes[1]
    kin_pref = [kin_runs[r]["final_metrics"]["kin_preference_percent"] for r in runs]
    colors = ['#2ecc71' if p > 50 else '#e74c3c' for p in kin_pref]
    bars = ax.bar(runs, kin_pref, color=colors)
    ax.axhline(y=50, color='gray', linestyle='--', label='Random (50%)')
    ax.set_xlabel('Run')
    ax.set_ylabel('Kin Preference (%)')
    ax.set_title('Kin Preference (% of help to kin)')
    ax.set_ylim(0, 100)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    for bar, val in zip(bars, kin_pref):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=10)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

    # 3. Episode Return comparison
    ax = axes[2]
    all_runs = list(summaries.keys())
    returns = [summaries[r]["final_metrics"]["episode_return"] for r in all_runs]
    modes = [summaries[r]["config"]["kin_mode"] for r in all_runs]
    colors = ['#3498db' if m == 'tags' else '#95a5a6' for m in modes]
    bars = ax.bar(all_runs, returns, color=colors)
    ax.set_xlabel('Run')
    ax.set_ylabel('Episode Return')
    ax.set_title('Episode Return by Run')
    ax.grid(axis='y', alpha=0.3)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='#3498db', label='Kin Selection'),
                       Patch(facecolor='#95a5a6', label='No Kin')]
    ax.legend(handles=legend_elements)

    plt.tight_layout()
    output_path = output_dir / "kin_analysis.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


def plot_altruism_breakdown(summaries: dict, output_dir: Path):
    """Create detailed breakdown of altruistic behaviors."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Get all runs sorted by kin_mode
    runs = sorted(summaries.keys(), key=lambda r: (summaries[r]["config"]["kin_mode"], r))

    # 1. Shares vs Sacrifices
    ax = axes[0]
    shares = [summaries[r]["final_metrics"]["total_shares"] for r in runs]
    sacrifices = [summaries[r]["final_metrics"]["total_sacrifices"] for r in runs]

    x = np.arange(len(runs))
    width = 0.35
    ax.bar(x - width/2, shares, width, label='Shares', color='#9b59b6')
    ax.bar(x + width/2, sacrifices, width, label='Sacrifices', color='#e67e22')
    ax.set_xlabel('Run')
    ax.set_ylabel('Count')
    ax.set_title('Altruism Type: Shares vs Sacrifices')
    ax.set_xticks(x)
    ax.set_xticklabels(runs, rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    # 2. Kin vs Non-Kin Help Ratio
    ax = axes[1]
    kin_runs = {k: v for k, v in summaries.items() if v["config"]["kin_mode"] == "tags"}

    if kin_runs:
        runs_kin = list(kin_runs.keys())
        ratios = []
        for r in runs_kin:
            kin_h = kin_runs[r]["final_metrics"]["kin_help"]
            nonkin_h = kin_runs[r]["final_metrics"]["nonkin_help"]
            ratio = kin_h / nonkin_h if nonkin_h > 0 else 0
            ratios.append(ratio)

        bars = ax.bar(runs_kin, ratios, color='#1abc9c')
        ax.axhline(y=1, color='gray', linestyle='--', label='Equal (1:1)')
        ax.set_xlabel('Run')
        ax.set_ylabel('Kin/Non-Kin Ratio')
        ax.set_title('How many times more help to kin?')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        for bar, val in zip(bars, ratios):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                    f'{val:.1f}x', ha='center', va='bottom', fontsize=10)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

    plt.tight_layout()
    output_path = output_dir / "altruism_breakdown.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


def plot_summary_comparison(summaries: dict, output_dir: Path):
    """Create summary comparison chart."""
    fig, ax = plt.subplots(figsize=(10, 8))

    # Prepare data
    metrics = ['Episode Return', 'Total Altruistic', 'Kin Help', 'Non-Kin Help', 'Kin Preference %']

    baseline = None
    kin_data = None

    for name, data in summaries.items():
        if data["config"]["kin_mode"] == "none":
            baseline = data
        elif data["config"]["kin_mode"] == "tags" and "1.0" in name:
            kin_data = data

    if baseline and kin_data:
        baseline_vals = [
            baseline["final_metrics"]["episode_return"],
            baseline["final_metrics"]["total_altruistic"],
            baseline["final_metrics"]["kin_help"],
            baseline["final_metrics"]["nonkin_help"],
            baseline["final_metrics"]["kin_preference_percent"],
        ]

        kin_vals = [
            kin_data["final_metrics"]["episode_return"],
            kin_data["final_metrics"]["total_altruistic"],
            kin_data["final_metrics"]["kin_help"],
            kin_data["final_metrics"]["nonkin_help"],
            kin_data["final_metrics"]["kin_preference_percent"],
        ]

        x = np.arange(len(metrics))
        width = 0.35

        # Normalize for visualization (log scale for large differences)
        ax.barh(x - width/2, baseline_vals, width, label='Baseline (no kin)', color='#95a5a6')
        ax.barh(x + width/2, kin_vals, width, label='Kin Selection', color='#2ecc71')

        ax.set_yticks(x)
        ax.set_yticklabels(metrics)
        ax.set_xlabel('Value')
        ax.set_title('Baseline vs Kin Selection Comparison')
        ax.legend()
        ax.set_xscale('symlog')  # Symmetric log scale for zero values
        ax.grid(axis='x', alpha=0.3)

        # Add value labels
        for i, (b, k) in enumerate(zip(baseline_vals, kin_vals)):
            ax.text(max(b, 1), i - width/2, f'{b:.1f}', va='center', fontsize=9)
            ax.text(max(k, 1), i + width/2, f'{k:.1f}', va='center', fontsize=9)

    plt.tight_layout()
    output_path = output_dir / "summary_comparison.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


def create_text_report(summaries: dict, output_dir: Path):
    """Create a text report with key findings."""
    report_lines = [
        "=" * 70,
        "  EMERGENCE OF ALTRUISM - EXPERIMENT RESULTS",
        "=" * 70,
        "",
        "## Key Findings",
        "",
    ]

    baseline = None
    kin_data = None

    for name, data in summaries.items():
        if data["config"]["kin_mode"] == "none":
            baseline = data
        elif data["config"]["kin_mode"] == "tags" and "1.0" in name:
            kin_data = data

    if baseline and kin_data:
        # Calculate key metrics
        kin_help = kin_data["final_metrics"]["kin_help"]
        nonkin_help = kin_data["final_metrics"]["nonkin_help"]
        kin_ratio = kin_help / nonkin_help if nonkin_help > 0 else float('inf')

        report_lines.extend([
            "### 1. Kin Selection Enables Altruism",
            f"   - Baseline (no kin):  {baseline['final_metrics']['total_altruistic']:.1f} altruistic acts",
            f"   - Kin selection:      {kin_data['final_metrics']['total_altruistic']:.1f} altruistic acts",
            f"   - Increase:           {kin_data['final_metrics']['total_altruistic'] / max(baseline['final_metrics']['total_altruistic'], 0.001):.0f}x more altruism",
            "",
            "### 2. Kin Discrimination",
            f"   - Kin help:           {kin_help:.1f}",
            f"   - Non-kin help:       {nonkin_help:.1f}",
            f"   - Kin preference:     {kin_data['final_metrics']['kin_preference_percent']:.1f}%",
            f"   - Kin/Non-kin ratio:  {kin_ratio:.1f}x more help to kin",
            "",
            "### 3. Collective Benefit",
            f"   - Baseline return:    {baseline['final_metrics']['episode_return']:.1f}",
            f"   - Kin selection:      {kin_data['final_metrics']['episode_return']:.1f}",
            f"   - Improvement:        {kin_data['final_metrics']['episode_return'] / baseline['final_metrics']['episode_return']:.1f}x",
            "",
            "### 4. Hamilton's Rule Confirmed",
            "   - r × B > C (relatedness × benefit > cost)",
            "   - Agents learned to preferentially help relatives",
            "   - This matches biological kin selection theory",
            "",
            "=" * 70,
        ])

    report_text = "\n".join(report_lines)

    output_path = output_dir / "analysis_report.txt"
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(report_text)
    print(f"Saved: {output_path}")

    # Also print to console
    print("\n" + report_text)


def main():
    parser = argparse.ArgumentParser(description="Visualize training results")
    parser.add_argument("--results_dir", type=str, required=True, help="Directory with result JSON files")
    parser.add_argument("--output_dir", type=str, default=None, help="Output directory for plots")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir) if args.output_dir else results_dir / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading results from: {results_dir}")
    summaries = load_summaries(results_dir)
    print(f"Found {len(summaries)} runs: {list(summaries.keys())}")

    if not summaries:
        print("No summary files found!")
        return

    print("\nGenerating visualizations...")
    plot_kin_vs_nonkin_comparison(summaries, output_dir)
    plot_altruism_breakdown(summaries, output_dir)
    plot_summary_comparison(summaries, output_dir)
    create_text_report(summaries, output_dir)

    print(f"\nAll plots saved to: {output_dir}")


if __name__ == "__main__":
    main()
