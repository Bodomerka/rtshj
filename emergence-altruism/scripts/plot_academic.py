#!/usr/bin/env python3
"""Generate publication-quality academic plots for kin selection experiments."""

import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from pathlib import Path
import argparse

# Academic style settings
plt.style.use('seaborn-v0_8-whitegrid')
mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['font.size'] = 11
mpl.rcParams['axes.labelsize'] = 12
mpl.rcParams['axes.titlesize'] = 13
mpl.rcParams['legend.fontsize'] = 10
mpl.rcParams['xtick.labelsize'] = 10
mpl.rcParams['ytick.labelsize'] = 10
mpl.rcParams['figure.dpi'] = 150
mpl.rcParams['savefig.dpi'] = 300
mpl.rcParams['savefig.bbox'] = 'tight'

# Color palette (colorblind-friendly)
COLORS = {
    'baseline_no_kin': '#999999',
    'kin_tags_0.25': '#4477AA',
    'kin_tags_0.5': '#228833',
    'kin_tags_0.75': '#CCBB44',
    'kin_tags_1.0': '#EE6677',
    'kin_test': '#AA3377',
}


def load_metrics(metrics_dir: Path) -> dict:
    """Load all .npz metrics files."""
    metrics = {}
    for f in metrics_dir.glob("*_metrics.npz"):
        run_name = f.stem.replace("_metrics", "")
        data = np.load(f)
        metrics[run_name] = {key: data[key] for key in data.files}
    return metrics


def load_summaries(results_dir: Path) -> dict:
    """Load all summary JSON files."""
    summaries = {}
    for f in results_dir.glob("*_summary.json"):
        with open(f, encoding='utf-8') as fp:
            data = json.load(fp)
            summaries[data["run_name"]] = data
    return summaries


def smooth(data: np.ndarray, window: int = 10) -> np.ndarray:
    """Apply moving average smoothing."""
    if len(data) < window:
        return data
    kernel = np.ones(window) / window
    return np.convolve(data, kernel, mode='valid')


def plot_training_curves(metrics: dict, output_dir: Path):
    """Plot training curves: shares and sacrifices over time."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Sort runs for consistent ordering
    run_order = ['baseline_no_kin', 'kin_tags_0.25', 'kin_tags_0.5', 'kin_tags_0.75', 'kin_tags_1.0']
    runs = [r for r in run_order if r in metrics]

    # Plot Sharing Behavior
    ax = axes[0]
    for run in runs:
        data = metrics[run]
        if 'total_shares' in data:
            y = smooth(data['total_shares'], window=5)
            x = np.arange(len(y))
            color = COLORS.get(run, '#333333')
            ax.plot(x, y, label=run.replace('_', ' '), color=color, linewidth=1.5)

    ax.set_xlabel('Update')
    ax.set_ylabel('Total Shares')
    ax.set_title('(a) Sharing Behavior')
    ax.legend(loc='upper right', framealpha=0.9)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)

    # Plot Sacrifice Behavior
    ax = axes[1]
    for run in runs:
        data = metrics[run]
        if 'total_sacrifices' in data:
            y = smooth(data['total_sacrifices'], window=5)
            x = np.arange(len(y))
            color = COLORS.get(run, '#333333')
            ax.plot(x, y, label=run.replace('_', ' '), color=color, linewidth=1.5)

    ax.set_xlabel('Update')
    ax.set_ylabel('Total Sacrifices')
    ax.set_title('(b) Sacrifice Behavior')
    ax.legend(loc='upper right', framealpha=0.9)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    output_path = output_dir / "fig1_altruism_curves.pdf"
    plt.savefig(output_path)
    plt.savefig(output_dir / "fig1_altruism_curves.png")
    print(f"Saved: {output_path}")
    plt.close()


def plot_kin_preference_curves(metrics: dict, output_dir: Path):
    """Plot kin help vs non-kin help over training."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    run_order = ['kin_tags_0.25', 'kin_tags_0.5', 'kin_tags_0.75', 'kin_tags_1.0']
    runs = [r for r in run_order if r in metrics]

    # Plot Kin Help vs Non-Kin Help
    ax = axes[0]
    for run in runs:
        data = metrics[run]
        if 'total_kin_help' in data:
            kin = smooth(data['total_kin_help'], window=5)
            nonkin = smooth(data['total_nonkin_help'], window=5)
            x = np.arange(len(kin))
            color = COLORS.get(run, '#333333')
            ax.plot(x, kin, label=f'{run} (kin)', color=color, linewidth=1.5)
            ax.plot(x, nonkin, label=f'{run} (non-kin)', color=color,
                   linewidth=1.5, linestyle='--', alpha=0.6)

    ax.set_xlabel('Update')
    ax.set_ylabel('Help Count')
    ax.set_title('(a) Kin vs Non-Kin Help Over Training')
    ax.legend(loc='upper right', framealpha=0.9, ncol=2, fontsize=8)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)

    # Plot Kin Preference Percentage
    ax = axes[1]
    for run in runs:
        data = metrics[run]
        if 'total_kin_help' in data and 'total_nonkin_help' in data:
            kin = data['total_kin_help']
            nonkin = data['total_nonkin_help']
            total = kin + nonkin
            # Avoid division by zero
            pref = np.where(total > 0, kin / total * 100, 50)
            pref_smooth = smooth(pref, window=10)
            x = np.arange(len(pref_smooth))
            color = COLORS.get(run, '#333333')
            ax.plot(x, pref_smooth, label=run.replace('_', ' '),
                   color=color, linewidth=1.5)

    ax.axhline(y=50, color='gray', linestyle=':', linewidth=1, label='Random (50%)')
    ax.set_xlabel('Update')
    ax.set_ylabel('Kin Preference (%)')
    ax.set_title('(b) Kin Preference Over Training')
    ax.legend(loc='lower right', framealpha=0.9)
    ax.set_xlim(left=0)
    ax.set_ylim(0, 100)

    plt.tight_layout()
    output_path = output_dir / "fig2_kin_preference.pdf"
    plt.savefig(output_path)
    plt.savefig(output_dir / "fig2_kin_preference.png")
    print(f"Saved: {output_path}")
    plt.close()


def plot_episode_returns(metrics: dict, output_dir: Path):
    """Plot episode returns comparison."""
    fig, ax = plt.subplots(figsize=(8, 5))

    run_order = ['baseline_no_kin', 'kin_tags_0.25', 'kin_tags_0.5', 'kin_tags_0.75', 'kin_tags_1.0']
    runs = [r for r in run_order if r in metrics]

    for run in runs:
        data = metrics[run]
        if 'episode_return' in data:
            y = smooth(data['episode_return'], window=10)
            x = np.arange(len(y))
            color = COLORS.get(run, '#333333')
            ax.plot(x, y, label=run.replace('_', ' '), color=color, linewidth=1.5)

    ax.set_xlabel('Update')
    ax.set_ylabel('Episode Return')
    ax.set_title('Episode Returns During Training')
    ax.legend(loc='best', framealpha=0.9)
    ax.set_xlim(left=0)

    plt.tight_layout()
    output_path = output_dir / "fig3_returns.pdf"
    plt.savefig(output_path)
    plt.savefig(output_dir / "fig3_returns.png")
    print(f"Saved: {output_path}")
    plt.close()


def plot_final_comparison_bar(summaries: dict, output_dir: Path):
    """Create bar chart comparing final metrics across runs."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    run_order = ['baseline_no_kin', 'kin_tags_0.25', 'kin_tags_0.5', 'kin_tags_0.75', 'kin_tags_1.0']
    runs = [r for r in run_order if r in summaries]
    labels = [r.replace('_', '\n') for r in runs]
    colors = [COLORS.get(r, '#333333') for r in runs]

    # (a) Episode Return
    ax = axes[0, 0]
    values = [summaries[r]['final_metrics']['episode_return'] for r in runs]
    bars = ax.bar(labels, values, color=colors, edgecolor='black', linewidth=0.5)
    ax.set_ylabel('Episode Return')
    ax.set_title('(a) Final Episode Return')
    ax.tick_params(axis='x', labelsize=8)

    # (b) Total Altruistic Actions
    ax = axes[0, 1]
    values = [summaries[r]['final_metrics']['total_altruistic'] for r in runs]
    bars = ax.bar(labels, values, color=colors, edgecolor='black', linewidth=0.5)
    ax.set_ylabel('Total Altruistic Actions')
    ax.set_title('(b) Altruistic Behavior')
    ax.tick_params(axis='x', labelsize=8)

    # (c) Kin Help vs Non-Kin Help (stacked)
    ax = axes[1, 0]
    kin_help = [summaries[r]['final_metrics']['kin_help'] for r in runs]
    nonkin_help = [summaries[r]['final_metrics']['nonkin_help'] for r in runs]
    x = np.arange(len(runs))
    width = 0.6
    ax.bar(x, kin_help, width, label='Kin Help', color='#2ecc71', edgecolor='black', linewidth=0.5)
    ax.bar(x, nonkin_help, width, bottom=kin_help, label='Non-Kin Help',
           color='#e74c3c', edgecolor='black', linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel('Help Count')
    ax.set_title('(c) Kin vs Non-Kin Help')
    ax.legend(loc='upper left')

    # (d) Kin Preference Percentage
    ax = axes[1, 1]
    values = [summaries[r]['final_metrics']['kin_preference_percent'] for r in runs]
    bars = ax.bar(labels, values, color=colors, edgecolor='black', linewidth=0.5)
    ax.axhline(y=50, color='gray', linestyle='--', linewidth=1, label='Random (50%)')
    ax.set_ylabel('Kin Preference (%)')
    ax.set_title('(d) Kin Preference')
    ax.set_ylim(0, 100)
    ax.tick_params(axis='x', labelsize=8)
    ax.legend(loc='lower right')

    # Add value labels on bars
    for ax_row in axes:
        for ax in ax_row:
            for bar in ax.patches:
                if bar.get_height() > 0:
                    ax.annotate(f'{bar.get_height():.0f}',
                               xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                               xytext=(0, 3), textcoords='offset points',
                               ha='center', va='bottom', fontsize=7)

    plt.tight_layout()
    output_path = output_dir / "fig4_final_comparison.pdf"
    plt.savefig(output_path)
    plt.savefig(output_dir / "fig4_final_comparison.png")
    print(f"Saved: {output_path}")
    plt.close()


def plot_hamilton_rule_validation(summaries: dict, output_dir: Path):
    """Create visualization validating Hamilton's rule."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # Get kin selection runs
    kin_runs = {k: v for k, v in summaries.items()
                if v['config']['kin_mode'] == 'tags' and 'kin_tags' in k}

    if not kin_runs:
        print("No kin selection runs found for Hamilton's rule validation")
        return

    # (a) Kin Preference vs Random
    ax = axes[0]

    run_order = ['kin_tags_0.25', 'kin_tags_0.5', 'kin_tags_0.75', 'kin_tags_1.0']
    runs = [r for r in run_order if r in kin_runs]

    kin_pref = [kin_runs[r]['final_metrics']['kin_preference_percent'] for r in runs]
    labels = [r.replace('kin_tags_', 'r=') for r in runs]
    colors = [COLORS.get(r, '#333333') for r in runs]

    bars = ax.bar(labels, kin_pref, color=colors, edgecolor='black', linewidth=0.5)
    ax.axhline(y=50, color='red', linestyle='--', linewidth=2, label='Random baseline (50%)')
    ax.set_xlabel('Kin Reward Coefficient (r)')
    ax.set_ylabel('Kin Preference (%)')
    ax.set_title("(a) Hamilton's Rule: Kin Preference")
    ax.set_ylim(0, 100)
    ax.legend(loc='lower right')

    for bar, val in zip(bars, kin_pref):
        ax.annotate(f'{val:.1f}%',
                   xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                   xytext=(0, 5), textcoords='offset points',
                   ha='center', va='bottom', fontsize=10, fontweight='bold')

    # (b) Kin/Non-Kin Ratio
    ax = axes[1]

    ratios = []
    for r in runs:
        kin_h = kin_runs[r]['final_metrics']['kin_help']
        nonkin_h = kin_runs[r]['final_metrics']['nonkin_help']
        ratio = kin_h / nonkin_h if nonkin_h > 0 else 0
        ratios.append(ratio)

    bars = ax.bar(labels, ratios, color=colors, edgecolor='black', linewidth=0.5)
    ax.axhline(y=1, color='red', linestyle='--', linewidth=2, label='Equal treatment (1:1)')
    ax.set_xlabel('Kin Reward Coefficient (r)')
    ax.set_ylabel('Kin/Non-Kin Help Ratio')
    ax.set_title('(b) Kin Discrimination Factor')
    ax.legend(loc='upper left')

    for bar, val in zip(bars, ratios):
        ax.annotate(f'{val:.1f}x',
                   xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                   xytext=(0, 5), textcoords='offset points',
                   ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.tight_layout()
    output_path = output_dir / "fig5_hamilton_rule.pdf"
    plt.savefig(output_path)
    plt.savefig(output_dir / "fig5_hamilton_rule.png")
    print(f"Saved: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Generate academic plots")
    parser.add_argument("--metrics_dir", type=str, default=None,
                        help="Directory with .npz metrics files")
    parser.add_argument("--summaries_dir", type=str, required=True,
                        help="Directory with summary JSON files")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory for plots")
    args = parser.parse_args()

    summaries_dir = Path(args.summaries_dir)
    output_dir = Path(args.output_dir) if args.output_dir else summaries_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading summaries from: {summaries_dir}")
    summaries = load_summaries(summaries_dir)
    print(f"Found {len(summaries)} runs: {list(summaries.keys())}")

    # Load metrics if available
    metrics = {}
    if args.metrics_dir:
        metrics_dir = Path(args.metrics_dir)
        print(f"Loading metrics from: {metrics_dir}")
        metrics = load_metrics(metrics_dir)
        print(f"Found {len(metrics)} metrics files")

    print(f"\nGenerating academic figures...")

    # Always generate summary-based plots
    plot_final_comparison_bar(summaries, output_dir)
    plot_hamilton_rule_validation(summaries, output_dir)

    # Generate curve plots if metrics available
    if metrics:
        plot_training_curves(metrics, output_dir)
        plot_kin_preference_curves(metrics, output_dir)
        plot_episode_returns(metrics, output_dir)
    else:
        print("\nNote: No .npz metrics files found. Training curve plots skipped.")
        print("To generate training curves, provide --metrics_dir with .npz files.")

    print(f"\nAll figures saved to: {output_dir}")


if __name__ == "__main__":
    main()
