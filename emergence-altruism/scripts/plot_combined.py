#!/usr/bin/env python3
"""Generate combined academic plots with all K values on same graphs."""

import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from pathlib import Path
import argparse

# Academic style
plt.style.use('seaborn-v0_8-whitegrid')
mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['font.size'] = 11
mpl.rcParams['axes.labelsize'] = 12
mpl.rcParams['axes.titlesize'] = 13
mpl.rcParams['legend.fontsize'] = 9
mpl.rcParams['figure.dpi'] = 150
mpl.rcParams['savefig.dpi'] = 300

# Color palette for different K values
COLORS = {
    'baseline_no_kin': '#888888',
    'kin_tags_0.25': '#3498db',
    'kin_tags_0.5': '#2ecc71',
    'kin_tags_0.75': '#f39c12',
    'kin_tags_1.0': '#e74c3c',
    'kin_test': '#9b59b6',
    'test_chunked': '#1abc9c',
}

LABELS = {
    'baseline_no_kin': 'Baseline (K=0)',
    'kin_tags_0.25': 'K=0.25',
    'kin_tags_0.5': 'K=0.5',
    'kin_tags_0.75': 'K=0.75',
    'kin_tags_1.0': 'K=1.0',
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


def get_ordered_runs(metrics_or_summaries: dict):
    """Get runs in order: baseline first, then by K value."""
    order = ['baseline_no_kin', 'kin_tags_0.25', 'kin_tags_0.5', 'kin_tags_0.75', 'kin_tags_1.0']
    return [r for r in order if r in metrics_or_summaries]


def plot_altruism_combined(metrics: dict, output_dir: Path):
    """Combined plot: Shares and Sacrifices with all K values."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    runs = get_ordered_runs(metrics)

    # (a) Total Shares
    ax = axes[0]
    for run in runs:
        if 'total_shares' in metrics[run]:
            y = smooth(metrics[run]['total_shares'], window=5)
            x = np.arange(len(y))
            label = LABELS.get(run, run)
            color = COLORS.get(run, '#333')
            lw = 2.5 if run == 'baseline_no_kin' else 1.8
            ls = '--' if run == 'baseline_no_kin' else '-'
            ax.plot(x, y, label=label, color=color, linewidth=lw, linestyle=ls)

    ax.set_xlabel('Training Update')
    ax.set_ylabel('Total Shares per Episode')
    ax.set_title('(a) Sharing Behavior')
    ax.legend(loc='upper right')
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)

    # (b) Total Sacrifices
    ax = axes[1]
    for run in runs:
        if 'total_sacrifices' in metrics[run]:
            y = smooth(metrics[run]['total_sacrifices'], window=5)
            x = np.arange(len(y))
            label = LABELS.get(run, run)
            color = COLORS.get(run, '#333')
            lw = 2.5 if run == 'baseline_no_kin' else 1.8
            ls = '--' if run == 'baseline_no_kin' else '-'
            ax.plot(x, y, label=label, color=color, linewidth=lw, linestyle=ls)

    ax.set_xlabel('Training Update')
    ax.set_ylabel('Total Sacrifices per Episode')
    ax.set_title('(b) Sacrifice Behavior')
    ax.legend(loc='upper right')
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    for ext in ['pdf', 'png']:
        plt.savefig(output_dir / f"fig1_altruism_by_K.{ext}")
    print(f"Saved: fig1_altruism_by_K.pdf/png")
    plt.close()


def plot_kin_help_combined(metrics: dict, output_dir: Path):
    """Combined plot: Kin Help vs Non-Kin Help for all K values."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Only kin selection runs
    kin_runs = [r for r in get_ordered_runs(metrics) if 'kin_tags' in r]

    # (a) Kin Help
    ax = axes[0]
    for run in kin_runs:
        if 'total_kin_help' in metrics[run]:
            y = smooth(metrics[run]['total_kin_help'], window=5)
            x = np.arange(len(y))
            label = LABELS.get(run, run)
            color = COLORS.get(run, '#333')
            ax.plot(x, y, label=label, color=color, linewidth=1.8)

    ax.set_xlabel('Training Update')
    ax.set_ylabel('Kin Help Count')
    ax.set_title('(a) Help Given to Kin')
    ax.legend(loc='upper right')
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)

    # (b) Non-Kin Help
    ax = axes[1]
    for run in kin_runs:
        if 'total_nonkin_help' in metrics[run]:
            y = smooth(metrics[run]['total_nonkin_help'], window=5)
            x = np.arange(len(y))
            label = LABELS.get(run, run)
            color = COLORS.get(run, '#333')
            ax.plot(x, y, label=label, color=color, linewidth=1.8)

    ax.set_xlabel('Training Update')
    ax.set_ylabel('Non-Kin Help Count')
    ax.set_title('(b) Help Given to Non-Kin')
    ax.legend(loc='upper right')
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    for ext in ['pdf', 'png']:
        plt.savefig(output_dir / f"fig2_kin_nonkin_help.{ext}")
    print(f"Saved: fig2_kin_nonkin_help.pdf/png")
    plt.close()


def plot_kin_preference_over_time(metrics: dict, output_dir: Path):
    """Plot kin preference percentage over training for all K values."""
    fig, ax = plt.subplots(figsize=(10, 6))

    kin_runs = [r for r in get_ordered_runs(metrics) if 'kin_tags' in r]

    for run in kin_runs:
        if 'total_kin_help' in metrics[run] and 'total_nonkin_help' in metrics[run]:
            kin = metrics[run]['total_kin_help'].astype(float)
            nonkin = metrics[run]['total_nonkin_help'].astype(float)
            total = kin + nonkin
            # Safe division - avoid division by zero
            with np.errstate(divide='ignore', invalid='ignore'):
                pref = np.where(total > 0, kin / total * 100, 50.0)
                pref = np.nan_to_num(pref, nan=50.0)
            y = smooth(pref, window=15)
            x = np.arange(len(y))
            label = LABELS.get(run, run)
            color = COLORS.get(run, '#333')
            ax.plot(x, y, label=label, color=color, linewidth=2)

    ax.axhline(y=50, color='gray', linestyle='--', linewidth=2, alpha=0.7, label='Random (50%)')
    ax.set_xlabel('Training Update')
    ax.set_ylabel('Kin Preference (%)')
    ax.set_title('Kin Preference Over Training (% of help to relatives)')
    ax.legend(loc='lower right')
    ax.set_xlim(left=0)
    ax.set_ylim(0, 100)
    ax.fill_between(ax.get_xlim(), 50, 100, alpha=0.1, color='green', label='_nolegend_')
    ax.fill_between(ax.get_xlim(), 0, 50, alpha=0.1, color='red', label='_nolegend_')

    plt.tight_layout()
    for ext in ['pdf', 'png']:
        plt.savefig(output_dir / f"fig3_kin_preference_time.{ext}")
    print(f"Saved: fig3_kin_preference_time.pdf/png")
    plt.close()


def plot_episode_returns_combined(metrics: dict, output_dir: Path):
    """Episode returns for all K values."""
    fig, ax = plt.subplots(figsize=(10, 6))

    runs = get_ordered_runs(metrics)

    for run in runs:
        if 'episode_return' in metrics[run]:
            y = smooth(metrics[run]['episode_return'], window=10)
            x = np.arange(len(y))
            label = LABELS.get(run, run)
            color = COLORS.get(run, '#333')
            lw = 2.5 if run == 'baseline_no_kin' else 1.8
            ls = '--' if run == 'baseline_no_kin' else '-'
            ax.plot(x, y, label=label, color=color, linewidth=lw, linestyle=ls)

    ax.set_xlabel('Training Update')
    ax.set_ylabel('Episode Return')
    ax.set_title('Episode Returns by Kin Selection Coefficient (K)')
    ax.legend(loc='best')
    ax.set_xlim(left=0)

    plt.tight_layout()
    for ext in ['pdf', 'png']:
        plt.savefig(output_dir / f"fig4_returns_by_K.{ext}")
    print(f"Saved: fig4_returns_by_K.pdf/png")
    plt.close()


def plot_final_bars(summaries: dict, output_dir: Path):
    """Bar charts of final metrics for all K values."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    runs = [r for r in get_ordered_runs(summaries) if r in summaries]
    if not runs:
        print("Warning: No summaries found. Skipping plot_final_bars.")
        plt.close()
        return
    x = np.arange(len(runs))
    labels = [LABELS.get(r, r) for r in runs]
    colors = [COLORS.get(r, '#333') for r in runs]

    # (a) Episode Return
    ax = axes[0, 0]
    vals = [summaries[r]['final_metrics']['episode_return'] for r in runs]
    bars = ax.bar(x, vals, color=colors, edgecolor='black', linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_ylabel('Episode Return')
    ax.set_title('(a) Final Episode Return')
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                f'{v:.0f}', ha='center', va='bottom', fontsize=9)

    # (b) Kin Preference
    ax = axes[0, 1]
    vals = [summaries[r]['final_metrics']['kin_preference_percent'] for r in runs]
    bars = ax.bar(x, vals, color=colors, edgecolor='black', linewidth=0.5)
    ax.axhline(y=50, color='red', linestyle='--', linewidth=2, label='Random')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_ylabel('Kin Preference (%)')
    ax.set_title('(b) Kin Preference')
    ax.set_ylim(0, 100)
    ax.legend()
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                f'{v:.1f}%', ha='center', va='bottom', fontsize=9)

    # (c) Kin vs Non-Kin Help (stacked)
    ax = axes[1, 0]
    kin_vals = [summaries[r]['final_metrics']['kin_help'] for r in runs]
    nonkin_vals = [summaries[r]['final_metrics']['nonkin_help'] for r in runs]
    ax.bar(x, kin_vals, color='#2ecc71', edgecolor='black', linewidth=0.5, label='Kin Help')
    ax.bar(x, nonkin_vals, bottom=kin_vals, color='#e74c3c', edgecolor='black', linewidth=0.5, label='Non-Kin Help')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_ylabel('Help Count')
    ax.set_title('(c) Kin vs Non-Kin Help')
    ax.legend()

    # (d) Kin/Non-Kin Ratio
    ax = axes[1, 1]
    ratios = []
    for r in runs:
        kin = summaries[r]['final_metrics']['kin_help']
        nonkin = summaries[r]['final_metrics']['nonkin_help']
        ratio = kin / nonkin if nonkin > 0 else 0
        ratios.append(ratio)
    bars = ax.bar(x, ratios, color=colors, edgecolor='black', linewidth=0.5)
    ax.axhline(y=1, color='red', linestyle='--', linewidth=2, label='Equal (1:1)')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_ylabel('Kin/Non-Kin Ratio')
    ax.set_title('(d) Kin Discrimination Factor')
    ax.legend()
    for bar, v in zip(bars, ratios):
        if v > 0:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                    f'{v:.1f}x', ha='center', va='bottom', fontsize=9, fontweight='bold')

    plt.tight_layout()
    for ext in ['pdf', 'png']:
        plt.savefig(output_dir / f"fig5_final_comparison.{ext}")
    print(f"Saved: fig5_final_comparison.pdf/png")
    plt.close()


def plot_hamilton_summary(summaries: dict, output_dir: Path):
    """Summary figure for Hamilton's rule validation."""
    fig, ax = plt.subplots(figsize=(10, 6))

    # Extract K values and metrics
    kin_runs = [r for r in get_ordered_runs(summaries) if 'kin_tags' in r]

    k_values = []
    kin_pref = []
    ratios = []

    for run in kin_runs:
        # Extract K from run name
        k = float(run.split('_')[-1])
        k_values.append(k)
        kin_pref.append(summaries[run]['final_metrics']['kin_preference_percent'])

        kin_h = summaries[run]['final_metrics']['kin_help']
        nonkin_h = summaries[run]['final_metrics']['nonkin_help']
        ratio = kin_h / nonkin_h if nonkin_h > 0 else 0
        ratios.append(ratio)

    # Plot
    ax2 = ax.twinx()

    line1, = ax.plot(k_values, kin_pref, 'o-', color='#3498db', linewidth=2.5,
                     markersize=12, label='Kin Preference (%)')
    ax.axhline(y=50, color='#3498db', linestyle='--', alpha=0.5)
    ax.set_xlabel('Kin Reward Coefficient (K)', fontsize=13)
    ax.set_ylabel('Kin Preference (%)', color='#3498db', fontsize=12)
    ax.tick_params(axis='y', labelcolor='#3498db')
    ax.set_ylim(0, 100)

    line2, = ax2.plot(k_values, ratios, 's-', color='#e74c3c', linewidth=2.5,
                      markersize=12, label='Kin/Non-Kin Ratio')
    ax2.axhline(y=1, color='#e74c3c', linestyle='--', alpha=0.5)
    ax2.set_ylabel('Kin/Non-Kin Help Ratio', color='#e74c3c', fontsize=12)
    ax2.tick_params(axis='y', labelcolor='#e74c3c')

    # Add annotations
    for k, pref, ratio in zip(k_values, kin_pref, ratios):
        ax.annotate(f'{pref:.1f}%', (k, pref), textcoords="offset points",
                    xytext=(0, 10), ha='center', fontsize=10, color='#3498db')
        ax2.annotate(f'{ratio:.1f}x', (k, ratio), textcoords="offset points",
                     xytext=(0, -15), ha='center', fontsize=10, color='#e74c3c')

    ax.set_title("Hamilton's Rule: Effect of Kin Reward Coefficient", fontsize=14)

    # Legend
    lines = [line1, line2]
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, loc='center right')

    plt.tight_layout()
    for ext in ['pdf', 'png']:
        plt.savefig(output_dir / f"fig6_hamilton_summary.{ext}")
    print(f"Saved: fig6_hamilton_summary.pdf/png")
    plt.close()


def plot_all_in_one(metrics: dict, summaries: dict, output_dir: Path):
    """Create a comprehensive 2x3 figure with all key results."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    # Use all runs from metrics for line plots
    all_runs = get_ordered_runs(metrics)
    kin_runs_all = [r for r in all_runs if 'kin_tags' in r]

    # Use only runs with summaries for bar charts
    runs_with_summaries = [r for r in all_runs if r in summaries]
    kin_runs_with_summaries = [r for r in runs_with_summaries if 'kin_tags' in r]

    # (a) Episode Returns - use all metrics
    ax = axes[0, 0]
    for run in all_runs:
        if 'episode_return' in metrics[run]:
            y = smooth(metrics[run]['episode_return'], window=10)
            x = np.arange(len(y))
            color = COLORS.get(run, '#333')
            lw = 2 if run == 'baseline_no_kin' else 1.5
            ls = '--' if run == 'baseline_no_kin' else '-'
            ax.plot(x, y, label=LABELS.get(run, run), color=color, linewidth=lw, linestyle=ls)
    ax.set_xlabel('Update')
    ax.set_ylabel('Episode Return')
    ax.set_title('(a) Episode Returns')
    ax.legend(fontsize=8)
    ax.set_xlim(left=0)

    # (b) Total Sacrifices - use all metrics
    ax = axes[0, 1]
    for run in all_runs:
        if 'total_sacrifices' in metrics[run]:
            y = smooth(metrics[run]['total_sacrifices'], window=5)
            x = np.arange(len(y))
            color = COLORS.get(run, '#333')
            lw = 2 if run == 'baseline_no_kin' else 1.5
            ls = '--' if run == 'baseline_no_kin' else '-'
            ax.plot(x, y, label=LABELS.get(run, run), color=color, linewidth=lw, linestyle=ls)
    ax.set_xlabel('Update')
    ax.set_ylabel('Total Sacrifices')
    ax.set_title('(b) Altruistic Sacrifices')
    ax.legend(fontsize=8)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)

    # (c) Kin Preference Over Time - use all kin runs
    ax = axes[0, 2]
    for run in kin_runs_all:
        if 'total_kin_help' in metrics[run]:
            kin = metrics[run]['total_kin_help'].astype(float)
            nonkin = metrics[run]['total_nonkin_help'].astype(float)
            total = kin + nonkin
            with np.errstate(divide='ignore', invalid='ignore'):
                pref = np.where(total > 0, kin / total * 100, 50.0)
                pref = np.nan_to_num(pref, nan=50.0)
            y = smooth(pref, window=15)
            x = np.arange(len(y))
            color = COLORS.get(run, '#333')
            ax.plot(x, y, label=LABELS.get(run, run), color=color, linewidth=1.5)
    ax.axhline(y=50, color='gray', linestyle='--', linewidth=1.5, alpha=0.7)
    ax.set_xlabel('Update')
    ax.set_ylabel('Kin Preference (%)')
    ax.set_title('(c) Kin Preference Over Time')
    ax.legend(fontsize=8)
    ax.set_xlim(left=0)
    ax.set_ylim(0, 100)

    # (d) Final Kin Preference Bar - use only runs with summaries
    ax = axes[1, 0]
    if runs_with_summaries:
        vals = [summaries[r]['final_metrics']['kin_preference_percent'] for r in runs_with_summaries]
        colors_list = [COLORS.get(r, '#333') for r in runs_with_summaries]
        x = np.arange(len(runs_with_summaries))
        bars = ax.bar(x, vals, color=colors_list, edgecolor='black', linewidth=0.5)
        ax.axhline(y=50, color='red', linestyle='--', linewidth=1.5)
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS.get(r, r) for r in runs_with_summaries], rotation=45, ha='right', fontsize=9)
        ax.set_ylabel('Kin Preference (%)')
        ax.set_title('(d) Final Kin Preference')
        ax.set_ylim(0, 100)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                    f'{v:.1f}%', ha='center', fontsize=8)
    else:
        ax.set_title('(d) Final Kin Preference (no data)')

    # (e) Final Kin vs Non-Kin - use only runs with summaries
    ax = axes[1, 1]
    if runs_with_summaries:
        kin_vals = [summaries[r]['final_metrics']['kin_help'] for r in runs_with_summaries]
        nonkin_vals = [summaries[r]['final_metrics']['nonkin_help'] for r in runs_with_summaries]
        x = np.arange(len(runs_with_summaries))
        width = 0.35
        ax.bar(x - width/2, kin_vals, width, label='Kin', color='#2ecc71', edgecolor='black', linewidth=0.5)
        ax.bar(x + width/2, nonkin_vals, width, label='Non-Kin', color='#e74c3c', edgecolor='black', linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS.get(r, r) for r in runs_with_summaries], rotation=45, ha='right', fontsize=9)
        ax.legend()
    ax.set_ylabel('Help Count')
    ax.set_title('(e) Kin vs Non-Kin Help')

    # (f) Kin Discrimination Ratio - use only runs with summaries
    ax = axes[1, 2]
    if runs_with_summaries:
        ratios = []
        colors_list = [COLORS.get(r, '#333') for r in runs_with_summaries]
        for r in runs_with_summaries:
            kin = summaries[r]['final_metrics']['kin_help']
            nonkin = summaries[r]['final_metrics']['nonkin_help']
            ratio = kin / nonkin if nonkin > 0 else 0
            ratios.append(ratio)
        x = np.arange(len(runs_with_summaries))
        bars = ax.bar(x, ratios, color=colors_list, edgecolor='black', linewidth=0.5)
        ax.axhline(y=1, color='red', linestyle='--', linewidth=1.5, label='Equal')
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS.get(r, r) for r in runs_with_summaries], rotation=45, ha='right', fontsize=9)
        for bar, v in zip(bars, ratios):
            if v > 0:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                        f'{v:.1f}x', ha='center', fontsize=9, fontweight='bold')
    ax.set_ylabel('Kin/Non-Kin Ratio')
    ax.set_title('(f) Kin Discrimination Factor')

    plt.tight_layout()
    for ext in ['pdf', 'png']:
        plt.savefig(output_dir / f"fig_combined_results.{ext}")
    print(f"Saved: fig_combined_results.pdf/png")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Generate combined academic plots")
    parser.add_argument("--metrics_dir", type=str, required=True, help="Directory with .npz files")
    parser.add_argument("--summaries_dir", type=str, required=True, help="Directory with summary JSONs")
    parser.add_argument("--output_dir", type=str, default=None, help="Output directory")
    args = parser.parse_args()

    metrics_dir = Path(args.metrics_dir)
    summaries_dir = Path(args.summaries_dir)
    output_dir = Path(args.output_dir) if args.output_dir else summaries_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading metrics from: {metrics_dir}")
    metrics = load_metrics(metrics_dir)
    print(f"Found {len(metrics)} metrics: {list(metrics.keys())}")

    print(f"Loading summaries from: {summaries_dir}")
    summaries = load_summaries(summaries_dir)
    print(f"Found {len(summaries)} summaries: {list(summaries.keys())}")

    print(f"\nGenerating figures to: {output_dir}")

    # Generate all plots
    plot_altruism_combined(metrics, output_dir)
    plot_kin_help_combined(metrics, output_dir)
    plot_kin_preference_over_time(metrics, output_dir)
    plot_episode_returns_combined(metrics, output_dir)
    plot_final_bars(summaries, output_dir)
    plot_hamilton_summary(summaries, output_dir)
    plot_all_in_one(metrics, summaries, output_dir)

    print(f"\nAll figures saved to: {output_dir}")


if __name__ == "__main__":
    main()
