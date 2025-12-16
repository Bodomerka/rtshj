#!/usr/bin/env python3
"""Generate side-by-side comparison video: baseline vs altruism."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap
import imageio.v3 as iio

from src.config import Config, Actions
from src.env.core import AltruismEnv
from src.agents.networks import PolicyNetworkSimple, get_action_deterministic
from src.utils.checkpoint import load_params


# Colors
COLORS = {
    'bg': '#0d1117',
    'grid': '#161b22',
    'resource': '#238636',
    'agent_high': '#3fb950',
    'agent_mid': '#d29922',
    'agent_low': '#f85149',
    'agent_dead': '#484f58',
    'share': '#58a6ff',
    'sacrifice': '#f778ba',
    'kin_line': '#8b949e',
    'text': '#c9d1d9',
    'cluster_0': '#ff7b72',
    'cluster_1': '#79c0ff',
}


def render_single_env(ax, state, config, actions, title, step, total_return):
    """Render one environment view."""
    ax.set_facecolor(COLORS['grid'])

    H, W = config.env.grid_size, config.env.grid_size
    n_agents = config.env.n_agents

    # Resources
    resources = np.array(state.grid[:, :, 1])
    cmap = LinearSegmentedColormap.from_list('res', [COLORS['grid'], COLORS['resource']])
    ax.imshow(resources, cmap=cmap, vmin=0, vmax=1, origin='upper', extent=[0, W, H, 0], alpha=0.7)

    # Grid
    for i in range(H + 1):
        ax.axhline(y=i, color='#30363d', linewidth=0.3, alpha=0.5)
        ax.axvline(x=i, color='#30363d', linewidth=0.3, alpha=0.5)

    positions = np.array(state.agent_positions)
    health = np.array(state.agent_health)
    genetic_tags = np.array(state.genetic_tags)
    kin_matrix = np.array(state.kin_matrix)

    # Kin lines (only between alive agents with high kinship)
    for i in range(n_agents):
        if health[i] <= 0:
            continue
        for j in range(i + 1, n_agents):
            if health[j] <= 0:
                continue
            if kin_matrix[i, j] > 0.7:
                ax.plot(
                    [positions[i, 1] + 0.5, positions[j, 1] + 0.5],
                    [positions[i, 0] + 0.5, positions[j, 0] + 0.5],
                    color=COLORS['kin_line'], alpha=0.3, linewidth=1,
                    linestyle=':', zorder=1
                )

    # Draw share/sacrifice arrows
    if actions is not None:
        for i in range(n_agents):
            if health[i] <= 0:
                continue
            action = actions[i]
            if action in [Actions.SHARE, Actions.SACRIFICE]:
                # Find nearest agent
                dists = np.linalg.norm(positions - positions[i], axis=1)
                dists[i] = np.inf
                nearest = np.argmin(dists)
                if health[nearest] > 0:
                    color = COLORS['share'] if action == Actions.SHARE else COLORS['sacrifice']
                    ax.annotate('',
                        xy=(positions[nearest, 1] + 0.5, positions[nearest, 0] + 0.5),
                        xytext=(positions[i, 1] + 0.5, positions[i, 0] + 0.5),
                        arrowprops=dict(arrowstyle='->', color=color, lw=2.5),
                        zorder=20
                    )

    # Agents
    alive_count = 0
    for i in range(n_agents):
        r, c = positions[i]
        x, y = c + 0.5, r + 0.5

        if health[i] <= 0:
            # Dead agent (X mark)
            ax.scatter(x, y, s=100, c=COLORS['agent_dead'], marker='x', linewidths=2, zorder=5)
            continue

        alive_count += 1

        # Health-based color
        h_ratio = health[i] / config.env.initial_health
        if h_ratio > 0.6:
            agent_color = COLORS['agent_high']
        elif h_ratio > 0.3:
            agent_color = COLORS['agent_mid']
        else:
            agent_color = COLORS['agent_low']

        # Cluster color (ring)
        cluster = 0 if genetic_tags[i, 0] > 0 else 1
        cluster_color = COLORS['cluster_0'] if cluster == 0 else COLORS['cluster_1']

        # Draw agent
        circle_out = Circle((x, y), 0.42, facecolor='none', edgecolor=cluster_color, linewidth=2.5, zorder=10)
        circle_in = Circle((x, y), 0.32, facecolor=agent_color, edgecolor='white', linewidth=1, zorder=11)
        ax.add_patch(circle_out)
        ax.add_patch(circle_in)

        # Health bar above agent
        bar_w = 0.7
        bar_h = 0.12
        ax.add_patch(plt.Rectangle((x - bar_w/2, y - 0.65), bar_w, bar_h,
                                    facecolor='#30363d', edgecolor='none', zorder=12))
        ax.add_patch(plt.Rectangle((x - bar_w/2, y - 0.65), bar_w * h_ratio, bar_h,
                                    facecolor=agent_color, edgecolor='none', zorder=13))

    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])

    # Title with stats
    shares = int(state.total_shares)
    sacrifices = int(state.total_sacrifices)
    ax.set_title(f'{title}\nAlive: {alive_count}/{n_agents} | Shares: {shares} | Return: {total_return:.0f}',
                 color=COLORS['text'], fontsize=11, fontweight='bold', pad=8)


def render_comparison_frame(
    state_baseline, state_altruism,
    config_baseline, config_altruism,
    actions_baseline, actions_altruism,
    step, return_baseline, return_altruism,
    figsize=(16, 8)
):
    """Render comparison frame."""
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    fig.patch.set_facecolor(COLORS['bg'])

    # Left: Baseline
    render_single_env(axes[0], state_baseline, config_baseline,
                     actions_baseline, 'BASELINE (No Kin Selection)', step, return_baseline)

    # Right: Altruism
    render_single_env(axes[1], state_altruism, config_altruism,
                     actions_altruism, 'KIN SELECTION (kin_coef=1.0)', step, return_altruism)

    # Step counter at bottom
    fig.text(0.5, 0.02, f'Step {step}', ha='center', fontsize=14,
             color=COLORS['text'], fontweight='bold')

    # Legend
    fig.text(0.02, 0.02, '→ Share  ★ Sacrifice  ⚬ Dead', fontsize=9, color=COLORS['text'])

    plt.tight_layout(rect=[0, 0.05, 1, 1])

    fig.canvas.draw()
    image = np.array(fig.canvas.buffer_rgba())[:, :, :3]
    plt.close(fig)

    return image


def generate_comparison_video(
    checkpoint_baseline: str,
    checkpoint_altruism: str,
    output_path: str,
    max_steps: int = 1000,
    fps: int = 15,
    skip: int = 5,
    seed: int = 42,
):
    """Generate side-by-side comparison video."""
    print("Loading checkpoints...")

    params_baseline = load_params(checkpoint_baseline)
    params_altruism = load_params(checkpoint_altruism)

    # Configs
    config_baseline = Config()
    config_baseline.kin.mode = "none"
    config_baseline.kin.kin_coef = 0.0
    config_baseline.env.max_steps = max_steps

    config_altruism = Config()
    config_altruism.kin.mode = "tags"
    config_altruism.kin.kin_coef = 1.0
    config_altruism.env.max_steps = max_steps

    print(f"Max steps: {max_steps}, skip: {skip}, FPS: {fps}")

    # Environments
    env_baseline = AltruismEnv(config_baseline)
    env_altruism = AltruismEnv(config_altruism)

    # Networks
    network = PolicyNetworkSimple(n_actions=8, hidden_dim=128)

    # Init
    key = jax.random.PRNGKey(seed)
    key, k1, k2 = jax.random.split(key, 3)

    state_b = env_baseline.reset(k1)
    state_a = env_altruism.reset(k2)

    return_b = 0.0
    return_a = 0.0

    frames = []
    step = 0

    print("Generating frames...")

    while step < max_steps:
        # Get observations
        obs_b = env_baseline.get_obs(state_b)
        obs_a = env_altruism.get_obs(state_a)

        # Get actions
        actions_b = jax.vmap(lambda o: get_action_deterministic(params_baseline, network, o))(obs_b)
        actions_a = jax.vmap(lambda o: get_action_deterministic(params_altruism, network, o))(obs_a)

        # Render frame
        if step % skip == 0:
            frame = render_comparison_frame(
                state_b, state_a,
                config_baseline, config_altruism,
                np.array(actions_b), np.array(actions_a),
                step, return_b, return_a
            )
            frames.append(frame)

        # Step
        key, k1, k2 = jax.random.split(key, 3)

        out_b = env_baseline.step(state_b, actions_b, k1)
        out_a = env_altruism.step(state_a, actions_a, k2)

        state_b = out_b.state
        state_a = out_a.state

        return_b += float(out_b.rewards.sum())
        return_a += float(out_a.rewards.sum())

        step += 1

        if step % 200 == 0:
            alive_b = int((state_b.agent_health > 0).sum())
            alive_a = int((state_a.agent_health > 0).sum())

            # Action distribution
            actions_b_np = np.array(actions_b)
            actions_a_np = np.array(actions_a)

            action_names = ['NOOP', 'UP', 'DOWN', 'LEFT', 'RIGHT', 'HARVEST', 'SHARE', 'SACRIFICE']

            print(f"  Step {step}:")
            print(f"    Baseline - alive={alive_b}, actions: ", end="")
            for i, name in enumerate(action_names):
                count = (actions_b_np == i).sum()
                if count > 0:
                    print(f"{name}:{count} ", end="")
            print()

            print(f"    Altruism - alive={alive_a}, actions: ", end="")
            for i, name in enumerate(action_names):
                count = (actions_a_np == i).sum()
                if count > 0:
                    print(f"{name}:{count} ", end="")
            print()

        # Stop if both environments are done
        if state_b.done and state_a.done:
            break

    # Final frame
    frame = render_comparison_frame(
        state_b, state_a,
        config_baseline, config_altruism,
        None, None,
        step, return_b, return_a
    )
    frames.append(frame)

    # Save
    print(f"\nSaving to {output_path}...")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(str(output_path), frames, fps=fps, codec='libx264')

    duration = len(frames) / fps
    print(f"Done! {len(frames)} frames, {duration:.1f}s video")

    print(f"\nFinal results:")
    print(f"  Baseline: Return={return_b:.0f}, Shares={int(state_b.total_shares)}")
    print(f"  Altruism: Return={return_a:.0f}, Shares={int(state_a.total_shares)}")


def main():
    parser = argparse.ArgumentParser(description="Generate comparison video")
    parser.add_argument("--baseline", type=str, required=True, help="Baseline checkpoint")
    parser.add_argument("--altruism", type=str, required=True, help="Altruism checkpoint")
    parser.add_argument("--output", type=str, default="videos/comparison.mp4")
    parser.add_argument("--max_steps", type=int, default=1000)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--skip", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    generate_comparison_video(
        args.baseline, args.altruism, args.output,
        args.max_steps, args.fps, args.skip, args.seed
    )


if __name__ == "__main__":
    main()
