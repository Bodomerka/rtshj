#!/usr/bin/env python3
"""Generate video visualization of trained agents."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Circle
from matplotlib.colors import LinearSegmentedColormap
import imageio.v3 as iio

from dataclasses import replace
from src.config import Config, EnvConfig, KinConfig, TrainingConfig, NetworkConfig, Actions
from src.env.core import AltruismEnv
from src.agents.networks import PolicyNetworkSimple, get_action_deterministic
from src.utils.checkpoint import load_params


# Color scheme
COLORS = {
    'background': '#1a1a2e',
    'grid': '#16213e',
    'resource': '#4ecca3',
    'agent_healthy': '#00ff88',
    'agent_mid': '#ffff00',
    'agent_low': '#ff4444',
    'share_action': '#00bfff',
    'sacrifice_action': '#ff69b4',
}

# Cluster colors
CLUSTER_COLORS = ['#ff6b6b', '#4ecdc4', '#45b7d1', '#96ceb4', '#ffeaa7', '#a29bfe']


def get_agent_color(health: float, max_health: float = 10.0) -> str:
    """Get agent color based on health."""
    ratio = health / max_health
    if ratio > 0.6:
        return COLORS['agent_healthy']
    elif ratio > 0.3:
        return COLORS['agent_mid']
    else:
        return COLORS['agent_low']


def get_cluster_id(agent_idx: int, genetic_tags: np.ndarray, n_clusters: int = 2) -> int:
    """Get cluster based on genetic tags."""
    if genetic_tags.shape[1] > 0:
        # Use sign of first tag dimension for simple clustering
        return int(genetic_tags[agent_idx, 0] > 0)
    return agent_idx % n_clusters


def render_frame(
    state,
    config: Config,
    step_num: int,
    episode_return: float,
    actions: np.ndarray = None,
    figsize: tuple = (14, 10),
) -> np.ndarray:
    """Render a single frame."""
    fig, axes = plt.subplots(1, 2, figsize=figsize,
                             gridspec_kw={'width_ratios': [2, 1]})
    fig.patch.set_facecolor(COLORS['background'])

    ax_main = axes[0]
    ax_info = axes[1]

    H, W = config.env.grid_size, config.env.grid_size
    n_agents = config.env.n_agents

    # === Main Grid View ===
    ax_main.set_facecolor(COLORS['grid'])

    # Draw resources
    resources = np.array(state.grid[:, :, 1])
    resource_cmap = LinearSegmentedColormap.from_list(
        'resources', [COLORS['grid'], COLORS['resource']]
    )
    ax_main.imshow(resources, cmap=resource_cmap, vmin=0, vmax=1,
                   origin='upper', extent=[0, W, H, 0])

    # Draw grid lines
    for i in range(H + 1):
        ax_main.axhline(y=i, color='#333355', linewidth=0.5, alpha=0.3)
        ax_main.axvline(x=i, color='#333355', linewidth=0.5, alpha=0.3)

    # Draw kin connections
    positions = np.array(state.agent_positions)
    health = np.array(state.agent_health)
    genetic_tags = np.array(state.genetic_tags)
    kin_matrix = np.array(state.kin_matrix)

    for i in range(n_agents):
        if health[i] <= 0:
            continue
        for j in range(i + 1, n_agents):
            if health[j] <= 0:
                continue
            if kin_matrix[i, j] > 0.7:
                alpha = (kin_matrix[i, j] - 0.5) * 2
                ax_main.plot(
                    [positions[i, 1] + 0.5, positions[j, 1] + 0.5],
                    [positions[i, 0] + 0.5, positions[j, 0] + 0.5],
                    color='#ff6b6b', alpha=alpha * 0.4, linewidth=1.5,
                    linestyle='--', zorder=1
                )

    # Draw agents
    for i in range(n_agents):
        if health[i] <= 0:
            continue

        r, c = positions[i]
        x, y = c + 0.5, r + 0.5

        agent_color = get_agent_color(health[i], config.env.initial_health)
        cluster_id = get_cluster_id(i, genetic_tags, config.kin.n_clusters)
        cluster_color = CLUSTER_COLORS[cluster_id % len(CLUSTER_COLORS)]

        # Outer ring (cluster)
        circle_outer = Circle((x, y), 0.4, facecolor='none',
                              edgecolor=cluster_color, linewidth=3, zorder=10)
        ax_main.add_patch(circle_outer)

        # Inner circle (health)
        circle_inner = Circle((x, y), 0.3, facecolor=agent_color,
                              edgecolor='white', linewidth=1, zorder=11)
        ax_main.add_patch(circle_inner)

        # Agent ID
        ax_main.text(x, y, str(i), ha='center', va='center',
                    fontsize=8, fontweight='bold', color='black', zorder=12)

        # Action indicator
        if actions is not None:
            action = actions[i]
            if action == Actions.SHARE:
                ax_main.scatter(x, y - 0.5, marker='v', s=80,
                              color=COLORS['share_action'], zorder=15)
            elif action == Actions.SACRIFICE:
                ax_main.scatter(x, y - 0.5, marker='*', s=120,
                              color=COLORS['sacrifice_action'], zorder=15)

    ax_main.set_xlim(0, W)
    ax_main.set_ylim(H, 0)
    ax_main.set_aspect('equal')
    ax_main.set_title(f'Step {step_num} | Return: {episode_return:.1f}',
                     color='white', fontsize=14, fontweight='bold')
    ax_main.tick_params(colors='white', labelsize=8)

    # === Info Panel ===
    ax_info.set_facecolor(COLORS['background'])
    ax_info.axis('off')

    alive_agents = np.sum(health > 0)
    total_shares = int(state.total_shares)
    total_sacrifices = int(state.total_sacrifices)

    alive_health = health[health > 0]
    mean_health = np.mean(alive_health) if len(alive_health) > 0 else 0
    min_health = np.min(alive_health) if len(alive_health) > 0 else 0
    max_health = np.max(health)

    info_text = f"""
Agents Alive: {alive_agents}/{n_agents}

Total Shares: {total_shares}
Total Sacrifices: {total_sacrifices}

Kin Mode: {config.kin.mode}
Kin Coef: {config.kin.kin_reward_coef}

Health Stats:
  Mean: {mean_health:.1f}
  Min: {min_health:.1f}
  Max: {max_health:.1f}
    """

    ax_info.text(0.1, 0.95, info_text, transform=ax_info.transAxes,
                fontsize=11, color='white', verticalalignment='top',
                fontfamily='monospace')

    # Legend
    legend_y = 0.35
    ax_info.text(0.1, legend_y, 'Actions:', color='white', fontsize=10,
                transform=ax_info.transAxes, fontweight='bold')
    ax_info.scatter(0.15, legend_y - 0.05, marker='v', s=80,
                   color=COLORS['share_action'], transform=ax_info.transAxes)
    ax_info.text(0.22, legend_y - 0.05, 'Share', color='white', fontsize=9,
                transform=ax_info.transAxes, va='center')
    ax_info.scatter(0.15, legend_y - 0.10, marker='*', s=100,
                   color=COLORS['sacrifice_action'], transform=ax_info.transAxes)
    ax_info.text(0.22, legend_y - 0.10, 'Sacrifice', color='white', fontsize=9,
                transform=ax_info.transAxes, va='center')

    # Health legend
    ax_info.text(0.1, 0.15, 'Health:', color='white', fontsize=10,
                transform=ax_info.transAxes, fontweight='bold')
    health_items = [('High', COLORS['agent_healthy']),
                   ('Mid', COLORS['agent_mid']),
                   ('Low', COLORS['agent_low'])]
    for i, (label, color) in enumerate(health_items):
        ax_info.add_patch(Circle((0.15 + i * 0.22, 0.10), 0.025,
                                 facecolor=color, transform=ax_info.transAxes))
        ax_info.text(0.19 + i * 0.22, 0.10, label, color='white', fontsize=8,
                    transform=ax_info.transAxes, va='center')

    plt.tight_layout()

    # Convert to image
    fig.canvas.draw()
    image = np.array(fig.canvas.buffer_rgba())[:, :, :3]  # RGBA -> RGB

    plt.close(fig)
    return image


def generate_video(
    checkpoint_dir: str,
    output_path: str,
    config: Config = None,
    n_episodes: int = 1,
    max_steps: int = None,
    fps: int = 15,
    seed: int = 42,
    skip_frames: int = 1,
):
    """Generate video from trained checkpoint."""
    print(f"Loading checkpoint from {checkpoint_dir}...")

    # Load parameters
    params = load_params(checkpoint_dir)

    # Use default config if not provided
    if config is None:
        config = Config()

    if max_steps is not None:
        config = replace(config, env=replace(config.env, max_steps=max_steps))

    print(f"Config: {config.env.n_agents} agents, {config.env.grid_size}x{config.env.grid_size} grid")
    print(f"Kin mode: {config.kin.mode}, coef: {config.kin.kin_reward_coef}")
    print(f"Max steps: {config.env.max_steps}, skip_frames: {skip_frames}")

    # Create environment and network
    env = AltruismEnv(config)
    network = PolicyNetworkSimple(
        n_actions=config.network.n_actions,
        hidden_dim=config.network.hidden_dim,
    )

    # Collect frames
    frames = []
    key = jax.random.PRNGKey(seed)

    for ep in range(n_episodes):
        print(f"\nEpisode {ep + 1}/{n_episodes}")

        key, reset_key = jax.random.split(key)
        state = env.reset(reset_key)

        episode_return = 0.0
        step_num = 0

        while not state.done:
            # Get observations and actions
            obs = env.get_obs(state)
            actions = jax.vmap(
                lambda o: get_action_deterministic(params, network, o)
            )(obs)

            # Render frame (with skipping for long episodes)
            if step_num % skip_frames == 0:
                frame = render_frame(
                    state, config, step_num, episode_return,
                    actions=np.array(actions)
                )
                frames.append(frame)

            # Step environment
            key, step_key = jax.random.split(key)
            step_output = env.step(state, actions, step_key)
            state = step_output.state
            episode_return += float(step_output.rewards.sum())
            step_num += 1

            if step_num % 500 == 0:
                alive = int((state.agent_health > 0).sum())
                print(f"  Step {step_num}, Return: {episode_return:.1f}, Alive: {alive}")

        # Final frame
        frame = render_frame(state, config, step_num, episode_return)
        frames.append(frame)

        print(f"Episode finished: {step_num} steps, return={episode_return:.1f}")
        print(f"  Total shares: {int(state.total_shares)}")
        print(f"  Total sacrifices: {int(state.total_sacrifices)}")

    # Save video
    print(f"\nSaving video to {output_path}...")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    iio.imwrite(str(output_path), frames, fps=fps, codec='libx264')

    duration = len(frames) / fps
    print(f"Video saved! {len(frames)} frames at {fps} FPS = {duration:.1f}s")

    return frames


def main():
    parser = argparse.ArgumentParser(description="Generate visualization video")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to checkpoint directory")
    parser.add_argument("--output", type=str, default="videos/episode.mp4",
                        help="Output video path")
    parser.add_argument("--episodes", type=int, default=1,
                        help="Number of episodes to record")
    parser.add_argument("--max_steps", type=int, default=None,
                        help="Override max steps per episode")
    parser.add_argument("--fps", type=int, default=15,
                        help="Video frame rate")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--skip", type=int, default=1,
                        help="Render every N-th frame (for long episodes)")
    parser.add_argument("--kin_mode", type=str, default="tags",
                        help="Kin mode: none/tags/groups")
    parser.add_argument("--kin_coef", type=float, default=0.5,
                        help="Kin coefficient")
    args = parser.parse_args()

    # Create config with frozen dataclasses
    config = Config()
    config = replace(config, kin=replace(config.kin,
                                          mode=args.kin_mode,
                                          kin_reward_coef=args.kin_coef))

    generate_video(
        checkpoint_dir=args.checkpoint,
        output_path=args.output,
        config=config,
        n_episodes=args.episodes,
        max_steps=args.max_steps,
        fps=args.fps,
        seed=args.seed,
        skip_frames=args.skip,
    )


if __name__ == "__main__":
    main()
