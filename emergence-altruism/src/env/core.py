"""Core environment implementation - pure JAX functions.

REDESIGNED for proper kin selection study:
- Agents can CHOOSE who to help via targeted actions (SHARE_0..3, SACRIFICE_0..3)
- Clear observations of nearby agents with their kin coefficients
- Hamilton's rule (r×B > C) properly implemented
- HP recovery from resources
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from flax import struct

from src.config import (
    Config, Actions, ObsChannels, NearbyAgentFeatures,
    EnvConfig, KinConfig, MAX_NEARBY_AGENTS
)
from src.env.kin import init_genetic_tags, compute_kin_matrix


@struct.dataclass
class EnvState:
    """Environment state - all arrays, no Python objects."""

    # Grid state
    grid: jnp.ndarray  # (H, W, 2) - terrain, resources

    # Agent state
    agent_positions: jnp.ndarray  # (N_AGENTS, 2) - row, col positions
    agent_health: jnp.ndarray  # (N_AGENTS,)
    agent_resources: jnp.ndarray  # (N_AGENTS,)

    # Kin selection
    genetic_tags: jnp.ndarray  # (N_AGENTS, TAG_DIM)
    kin_matrix: jnp.ndarray  # (N_AGENTS, N_AGENTS)

    # Episode tracking
    step_count: jnp.ndarray  # scalar
    done: jnp.ndarray  # scalar bool

    # Metrics - track ACTUAL successful help
    total_shares: jnp.ndarray  # scalar - count of successful shares
    total_sacrifices: jnp.ndarray  # scalar - count of successful sacrifices
    total_kin_help: jnp.ndarray  # scalar - sum of (kin_coef * help_amount)
    total_nonkin_help: jnp.ndarray  # scalar - help to non-kin (kin < 0.5)


class StepOutput(NamedTuple):
    """Output of environment step."""
    state: EnvState
    obs: jnp.ndarray  # (N_AGENTS, obs_flat_dim)
    rewards: jnp.ndarray  # (N_AGENTS,)
    dones: jnp.ndarray  # (N_AGENTS,)
    info: dict


def reset(
    key: jax.Array,
    env_config: EnvConfig,
    kin_config: KinConfig,
) -> EnvState:
    """Reset environment to initial state."""
    key, grid_key, pos_key, tag_key = jax.random.split(key, 4)

    H, W = env_config.grid_size, env_config.grid_size
    n_agents = env_config.n_agents

    # Initialize grid
    # Channel 0: terrain (0 = empty, 1 = obstacle)
    # Channel 1: resources (0-1 amount)
    terrain = jnp.zeros((H, W))
    resources = jax.random.uniform(grid_key, (H, W)) * 0.5
    grid = jnp.stack([terrain, resources], axis=-1)

    # Initialize agent positions (random, non-overlapping)
    all_positions = jnp.stack(
        jnp.meshgrid(jnp.arange(H), jnp.arange(W), indexing='ij'),
        axis=-1
    ).reshape(-1, 2)

    # Sample without replacement
    indices = jax.random.permutation(pos_key, H * W)[:n_agents]
    agent_positions = all_positions[indices]

    # Initialize agent stats
    agent_health = jnp.full((n_agents,), env_config.initial_health)
    agent_resources = jnp.full((n_agents,), env_config.initial_resources)

    # Initialize genetic tags
    genetic_tags = init_genetic_tags(tag_key, n_agents, kin_config)
    kin_matrix = compute_kin_matrix(genetic_tags)

    return EnvState(
        grid=grid,
        agent_positions=agent_positions,
        agent_health=agent_health,
        agent_resources=agent_resources,
        genetic_tags=genetic_tags,
        kin_matrix=kin_matrix,
        step_count=jnp.array(0),
        done=jnp.array(False),
        total_shares=jnp.array(0.0),
        total_sacrifices=jnp.array(0.0),
        total_kin_help=jnp.array(0.0),
        total_nonkin_help=jnp.array(0.0),
    )


def _compute_nearby_agents(
    positions: jnp.ndarray,
    health: jnp.ndarray,
    kin_matrix: jnp.ndarray,
    max_health: float,
    grid_size: int,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Compute nearby agent slots for each agent.

    Returns:
        nearby_info: (N_AGENTS, MAX_NEARBY_AGENTS, N_FEATURES) - info about nearby agents
        nearby_indices: (N_AGENTS, MAX_NEARBY_AGENTS) - actual agent indices for targeting
    """
    n_agents = positions.shape[0]

    # Compute all pairwise distances
    diffs = positions[:, None, :] - positions[None, :, :]  # (N, N, 2)
    distances = jnp.linalg.norm(diffs.astype(jnp.float32), axis=-1)  # (N, N)

    # Mask self with large distance
    distances = distances.at[jnp.arange(n_agents), jnp.arange(n_agents)].set(jnp.inf)

    # For each agent, find MAX_NEARBY_AGENTS nearest agents
    # Sort by distance and take top k
    sorted_indices = jnp.argsort(distances, axis=1)  # (N, N)
    nearby_indices = sorted_indices[:, :MAX_NEARBY_AGENTS]  # (N, MAX_NEARBY)

    def get_nearby_features(agent_idx):
        """Get features for nearby agents of one agent."""
        my_pos = positions[agent_idx]
        my_nearby = nearby_indices[agent_idx]  # (MAX_NEARBY,)

        def get_one_nearby(slot_idx):
            other_idx = my_nearby[slot_idx]
            other_pos = positions[other_idx]
            other_health = health[other_idx]
            other_kin = kin_matrix[agent_idx, other_idx]

            # Relative position (normalized)
            dx = (other_pos[0] - my_pos[0]) / grid_size
            dy = (other_pos[1] - my_pos[1]) / grid_size

            # Check if this slot is valid (distance < inf means agent exists)
            dist = distances[agent_idx, other_idx]
            present = (dist < jnp.inf).astype(jnp.float32)

            # Also check if the other agent is alive
            present = present * (other_health > 0).astype(jnp.float32)

            return jnp.array([
                dx,
                dy,
                other_health / max_health,
                other_kin,
                present,
            ])

        features = jax.vmap(get_one_nearby)(jnp.arange(MAX_NEARBY_AGENTS))
        return features  # (MAX_NEARBY, N_FEATURES)

    nearby_info = jax.vmap(get_nearby_features)(jnp.arange(n_agents))

    return nearby_info, nearby_indices


def step(
    state: EnvState,
    actions: jnp.ndarray,
    key: jax.Array,
    env_config: EnvConfig,
    kin_config: KinConfig,
) -> StepOutput:
    """Execute one environment step."""
    n_agents = env_config.n_agents
    H, W = env_config.grid_size, env_config.grid_size

    key, resource_key = jax.random.split(key)

    # Store previous state for reward calculation
    prev_health = state.agent_health
    prev_resources = state.agent_resources

    # Compute nearby agents BEFORE processing actions (for targeting)
    _, nearby_indices = _compute_nearby_agents(
        state.agent_positions, state.agent_health, state.kin_matrix,
        env_config.initial_health, env_config.grid_size
    )

    # === Process Movement Actions ===
    new_positions = _process_movement(
        state.agent_positions, actions, H, W
    )

    # === Process Harvest Actions ===
    new_agent_resources, new_grid = _process_harvest(
        state.grid, new_positions, actions, state.agent_resources, env_config
    )

    # === HP Recovery from Resources ===
    new_health, new_agent_resources = _process_healing(
        state.agent_health, new_agent_resources, env_config
    )

    # === Process Targeted Share Actions ===
    new_agent_resources, share_amounts, share_targets = _process_targeted_share(
        actions, new_agent_resources, nearby_indices, state.agent_health, env_config
    )

    # === Process Targeted Sacrifice Actions ===
    new_health, sacrifice_amounts, sacrifice_targets = _process_targeted_sacrifice(
        actions, new_health, nearby_indices, env_config
    )

    # === Health Decay ===
    new_health = new_health - env_config.health_decay_rate
    new_health = jnp.maximum(new_health, 0.0)

    # === Resource Regrowth ===
    new_grid = _regrow_resources(new_grid, resource_key, env_config)

    # === Compute Rewards (Hamilton's Rule) ===
    rewards = _compute_rewards_hamilton(
        prev_health=prev_health,
        new_health=new_health,
        prev_resources=prev_resources,
        new_resources=new_agent_resources,
        share_amounts=share_amounts,
        share_targets=share_targets,
        sacrifice_amounts=sacrifice_amounts,
        sacrifice_targets=sacrifice_targets,
        kin_matrix=state.kin_matrix,
        env_config=env_config,
        kin_config=kin_config,
    )

    # === Update Metrics (actual successful help) ===
    # Count successful shares and sacrifices
    n_shares = jnp.sum(share_amounts > 0)
    n_sacrifices = jnp.sum(sacrifice_amounts > 0)

    # Calculate kin-weighted help
    def calc_kin_help(helper_idx):
        share_target = share_targets[helper_idx]
        sacrifice_target = sacrifice_targets[helper_idx]

        share_kin = state.kin_matrix[helper_idx, share_target] * share_amounts[helper_idx]
        sacrifice_kin = state.kin_matrix[helper_idx, sacrifice_target] * sacrifice_amounts[helper_idx]

        return share_kin + sacrifice_kin

    kin_help_per_agent = jax.vmap(calc_kin_help)(jnp.arange(n_agents))
    total_help = share_amounts + sacrifice_amounts

    # Kin help: where kin >= 0.5
    # Non-kin help: where kin < 0.5
    kin_help = jnp.sum(jnp.where(kin_help_per_agent >= 0.5 * total_help, total_help, 0.0))
    nonkin_help = jnp.sum(total_help) - kin_help

    # === Check Done ===
    step_count = state.step_count + 1
    all_dead = jnp.all(new_health <= 0)
    time_limit = step_count >= env_config.max_steps
    done = all_dead | time_limit

    # Agent-level dones
    agent_dones = new_health <= 0

    # === Create New State ===
    new_state = state.replace(
        grid=new_grid,
        agent_positions=new_positions,
        agent_health=new_health,
        agent_resources=new_agent_resources,
        step_count=step_count,
        done=done,
        total_shares=state.total_shares + n_shares,
        total_sacrifices=state.total_sacrifices + n_sacrifices,
        total_kin_help=state.total_kin_help + kin_help,
        total_nonkin_help=state.total_nonkin_help + nonkin_help,
    )

    # === Get Observations ===
    obs = get_obs(new_state, env_config)

    # === Info ===
    info = {
        "shares_this_step": n_shares,
        "sacrifices_this_step": n_sacrifices,
        "kin_help_this_step": kin_help,
        "alive_agents": jnp.sum(new_health > 0),
    }

    return StepOutput(new_state, obs, rewards, agent_dones, info)


def _process_movement(
    positions: jnp.ndarray,
    actions: jnp.ndarray,
    H: int,
    W: int,
) -> jnp.ndarray:
    """Process movement actions."""
    directions = jnp.array([
        [-1, 0],  # UP
        [1, 0],   # DOWN
        [0, -1],  # LEFT
        [0, 1],   # RIGHT
    ])

    is_moving = (actions >= Actions.MOVE_UP) & (actions <= Actions.MOVE_RIGHT)
    move_action_idx = actions - Actions.MOVE_UP
    move_action_idx = jnp.clip(move_action_idx, 0, 3)

    deltas = directions[move_action_idx]
    deltas = deltas * is_moving[:, None]

    new_positions = positions + deltas
    new_positions = jnp.clip(new_positions, 0, jnp.array([H - 1, W - 1]))

    return new_positions.astype(jnp.int32)


def _process_harvest(
    grid: jnp.ndarray,
    positions: jnp.ndarray,
    actions: jnp.ndarray,
    agent_resources: jnp.ndarray,
    config: EnvConfig,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Process harvest actions."""
    is_harvesting = actions == Actions.HARVEST

    rows, cols = positions[:, 0], positions[:, 1]
    resource_at_pos = grid[rows, cols, 1]

    harvest_amount = jnp.minimum(resource_at_pos, config.harvest_amount)
    harvest_amount = harvest_amount * is_harvesting

    new_resources = agent_resources + harvest_amount

    new_grid = grid.at[rows, cols, 1].add(-harvest_amount)
    new_grid = jnp.maximum(new_grid, 0.0)

    return new_resources, new_grid


def _process_healing(
    health: jnp.ndarray,
    resources: jnp.ndarray,
    config: EnvConfig,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Auto-heal agents when health is low and they have resources."""
    needs_healing = health < config.auto_heal_threshold
    has_resources = resources >= (1.0 / config.resource_to_hp_rate)

    # Convert resources to HP
    can_heal = needs_healing & has_resources
    hp_to_gain = jnp.minimum(
        config.auto_heal_threshold - health,  # How much HP needed
        resources * config.resource_to_hp_rate  # How much HP available from resources
    )
    hp_to_gain = hp_to_gain * can_heal

    resources_spent = hp_to_gain / config.resource_to_hp_rate

    new_health = health + hp_to_gain
    new_resources = resources - resources_spent

    return new_health, new_resources


def _process_targeted_share(
    actions: jnp.ndarray,
    agent_resources: jnp.ndarray,
    nearby_indices: jnp.ndarray,
    agent_health: jnp.ndarray,
    config: EnvConfig,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Process targeted share actions (SHARE_0..3).

    Returns:
        new_resources: Updated resource amounts
        share_amounts: (N_AGENTS,) actual amount each agent shared
        share_targets: (N_AGENTS,) target agent index for each agent
    """
    n_agents = actions.shape[0]

    # Determine which slot each agent is targeting
    is_sharing = (actions >= Actions.SHARE_0) & (actions <= Actions.SHARE_3)
    target_slot = jnp.clip(actions - Actions.SHARE_0, 0, MAX_NEARBY_AGENTS - 1)

    # Get target agent index from nearby_indices
    target_indices = nearby_indices[jnp.arange(n_agents), target_slot]

    # Check if target is valid (alive)
    target_alive = agent_health[target_indices] > 0

    # Calculate share amount
    share_amount = jnp.minimum(agent_resources, config.share_amount)
    share_amount = share_amount * is_sharing * target_alive

    # Update resources
    new_resources = agent_resources - share_amount

    # Add to targets
    received = jnp.zeros(n_agents)
    received = received.at[target_indices].add(share_amount)
    new_resources = new_resources + received

    return new_resources, share_amount, target_indices


def _process_targeted_sacrifice(
    actions: jnp.ndarray,
    agent_health: jnp.ndarray,
    nearby_indices: jnp.ndarray,
    config: EnvConfig,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Process targeted sacrifice actions (SACRIFICE_0..3).

    Returns:
        new_health: Updated health amounts
        sacrifice_amounts: (N_AGENTS,) HP benefit given by each agent
        sacrifice_targets: (N_AGENTS,) target agent index for each agent
    """
    n_agents = actions.shape[0]

    # Determine which slot each agent is targeting
    is_sacrificing = (actions >= Actions.SACRIFICE_0) & (actions <= Actions.SACRIFICE_3)
    target_slot = jnp.clip(actions - Actions.SACRIFICE_0, 0, MAX_NEARBY_AGENTS - 1)

    # Get target agent index
    target_indices = nearby_indices[jnp.arange(n_agents), target_slot]

    # Check if target is valid (alive) and self has enough HP
    target_alive = agent_health[target_indices] > 0
    can_sacrifice = agent_health >= config.sacrifice_hp_cost

    # Calculate sacrifice
    do_sacrifice = is_sacrificing * target_alive * can_sacrifice
    hp_cost = config.sacrifice_hp_cost * do_sacrifice
    hp_benefit = config.sacrifice_hp_benefit * do_sacrifice

    # Update health
    new_health = agent_health - hp_cost

    # Add benefit to targets
    received = jnp.zeros(n_agents)
    received = received.at[target_indices].add(hp_benefit)
    new_health = new_health + received

    # Cap health at initial
    new_health = jnp.minimum(new_health, config.initial_health)

    return new_health, hp_benefit, target_indices


def _regrow_resources(
    grid: jnp.ndarray,
    key: jax.Array,
    config: EnvConfig,
) -> jnp.ndarray:
    """Regrow resources on grid."""
    H, W = grid.shape[:2]

    regrow_mask = jax.random.uniform(key, (H, W)) < config.resource_respawn_rate
    regrow_amount = regrow_mask.astype(jnp.float32) * 0.1

    new_resources = grid[:, :, 1] + regrow_amount
    new_resources = jnp.clip(new_resources, 0.0, 1.0)

    return grid.at[:, :, 1].set(new_resources)


def _compute_rewards_hamilton(
    prev_health: jnp.ndarray,
    new_health: jnp.ndarray,
    prev_resources: jnp.ndarray,
    new_resources: jnp.ndarray,
    share_amounts: jnp.ndarray,
    share_targets: jnp.ndarray,
    sacrifice_amounts: jnp.ndarray,
    sacrifice_targets: jnp.ndarray,
    kin_matrix: jnp.ndarray,
    env_config: EnvConfig,
    kin_config: KinConfig,
) -> jnp.ndarray:
    """Compute rewards following Hamilton's rule: r × B > C.

    For each help action:
    - Cost C to helper (lost HP or resources)
    - Benefit B to recipient
    - Helper gets reward: r × B where r = kin coefficient

    This means helping high-kin relatives is more rewarding!
    """
    n_agents = prev_health.shape[0]

    # === Base survival reward ===
    alive = (new_health > 0).astype(jnp.float32)
    survival_reward = 0.1 * alive

    # === Resource reward (for harvesting) ===
    resource_gain = jnp.maximum(new_resources - prev_resources, 0.0)
    resource_reward = resource_gain * 0.2

    # === Direct health change reward ===
    # This captures both: getting helped (positive) and decay (negative)
    health_change = new_health - prev_health
    # But exclude the cost of sacrifice (we handle that separately in Hamilton)
    health_reward = health_change * 0.1

    # === Hamilton's Rule Reward for Altruism ===
    # Helper gets r × B for each help action

    def calc_hamilton_reward(agent_idx):
        # Share reward: r × share_amount (benefit to recipient)
        share_target = share_targets[agent_idx]
        share_r = kin_matrix[agent_idx, share_target]
        share_benefit = share_amounts[agent_idx]  # Resources transferred
        share_hamilton = share_r * share_benefit

        # Sacrifice reward: r × sacrifice_benefit
        sacrifice_target = sacrifice_targets[agent_idx]
        sacrifice_r = kin_matrix[agent_idx, sacrifice_target]
        sacrifice_benefit = sacrifice_amounts[agent_idx]  # HP given
        sacrifice_hamilton = sacrifice_r * sacrifice_benefit

        return share_hamilton + sacrifice_hamilton

    hamilton_rewards = jax.vmap(calc_hamilton_reward)(jnp.arange(n_agents))

    # Scale by kin_reward_coef
    hamilton_rewards = hamilton_rewards * kin_config.kin_reward_coef

    # === Total reward ===
    reward = survival_reward + resource_reward + health_reward + hamilton_rewards

    return reward


def get_obs(state: EnvState, config: EnvConfig) -> jnp.ndarray:
    """Get observations for all agents.

    Observation structure:
    1. Grid view (egocentric): terrain, resources, agents
    2. Nearby agents info: for each of 4 slots, [dx, dy, health, kin_coef, present]
    3. Self features: [health, resources]
    """
    n_agents = config.n_agents
    view_size = config.view_size
    half_view = view_size // 2
    H, W = config.grid_size, config.grid_size

    # Compute nearby agents info
    nearby_info, _ = _compute_nearby_agents(
        state.agent_positions, state.agent_health, state.kin_matrix,
        config.initial_health, config.grid_size
    )

    # Build agent map
    agent_map = jnp.zeros((H, W))
    rows, cols = state.agent_positions[:, 0], state.agent_positions[:, 1]
    agent_map = agent_map.at[rows, cols].set(1.0)

    def get_single_obs(agent_idx):
        pos = state.agent_positions[agent_idx]

        # Pad grid for boundary handling
        padded_terrain = jnp.pad(state.grid[:, :, 0], half_view, mode='constant', constant_values=1.0)
        padded_resources = jnp.pad(state.grid[:, :, 1], half_view, mode='constant', constant_values=0.0)
        padded_agents = jnp.pad(agent_map, half_view, mode='constant', constant_values=0.0)

        # Extract view centered on agent
        r, c = pos[0] + half_view, pos[1] + half_view

        terrain_view = jax.lax.dynamic_slice(
            padded_terrain, (r - half_view, c - half_view), (view_size, view_size)
        )
        resource_view = jax.lax.dynamic_slice(
            padded_resources, (r - half_view, c - half_view), (view_size, view_size)
        )
        agent_view = jax.lax.dynamic_slice(
            padded_agents, (r - half_view, c - half_view), (view_size, view_size)
        )

        # Stack channels
        grid_view = jnp.stack([terrain_view, resource_view, agent_view], axis=-1)

        # Self features
        self_features = jnp.array([
            state.agent_health[agent_idx] / config.initial_health,
            state.agent_resources[agent_idx] / 10.0,
        ])

        # Nearby agents features (already computed)
        nearby_features = nearby_info[agent_idx].flatten()  # (MAX_NEARBY * N_FEATURES,)

        # Flatten and concatenate
        obs_flat = jnp.concatenate([
            grid_view.flatten(),
            nearby_features,
            self_features,
        ])

        return obs_flat

    obs = jax.vmap(get_single_obs)(jnp.arange(n_agents))

    return obs


def get_obs_shape(config: EnvConfig, kin_config: KinConfig) -> int:
    """Calculate observation dimension."""
    view_size = config.view_size
    n_grid_channels = ObsChannels.N_CHANNELS  # 3: terrain, resources, agents
    nearby_features = MAX_NEARBY_AGENTS * NearbyAgentFeatures.N_FEATURES  # 4 * 5 = 20
    self_features = 2  # health, resources

    return view_size * view_size * n_grid_channels + nearby_features + self_features


class AltruismEnv:
    """Wrapper class for convenient environment usage."""

    def __init__(self, config: Config):
        self.config = config
        self.env_config = config.env
        self.kin_config = config.kin
        self.obs_shape = get_obs_shape(self.env_config, self.kin_config)

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: jax.Array) -> EnvState:
        return reset(key, self.env_config, self.kin_config)

    @partial(jax.jit, static_argnums=(0,))
    def step(self, state: EnvState, actions: jnp.ndarray, key: jax.Array) -> StepOutput:
        return step(state, actions, key, self.env_config, self.kin_config)

    @partial(jax.jit, static_argnums=(0,))
    def get_obs(self, state: EnvState) -> jnp.ndarray:
        return get_obs(state, self.env_config)
