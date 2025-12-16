"""Genetic tags and kin selection mechanics."""

import jax
import jax.numpy as jnp
from src.config import KinConfig


def init_genetic_tags(key: jax.Array, n_agents: int, config: KinConfig) -> jnp.ndarray:
    """Initialize genetic tags for agents.

    Args:
        key: JAX random key
        n_agents: Number of agents
        config: Kin configuration

    Returns:
        tags: (n_agents, tag_dim) array of genetic tags
    """
    if config.mode == "none":
        return jnp.zeros((n_agents, config.tag_dim))

    elif config.mode == "groups":
        # Hard assignment: one-hot encoding of group membership
        group_ids = jnp.arange(n_agents) // (n_agents // config.n_groups)
        return jax.nn.one_hot(group_ids, config.n_groups)

    elif config.mode == "tags":
        return _init_tags_by_strategy(key, n_agents, config)

    else:
        raise ValueError(f"Unknown kin mode: {config.mode}")


def _init_tags_by_strategy(
    key: jax.Array, n_agents: int, config: KinConfig
) -> jnp.ndarray:
    """Initialize tags based on strategy."""

    if config.tag_init == "random":
        # Random tags - all agents roughly equally similar
        return jax.random.normal(key, (n_agents, config.tag_dim))

    elif config.tag_init == "clusters":
        # K clusters with low within-cluster variance
        key1, key2 = jax.random.split(key)

        # Create cluster centers
        cluster_centers = jax.random.normal(key1, (config.n_clusters, config.tag_dim))

        # Assign agents to clusters (round-robin)
        cluster_ids = jnp.arange(n_agents) % config.n_clusters

        # Add noise within clusters
        noise = jax.random.normal(key2, (n_agents, config.tag_dim)) * config.within_cluster_std

        return cluster_centers[cluster_ids] + noise

    elif config.tag_init == "families":
        # Hierarchical: 2 families, each with sub-clusters
        # Family members are more similar than non-family
        key1, key2, key3 = jax.random.split(key, 3)

        n_families = config.n_clusters
        agents_per_family = n_agents // n_families

        # Family-level features (first half of tag_dim)
        family_dim = config.tag_dim // 2
        family_centers = jax.random.normal(key1, (n_families, family_dim)) * 2.0

        # Individual features (second half)
        individual_dim = config.tag_dim - family_dim
        individual_features = jax.random.normal(key2, (n_agents, individual_dim))

        # Assign families
        family_ids = jnp.arange(n_agents) // agents_per_family
        family_features = family_centers[family_ids]

        # Add within-family noise
        family_noise = jax.random.normal(key3, (n_agents, family_dim)) * config.within_cluster_std
        family_features = family_features + family_noise

        # Concatenate family and individual features
        return jnp.concatenate([family_features, individual_features], axis=-1)

    else:
        raise ValueError(f"Unknown tag_init: {config.tag_init}")


def compute_kin_matrix(tags: jnp.ndarray) -> jnp.ndarray:
    """Compute pairwise kin coefficients from genetic tags.

    Uses cosine similarity scaled to [0, 1].

    Args:
        tags: (n_agents, tag_dim) genetic tags

    Returns:
        kin_matrix: (n_agents, n_agents) pairwise kin coefficients in [0, 1]
    """
    # Normalize tags
    norms = jnp.linalg.norm(tags, axis=-1, keepdims=True)
    tags_normalized = tags / (norms + 1e-8)

    # Cosine similarity: (N, N)
    similarity = tags_normalized @ tags_normalized.T

    # Scale from [-1, 1] to [0, 1]
    kin_matrix = (similarity + 1.0) / 2.0

    return kin_matrix


def get_kin_to_nearest(
    agent_idx: int,
    agent_positions: jnp.ndarray,
    kin_matrix: jnp.ndarray,
) -> tuple[int, float]:
    """Get the nearest agent and kin coefficient to them.

    Args:
        agent_idx: Index of the acting agent
        agent_positions: (n_agents, 2) positions
        kin_matrix: (n_agents, n_agents) kin coefficients

    Returns:
        nearest_idx: Index of nearest agent
        kin_coef: Kin coefficient to nearest agent
    """
    n_agents = agent_positions.shape[0]

    # Compute distances
    pos = agent_positions[agent_idx]
    diffs = agent_positions - pos
    distances = jnp.linalg.norm(diffs, axis=-1)

    # Mask self (set to inf)
    distances = distances.at[agent_idx].set(jnp.inf)

    # Find nearest
    nearest_idx = jnp.argmin(distances)
    kin_coef = kin_matrix[agent_idx, nearest_idx]

    return nearest_idx, kin_coef


def compute_help_matrix(
    actions: jnp.ndarray,
    agent_positions: jnp.ndarray,
    share_action: int = 6,
    sacrifice_action: int = 7,
) -> jnp.ndarray:
    """Compute who helped whom in this step.

    Args:
        actions: (n_agents,) actions taken
        agent_positions: (n_agents, 2) positions
        share_action: Action ID for SHARE
        sacrifice_action: Action ID for SACRIFICE

    Returns:
        help_matrix: (n_agents, n_agents) where [i,j] = 1 if i helped j
    """
    n_agents = actions.shape[0]

    # Compute pairwise distances
    diffs = agent_positions[:, None, :] - agent_positions[None, :, :]  # (N, N, 2)
    distances = jnp.linalg.norm(diffs, axis=-1)  # (N, N)

    # Mask self
    distances = distances.at[jnp.arange(n_agents), jnp.arange(n_agents)].set(jnp.inf)

    # Find nearest neighbor for each agent
    nearest_idx = jnp.argmin(distances, axis=1)  # (N,)

    # Check which agents are helping
    is_helping = (actions == share_action) | (actions == sacrifice_action)

    # Create help matrix
    help_matrix = jnp.zeros((n_agents, n_agents))

    # Use advanced indexing to set help[i, nearest[i]] = is_helping[i]
    help_matrix = help_matrix.at[jnp.arange(n_agents), nearest_idx].set(
        is_helping.astype(jnp.float32)
    )

    return help_matrix
