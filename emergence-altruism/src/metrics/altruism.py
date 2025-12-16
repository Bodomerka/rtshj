"""Altruism-specific metrics tracking."""

from typing import NamedTuple

import jax.numpy as jnp
from flax import struct

from src.env.core import EnvState
from src.config import Actions


@struct.dataclass
class AltruismMetrics:
    """Accumulated altruism metrics."""

    # Action counts
    total_actions: jnp.ndarray
    share_count: jnp.ndarray
    sacrifice_count: jnp.ndarray

    # Help tracking
    help_matrix: jnp.ndarray  # (N_AGENTS, N_AGENTS) cumulative help

    # Episode tracking
    n_episodes: jnp.ndarray

    @property
    def altruism_rate(self) -> jnp.ndarray:
        """Fraction of actions that are altruistic."""
        altruistic = self.share_count + self.sacrifice_count
        return altruistic / (self.total_actions + 1e-8)

    @property
    def share_rate(self) -> jnp.ndarray:
        """Fraction of actions that are SHARE."""
        return self.share_count / (self.total_actions + 1e-8)

    @property
    def sacrifice_rate(self) -> jnp.ndarray:
        """Fraction of actions that are SACRIFICE."""
        return self.sacrifice_count / (self.total_actions + 1e-8)

    @property
    def reciprocity(self) -> jnp.ndarray:
        """Correlation between help given and help received.

        High reciprocity suggests tit-for-tat or mutual aid strategies.
        """
        help_given = self.help_matrix.sum(axis=1)
        help_received = self.help_matrix.sum(axis=0)

        # Pearson correlation
        mean_given = help_given.mean()
        mean_received = help_received.mean()

        cov = ((help_given - mean_given) * (help_received - mean_received)).mean()
        std_given = jnp.std(help_given)
        std_received = jnp.std(help_received)

        return cov / (std_given * std_received + 1e-8)


class AltruismAnalysis(NamedTuple):
    """Detailed altruism analysis results."""
    altruism_rate: float
    share_rate: float
    sacrifice_rate: float
    reciprocity: float
    kin_preference: float  # help_kin / help_non_kin ratio
    within_cluster_help: float
    between_cluster_help: float


def compute_altruism_metrics(
    env_state: EnvState,
    actions: jnp.ndarray,
    n_agents: int,
) -> dict:
    """Compute altruism metrics for a single step.

    Args:
        env_state: Current environment state
        actions: (N_AGENTS,) actions taken
        n_agents: Number of agents

    Returns:
        Dictionary of metrics
    """
    share_count = jnp.sum(actions == Actions.SHARE)
    sacrifice_count = jnp.sum(actions == Actions.SACRIFICE)
    total_actions = n_agents

    altruism_rate = (share_count + sacrifice_count) / total_actions

    return {
        "share_count": share_count,
        "sacrifice_count": sacrifice_count,
        "altruism_rate": altruism_rate,
    }


def compute_kin_preference(
    help_matrix: jnp.ndarray,
    kin_matrix: jnp.ndarray,
    threshold: float = 0.5,
) -> float:
    """Compute kin preference ratio.

    Args:
        help_matrix: (N, N) who helped whom
        kin_matrix: (N, N) kinship coefficients
        threshold: Kinship threshold for "kin" vs "non-kin"

    Returns:
        Ratio of help to kin vs help to non-kin (>1 means kin preference)
    """
    n = help_matrix.shape[0]

    # Masks for kin vs non-kin (excluding self)
    is_kin = kin_matrix > threshold
    self_mask = jnp.eye(n, dtype=bool)

    kin_mask = is_kin & ~self_mask
    non_kin_mask = ~is_kin & ~self_mask

    # Total help to each category
    help_to_kin = (help_matrix * kin_mask).sum()
    help_to_non_kin = (help_matrix * non_kin_mask).sum()

    # Number of potential recipients in each category
    n_kin = kin_mask.sum()
    n_non_kin = non_kin_mask.sum()

    # Normalized help rates
    kin_help_rate = help_to_kin / (n_kin + 1e-8)
    non_kin_help_rate = help_to_non_kin / (n_non_kin + 1e-8)

    # Preference ratio
    preference = kin_help_rate / (non_kin_help_rate + 1e-8)

    return float(preference)


def analyze_altruism_patterns(
    env_state: EnvState,
    kin_threshold: float = 0.5,
) -> AltruismAnalysis:
    """Detailed analysis of altruism patterns.

    Args:
        env_state: Environment state with accumulated metrics
        kin_threshold: Threshold for kin classification

    Returns:
        AltruismAnalysis with detailed metrics
    """
    total_steps = float(env_state.step_count)
    n_agents = env_state.agent_health.shape[0]
    total_actions = total_steps * n_agents

    # Basic rates
    altruism_rate = float((env_state.total_shares + env_state.total_sacrifices) / (total_actions + 1e-8))
    share_rate = float(env_state.total_shares / (total_actions + 1e-8))
    sacrifice_rate = float(env_state.total_sacrifices / (total_actions + 1e-8))

    # Reciprocity
    help_matrix = env_state.cumulative_help_matrix
    help_given = help_matrix.sum(axis=1)
    help_received = help_matrix.sum(axis=0)

    if help_given.std() > 0 and help_received.std() > 0:
        reciprocity = float(jnp.corrcoef(help_given, help_received)[0, 1])
    else:
        reciprocity = 0.0

    # Kin preference
    kin_preference = compute_kin_preference(help_matrix, env_state.kin_matrix, kin_threshold)

    # Within vs between cluster help
    is_kin = env_state.kin_matrix > kin_threshold
    self_mask = jnp.eye(n_agents, dtype=bool)

    within_help = float((help_matrix * is_kin * ~self_mask).sum())
    between_help = float((help_matrix * ~is_kin * ~self_mask).sum())

    return AltruismAnalysis(
        altruism_rate=altruism_rate,
        share_rate=share_rate,
        sacrifice_rate=sacrifice_rate,
        reciprocity=reciprocity,
        kin_preference=kin_preference,
        within_cluster_help=within_help,
        between_cluster_help=between_help,
    )
