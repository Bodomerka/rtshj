"""Neural network architectures for policy and value functions.

UPDATED for redesigned observation structure:
- Grid view: (view_size, view_size, 3) - terrain, resources, agents
- Nearby agents: (MAX_NEARBY_AGENTS * 5) - dx, dy, health, kin_coef, present
- Self features: (2,) - health, resources
"""

from typing import Sequence

import jax
import jax.numpy as jnp
from flax import linen as nn

from src.config import NetworkConfig, EnvConfig, KinConfig, ObsChannels, MAX_NEARBY_AGENTS, NearbyAgentFeatures


class CNN(nn.Module):
    """Convolutional feature extractor for grid observations."""

    channels: Sequence[int] = (32, 64)
    kernel_size: int = 3

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """
        Args:
            x: (VIEW_SIZE, VIEW_SIZE, CHANNELS) grid observation

        Returns:
            features: (hidden_dim,) flattened features
        """
        for ch in self.channels:
            x = nn.Conv(ch, (self.kernel_size, self.kernel_size), padding="SAME")(x)
            x = nn.relu(x)

        # Global average pooling
        x = jnp.mean(x, axis=(0, 1))  # (channels[-1],)

        return x


class PolicyNetwork(nn.Module):
    """Actor-Critic network for kin selection study.

    Processes:
    1. Grid view through CNN
    2. Nearby agents info through MLP (crucial for choosing who to help!)
    3. Self features

    Output: action logits (14 actions) and value estimate
    """

    n_actions: int = 14  # 6 base + 4 SHARE + 4 SACRIFICE
    hidden_dim: int = 128
    cnn_channels: Sequence[int] = (32, 64)

    @nn.compact
    def __call__(
        self,
        obs_flat: jnp.ndarray,
        view_size: int = 7,
        n_grid_channels: int = 3,  # terrain, resources, agents
        n_nearby_features: int = MAX_NEARBY_AGENTS * NearbyAgentFeatures.N_FEATURES,  # 4*5=20
        n_self_features: int = 2,  # health, resources
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Forward pass.

        Args:
            obs_flat: Flattened observation: [grid_view, nearby_agents, self_features]
            view_size: Size of egocentric view (7)
            n_grid_channels: Number of grid channels (3)
            n_nearby_features: Features for nearby agents (20)
            n_self_features: Self features (2)

        Returns:
            logits: (n_actions,) action logits
            value: () scalar value estimate
        """
        # Parse observation
        grid_size = view_size * view_size * n_grid_channels
        grid_flat = obs_flat[:grid_size]
        nearby_features = obs_flat[grid_size:grid_size + n_nearby_features]
        self_features = obs_flat[grid_size + n_nearby_features:]

        # Reshape grid observation
        grid_view = grid_flat.reshape(view_size, view_size, n_grid_channels)

        # CNN for spatial features
        cnn = CNN(channels=self.cnn_channels)
        spatial_features = cnn(grid_view)  # (cnn_channels[-1],)

        # Process nearby agents features separately (important for targeting!)
        # This helps the network learn to differentiate between kin and non-kin
        nearby_hidden = nn.Dense(32)(nearby_features)
        nearby_hidden = nn.relu(nearby_hidden)

        # Concatenate all features
        x = jnp.concatenate([spatial_features, nearby_hidden, self_features])

        # Shared MLP
        x = nn.Dense(self.hidden_dim)(x)
        x = nn.relu(x)
        x = nn.Dense(self.hidden_dim)(x)
        x = nn.relu(x)

        # Actor head
        logits = nn.Dense(self.n_actions)(x)

        # Critic head
        value = nn.Dense(1)(x)
        value = jnp.squeeze(value, -1)

        return logits, value


class PolicyNetworkSimple(nn.Module):
    """Simpler MLP-only network for faster iteration."""

    n_actions: int = 14  # 6 base + 4 SHARE + 4 SACRIFICE
    hidden_dim: int = 128

    @nn.compact
    def __call__(self, obs: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Forward pass on flattened observation."""
        x = nn.Dense(self.hidden_dim)(obs)
        x = nn.relu(x)
        x = nn.Dense(self.hidden_dim)(x)
        x = nn.relu(x)

        logits = nn.Dense(self.n_actions)(x)
        value = nn.Dense(1)(x)

        return logits, jnp.squeeze(value, -1)


def create_policy_network(config: NetworkConfig) -> PolicyNetwork:
    """Factory function to create policy network."""
    return PolicyNetwork(
        n_actions=config.n_actions,
        hidden_dim=config.hidden_dim,
        cnn_channels=config.cnn_channels,
    )


def init_network_params(
    network: nn.Module,
    key: jax.Array,
    obs_shape: int,
) -> dict:
    """Initialize network parameters.

    Args:
        network: Flax module
        key: JAX random key
        obs_shape: Observation dimension

    Returns:
        params: Network parameters
    """
    dummy_obs = jnp.zeros(obs_shape)
    params = network.init(key, dummy_obs)
    return params


def get_action_and_value(
    params: dict,
    network: nn.Module,
    obs: jnp.ndarray,
    key: jax.Array,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Sample action and compute log prob, entropy, value.

    Args:
        params: Network parameters
        network: Policy network
        obs: (obs_dim,) observation
        key: JAX random key

    Returns:
        action: () sampled action
        log_prob: () log probability of action
        entropy: () entropy of action distribution
        value: () value estimate
    """
    logits, value = network.apply(params, obs)

    # Sample action
    action = jax.random.categorical(key, logits)

    # Compute log prob
    log_probs = jax.nn.log_softmax(logits)
    log_prob = log_probs[action]

    # Compute entropy
    probs = jax.nn.softmax(logits)
    entropy = -jnp.sum(probs * log_probs)

    return action, log_prob, entropy, value


def get_action_deterministic(
    params: dict,
    network: nn.Module,
    obs: jnp.ndarray,
) -> jnp.ndarray:
    """Get deterministic action (argmax)."""
    logits, _ = network.apply(params, obs)
    return jnp.argmax(logits)
