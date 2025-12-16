"""PPO algorithm implementation - pure JAX."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax
from flax import struct
from flax.training.train_state import TrainState

from src.config import TrainingConfig


@struct.dataclass
class Transition:
    """Single transition data."""
    obs: jnp.ndarray           # (obs_dim,)
    action: jnp.ndarray        # ()
    reward: jnp.ndarray        # ()
    done: jnp.ndarray          # ()
    log_prob: jnp.ndarray      # ()
    value: jnp.ndarray         # ()


@struct.dataclass
class Batch:
    """Batch of transitions with computed advantages."""
    obs: jnp.ndarray           # (batch_size, obs_dim)
    actions: jnp.ndarray       # (batch_size,)
    log_probs: jnp.ndarray     # (batch_size,)
    values: jnp.ndarray        # (batch_size,)
    advantages: jnp.ndarray    # (batch_size,)
    returns: jnp.ndarray       # (batch_size,)


class PPOLossOutput(NamedTuple):
    """Output of PPO loss computation."""
    total_loss: jnp.ndarray
    policy_loss: jnp.ndarray
    value_loss: jnp.ndarray
    entropy: jnp.ndarray
    approx_kl: jnp.ndarray
    clip_fraction: jnp.ndarray


def compute_gae(
    rewards: jnp.ndarray,
    values: jnp.ndarray,
    dones: jnp.ndarray,
    last_value: jnp.ndarray,
    gamma: float,
    gae_lambda: float,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Compute Generalized Advantage Estimation.

    Args:
        rewards: (T,) rewards
        values: (T,) value estimates
        dones: (T,) done flags
        last_value: () bootstrap value
        gamma: discount factor
        gae_lambda: GAE lambda

    Returns:
        advantages: (T,) advantages
        returns: (T,) returns (advantages + values)
    """
    T = rewards.shape[0]

    def _scan_fn(carry, t):
        gae, next_value = carry
        idx = T - 1 - t  # Reverse order

        delta = rewards[idx] + gamma * next_value * (1 - dones[idx]) - values[idx]
        gae = delta + gamma * gae_lambda * (1 - dones[idx]) * gae

        return (gae, values[idx]), gae

    # Scan backwards
    _, advantages_reversed = jax.lax.scan(
        _scan_fn,
        (jnp.array(0.0), last_value),
        jnp.arange(T),
    )

    # Reverse to get correct order
    advantages = jnp.flip(advantages_reversed)
    returns = advantages + values

    return advantages, returns


def ppo_loss(
    params: dict,
    network,
    batch: Batch,
    config: TrainingConfig,
) -> tuple[jnp.ndarray, PPOLossOutput]:
    """Compute PPO loss.

    Args:
        params: Network parameters
        network: Policy network
        batch: Batch of transitions
        config: Training configuration

    Returns:
        loss: Scalar loss
        aux: Auxiliary outputs
    """
    # Extract config values as concrete Python types to avoid tracing issues
    clip_eps = float(config.clip_eps)
    vf_coef = float(config.vf_coef)
    ent_coef = float(config.ent_coef)

    # Forward pass
    logits, values = jax.vmap(lambda obs: network.apply(params, obs))(batch.obs)

    # Action log probs
    log_probs_all = jax.nn.log_softmax(logits)
    log_probs = jnp.take_along_axis(
        log_probs_all,
        batch.actions[:, None],
        axis=1
    ).squeeze(-1)

    # Entropy
    probs = jax.nn.softmax(logits)
    entropy = -jnp.sum(probs * log_probs_all, axis=-1)

    # Policy loss with clipping
    ratio = jnp.exp(log_probs - batch.log_probs)
    advantages_normalized = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)

    pg_loss1 = -advantages_normalized * ratio
    pg_loss2 = -advantages_normalized * jnp.clip(ratio, 1 - clip_eps, 1 + clip_eps)
    policy_loss = jnp.maximum(pg_loss1, pg_loss2).mean()

    # Value loss (clipped)
    value_pred_clipped = batch.values + jnp.clip(
        values - batch.values,
        -clip_eps,
        clip_eps
    )
    value_loss1 = (values - batch.returns) ** 2
    value_loss2 = (value_pred_clipped - batch.returns) ** 2
    value_loss = 0.5 * jnp.maximum(value_loss1, value_loss2).mean()

    # Total loss
    entropy_mean = entropy.mean()
    total_loss = policy_loss + vf_coef * value_loss - ent_coef * entropy_mean

    # Metrics
    approx_kl = ((ratio - 1) - jnp.log(ratio)).mean()
    clip_fraction = jnp.mean(jnp.abs(ratio - 1.0) > clip_eps)

    aux = PPOLossOutput(
        total_loss=total_loss,
        policy_loss=policy_loss,
        value_loss=value_loss,
        entropy=entropy_mean,
        approx_kl=approx_kl,
        clip_fraction=clip_fraction,
    )

    return total_loss, aux


def create_train_state(
    params: dict,
    config: TrainingConfig,
) -> TrainState:
    """Create Flax TrainState with optimizer."""
    # Extract config values as concrete Python types to avoid tracing issues
    lr = float(config.lr)
    max_grad_norm = float(config.max_grad_norm)

    tx = optax.chain(
        optax.clip_by_global_norm(max_grad_norm),
        optax.adam(lr, eps=1e-5),
    )

    return TrainState.create(
        apply_fn=None,  # We pass network separately
        params=params,
        tx=tx,
    )


def update_ppo(
    train_state: TrainState,
    network,
    batch: Batch,
    config: TrainingConfig,
) -> tuple[TrainState, PPOLossOutput]:
    """Single PPO update step.

    Args:
        train_state: Current training state
        network: Policy network
        batch: Batch of transitions
        config: Training configuration

    Returns:
        new_train_state: Updated training state
        loss_info: Loss metrics
    """
    grad_fn = jax.value_and_grad(ppo_loss, has_aux=True)
    (_, aux), grads = grad_fn(train_state.params, network, batch, config)

    train_state = train_state.apply_gradients(grads=grads)

    return train_state, aux


def update_ppo_epochs(
    train_state: TrainState,
    network,
    trajectories: Transition,
    last_value: jnp.ndarray,
    config: TrainingConfig,
    key: jax.Array,
) -> tuple[TrainState, dict]:
    """Run PPO update for multiple epochs.

    Args:
        train_state: Current training state
        network: Policy network
        trajectories: Collected transitions (T, N_ENVS, N_AGENTS, ...)
        last_value: Bootstrap values (N_ENVS, N_AGENTS)
        config: Training configuration
        key: Random key for shuffling

    Returns:
        new_train_state: Updated training state
        metrics: Training metrics
    """
    T, n_envs, n_agents = trajectories.obs.shape[:3]
    obs_dim = trajectories.obs.shape[3]

    # Extract config values as concrete Python types to avoid tracing issues
    gamma = float(config.gamma)
    gae_lambda = float(config.gae_lambda)
    n_minibatches = int(config.n_minibatches)
    n_epochs = int(config.n_epochs)

    # Compute GAE for each env and agent
    # Need to transpose from (T, N_ENVS, N_AGENTS) to (N_ENVS, N_AGENTS, T)
    # so that vmap can iterate over envs and agents
    def compute_gae_single(rewards, values, dones, last_val):
        return compute_gae(rewards, values, dones, last_val, gamma, gae_lambda)

    # vmap over envs (axis 0) and agents (axis 0 of inner)
    compute_gae_batch = jax.vmap(jax.vmap(compute_gae_single))

    # Transpose: (T, N_ENVS, N_AGENTS) -> (N_ENVS, N_AGENTS, T)
    rewards_t = jnp.transpose(trajectories.reward, (1, 2, 0))
    values_t = jnp.transpose(trajectories.value, (1, 2, 0))
    dones_t = jnp.transpose(trajectories.done, (1, 2, 0))

    advantages, returns = compute_gae_batch(
        rewards_t,    # (N_ENVS, N_AGENTS, T)
        values_t,     # (N_ENVS, N_AGENTS, T)
        dones_t,      # (N_ENVS, N_AGENTS, T)
        last_value,   # (N_ENVS, N_AGENTS)
    )
    # advantages, returns: (N_ENVS, N_AGENTS, T)

    # Transpose back to (T, N_ENVS, N_AGENTS) for flattening
    advantages = jnp.transpose(advantages, (2, 0, 1))
    returns = jnp.transpose(returns, (2, 0, 1))

    # Flatten batch - use concrete Python int for batch_size
    batch_size = int(T) * int(n_envs) * int(n_agents)
    minibatch_size = batch_size // n_minibatches

    batch = Batch(
        obs=trajectories.obs.reshape(batch_size, -1),
        actions=trajectories.action.reshape(batch_size),
        log_probs=trajectories.log_prob.reshape(batch_size),
        values=trajectories.value.reshape(batch_size),
        advantages=advantages.reshape(batch_size),
        returns=returns.reshape(batch_size),
    )

    # PPO epochs
    def _epoch(carry, _):
        train_state, key = carry
        key, shuffle_key = jax.random.split(key)

        # Shuffle
        perm = jax.random.permutation(shuffle_key, batch_size)
        shuffled_batch = jax.tree.map(lambda x: x[perm], batch)

        def _minibatch_update(train_state, start_idx):
            # Use concrete sizes for dynamic_slice (required by JAX)
            minibatch = Batch(
                obs=jax.lax.dynamic_slice(shuffled_batch.obs, (start_idx, 0), (minibatch_size, obs_dim)),
                actions=jax.lax.dynamic_slice(shuffled_batch.actions, (start_idx,), (minibatch_size,)),
                log_probs=jax.lax.dynamic_slice(shuffled_batch.log_probs, (start_idx,), (minibatch_size,)),
                values=jax.lax.dynamic_slice(shuffled_batch.values, (start_idx,), (minibatch_size,)),
                advantages=jax.lax.dynamic_slice(shuffled_batch.advantages, (start_idx,), (minibatch_size,)),
                returns=jax.lax.dynamic_slice(shuffled_batch.returns, (start_idx,), (minibatch_size,)),
            )
            return update_ppo(train_state, network, minibatch, config)

        # Scan over minibatches
        train_state, losses = jax.lax.scan(
            lambda s, i: _minibatch_update(s, i * minibatch_size),
            train_state,
            jnp.arange(n_minibatches),
        )

        return (train_state, key), losses

    # Scan over epochs
    (train_state, _), all_losses = jax.lax.scan(
        _epoch,
        (train_state, key),
        None,
        length=n_epochs,
    )

    # Average metrics
    metrics = {
        "policy_loss": all_losses.policy_loss.mean(),
        "value_loss": all_losses.value_loss.mean(),
        "entropy": all_losses.entropy.mean(),
        "approx_kl": all_losses.approx_kl.mean(),
        "clip_fraction": all_losses.clip_fraction.mean(),
    }

    return train_state, metrics
