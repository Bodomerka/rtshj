"""Evaluation utilities for trained models."""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from src.config import Config
from src.env.core import AltruismEnv, EnvState
from src.agents.networks import PolicyNetworkSimple, get_action_deterministic


class EvalMetrics(NamedTuple):
    """Evaluation metrics."""
    episode_return: float
    episode_length: float
    total_shares: float
    total_sacrifices: float
    altruism_rate: float
    survival_rate: float


def evaluate(
    params: dict,
    config: Config,
    n_episodes: int = 10,
    key: jax.Array = None,
) -> EvalMetrics:
    """Evaluate trained model.

    Args:
        params: Trained network parameters
        config: Configuration
        n_episodes: Number of episodes to evaluate
        key: Random key

    Returns:
        EvalMetrics with averaged statistics
    """
    if key is None:
        key = jax.random.PRNGKey(0)

    env = AltruismEnv(config)
    network = PolicyNetworkSimple(
        n_actions=config.network.n_actions,
        hidden_dim=config.network.hidden_dim,
    )

    def run_episode(key):
        """Run single evaluation episode."""
        state = env.reset(key)
        obs = env.get_obs(state)

        def step_fn(carry, _):
            state, obs, total_reward, step = carry

            # Get deterministic actions
            actions = jax.vmap(
                lambda o: get_action_deterministic(params, network, o)
            )(obs)

            # Step environment
            key_step = jax.random.PRNGKey(step)  # Deterministic for eval
            step_output = env.step(state, actions, key_step)

            new_obs = env.get_obs(step_output.state)
            reward = step_output.rewards.sum()

            return (step_output.state, new_obs, total_reward + reward, step + 1), None

        (final_state, _, total_reward, final_step), _ = jax.lax.scan(
            step_fn,
            (state, obs, jnp.array(0.0), jnp.array(0)),
            None,
            length=config.env.max_steps,
        )

        return {
            "episode_return": total_reward,
            "episode_length": final_step,
            "total_shares": final_state.total_shares,
            "total_sacrifices": final_state.total_sacrifices,
            "survival_rate": (final_state.agent_health > 0).mean(),
        }

    # Run episodes
    keys = jax.random.split(key, n_episodes)
    results = jax.vmap(run_episode)(keys)

    # Average results
    total_actions = results["episode_length"] * config.n_agents
    altruism_rate = (results["total_shares"] + results["total_sacrifices"]) / (total_actions + 1e-8)

    return EvalMetrics(
        episode_return=float(results["episode_return"].mean()),
        episode_length=float(results["episode_length"].mean()),
        total_shares=float(results["total_shares"].mean()),
        total_sacrifices=float(results["total_sacrifices"].mean()),
        altruism_rate=float(altruism_rate.mean()),
        survival_rate=float(results["survival_rate"].mean()),
    )


@partial(jax.jit, static_argnums=(2,))
def evaluate_jit(params: dict, key: jax.Array, config: Config) -> dict:
    """JIT-compiled evaluation for a single episode.

    Args:
        params: Network parameters
        key: Random key
        config: Configuration

    Returns:
        Dictionary of metrics
    """
    env = AltruismEnv(config)
    network = PolicyNetworkSimple(
        n_actions=config.network.n_actions,
        hidden_dim=config.network.hidden_dim,
    )

    state = env.reset(key)
    obs = env.get_obs(state)

    def step_fn(carry, _):
        state, obs, total_reward = carry

        actions = jax.vmap(
            lambda o: get_action_deterministic(params, network, o)
        )(obs)

        key_step = jax.random.PRNGKey(0)
        step_output = env.step(state, actions, key_step)
        new_obs = env.get_obs(step_output.state)

        return (step_output.state, new_obs, total_reward + step_output.rewards.sum()), None

    (final_state, _, total_reward), _ = jax.lax.scan(
        step_fn,
        (state, obs, jnp.array(0.0)),
        None,
        length=config.env.max_steps,
    )

    total_actions = config.env.max_steps * config.n_agents
    altruism_count = final_state.total_shares + final_state.total_sacrifices

    return {
        "episode_return": total_reward,
        "total_shares": final_state.total_shares,
        "total_sacrifices": final_state.total_sacrifices,
        "altruism_rate": altruism_count / total_actions,
        "survival_rate": (final_state.agent_health > 0).mean(),
    }
