"""Main training loop with lax.scan - fully GPU-native."""

from __future__ import annotations

import time
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from flax import struct
from flax.training.train_state import TrainState

from src.config import Config
from src.env.core import AltruismEnv, EnvState, get_obs
from src.agents.networks import PolicyNetworkSimple, init_network_params, get_action_and_value
from src.agents.ppo import Transition, update_ppo_epochs, create_train_state


@struct.dataclass
class RunnerState:
    """State carried through training loop."""
    train_state: TrainState
    env_state: EnvState
    obs: jnp.ndarray
    key: jax.Array
    step: jnp.ndarray


class TrainingMetrics(NamedTuple):
    """Metrics from a training iteration."""
    episode_return: jnp.ndarray
    episode_length: jnp.ndarray
    total_shares: jnp.ndarray
    total_sacrifices: jnp.ndarray
    policy_loss: jnp.ndarray
    value_loss: jnp.ndarray
    entropy: jnp.ndarray
    approx_kl: jnp.ndarray


def make_train(config: Config):
    """Create the training function.

    Returns a jitted function that runs the entire training loop.
    """
    env = AltruismEnv(config)
    network = PolicyNetworkSimple(
        n_actions=config.network.n_actions,
        hidden_dim=config.network.hidden_dim,
    )

    def train(key: jax.Array):
        """Main training loop."""
        # Split keys
        key, init_key, env_key = jax.random.split(key, 3)

        # Initialize network
        obs_shape = env.obs_shape
        params = init_network_params(network, init_key, obs_shape)
        train_state = create_train_state(params, config.training)

        # Initialize environments (vmapped)
        env_keys = jax.random.split(env_key, config.n_envs)
        env_states = jax.vmap(env.reset)(env_keys)

        # Get initial observations
        obs = jax.vmap(env.get_obs)(env_states)  # (N_ENVS, N_AGENTS, obs_dim)

        # Initial runner state
        runner_state = RunnerState(
            train_state=train_state,
            env_state=env_states,
            obs=obs,
            key=key,
            step=jnp.array(0),
        )

        # Training loop using lax.scan
        def _update_step(runner_state: RunnerState, _):
            """Single training iteration: rollout + PPO update."""

            # === Rollout Collection ===
            def _env_step(carry, _):
                """Single environment step for all envs and agents."""
                runner_state = carry
                key, act_key, step_key = jax.random.split(runner_state.key, 3)

                # Get actions for all agents in all envs
                # obs: (N_ENVS, N_AGENTS, obs_dim)
                act_keys = jax.random.split(act_key, config.n_envs * config.n_agents).reshape(
                    config.n_envs, config.n_agents, 2
                )

                # vmap over envs, then over agents
                def get_actions_env(obs_env, keys_env):
                    return jax.vmap(
                        lambda o, k: get_action_and_value(runner_state.train_state.params, network, o, k)
                    )(obs_env, keys_env)

                actions, log_probs, entropies, values = jax.vmap(get_actions_env)(
                    runner_state.obs, act_keys
                )
                # actions: (N_ENVS, N_AGENTS)
                # values: (N_ENVS, N_AGENTS)

                # Step environments
                step_keys = jax.random.split(step_key, config.n_envs)

                def step_single_env(state, action, step_key):
                    return env.step(state, action, step_key)

                step_outputs = jax.vmap(step_single_env)(
                    runner_state.env_state, actions, step_keys
                )
                # step_outputs.state: vmapped EnvState
                # step_outputs.obs: (N_ENVS, N_AGENTS, obs_dim)
                # step_outputs.rewards: (N_ENVS, N_AGENTS)
                # step_outputs.dones: (N_ENVS, N_AGENTS)

                # Handle episode resets
                def maybe_reset(env_state, done, reset_key):
                    return jax.lax.cond(
                        done,
                        lambda _: env.reset(reset_key),
                        lambda _: env_state,
                        None
                    )

                reset_keys = jax.random.split(key, config.n_envs)
                episode_done = step_outputs.state.done  # (N_ENVS,)

                new_env_states = jax.vmap(maybe_reset)(
                    step_outputs.state, episode_done, reset_keys
                )

                # Get new observations
                new_obs = jax.vmap(env.get_obs)(new_env_states)

                # Store transition
                transition = Transition(
                    obs=runner_state.obs,
                    action=actions,
                    reward=step_outputs.rewards,
                    done=step_outputs.dones,
                    log_prob=log_probs,
                    value=values,
                )

                # Update runner state
                new_runner_state = runner_state.replace(
                    env_state=new_env_states,
                    obs=new_obs,
                    key=key,
                )

                return new_runner_state, transition

            # Collect T_HORIZON steps
            runner_state, trajectories = jax.lax.scan(
                _env_step,
                runner_state,
                None,
                length=config.training.t_horizon,
            )
            # trajectories: Transition with shape (T, N_ENVS, N_AGENTS, ...)

            # === Bootstrap value ===
            # Get value of last observation
            def get_value(obs):
                _, value = network.apply(runner_state.train_state.params, obs)
                return value

            last_values = jax.vmap(jax.vmap(get_value))(runner_state.obs)  # (N_ENVS, N_AGENTS)

            # === PPO Update ===
            key, ppo_key = jax.random.split(runner_state.key)
            train_state, ppo_metrics = update_ppo_epochs(
                runner_state.train_state,
                network,
                trajectories,
                last_values,
                config.training,
                ppo_key,
            )

            # === Compute Metrics ===
            # Episode returns (sum over agents and time)
            episode_return = trajectories.reward.sum(axis=(0, 2)).mean()  # Mean over envs
            episode_length = jnp.array(config.training.t_horizon, dtype=jnp.float32)

            # Altruism metrics from env state
            total_shares = runner_state.env_state.total_shares.mean()
            total_sacrifices = runner_state.env_state.total_sacrifices.mean()

            metrics = TrainingMetrics(
                episode_return=episode_return,
                episode_length=episode_length,
                total_shares=total_shares,
                total_sacrifices=total_sacrifices,
                policy_loss=ppo_metrics["policy_loss"],
                value_loss=ppo_metrics["value_loss"],
                entropy=ppo_metrics["entropy"],
                approx_kl=ppo_metrics["approx_kl"],
            )

            # Update runner state
            runner_state = runner_state.replace(
                train_state=train_state,
                key=key,
                step=runner_state.step + 1,
            )

            return runner_state, metrics

        # Run training loop
        runner_state, metrics = jax.lax.scan(
            _update_step,
            runner_state,
            None,
            length=config.training.num_updates,
        )

        return runner_state, metrics

    return train


def train(config: Config):
    """Train the model.

    Args:
        config: Training configuration

    Returns:
        final_state: Final runner state with trained parameters
        metrics: Training metrics over time
    """
    # Create training function
    train_fn = make_train(config)

    # JIT compile
    print("JIT compiling training function...")
    start_compile = time.time()
    train_jit = jax.jit(train_fn)

    # Run training
    key = jax.random.PRNGKey(config.seed)

    # Warm-up compilation
    _ = train_jit(key).block_until_ready()
    compile_time = time.time() - start_compile
    print(f"Compilation took {compile_time:.2f}s")

    # Actual training run
    print("Starting training...")
    start_train = time.time()

    key = jax.random.PRNGKey(config.seed + 1)  # Different seed for actual run
    final_state, metrics = train_jit(key)

    # Block until done
    jax.tree.map(lambda x: x.block_until_ready(), (final_state, metrics))
    train_time = time.time() - start_train

    # Calculate statistics
    total_steps = config.training.num_updates * config.training.t_horizon * config.n_envs * config.n_agents
    sps = total_steps / train_time

    print(f"Training completed in {train_time:.2f}s")
    print(f"Steps per second: {sps:,.0f}")
    print(f"Final episode return: {metrics.episode_return[-1]:.3f}")

    return final_state, metrics


@partial(jax.jit, static_argnums=(1,))
def train_step(runner_state: RunnerState, config: Config):
    """Single training step for interactive use.

    Useful for logging and checkpointing between steps.
    """
    env = AltruismEnv(config)
    network = PolicyNetworkSimple(
        n_actions=config.network.n_actions,
        hidden_dim=config.network.hidden_dim,
    )

    # Rollout
    def _env_step(carry, _):
        runner_state = carry
        key, act_key, step_key = jax.random.split(runner_state.key, 3)

        act_keys = jax.random.split(act_key, config.n_envs * config.n_agents).reshape(
            config.n_envs, config.n_agents, 2
        )

        def get_actions_env(obs_env, keys_env):
            return jax.vmap(
                lambda o, k: get_action_and_value(runner_state.train_state.params, network, o, k)
            )(obs_env, keys_env)

        actions, log_probs, entropies, values = jax.vmap(get_actions_env)(
            runner_state.obs, act_keys
        )

        step_keys = jax.random.split(step_key, config.n_envs)

        step_outputs = jax.vmap(lambda s, a, k: env.step(s, a, k))(
            runner_state.env_state, actions, step_keys
        )

        reset_keys = jax.random.split(key, config.n_envs)
        episode_done = step_outputs.state.done

        def maybe_reset(env_state, done, reset_key):
            return jax.lax.cond(done, lambda _: env.reset(reset_key), lambda _: env_state, None)

        new_env_states = jax.vmap(maybe_reset)(step_outputs.state, episode_done, reset_keys)
        new_obs = jax.vmap(env.get_obs)(new_env_states)

        transition = Transition(
            obs=runner_state.obs,
            action=actions,
            reward=step_outputs.rewards,
            done=step_outputs.dones,
            log_prob=log_probs,
            value=values,
        )

        new_runner_state = runner_state.replace(
            env_state=new_env_states,
            obs=new_obs,
            key=key,
        )

        return new_runner_state, transition

    runner_state, trajectories = jax.lax.scan(
        _env_step,
        runner_state,
        None,
        length=config.training.t_horizon,
    )

    # Bootstrap
    def get_value(obs):
        _, value = network.apply(runner_state.train_state.params, obs)
        return value

    last_values = jax.vmap(jax.vmap(get_value))(runner_state.obs)

    # PPO update
    key, ppo_key = jax.random.split(runner_state.key)
    train_state, ppo_metrics = update_ppo_epochs(
        runner_state.train_state,
        network,
        trajectories,
        last_values,
        config.training,
        ppo_key,
    )

    # Metrics
    episode_return = trajectories.reward.sum(axis=(0, 2)).mean()
    total_shares = runner_state.env_state.total_shares.mean()
    total_sacrifices = runner_state.env_state.total_sacrifices.mean()
    total_kin_help = runner_state.env_state.total_kin_help.mean()
    total_nonkin_help = runner_state.env_state.total_nonkin_help.mean()

    metrics = {
        "episode_return": episode_return,
        "total_shares": total_shares,
        "total_sacrifices": total_sacrifices,
        "total_kin_help": total_kin_help,
        "total_nonkin_help": total_nonkin_help,
        **ppo_metrics,
    }

    runner_state = runner_state.replace(
        train_state=train_state,
        key=key,
        step=runner_state.step + 1,
    )

    return runner_state, metrics
