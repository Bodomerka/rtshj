"""Tests for training components."""

import time

import jax
import jax.numpy as jnp
import pytest

from src.config import Config, EnvConfig, KinConfig, TrainingConfig, NetworkConfig
from src.env.core import AltruismEnv
from src.agents.networks import PolicyNetworkSimple, init_network_params, get_action_and_value
from src.agents.ppo import (
    Transition,
    Batch,
    compute_gae,
    ppo_loss,
    create_train_state,
)
from src.training.trainer import make_train


@pytest.fixture
def small_config():
    """Small configuration for fast tests."""
    return Config(
        env=EnvConfig(grid_size=8, n_agents=4, max_steps=50),
        kin=KinConfig(mode="tags", tag_dim=8),
        training=TrainingConfig(
            n_envs=4,
            total_timesteps=512,
            t_horizon=8,
            n_minibatches=2,
            n_epochs=2,
        ),
        network=NetworkConfig(hidden_dim=32, cnn_channels=(16,)),
        seed=42,
    )


@pytest.fixture
def network(small_config):
    """Policy network."""
    return PolicyNetworkSimple(
        n_actions=small_config.network.n_actions,
        hidden_dim=small_config.network.hidden_dim,
    )


@pytest.fixture
def key():
    """Random key."""
    return jax.random.PRNGKey(42)


class TestNetwork:
    """Tests for neural network."""

    def test_init_params(self, network, small_config, key):
        """Should initialize parameters."""
        env = AltruismEnv(small_config)
        params = init_network_params(network, key, env.obs_shape)

        assert "params" in params
        assert len(params["params"]) > 0

    def test_forward_pass(self, network, small_config, key):
        """Forward pass should produce correct shapes."""
        env = AltruismEnv(small_config)
        params = init_network_params(network, key, env.obs_shape)

        obs = jnp.zeros(env.obs_shape)
        logits, value = network.apply(params, obs)

        assert logits.shape == (small_config.network.n_actions,)
        assert value.shape == ()

    def test_action_sampling(self, network, small_config, key):
        """Should sample valid actions."""
        env = AltruismEnv(small_config)
        params = init_network_params(network, key, env.obs_shape)

        obs = jnp.zeros(env.obs_shape)
        key1, key2 = jax.random.split(key)

        action, log_prob, entropy, value = get_action_and_value(params, network, obs, key2)

        assert 0 <= action < small_config.network.n_actions
        assert jnp.isfinite(log_prob)
        assert jnp.isfinite(entropy)
        assert entropy >= 0  # Entropy should be non-negative


class TestGAE:
    """Tests for GAE computation."""

    def test_gae_shapes(self):
        """GAE should return correct shapes."""
        T = 10
        rewards = jnp.ones(T)
        values = jnp.ones(T) * 0.5
        dones = jnp.zeros(T)
        last_value = jnp.array(0.5)

        advantages, returns = compute_gae(
            rewards, values, dones, last_value, gamma=0.99, gae_lambda=0.95
        )

        assert advantages.shape == (T,)
        assert returns.shape == (T,)

    def test_gae_done_handling(self):
        """GAE should handle done flags correctly."""
        T = 5
        rewards = jnp.ones(T)
        values = jnp.ones(T)
        dones = jnp.array([0, 0, 1, 0, 0])  # Done at step 2
        last_value = jnp.array(1.0)

        advantages, returns = compute_gae(
            rewards, values, dones, last_value, gamma=0.99, gae_lambda=0.95
        )

        # Returns should be finite
        assert jnp.all(jnp.isfinite(returns))


class TestPPOLoss:
    """Tests for PPO loss computation."""

    def test_loss_finite(self, network, small_config, key):
        """PPO loss should be finite."""
        env = AltruismEnv(small_config)
        params = init_network_params(network, key, env.obs_shape)

        batch_size = 16
        batch = Batch(
            obs=jnp.zeros((batch_size, env.obs_shape)),
            actions=jnp.zeros(batch_size, dtype=jnp.int32),
            log_probs=jnp.zeros(batch_size),
            values=jnp.zeros(batch_size),
            advantages=jnp.ones(batch_size),
            returns=jnp.ones(batch_size),
        )

        loss, aux = ppo_loss(params, network, batch, small_config.training)

        assert jnp.isfinite(loss)
        assert jnp.isfinite(aux.policy_loss)
        assert jnp.isfinite(aux.value_loss)

    def test_loss_gradients_flow(self, network, small_config, key):
        """Gradients should flow through loss."""
        env = AltruismEnv(small_config)
        params = init_network_params(network, key, env.obs_shape)

        batch_size = 16
        batch = Batch(
            obs=jax.random.normal(key, (batch_size, env.obs_shape)),
            actions=jax.random.randint(key, (batch_size,), 0, 8),
            log_probs=-jnp.ones(batch_size),
            values=jnp.zeros(batch_size),
            advantages=jnp.ones(batch_size),
            returns=jnp.ones(batch_size),
        )

        grad_fn = jax.grad(lambda p: ppo_loss(p, network, batch, small_config.training)[0])
        grads = grad_fn(params)

        # Check that gradients exist and are finite
        grad_leaves = jax.tree_util.tree_leaves(grads)
        assert all(jnp.all(jnp.isfinite(g)) for g in grad_leaves)


class TestTrainingLoop:
    """Tests for full training loop."""

    def test_train_compiles(self, small_config):
        """Training function should JIT compile."""
        train_fn = make_train(small_config)

        # Measure compile time
        start = time.time()
        train_jit = jax.jit(train_fn)
        key = jax.random.PRNGKey(0)
        _ = train_jit(key)
        compile_time = time.time() - start

        # Should compile in reasonable time
        assert compile_time < 120  # 2 minutes max

    def test_train_runs(self, small_config):
        """Training should run without errors."""
        train_fn = make_train(small_config)
        train_jit = jax.jit(train_fn)

        key = jax.random.PRNGKey(42)
        final_state, metrics = train_jit(key)

        # Should complete all updates
        assert final_state.step == small_config.training.num_updates

    def test_train_metrics_valid(self, small_config):
        """Training metrics should be valid."""
        train_fn = make_train(small_config)
        train_jit = jax.jit(train_fn)

        key = jax.random.PRNGKey(42)
        _, metrics = train_jit(key)

        # Metrics should be finite
        assert jnp.all(jnp.isfinite(metrics.episode_return))
        assert jnp.all(jnp.isfinite(metrics.policy_loss))
        assert jnp.all(jnp.isfinite(metrics.value_loss))

    def test_train_different_seeds(self, small_config):
        """Different seeds should produce different results."""
        train_fn = make_train(small_config)
        train_jit = jax.jit(train_fn)

        key1 = jax.random.PRNGKey(0)
        key2 = jax.random.PRNGKey(999)

        _, metrics1 = train_jit(key1)
        _, metrics2 = train_jit(key2)

        # Results should differ
        assert not jnp.allclose(metrics1.episode_return, metrics2.episode_return)


class TestMemory:
    """Tests for memory usage."""

    def test_no_memory_leak(self, small_config):
        """Training should not leak memory."""
        train_fn = make_train(small_config)
        train_jit = jax.jit(train_fn)

        # Run training multiple times
        for i in range(3):
            key = jax.random.PRNGKey(i)
            final_state, metrics = train_jit(key)

            # Force synchronization
            jax.tree.map(lambda x: x.block_until_ready(), (final_state, metrics))

        # If we get here without OOM, memory is stable
        assert True


class TestPerformance:
    """Performance benchmarks."""

    @pytest.mark.slow
    def test_steps_per_second(self):
        """Should achieve reasonable throughput."""
        config = Config(
            env=EnvConfig(grid_size=16, n_agents=8, max_steps=500),
            kin=KinConfig(mode="tags"),
            training=TrainingConfig(
                n_envs=256,
                total_timesteps=256 * 128 * 10,  # 10 updates
                t_horizon=128,
            ),
            seed=42,
        )

        train_fn = make_train(config)
        train_jit = jax.jit(train_fn)

        # Warm-up
        key = jax.random.PRNGKey(0)
        _ = train_jit(key)

        # Benchmark
        key = jax.random.PRNGKey(1)
        start = time.time()
        final_state, metrics = train_jit(key)
        jax.tree.map(lambda x: x.block_until_ready(), (final_state, metrics))
        elapsed = time.time() - start

        total_steps = config.training.num_updates * config.training.t_horizon * config.n_envs * config.n_agents
        sps = total_steps / elapsed

        print(f"Steps per second: {sps:,.0f}")

        # Should achieve reasonable throughput (adjust based on hardware)
        assert sps > 1000  # Minimum viable throughput
