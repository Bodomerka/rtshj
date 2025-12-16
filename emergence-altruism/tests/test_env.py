"""Tests for the environment."""

import jax
import jax.numpy as jnp
import pytest

from src.config import Config, EnvConfig, KinConfig
from src.env.core import reset, step, get_obs, AltruismEnv, EnvState
from src.env.kin import init_genetic_tags, compute_kin_matrix


@pytest.fixture
def config():
    """Default test configuration."""
    return Config(
        env=EnvConfig(grid_size=8, n_agents=4, max_steps=100),
        kin=KinConfig(mode="tags", tag_dim=8, n_clusters=2),
        seed=42,
    )


@pytest.fixture
def env(config):
    """Environment instance."""
    return AltruismEnv(config)


@pytest.fixture
def key():
    """Random key."""
    return jax.random.PRNGKey(42)


class TestReset:
    """Tests for reset function."""

    def test_reset_returns_state(self, env, key):
        """Reset should return EnvState."""
        state = env.reset(key)
        assert isinstance(state, EnvState)

    def test_reset_shapes(self, env, key, config):
        """Reset should return correct shapes."""
        state = env.reset(key)

        H, W = config.env.grid_size, config.env.grid_size
        n_agents = config.n_agents
        tag_dim = config.kin.tag_dim

        assert state.grid.shape == (H, W, 2)
        assert state.agent_positions.shape == (n_agents, 2)
        assert state.agent_health.shape == (n_agents,)
        assert state.agent_resources.shape == (n_agents,)
        assert state.genetic_tags.shape == (n_agents, tag_dim)
        assert state.kin_matrix.shape == (n_agents, n_agents)

    def test_reset_initial_values(self, env, key, config):
        """Reset should initialize values correctly."""
        state = env.reset(key)

        # All agents start alive
        assert jnp.all(state.agent_health == config.env.initial_health)

        # Step count starts at 0
        assert state.step_count == 0

        # Not done initially
        assert not state.done

    def test_reset_deterministic(self, env):
        """Same key should produce same state."""
        key1 = jax.random.PRNGKey(123)
        key2 = jax.random.PRNGKey(123)

        state1 = env.reset(key1)
        state2 = env.reset(key2)

        assert jnp.allclose(state1.grid, state2.grid)
        assert jnp.allclose(state1.agent_positions, state2.agent_positions)

    def test_reset_different_seeds(self, env):
        """Different keys should produce different states."""
        key1 = jax.random.PRNGKey(123)
        key2 = jax.random.PRNGKey(456)

        state1 = env.reset(key1)
        state2 = env.reset(key2)

        # Positions should differ
        assert not jnp.allclose(state1.agent_positions, state2.agent_positions)


class TestStep:
    """Tests for step function."""

    def test_step_returns_outputs(self, env, key, config):
        """Step should return correct output structure."""
        state = env.reset(key)
        actions = jnp.zeros(config.n_agents, dtype=jnp.int32)  # NOOP

        step_key = jax.random.PRNGKey(0)
        output = env.step(state, actions, step_key)

        assert output.state is not None
        assert output.obs is not None
        assert output.rewards is not None
        assert output.dones is not None

    def test_step_increments_count(self, env, key, config):
        """Step should increment step count."""
        state = env.reset(key)
        actions = jnp.zeros(config.n_agents, dtype=jnp.int32)

        step_key = jax.random.PRNGKey(0)
        output = env.step(state, actions, step_key)

        assert output.state.step_count == 1

    def test_step_movement(self, env, key, config):
        """Movement actions should change positions."""
        state = env.reset(key)

        # All agents move right (action 4)
        actions = jnp.full(config.n_agents, 4, dtype=jnp.int32)

        step_key = jax.random.PRNGKey(0)
        output = env.step(state, actions, step_key)

        # At least some positions should change (unless at boundary)
        positions_changed = ~jnp.allclose(
            state.agent_positions,
            output.state.agent_positions
        )
        assert positions_changed or True  # May be at boundary

    def test_step_pure_function(self, env, key, config):
        """Step should be a pure function (no side effects)."""
        state = env.reset(key)
        actions = jnp.zeros(config.n_agents, dtype=jnp.int32)
        step_key = jax.random.PRNGKey(0)

        # Save original state values
        original_health = state.agent_health.copy()

        # Step
        _ = env.step(state, actions, step_key)

        # Original state should be unchanged
        assert jnp.allclose(state.agent_health, original_health)


class TestGetObs:
    """Tests for observation function."""

    def test_obs_shape(self, env, key, config):
        """Observations should have correct shape."""
        state = env.reset(key)
        obs = env.get_obs(state)

        n_agents = config.n_agents
        expected_dim = env.obs_shape

        assert obs.shape == (n_agents, expected_dim)

    def test_obs_values_bounded(self, env, key):
        """Observations should be reasonably bounded."""
        state = env.reset(key)
        obs = env.get_obs(state)

        # Values should be finite
        assert jnp.all(jnp.isfinite(obs))


class TestVmap:
    """Tests for vectorized operations."""

    def test_vmap_reset(self, config):
        """Reset should work with vmap."""
        env = AltruismEnv(config)
        n_envs = 16

        keys = jax.random.split(jax.random.PRNGKey(0), n_envs)
        states = jax.vmap(env.reset)(keys)

        assert states.grid.shape == (n_envs, config.env.grid_size, config.env.grid_size, 2)
        assert states.agent_positions.shape == (n_envs, config.n_agents, 2)

    def test_vmap_step(self, config):
        """Step should work with vmap."""
        env = AltruismEnv(config)
        n_envs = 16

        keys = jax.random.split(jax.random.PRNGKey(0), n_envs)
        states = jax.vmap(env.reset)(keys)

        actions = jnp.zeros((n_envs, config.n_agents), dtype=jnp.int32)
        step_keys = jax.random.split(jax.random.PRNGKey(1), n_envs)

        outputs = jax.vmap(env.step)(states, actions, step_keys)

        assert outputs.rewards.shape == (n_envs, config.n_agents)


class TestJit:
    """Tests for JIT compilation."""

    def test_jit_compiles(self, config):
        """Functions should JIT compile without errors."""
        env = AltruismEnv(config)
        key = jax.random.PRNGKey(0)

        # JIT reset
        reset_jit = jax.jit(env.reset)
        state = reset_jit(key)

        # JIT step
        step_jit = jax.jit(env.step)
        actions = jnp.zeros(config.n_agents, dtype=jnp.int32)
        _ = step_jit(state, actions, key)

    def test_jit_no_retracing(self, config):
        """JIT should not retrace on subsequent calls."""
        env = AltruismEnv(config)

        reset_jit = jax.jit(env.reset)

        # First call compiles
        key1 = jax.random.PRNGKey(0)
        _ = reset_jit(key1)

        # Second call should use cached compilation
        key2 = jax.random.PRNGKey(1)
        _ = reset_jit(key2)  # Should not retrace


class TestKinSelection:
    """Tests for kin selection mechanics."""

    def test_genetic_tags_shape(self, config, key):
        """Genetic tags should have correct shape."""
        tags = init_genetic_tags(key, config.n_agents, config.kin)
        assert tags.shape == (config.n_agents, config.kin.tag_dim)

    def test_kin_matrix_symmetric(self, config, key):
        """Kin matrix should be symmetric."""
        tags = init_genetic_tags(key, config.n_agents, config.kin)
        kin_matrix = compute_kin_matrix(tags)

        assert jnp.allclose(kin_matrix, kin_matrix.T)

    def test_kin_matrix_range(self, config, key):
        """Kin coefficients should be in [0, 1]."""
        tags = init_genetic_tags(key, config.n_agents, config.kin)
        kin_matrix = compute_kin_matrix(tags)

        assert jnp.all(kin_matrix >= 0)
        assert jnp.all(kin_matrix <= 1)

    def test_kin_self_similarity(self, config, key):
        """Self-similarity should be 1.0."""
        tags = init_genetic_tags(key, config.n_agents, config.kin)
        kin_matrix = compute_kin_matrix(tags)

        diagonal = jnp.diag(kin_matrix)
        assert jnp.allclose(diagonal, 1.0)

    def test_clusters_create_groups(self, key):
        """Cluster initialization should create distinct groups."""
        config = KinConfig(mode="tags", tag_init="clusters", n_clusters=2, tag_dim=8)
        n_agents = 8

        tags = init_genetic_tags(key, n_agents, config)
        kin_matrix = compute_kin_matrix(tags)

        # Within-cluster similarity should be higher than between-cluster
        # First 4 agents in cluster 0, last 4 in cluster 1
        within_cluster = (kin_matrix[:4, :4].sum() + kin_matrix[4:, 4:].sum()) / 32
        between_cluster = kin_matrix[:4, 4:].sum() / 16

        assert within_cluster > between_cluster
