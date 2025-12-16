"""Configuration dataclasses for the MARL altruism framework.

REDESIGNED for proper kin selection study:
- Agents can CHOOSE who to help (targeted actions to nearby agent slots)
- Observations clearly show kin coefficients to nearby agents
- Hamilton's rule (r×B > C) is properly balanced
- HP recovery mechanism from resources
"""

from dataclasses import dataclass, field
from typing import Literal


# Number of nearby agent "slots" for targeted actions
MAX_NEARBY_AGENTS = 4


@dataclass(frozen=True)
class EnvConfig:
    """Environment configuration."""

    grid_size: int = 16
    n_agents: int = 8
    view_size: int = 7  # Egocentric view (7x7)
    max_steps: int = 1000  # Reduced from 5000 for faster episodes
    resource_respawn_rate: float = 0.02  # Increased for more resources
    initial_health: float = 10.0
    initial_resources: float = 0.0
    health_decay_rate: float = 0.01
    harvest_amount: float = 1.0
    share_amount: float = 1.0
    sacrifice_hp_cost: float = 1.0
    sacrifice_hp_benefit: float = 3.0  # Increased! Now r×B > C for kin >= 0.34

    # HP Recovery: agents can convert resources to health
    resource_to_hp_rate: float = 0.5  # 2 resources = 1 HP
    auto_heal_threshold: float = 5.0  # Auto-heal when HP < threshold and have resources


@dataclass(frozen=True)
class KinConfig:
    """Kin selection configuration."""

    mode: Literal["none", "tags", "groups"] = "tags"
    tag_dim: int = 16
    tag_init: Literal["random", "clusters", "families"] = "clusters"
    n_clusters: int = 2
    within_cluster_std: float = 0.1
    n_groups: int = 2  # For mode="groups"
    kin_reward_coef: float = 1.0  # How much to weight kin-based altruism reward
    # Note: actual kin coefficient (r in Hamilton's rule) comes from kin_matrix


@dataclass(frozen=True)
class TrainingConfig:
    """Training hyperparameters."""

    # Scale
    n_envs: int = 1024
    total_timesteps: int = 50_000_000
    t_horizon: int = 128  # Steps before PPO update

    # PPO
    n_minibatches: int = 8
    n_epochs: int = 4
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5

    # Reward shaping
    group_reward: bool = False
    group_coef: float = 0.1

    # Logging
    log_freq: int = 10  # Log every N updates
    save_freq: int = 100  # Checkpoint every N updates
    wandb_project: str = "altruism-marl"
    wandb_entity: str | None = None

    # Paths
    checkpoint_dir: str = "checkpoints"

    @property
    def num_updates(self) -> int:
        """Number of PPO updates."""
        return self.total_timesteps // (self.n_envs * self.t_horizon)

    @property
    def batch_size(self) -> int:
        """Total batch size per update."""
        return self.n_envs * self.t_horizon

    @property
    def minibatch_size(self) -> int:
        """Minibatch size."""
        return self.batch_size // self.n_minibatches


@dataclass(frozen=True)
class NetworkConfig:
    """Network architecture configuration."""

    cnn_channels: tuple[int, ...] = (32, 64)
    cnn_kernel_size: int = 3
    hidden_dim: int = 128

    @property
    def n_actions(self) -> int:
        """Total number of actions.

        Actions:
        - NOOP (1)
        - Movement: UP, DOWN, LEFT, RIGHT (4)
        - HARVEST (1)
        - SHARE_TO_SLOT_0..3 (MAX_NEARBY_AGENTS)
        - SACRIFICE_TO_SLOT_0..3 (MAX_NEARBY_AGENTS)
        """
        return 6 + MAX_NEARBY_AGENTS * 2  # 6 + 4*2 = 14 actions


@dataclass(frozen=True)
class Config:
    """Complete configuration."""

    env: EnvConfig = field(default_factory=EnvConfig)
    kin: KinConfig = field(default_factory=KinConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    seed: int = 42

    @property
    def n_agents(self) -> int:
        return self.env.n_agents

    @property
    def n_envs(self) -> int:
        return self.training.n_envs


# Action constants - REDESIGNED with targeted help
class Actions:
    """Action space with targeted help actions.

    Agents can choose WHO to help by selecting a "slot" (0-3).
    Slots are filled with the 4 nearest agents, sorted by distance.
    """
    NOOP = 0
    MOVE_UP = 1
    MOVE_DOWN = 2
    MOVE_LEFT = 3
    MOVE_RIGHT = 4
    HARVEST = 5

    # Targeted actions: help the agent in slot N (0-3, sorted by distance)
    SHARE_0 = 6
    SHARE_1 = 7
    SHARE_2 = 8
    SHARE_3 = 9
    SACRIFICE_0 = 10
    SACRIFICE_1 = 11
    SACRIFICE_2 = 12
    SACRIFICE_3 = 13

    N_ACTIONS = 14

    @classmethod
    def is_share(cls, action: int) -> bool:
        return cls.SHARE_0 <= action <= cls.SHARE_3

    @classmethod
    def is_sacrifice(cls, action: int) -> bool:
        return cls.SACRIFICE_0 <= action <= cls.SACRIFICE_3

    @classmethod
    def get_target_slot(cls, action: int) -> int:
        """Get target slot index (0-3) from action."""
        if cls.is_share(action):
            return action - cls.SHARE_0
        elif cls.is_sacrifice(action):
            return action - cls.SACRIFICE_0
        return -1  # Not a targeted action


# Observation structure
class ObsChannels:
    """Grid observation channels."""
    TERRAIN = 0
    RESOURCES = 1
    AGENTS = 2  # Binary: 1 if agent present
    N_CHANNELS = 3  # Simplified - kin info moved to structured obs


# Nearby agent observation (per slot)
class NearbyAgentFeatures:
    """Features for each nearby agent slot.

    Each of the MAX_NEARBY_AGENTS slots contains:
    - dx: relative x position (-1 to 1 normalized)
    - dy: relative y position (-1 to 1 normalized)
    - health: health of agent (0-1 normalized)
    - kin_coef: kinship coefficient (0-1)
    - present: 1 if slot is filled, 0 if empty
    """
    DX = 0
    DY = 1
    HEALTH = 2
    KIN_COEF = 3
    PRESENT = 4
    N_FEATURES = 5
