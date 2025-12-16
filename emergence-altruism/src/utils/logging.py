"""Logging utilities for W&B integration."""

import dataclasses
from typing import Any

import jax.numpy as jnp
import numpy as np

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

from src.config import Config


def setup_wandb(config: Config, run_name: str = None) -> None:
    """Initialize Weights & Biases logging.

    Args:
        config: Training configuration
        run_name: Optional run name
    """
    if not WANDB_AVAILABLE:
        print("W&B not available, skipping logging setup")
        return

    # Convert config to dict
    config_dict = {
        "env": dataclasses.asdict(config.env),
        "kin": dataclasses.asdict(config.kin),
        "training": {
            k: v for k, v in dataclasses.asdict(config.training).items()
            if not k.startswith("_")
        },
        "network": dataclasses.asdict(config.network),
        "seed": config.seed,
    }

    # Create tags
    tags = [
        f"kin_{config.kin.mode}",
        f"n_agents_{config.n_agents}",
        f"n_envs_{config.n_envs}",
    ]

    if config.training.group_reward:
        tags.append("group_reward")

    wandb.init(
        project=config.training.wandb_project,
        entity=config.training.wandb_entity,
        config=config_dict,
        name=run_name,
        tags=tags,
    )


def log_metrics(metrics: dict, step: int) -> None:
    """Log metrics to W&B.

    Args:
        metrics: Dictionary of metrics (can contain JAX arrays)
        step: Training step
    """
    if not WANDB_AVAILABLE:
        return

    # Convert JAX arrays to Python scalars
    clean_metrics = {}
    for key, value in metrics.items():
        if isinstance(value, (jnp.ndarray, np.ndarray)):
            clean_metrics[key] = float(value)
        elif isinstance(value, (int, float)):
            clean_metrics[key] = value

    wandb.log(clean_metrics, step=step)


def log_training_metrics(
    step: int,
    episode_return: float,
    episode_length: float,
    policy_loss: float,
    value_loss: float,
    entropy: float,
    approx_kl: float,
    shares: float,
    sacrifices: float,
    sps: float = None,
) -> None:
    """Log standard training metrics.

    Args:
        step: Training step
        episode_return: Mean episode return
        episode_length: Mean episode length
        policy_loss: Policy loss
        value_loss: Value loss
        entropy: Policy entropy
        approx_kl: Approximate KL divergence
        shares: Total share actions
        sacrifices: Total sacrifice actions
        sps: Steps per second (optional)
    """
    metrics = {
        "train/episode_return": episode_return,
        "train/episode_length": episode_length,
        "train/policy_loss": policy_loss,
        "train/value_loss": value_loss,
        "train/entropy": entropy,
        "train/approx_kl": approx_kl,
        "altruism/shares": shares,
        "altruism/sacrifices": sacrifices,
        "altruism/total": shares + sacrifices,
    }

    if sps is not None:
        metrics["perf/steps_per_second"] = sps

    log_metrics(metrics, step)


def log_altruism_analysis(step: int, analysis: Any) -> None:
    """Log detailed altruism analysis.

    Args:
        step: Training step
        analysis: AltruismAnalysis object
    """
    metrics = {
        "altruism/rate": analysis.altruism_rate,
        "altruism/share_rate": analysis.share_rate,
        "altruism/sacrifice_rate": analysis.sacrifice_rate,
        "altruism/reciprocity": analysis.reciprocity,
        "altruism/kin_preference": analysis.kin_preference,
        "altruism/within_cluster_help": analysis.within_cluster_help,
        "altruism/between_cluster_help": analysis.between_cluster_help,
    }

    log_metrics(metrics, step)


def finish_wandb() -> None:
    """Finish W&B run."""
    if WANDB_AVAILABLE and wandb.run is not None:
        wandb.finish()


class ConsoleLogger:
    """Simple console logger when W&B is not available."""

    def __init__(self, log_freq: int = 10):
        self.log_freq = log_freq

    def log(self, step: int, metrics: dict) -> None:
        """Log metrics to console."""
        if step % self.log_freq != 0:
            return

        # Format metrics
        parts = [f"Step {step:,}"]
        for key, value in metrics.items():
            if isinstance(value, float):
                parts.append(f"{key}={value:.4f}")
            else:
                parts.append(f"{key}={value}")

        print(" | ".join(parts))
