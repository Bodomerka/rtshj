#!/usr/bin/env python3
"""Evaluation script for trained models."""

import argparse

import jax
import yaml

from src.config import Config, EnvConfig, KinConfig, TrainingConfig, NetworkConfig
from src.training.evaluation import evaluate
from src.utils.checkpoint import load_params
from src.metrics.altruism import analyze_altruism_patterns


def load_config(config_path: str) -> Config:
    """Load configuration from YAML file."""
    with open(config_path) as f:
        cfg_dict = yaml.safe_load(f)

    return Config(
        env=EnvConfig(**cfg_dict.get("env", {})),
        kin=KinConfig(**cfg_dict.get("kin", {})),
        training=TrainingConfig(**cfg_dict.get("training", {})),
        network=NetworkConfig(**cfg_dict.get("network", {})),
        seed=cfg_dict.get("seed", 42),
    )


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained model")
    parser.add_argument("--checkpoint_dir", type=str, required=True, help="Checkpoint directory")
    parser.add_argument("--config", type=str, required=True, help="Config file path")
    parser.add_argument("--step", type=int, default=None, help="Checkpoint step (default: latest)")
    parser.add_argument("--n_episodes", type=int, default=100, help="Number of eval episodes")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    args = parser.parse_args()

    # Load config and params
    config = load_config(args.config)
    params = load_params(args.checkpoint_dir, step=args.step)

    print("=" * 60)
    print(f"Evaluating checkpoint from {args.checkpoint_dir}")
    print(f"  Kin mode: {config.kin.mode}")
    print(f"  N episodes: {args.n_episodes}")
    print("=" * 60)

    # Run evaluation
    key = jax.random.PRNGKey(args.seed)
    metrics = evaluate(params, config, n_episodes=args.n_episodes, key=key)

    print("\nResults:")
    print(f"  Episode return: {metrics.episode_return:.2f} +/- ???")
    print(f"  Episode length: {metrics.episode_length:.1f}")
    print(f"  Total shares: {metrics.total_shares:.1f}")
    print(f"  Total sacrifices: {metrics.total_sacrifices:.1f}")
    print(f"  Altruism rate: {metrics.altruism_rate:.4f}")
    print(f"  Survival rate: {metrics.survival_rate:.2%}")

    return metrics


if __name__ == "__main__":
    main()
