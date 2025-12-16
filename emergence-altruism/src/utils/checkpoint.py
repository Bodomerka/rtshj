"""Checkpointing utilities using Orbax."""

import os
from pathlib import Path
from typing import Any

import jax
import orbax.checkpoint as ocp

from src.config import Config


def create_checkpoint_manager(
    checkpoint_dir: str,
    max_to_keep: int = 5,
) -> ocp.CheckpointManager:
    """Create an Orbax checkpoint manager.

    Args:
        checkpoint_dir: Directory to save checkpoints
        max_to_keep: Maximum number of checkpoints to keep

    Returns:
        CheckpointManager instance
    """
    # Convert to absolute path (required by Orbax)
    checkpoint_path = Path(checkpoint_dir).resolve()
    checkpoint_path.mkdir(parents=True, exist_ok=True)

    options = ocp.CheckpointManagerOptions(
        max_to_keep=max_to_keep,
        save_interval_steps=1,
    )

    return ocp.CheckpointManager(
        str(checkpoint_path),
        ocp.PyTreeCheckpointer(),
        options=options,
    )


def save_checkpoint(
    checkpoint_manager: ocp.CheckpointManager,
    step: int,
    params: dict,
    config: Config = None,
) -> None:
    """Save a checkpoint.

    Args:
        checkpoint_manager: Orbax checkpoint manager
        step: Training step
        params: Model parameters
        config: Optional config to save
    """
    state = {"params": params}
    if config is not None:
        # Store config as metadata (will be serialized)
        state["config_seed"] = config.seed

    checkpoint_manager.save(step, state)


def load_checkpoint(
    checkpoint_manager: ocp.CheckpointManager,
    step: int = None,
) -> dict:
    """Load a checkpoint.

    Args:
        checkpoint_manager: Orbax checkpoint manager
        step: Step to load (None for latest)

    Returns:
        Checkpoint state dictionary
    """
    if step is None:
        step = checkpoint_manager.latest_step()

    if step is None:
        raise ValueError("No checkpoints found")

    return checkpoint_manager.restore(step)


def load_params(checkpoint_dir: str, step: int = None) -> dict:
    """Convenience function to load just the parameters.

    Args:
        checkpoint_dir: Directory containing checkpoints
        step: Step to load (None for latest)

    Returns:
        Model parameters
    """
    manager = create_checkpoint_manager(checkpoint_dir)
    state = load_checkpoint(manager, step)
    return state["params"]


def list_checkpoints(checkpoint_dir: str) -> list[int]:
    """List available checkpoint steps.

    Args:
        checkpoint_dir: Directory containing checkpoints

    Returns:
        List of available steps
    """
    manager = create_checkpoint_manager(checkpoint_dir)
    return manager.all_steps()
