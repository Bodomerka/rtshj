"""File logging utilities for saving all training output."""

import sys
import json
from datetime import datetime
from pathlib import Path
from dataclasses import asdict
from typing import TextIO


class TeeLogger:
    """Logger that writes to both stdout and file simultaneously."""

    def __init__(self, log_file: Path | str):
        self.log_file = Path(log_file)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self.file: TextIO = open(self.log_file, 'w', encoding='utf-8')
        self.stdout = sys.stdout
        self.start_time = datetime.now()

        # Write header
        header = f"""
================================================================================
  TRAINING LOG
  Started: {self.start_time.strftime('%Y-%m-%d %H:%M:%S')}
  Log file: {self.log_file}
================================================================================

"""
        self.file.write(header)
        self.file.flush()

    def write(self, msg: str):
        """Write to both stdout and file."""
        self.stdout.write(msg)
        self.file.write(msg)
        # Flush periodically to ensure logs are saved
        if '\n' in msg:
            self.file.flush()

    def flush(self):
        """Flush both streams."""
        self.stdout.flush()
        self.file.flush()

    def close(self):
        """Close file and restore stdout."""
        duration = datetime.now() - self.start_time
        footer = f"""

================================================================================
  LOG COMPLETED
  Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
  Duration: {duration}
================================================================================
"""
        self.file.write(footer)
        self.file.flush()
        self.file.close()
        sys.stdout = self.stdout


def setup_file_logging(log_dir: str | Path, run_name: str) -> TeeLogger:
    """Setup file logging for training.

    Args:
        log_dir: Directory for log files
        run_name: Name of the run

    Returns:
        TeeLogger instance (call .close() when done)
    """
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = log_dir / f"{run_name}_{timestamp}.log"

    logger = TeeLogger(log_file)
    sys.stdout = logger

    return logger


def save_config_to_json(config, log_dir: str | Path, run_name: str):
    """Save configuration to JSON file.

    Args:
        config: Config dataclass
        log_dir: Directory for log files
        run_name: Name of the run
    """
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    # Convert config to dict
    config_dict = {
        "seed": config.seed,
        "env": asdict(config.env),
        "kin": asdict(config.kin),
        "training": {
            k: v for k, v in asdict(config.training).items()
            if not k.startswith('_')  # Skip properties
        },
        "network": {
            k: v for k, v in asdict(config.network).items()
            if not k.startswith('_')
        },
    }

    config_file = log_dir / f"{run_name}_config.json"
    with open(config_file, 'w') as f:
        json.dump(config_dict, f, indent=2, default=str)

    print(f"  Config saved to: {config_file}")
    return config_file


def save_summary(metrics, config, train_time: float, log_dir: str | Path, run_name: str):
    """Save final training summary to JSON.

    Args:
        metrics: Training metrics
        config: Configuration
        train_time: Training duration in seconds
        log_dir: Log directory
        run_name: Run name
    """
    import numpy as np

    log_dir = Path(log_dir)

    # Calculate derived metrics
    total_steps = (
        config.training.num_updates *
        config.training.t_horizon *
        config.n_envs *
        config.n_agents
    )

    kin_help_final = float(metrics.total_kin_help[-1])
    nonkin_help_final = float(metrics.total_nonkin_help[-1])
    total_help = kin_help_final + nonkin_help_final
    kin_preference = (kin_help_final / total_help * 100) if total_help > 0 else 0

    summary = {
        "run_name": run_name,
        "timestamp": datetime.now().isoformat(),
        "config": {
            "seed": config.seed,
            "kin_mode": config.kin.mode,
            "kin_reward_coef": config.kin.kin_reward_coef,
            "n_envs": config.n_envs,
            "n_agents": config.n_agents,
            "total_timesteps": config.training.total_timesteps,
        },
        "performance": {
            "train_time_seconds": train_time,
            "train_time_minutes": train_time / 60,
            "total_steps": total_steps,
            "steps_per_second": total_steps / train_time,
        },
        "final_metrics": {
            "episode_return": float(metrics.episode_return[-1]),
            "total_shares": float(metrics.total_shares[-1]),
            "total_sacrifices": float(metrics.total_sacrifices[-1]),
            "total_altruistic": float(metrics.total_shares[-1]) + float(metrics.total_sacrifices[-1]),
            "kin_help": kin_help_final,
            "nonkin_help": nonkin_help_final,
            "kin_preference_percent": kin_preference,
            "policy_loss": float(metrics.policy_loss[-1]),
            "value_loss": float(metrics.value_loss[-1]),
            "entropy": float(metrics.entropy[-1]),
        },
        "training_curve": {
            "start_return": float(metrics.episode_return[0]),
            "max_return": float(np.max(metrics.episode_return)),
            "final_return": float(metrics.episode_return[-1]),
        },
    }

    summary_file = log_dir / f"{run_name}_summary.json"
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"  Summary saved to: {summary_file}")
    return summary_file
