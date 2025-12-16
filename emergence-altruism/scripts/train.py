#!/usr/bin/env python3
"""Main training script with detailed logging."""

import argparse
import time
from datetime import datetime
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from dataclasses import replace
from src.config import Config, EnvConfig, KinConfig, TrainingConfig, NetworkConfig
from src.training.trainer import make_train, RunnerState
from src.training.evaluation import evaluate
from src.utils.logging import setup_wandb, log_training_metrics, finish_wandb, ConsoleLogger
from src.utils.checkpoint import create_checkpoint_manager, save_checkpoint
from src.utils.file_logger import setup_file_logging, save_config_to_json, save_summary


def print_banner():
    """Print startup banner."""
    print("\n" + "=" * 70)
    print("   EMERGENCE OF ALTRUISM - GPU-Native MARL Training")
    print("=" * 70)


def print_config(config: Config):
    """Print configuration summary."""
    print("\n[Configuration]")
    print(f"  Seed:              {config.seed}")
    print(f"\n[Environment]")
    print(f"  Grid size:         {config.env.grid_size}x{config.env.grid_size}")
    print(f"  Agents:            {config.env.n_agents}")
    print(f"  Max steps:         {config.env.max_steps}")
    print(f"  View size:         {config.env.view_size}x{config.env.view_size}")
    print(f"\n[Kin Selection]")
    print(f"  Mode:              {config.kin.mode}")
    if config.kin.mode == "tags":
        print(f"  Tag dim:           {config.kin.tag_dim}")
        print(f"  Tag init:          {config.kin.tag_init}")
        print(f"  Clusters:          {config.kin.n_clusters}")
    print(f"  Kin reward coef:   {config.kin.kin_reward_coef}")
    print(f"\n[Training]")
    print(f"  Parallel envs:     {config.training.n_envs:,}")
    print(f"  Total timesteps:   {config.training.total_timesteps:,}")
    print(f"  Horizon:           {config.training.t_horizon}")
    print(f"  Minibatches:       {config.training.n_minibatches}")
    print(f"  Epochs:            {config.training.n_epochs}")
    print(f"  Learning rate:     {config.training.lr}")
    print(f"  Gamma:             {config.training.gamma}")
    print(f"  GAE lambda:        {config.training.gae_lambda}")
    print(f"  Clip epsilon:      {config.training.clip_eps}")
    print(f"  Entropy coef:      {config.training.ent_coef}")
    print(f"  Value coef:        {config.training.vf_coef}")
    print(f"  Group reward:      {config.training.group_reward}")
    if config.training.group_reward:
        print(f"  Group coef:        {config.training.group_coef}")
    print(f"\n[Scale]")
    print(f"  Updates:           {config.training.num_updates:,}")
    print(f"  Batch size:        {config.training.batch_size:,}")
    print(f"  Steps per update:  {config.training.t_horizon * config.training.n_envs * config.env.n_agents:,}")


def print_progress(update: int, total_updates: int, metrics: dict, elapsed: float, sps: float):
    """Print training progress."""
    pct = 100 * update / total_updates
    bar_len = 30
    filled = int(bar_len * update / total_updates)
    bar = "█" * filled + "░" * (bar_len - filled)

    print(f"\r[{bar}] {pct:5.1f}% | "
          f"Update {update:,}/{total_updates:,} | "
          f"Return: {metrics['episode_return']:7.2f} | "
          f"Shares: {metrics['total_shares']:5.1f} | "
          f"Sacrifices: {metrics['total_sacrifices']:5.1f} | "
          f"SPS: {sps:,.0f} | "
          f"Time: {elapsed:.0f}s", end="", flush=True)


def load_config(config_path: str = None) -> Config:
    """Load configuration from YAML file."""
    if config_path is None:
        return Config()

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
    parser = argparse.ArgumentParser(description="Train altruism MARL")
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--n_envs", type=int, default=None, help="Number of parallel envs")
    parser.add_argument("--total_timesteps", type=int, default=None, help="Total timesteps")
    parser.add_argument("--wandb", action="store_true", help="Enable W&B logging")
    parser.add_argument("--run_name", type=str, default=None, help="W&B run name")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints", help="Checkpoint dir")
    parser.add_argument("--kin_mode", type=str, default=None, help="Kin mode: none/tags/groups")
    parser.add_argument("--kin_coef", type=float, default=None, help="Kin reward coefficient")
    parser.add_argument("--log_dir", type=str, default="logs", help="Directory for log files")
    parser.add_argument("--no_log_file", action="store_true", help="Disable file logging")
    args = parser.parse_args()

    # Setup run name early (before config load so we can log everything)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_name = args.run_name or f"run_{timestamp}"

    # Setup file logging (before any output)
    file_logger = None
    if not args.no_log_file:
        file_logger = setup_file_logging(args.log_dir, run_name)

    print_banner()

    # Load config
    config = load_config(args.config)

    # Override with CLI args (frozen dataclasses - use replace)
    if args.seed is not None:
        config = replace(config, seed=args.seed)
    if args.n_envs is not None:
        config = replace(config, training=replace(config.training, n_envs=args.n_envs))
    if args.total_timesteps is not None:
        config = replace(config, training=replace(config.training, total_timesteps=args.total_timesteps))
    if args.kin_mode is not None:
        config = replace(config, kin=replace(config.kin, mode=args.kin_mode))
    if args.kin_coef is not None:
        config = replace(config, kin=replace(config.kin, kin_reward_coef=args.kin_coef))

    # Print config summary
    print_config(config)

    # Save config to log dir
    if not args.no_log_file:
        save_config_to_json(config, args.log_dir, run_name)
        print(f"  Log directory:     {args.log_dir}/")

    # Device info
    print(f"\n[Device]")
    devices = jax.devices()
    print(f"  JAX devices:       {devices}")
    if devices[0].platform == "gpu":
        print(f"  GPU detected - training will be fast!")
    else:
        print(f"  CPU only - consider using GPU for faster training")

    # Setup logging
    if args.wandb:
        print(f"\n[Logging]")
        print(f"  W&B enabled")
        setup_wandb(config, run_name=args.run_name)

    # Setup checkpointing - use run_name subfolder
    checkpoint_path = f"{args.checkpoint_dir}/{run_name}"
    checkpoint_manager = create_checkpoint_manager(checkpoint_path)
    print(f"  Checkpoints:       {checkpoint_path}/")

    # Create training function - use iterative version with progress
    print(f"\n[Compilation]")
    print(f"  JIT compiling training step...")

    # Chunked training with progress
    from src.training.trainer import train_step
    from src.env.core import AltruismEnv
    from src.agents.networks import PolicyNetworkSimple, init_network_params
    from src.agents.ppo import create_train_state

    # Initialize
    env = AltruismEnv(config)
    network = PolicyNetworkSimple(
        n_actions=config.network.n_actions,
        hidden_dim=config.network.hidden_dim,
    )

    key = jax.random.PRNGKey(config.seed)
    key, init_key, env_key = jax.random.split(key, 3)

    params = init_network_params(network, init_key, env.obs_shape)
    train_state = create_train_state(params, config.training)

    env_keys = jax.random.split(env_key, config.n_envs)
    env_states = jax.vmap(env.reset)(env_keys)
    obs = jax.vmap(env.get_obs)(env_states)

    runner_state = RunnerState(
        train_state=train_state,
        env_state=env_states,
        obs=obs,
        key=key,
        step=jnp.array(0),
    )

    # Create chunked training function (runs CHUNK_SIZE updates at once)
    CHUNK_SIZE = 50  # Updates per chunk

    @jax.jit
    def train_chunk(runner_state):
        """Run CHUNK_SIZE updates in one JIT call."""
        def body_fn(rs, _):
            new_rs, metrics = train_step(rs, config)
            return new_rs, metrics

        final_rs, all_metrics = jax.lax.scan(
            body_fn,
            runner_state,
            None,
            length=CHUNK_SIZE,
        )
        return final_rs, all_metrics

    # Warm-up compilation
    start_compile = time.time()
    print(f"  Running warm-up compilation...")
    _ = train_chunk(runner_state)
    jax.block_until_ready(_)
    compile_time = time.time() - start_compile
    print(f"  Compilation time:  {compile_time:.2f}s")

    # Training with progress
    print(f"\n[Training]")
    print(f"  Started at:        {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    num_updates = config.training.num_updates
    num_chunks = (num_updates + CHUNK_SIZE - 1) // CHUNK_SIZE

    start_train = time.time()
    all_returns = []
    all_shares = []
    all_sacrifices = []
    all_policy_loss = []
    all_value_loss = []
    all_entropy = []
    all_approx_kl = []
    all_kin_help = []
    all_nonkin_help = []

    for chunk_idx in range(num_chunks):
        runner_state, chunk_metrics = train_chunk(runner_state)

        # Sync only once per chunk
        returns = float(chunk_metrics['episode_return'].mean())
        shares = float(chunk_metrics['total_shares'].mean())
        sacrifices = float(chunk_metrics['total_sacrifices'].mean())
        kin_help = float(chunk_metrics['total_kin_help'].mean())
        nonkin_help = float(chunk_metrics['total_nonkin_help'].mean())

        all_returns.extend(chunk_metrics['episode_return'].tolist())
        all_shares.extend(chunk_metrics['total_shares'].tolist())
        all_sacrifices.extend(chunk_metrics['total_sacrifices'].tolist())
        all_policy_loss.extend(chunk_metrics['policy_loss'].tolist())
        all_value_loss.extend(chunk_metrics['value_loss'].tolist())
        all_entropy.extend(chunk_metrics['entropy'].tolist())
        all_approx_kl.extend(chunk_metrics['approx_kl'].tolist())
        all_kin_help.extend(chunk_metrics['total_kin_help'].tolist())
        all_nonkin_help.extend(chunk_metrics['total_nonkin_help'].tolist())

        updates_done = min((chunk_idx + 1) * CHUNK_SIZE, num_updates)
        elapsed = time.time() - start_train
        sps_current = (updates_done * config.training.t_horizon * config.n_envs * config.n_agents) / elapsed

        pct = 100 * updates_done / num_updates
        print(f"\r  [{chunk_idx+1}/{num_chunks}] {pct:5.1f}% | "
              f"return={returns:7.1f} | kin={kin_help:5.1f} | nonkin={nonkin_help:5.1f} | "
              f"SPS={sps_current:,.0f}", end="", flush=True)

    print()  # newline after progress

    # Create metrics object for compatibility
    class MetricsCompat:
        def __init__(self):
            self.episode_return = np.array(all_returns)
            self.episode_length = np.full(len(all_returns), config.training.t_horizon)
            self.total_shares = np.array(all_shares)
            self.total_sacrifices = np.array(all_sacrifices)
            self.policy_loss = np.array(all_policy_loss)
            self.value_loss = np.array(all_value_loss)
            self.entropy = np.array(all_entropy)
            self.approx_kl = np.array(all_approx_kl)
            self.total_kin_help = np.array(all_kin_help)
            self.total_nonkin_help = np.array(all_nonkin_help)

    final_state = runner_state
    metrics = MetricsCompat()

    train_time = time.time() - start_train

    # Calculate statistics
    total_steps = (
        config.training.num_updates *
        config.training.t_horizon *
        config.n_envs *
        config.n_agents
    )
    sps = total_steps / train_time

    # Results
    print("\n" + "=" * 70)
    print("                        TRAINING COMPLETED")
    print("=" * 70)

    print(f"\n[Performance]")
    print(f"  Training time:     {train_time:.2f}s ({train_time/60:.1f} min)")
    print(f"  Total steps:       {total_steps:,}")
    print(f"  Steps per second:  {sps:,.0f}")

    print(f"\n[Final Metrics]")
    print(f"  Episode return:    {float(metrics.episode_return[-1]):.3f}")
    print(f"  Policy loss:       {float(metrics.policy_loss[-1]):.4f}")
    print(f"  Value loss:        {float(metrics.value_loss[-1]):.4f}")
    print(f"  Entropy:           {float(metrics.entropy[-1]):.4f}")

    print(f"\n[Altruism Metrics]")
    print(f"  Total shares:      {float(metrics.total_shares[-1]):.1f}")
    print(f"  Total sacrifices:  {float(metrics.total_sacrifices[-1]):.1f}")
    total_altruistic = float(metrics.total_shares[-1]) + float(metrics.total_sacrifices[-1])
    print(f"  Total altruistic:  {total_altruistic:.1f}")
    print(f"\n[Kin vs Non-Kin Help]")
    kin_help_final = float(metrics.total_kin_help[-1])
    nonkin_help_final = float(metrics.total_nonkin_help[-1])
    print(f"  Kin help:          {kin_help_final:.1f}")
    print(f"  Non-kin help:      {nonkin_help_final:.1f}")
    if kin_help_final + nonkin_help_final > 0:
        kin_ratio = kin_help_final / (kin_help_final + nonkin_help_final) * 100
        print(f"  Kin preference:    {kin_ratio:.1f}% (higher = more help to kin)")

    # Training curve summary
    returns = np.array(metrics.episode_return)
    print(f"\n[Training Progress]")
    print(f"  Start return:      {returns[0]:.3f}")
    print(f"  Max return:        {returns.max():.3f}")
    print(f"  Final return:      {returns[-1]:.3f}")

    # Save final checkpoint
    save_checkpoint(
        checkpoint_manager,
        config.training.num_updates,
        final_state.train_state.params,
        config,
    )
    print(f"\n[Checkpoint]")
    print(f"  Saved to:          {checkpoint_path}/")

    # Save all metrics for later analysis
    results_dir = Path(args.checkpoint_dir) / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = results_dir / f"{run_name}_metrics.npz"

    np.savez(
        metrics_file,
        # Training curves
        episode_return=np.array(metrics.episode_return),
        episode_length=np.array(metrics.episode_length),
        total_shares=np.array(metrics.total_shares),
        total_sacrifices=np.array(metrics.total_sacrifices),
        total_kin_help=np.array(metrics.total_kin_help),
        total_nonkin_help=np.array(metrics.total_nonkin_help),
        policy_loss=np.array(metrics.policy_loss),
        value_loss=np.array(metrics.value_loss),
        entropy=np.array(metrics.entropy),
        approx_kl=np.array(metrics.approx_kl),
        # Config
        seed=config.seed,
        n_envs=config.n_envs,
        n_agents=config.n_agents,
        total_timesteps=config.training.total_timesteps,
        kin_mode=config.kin.mode,
        kin_reward_coef=config.kin.kin_reward_coef,
        # Performance
        train_time=train_time,
        steps_per_second=sps,
    )
    print(f"\n[Metrics]")
    print(f"  Saved to:          {metrics_file}")

    # Run evaluation
    print(f"\n[Evaluation]")
    print(f"  Running 10 deterministic episodes...")
    eval_metrics = evaluate(
        final_state.train_state.params,
        config,
        n_episodes=10,
        key=jax.random.PRNGKey(config.seed + 100),
    )

    print(f"  Episode return:    {eval_metrics.episode_return:.2f}")
    print(f"  Episode length:    {eval_metrics.episode_length:.1f}")
    print(f"  Altruism rate:     {eval_metrics.altruism_rate:.4f} ({eval_metrics.altruism_rate*100:.2f}%)")
    print(f"  Survival rate:     {eval_metrics.survival_rate:.2%}")

    # Save evaluation results
    eval_file = results_dir / f"{run_name}_eval.npz"
    np.savez(
        eval_file,
        episode_return=float(eval_metrics.episode_return),
        episode_length=float(eval_metrics.episode_length),
        altruism_rate=float(eval_metrics.altruism_rate),
        survival_rate=float(eval_metrics.survival_rate),
    )
    print(f"  Eval saved to:     {eval_file}")

    # Save summary to log dir
    if not args.no_log_file:
        save_summary(metrics, config, train_time, args.log_dir, run_name)

    # Finish logging
    if args.wandb:
        finish_wandb()
        print(f"\n[W&B]")
        print(f"  Run finished and synced")

    print("\n" + "=" * 70)
    print(f"  Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70 + "\n")

    # Close file logger
    if file_logger is not None:
        print(f"  Log saved to: {file_logger.log_file}")
        file_logger.close()

    return final_state, metrics


if __name__ == "__main__":
    main()
