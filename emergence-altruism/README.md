# Emergence of Altruism: GPU-Native MARL Framework

A fully GPU-accelerated multi-agent reinforcement learning framework for studying emergent altruistic behavior using JAX.

## Key Features

- **Zero Python loops in hot path** - entire training loop runs on GPU via `jax.lax.scan`
- **Vectorized across environments and agents** - double `vmap` for massive parallelization
- **Genetic tags for kin selection** - configurable relatedness mechanisms
- **Pure JAX environment** - JIT-compilable, no CPU synchronization

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         GPU (jitted)                            │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │  vmap over N_ENVS                                         │  │
│  │  ┌─────────────────────────────────────────────────────┐  │  │
│  │  │  vmap over N_AGENTS                                 │  │  │
│  │  │  obs_grid ─→ CNN ─┐                                 │  │  │
│  │  │  obs_self ────────┼─→ concat ─→ MLP ─→ (π, V)       │  │  │
│  │  │  genetic_tag ─────┘                                 │  │  │
│  │  └─────────────────────────────────────────────────────┘  │  │
│  │                         ↓                                 │  │
│  │           Environment Step (pure JAX)                     │  │
│  └───────────────────────────────────────────────────────────┘  │
│                         ↓                                       │
│            lax.scan over T_HORIZON                              │
└─────────────────────────────────────────────────────────────────┘
```

## Installation

### Using Conda (Recommended)

```bash
conda env create -f environment.yml
conda activate altruism-marl
pip install -e .
```

### Using pip

```bash
pip install -e ".[dev]"
```

### Verify Installation

```bash
python -c "import jax; print(f'JAX devices: {jax.devices()}')"
python -c "from src.env import AltruismEnv; print('Environment OK')"
```

## Quick Start

### Training

```bash
# Default configuration
python scripts/train.py

# With specific config
python scripts/train.py --config config/experiments/kin_clusters.yaml

# With W&B logging
python scripts/train.py --config config/default.yaml --wandb

# Override parameters
python scripts/train.py --n_envs 512 --total_timesteps 10000000
```

### Evaluation

```bash
python scripts/eval.py \
    --checkpoint_dir checkpoints \
    --config config/default.yaml \
    --n_episodes 100
```

### Visualization

```bash
python scripts/visualize.py \
    --checkpoint_dir checkpoints \
    --config config/default.yaml \
    --output videos/episode.mp4
```

## Experiments

| Config | Kin Mode | Description |
|--------|----------|-------------|
| `baseline.yaml` | none | No kin selection, baseline altruism |
| `kin_clusters.yaml` | tags/clusters | 2 clusters, within-cluster helping |
| `kin_families.yaml` | tags/families | Hierarchical family structure |
| `kin_groups.yaml` | groups | Hard group assignment |
| `group_reward.yaml` | none | Group reward shaping |

Run all experiments:

```bash
for exp in baseline kin_clusters kin_families kin_groups group_reward; do
    python scripts/train.py \
        --config config/experiments/${exp}.yaml \
        --wandb \
        --run_name ${exp}
done
```

## Configuration

Key parameters in `config/default.yaml`:

```yaml
env:
  grid_size: 16
  n_agents: 8
  max_steps: 500

kin:
  mode: "tags"        # none, tags, groups
  tag_init: "clusters"
  n_clusters: 2
  kin_coef: 0.5

training:
  n_envs: 1024
  total_timesteps: 50000000
  t_horizon: 128
  lr: 3e-4
```

## Actions

| ID | Action | Description |
|----|--------|-------------|
| 0 | NOOP | Do nothing |
| 1-4 | MOVE | Move up/down/left/right |
| 5 | HARVEST | Collect resource at current cell |
| 6 | SHARE | Transfer 1 resource to nearest agent |
| 7 | SACRIFICE | Lose 1 HP, nearest agent gains 2 HP |

## Metrics

- **altruism_rate**: (shares + sacrifices) / total_actions
- **kin_preference**: help_to_kin / help_to_non_kin
- **reciprocity**: correlation(help_given, help_received)
- **survival_rate**: fraction of agents alive at episode end

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_env.py -v

# Run performance tests
pytest tests/test_training.py -v -m slow
```

## Project Structure

```
emergence-altruism/
├── config/
│   ├── default.yaml
│   └── experiments/
├── src/
│   ├── env/
│   │   ├── core.py      # Environment (reset, step)
│   │   └── kin.py       # Genetic tags, kin matrix
│   ├── agents/
│   │   ├── networks.py  # Policy network
│   │   └── ppo.py       # PPO algorithm
│   ├── training/
│   │   ├── trainer.py   # Main training loop
│   │   └── evaluation.py
│   ├── metrics/
│   │   └── altruism.py  # Altruism-specific metrics
│   └── utils/
│       ├── logging.py   # W&B integration
│       └── checkpoint.py
├── scripts/
│   ├── train.py
│   ├── eval.py
│   └── visualize.py
└── tests/
```

## Performance

Target: >30,000 steps/second on RTX 3060

Actual performance depends on:
- `n_envs`: More environments = better GPU utilization
- `n_agents`: More agents per env = more parallelism
- Network size: Smaller = faster

## License

MIT

## Citation

```bibtex
@software{emergence_altruism,
  title={Emergence of Altruism: GPU-Native MARL Framework},
  year={2024},
  url={https://github.com/...}
}
```
