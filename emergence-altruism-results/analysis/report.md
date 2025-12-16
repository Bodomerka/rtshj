# Emergence of Altruism: Training Report

Generated from 5 training run(s)

## Results Summary

| Run | Kin Mode | Kin Coef | Final Return | Altruism Rate | Survival Rate | SPS |
|-----|----------|----------|--------------|---------------|---------------|-----|
| baseline_no_kin | none | 0.00 | 14.1 | 0.0% | 100.0% | 8,630,301 |
| kin_tags_0.25 | tags | 0.25 | 197.2 | 100.0% | 100.0% | 8,569,494 |
| kin_tags_0.5 | tags | 0.50 | 375.6 | 100.0% | 100.0% | 8,564,831 |
| kin_tags_0.75 | tags | 0.75 | 558.0 | 100.0% | 100.0% | 8,566,836 |
| kin_tags_1.0 | tags | 1.00 | 741.0 | 100.0% | 100.0% | 8,563,369 |


## Detailed Results

### baseline_no_kin

**Configuration:**
- Seed: 42
- Environments: 1024
- Agents: 8
- Total Timesteps: 10,000,000
- Kin Mode: none
- Kin Coefficient: 0.0

**Training Statistics:**
- Initial Return: 40.62
- Final Return: 14.11
- Max Return: 40.62
- Training Time: 9.2s
- Steps/Second: 8,630,301

**Altruism Statistics:**
- Final Shares: 0.0
- Final Sacrifices: 0.0
- Total Altruistic Actions: 0.0

**Evaluation (10 episodes):**
- Episode Return: 75.32
- Altruism Rate: 0.00%
- Survival Rate: 100.00%

---

### kin_tags_0.25

**Configuration:**
- Seed: 42
- Environments: 1024
- Agents: 8
- Total Timesteps: 10,000,000
- Kin Mode: tags
- Kin Coefficient: 0.25

**Training Statistics:**
- Initial Return: 85.13
- Final Return: 197.21
- Max Return: 231.55
- Training Time: 9.3s
- Steps/Second: 8,569,494

**Altruism Statistics:**
- Final Shares: 1821.5
- Final Sacrifices: 0.3
- Total Altruistic Actions: 1821.8

**Evaluation (10 episodes):**
- Episode Return: 795.62
- Altruism Rate: 100.00%
- Survival Rate: 100.00%

---

### kin_tags_0.5

**Configuration:**
- Seed: 42
- Environments: 1024
- Agents: 8
- Total Timesteps: 10,000,000
- Kin Mode: tags
- Kin Coefficient: 0.5

**Training Statistics:**
- Initial Return: 129.62
- Final Return: 375.61
- Max Return: 415.86
- Training Time: 9.3s
- Steps/Second: 8,564,831

**Altruism Statistics:**
- Final Shares: 1823.3
- Final Sacrifices: 0.4
- Total Altruistic Actions: 1823.6

**Evaluation (10 episodes):**
- Episode Return: 1551.23
- Altruism Rate: 100.00%
- Survival Rate: 100.00%

---

### kin_tags_0.75

**Configuration:**
- Seed: 42
- Environments: 1024
- Agents: 8
- Total Timesteps: 10,000,000
- Kin Mode: tags
- Kin Coefficient: 0.75

**Training Statistics:**
- Initial Return: 174.10
- Final Return: 558.00
- Max Return: 597.30
- Training Time: 9.3s
- Steps/Second: 8,566,836

**Altruism Statistics:**
- Final Shares: 1823.2
- Final Sacrifices: 0.5
- Total Altruistic Actions: 1823.6

**Evaluation (10 episodes):**
- Episode Return: 2306.80
- Altruism Rate: 100.00%
- Survival Rate: 100.00%

---

### kin_tags_1.0

**Configuration:**
- Seed: 42
- Environments: 1024
- Agents: 8
- Total Timesteps: 10,000,000
- Kin Mode: tags
- Kin Coefficient: 1.0

**Training Statistics:**
- Initial Return: 218.58
- Final Return: 741.05
- Max Return: 778.85
- Training Time: 9.3s
- Steps/Second: 8,563,369

**Altruism Statistics:**
- Final Shares: 1822.7
- Final Sacrifices: 0.8
- Total Altruistic Actions: 1823.4

**Evaluation (10 episodes):**
- Episode Return: 3062.46
- Altruism Rate: 100.00%
- Survival Rate: 100.00%

---
