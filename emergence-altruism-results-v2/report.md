# Emergence of Altruism: Training Report

Generated from 5 training run(s)

## Results Summary

| Run | Kin Mode | Kin Coef | Final Return | Altruism Rate | Survival Rate | SPS |
|-----|----------|----------|--------------|---------------|---------------|-----|
| kin_tags_0.25 | tags | 0.25 | 207.5 | 100.0% | 0.0% | 8,642,135 |
| kin_tags_0.5 | tags | 0.50 | 377.5 | 100.0% | 0.0% | 8,648,582 |
| kin_tags_0.75 | tags | 0.75 | 557.0 | 100.0% | 0.0% | 8,636,059 |
| kin_tags_1.0 | tags | 1.00 | 741.9 | 100.0% | 0.0% | 8,638,863 |
| baseline_no_kin | none | 0.00 | 15.2 | 0.0% | 0.0% | 8,716,921 |


## Detailed Results

### kin_tags_0.25

**Configuration:**
- Seed: 42
- Environments: 1024
- Agents: 8
- Total Timesteps: 100,000,000
- Kin Mode: tags
- Kin Coefficient: 0.25

**Training Statistics:**
- Initial Return: 85.13
- Final Return: 207.54
- Max Return: 255.95
- Training Time: 92.5s
- Steps/Second: 8,642,135

**Altruism Statistics:**
- Final Shares: 3799.3
- Final Sacrifices: 7.1
- Total Altruistic Actions: 3806.5

**Evaluation (10 episodes):**
- Episode Return: 7636.03
- Altruism Rate: 100.00%
- Survival Rate: 0.00%

---

### kin_tags_0.5

**Configuration:**
- Seed: 42
- Environments: 1024
- Agents: 8
- Total Timesteps: 100,000,000
- Kin Mode: tags
- Kin Coefficient: 0.5

**Training Statistics:**
- Initial Return: 129.62
- Final Return: 377.47
- Max Return: 443.95
- Training Time: 92.4s
- Steps/Second: 8,648,582

**Altruism Statistics:**
- Final Shares: 4102.0
- Final Sacrifices: 0.5
- Total Altruistic Actions: 4102.5

**Evaluation (10 episodes):**
- Episode Return: 15192.15
- Altruism Rate: 100.00%
- Survival Rate: 0.00%

---

### kin_tags_0.75

**Configuration:**
- Seed: 42
- Environments: 1024
- Agents: 8
- Total Timesteps: 100,000,000
- Kin Mode: tags
- Kin Coefficient: 0.75

**Training Statistics:**
- Initial Return: 174.10
- Final Return: 556.96
- Max Return: 630.83
- Training Time: 92.5s
- Steps/Second: 8,636,059

**Altruism Statistics:**
- Final Shares: 3965.4
- Final Sacrifices: 0.8
- Total Altruistic Actions: 3966.2

**Evaluation (10 episodes):**
- Episode Return: 22748.59
- Altruism Rate: 100.00%
- Survival Rate: 0.00%

---

### kin_tags_1.0

**Configuration:**
- Seed: 42
- Environments: 1024
- Agents: 8
- Total Timesteps: 100,000,000
- Kin Mode: tags
- Kin Coefficient: 1.0

**Training Statistics:**
- Initial Return: 218.58
- Final Return: 741.91
- Max Return: 825.61
- Training Time: 92.5s
- Steps/Second: 8,638,863

**Altruism Statistics:**
- Final Shares: 4104.4
- Final Sacrifices: 5.0
- Total Altruistic Actions: 4109.4

**Evaluation (10 episodes):**
- Episode Return: 30304.39
- Altruism Rate: 100.00%
- Survival Rate: 0.00%

---

### baseline_no_kin

**Configuration:**
- Seed: 42
- Environments: 1024
- Agents: 8
- Total Timesteps: 100,000,000
- Kin Mode: none
- Kin Coefficient: 0.0

**Training Statistics:**
- Initial Return: 40.62
- Final Return: 15.24
- Max Return: 40.62
- Training Time: 91.7s
- Steps/Second: 8,716,921

**Altruism Statistics:**
- Final Shares: 0.0
- Final Sacrifices: 0.0
- Total Altruistic Actions: 0.0

**Evaluation (10 episodes):**
- Episode Return: 889.37
- Altruism Rate: 0.00%
- Survival Rate: 0.00%

---
