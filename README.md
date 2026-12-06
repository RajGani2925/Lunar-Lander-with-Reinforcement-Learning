# LunarLander: Reward Design, Time Penalties & Reward Hacking

An experimental reinforcement-learning project using **Gymnasium's `LunarLander-v3`** environment and **Proximal Policy Optimization (PPO)** from Stable-Baselines3. The project investigates how changing the reward function affects an agent's landing behaviour, with an initial focus on time penalties and a planned extension into reward hacking and reward correction.

> **Project idea credit:** This project is based on an idea by [Hari Ganesh (@hariganesh24)](https://www.linkedin.com/in/hariganesh24/). Please see the acknowledgements below.

## Project objective

The goal is not simply to train an agent that earns a high reward. It is to investigate whether the reward function encourages the behaviour we actually want: a successful, accurate, controlled and reasonably efficient landing.

The project is organised as a sequence of experiments:

1. Train a baseline PPO agent using the environment's original reward.
2. Add different per-step time penalties and compare the resulting agents.
3. Investigate reward hacking by deliberately creating an incomplete reward function.
4. Correct the reward design to better align the agent's incentives with safe and successful landings.
5. Compare the approaches using independent evaluation metrics.

Experiments 1 and 2 have been implemented. Reward hacking and reward correction are planned next stages, not completed results.

## Environment and algorithm

- **Environment:** Gymnasium `LunarLander-v3`
- **Algorithm:** PPO (Proximal Policy Optimization)
- **Library:** Stable-Baselines3
- **Policy:** `MlpPolicy`
- **Training budget:** 1,000,000 timesteps per time-penalty model
- **Evaluation policy:** deterministic action selection (`deterministic=True`)
- **Evaluation seeds:** 1000 onward, reused across models for a fairer comparison

## Experiment 1: Baseline PPO agent

A PPO agent is trained on the unmodified LunarLander reward function. This model is the reference point for later experiments.

Model file: `lunar_lander_ppo.zip`

## Experiment 2: Time-penalty reward shaping

A custom Gymnasium `RewardWrapper` subtracts a fixed penalty from each environment-step reward:

\[
r_t^{\text{modified}} = r_t^{\text{original}} - \lambda
\]

Three values of \(\lambda\) were explored:

| Model | Per-step penalty | Model file |
|---|---:|---|
| Baseline | 0.00 | `lunar_lander_ppo.zip` |
| Penalty 0.01 | 0.01 | `lunar_lander_penalty_0.01.zip` |
| Penalty 0.03 | 0.03 | `lunar_lander_penalty_0.03.zip` |
| Penalty 0.05 | 0.05 | `lunar_lander_penalty_0.05.zip` |

The intention is to test whether penalising each additional step encourages faster completion. It may also create undesirable incentives, such as rushing a landing, which is why success, crash, accuracy and touchdown measurements are considered alongside reward and episode length.

### Preliminary results

The currently uploaded `episode_results(1).csv` contains **40 evaluation episodes: 10 episodes for each of the four models**. The figures below are from the accompanying `model_comparison(1).csv`; they are preliminary and should not be described as a 200-episode evaluation.

| Model | Success rate | Crash rate | Timeout rate | Average steps | Average reward |
|---|---:|---:|---:|---:|---:|
| Baseline | 90% | 10% | 0% | 356.3 | 208.26 |
| Penalty 0.01 | 90% | 0% | 10% | 481.9 | 231.86 |
| Penalty 0.03 | 60% | 20% | 20% | 481.8 | 159.63 |
| Penalty 0.05 | 90% | 0% | 0% | 527.8 | 147.25 |

**Initial observation:** In this small evaluation, the 0.01 penalty model had the highest average reward and tied the baseline on success rate, but it took more steps on average and had a 10% timeout rate. The 0.03 model performed worst on success rate. These results do not show that time penalties made the agent faster. A larger evaluation and repeated training runs with different training seeds are needed before drawing strong conclusions.

## Evaluation metrics

The evaluation scripts record or calculate several measures:

- **Episode reward:** Sum of the original environment rewards during an evaluation episode.
- **Episode length:** Number of environment steps before termination or truncation.
- **Success rate:** Fraction of episodes classified as successful landings.
- **Crash rate:** Fraction of episodes classified as crashes.
- **Timeout rate:** Fraction of episodes that were truncated by the environment time limit.
- **Landing error:** Horizontal distance between the lander's final horizontal position and the helipad centre, in the environment's world coordinates.
- **Within-pad rate:** Whether the recorded final horizontal position lies between the helipad's horizontal boundaries. This is a centre-position check, not a full check that the entire lander footprint fits on the pad.
- **Touchdown speed and angle:** Physical measurements recorded around leg-ground contact. Interpret these with care because the exact contact event and measurement timing depend on the evaluation script version.

The CSV files are the source of truth for the reported run. The evaluation scripts evolved during development, so older CSVs may have been generated by earlier measurement logic. Check which script generated a result before comparing metrics across runs.

## Repository contents

| File | Purpose |
|---|---|
| `test_lunar_lander.py` | Loads and visually runs the baseline agent for demonstration. |
| `time_penalty_training.py` | Trains three PPO agents with per-step penalties of 0.01, 0.03 and 0.05. |
| `evaluate_models.py` | Early human-rendered evaluation script for the four models. |
| `evaluate_models2.0.py` | Revised human-rendered evaluation script with additional landing measurements. |
| `final_evaluation.py` | Headless evaluation script designed for 200 episodes per model; selects CUDA for the policy if available. |
| `evaluation_results.csv` | Earlier episode-level evaluation output. |
| `episode_results(1).csv` | Episode-level results for the currently uploaded 40-episode run. |
| `model_comparison(1).csv` | Summary metrics for the currently uploaded 40-episode run. |
| `lunar_lander_ppo.zip` | Baseline PPO model. |
| `lunar_lander_penalty_0.01.zip` | PPO model trained with a 0.01 time penalty. |
| `lunar_lander_penalty_0.03.zip` | PPO model trained with a 0.03 time penalty. |
| `lunar_lander_penalty_0.05.zip` | PPO model trained with a 0.05 time penalty. |

> **File naming note:** The three uploaded penalty-model files are ZIP archives but currently have no `.zip` extension. Rename them with the `.zip` suffix before committing, as shown in the table, so their format is clear. Stable-Baselines3 commonly saves PPO models in this ZIP format.

## Setup

Use Python 3.10 or newer (the exact compatible versions depend on your local environment). Install the core packages:

```bash
pip install gymnasium[box2d] stable-baselines3 pandas numpy torch
```

If Box2D installation fails on your system, follow the current Gymnasium Box2D installation instructions for your operating system.

## Run the project

### 1. Watch the baseline agent

```bash
python test_lunar_lander.py
```

This opens the LunarLander environment in human-rendering mode.

### 2. Train the time-penalty models

```bash
python time_penalty_training.py
```

The script trains a fresh PPO model for each penalty value and saves the resulting model files.

### 3. Evaluate the models

For a quick visual evaluation, use one of the human-rendered evaluation scripts:

```bash
python evaluate_models.py
```

For headless evaluation, use:

```bash
python final_evaluation.py
```

`final_evaluation.py` is configured for 200 episodes per model and writes detailed and summary CSV files into a `results/` directory. It selects CUDA for PPO inference when PyTorch reports that CUDA is available. The LunarLander physics simulation itself still runs through the environment on the CPU, so GPU use does not guarantee a faster evaluation.

## Current limitations and next steps

- The currently included comparison CSV represents 10 episodes per model, not 200.
- Each penalty model was trained with the same training seed in the provided training script. Independent training seeds are needed to assess run-to-run variability.
- Evaluation uses environment-specific internal physics attributes in some script versions. These may change between Gymnasium releases.
- The current landing-position metric checks the lander's centre against the pad boundaries; it does not establish that the entire lander is safely inside the pad.
- Safe touchdown thresholds for speed and orientation have not yet been formally defined.
- Reward hacking and reward correction are planned experiments and should be added with their own training scripts, results and analysis once completed.

## Acknowledgements

The project idea is credited to **[Hari Ganesh (@hariganesh24)](https://www.linkedin.com/in/hariganesh24/)**. Thank you for the idea that inspired this exploration of reinforcement learning, reward design and LunarLander behaviour.

## License

No license has been specified yet. If you want others to reuse, modify or distribute this project, choose and add an appropriate open-source license file before publishing.
