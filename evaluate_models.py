
import gymnasium as gym
from stable_baselines3 import PPO
import pandas as pd
import numpy as np
import time


# Models to evaluate
models = {
    "Original": "lunar_lander_ppo",
    "Penalty_001": "lunar_lander_penalty_0.01",
    "Penalty_003": "lunar_lander_penalty_0.03",
    "Penalty_005": "lunar_lander_penalty_0.05"
}

EPISODES = 10

# Enable human visualization
env = gym.make(
    "LunarLander-v3",
    render_mode="human"
)

all_results = []


for model_name, model_path in models.items():

    print(f"\n========== {model_name} ==========")

    model = PPO.load(model_path)

    for episode in range(EPISODES):

        obs, info = env.reset(seed=1000 + episode)

        terminated = False
        truncated = False

        total_reward = 0
        steps = 0

        while not (terminated or truncated):

            action, _ = model.predict(
                obs,
                deterministic=True
            )

            obs, reward, terminated, truncated, info = env.step(action)

            total_reward += reward
            steps += 1

        # Landing information
        both_legs_contact = (
            obs[6] == 1 and obs[7] == 1
        )

        success = terminated and both_legs_contact
        crash = terminated and not both_legs_contact

        touchdown_speed = np.sqrt(
            obs[2]**2 + obs[3]**2
        )

        result = {
            "Model": model_name,
            "Episode": episode + 1,
            "Original_Reward": total_reward,
            "Steps": steps,
            "Success": success,
            "Crash": crash,
            "Truncated": truncated,
            "Touchdown_Speed": touchdown_speed
        }

        all_results.append(result)

        print(
            f"Episode {episode + 1}/10 | "
            f"Reward: {total_reward:.2f} | "
            f"Steps: {steps} | "
            f"Success: {success} | "
            f"Crash: {crash}"
        )

        # Brief pause between simulations
        time.sleep(1)


env.close()


# Save individual episode results
df = pd.DataFrame(all_results)
df.to_csv("evaluation_results.csv", index=False)


# Generate comparison
summary = df.groupby("Model").agg(
    Average_Reward=("Original_Reward", "mean"),
    Average_Steps=("Steps", "mean"),
    Successful_Landings=("Success", "sum"),
    Crashes=("Crash", "sum"),
    Truncated_Episodes=("Truncated", "sum"),
    Average_Touchdown_Speed=("Touchdown_Speed", "mean")
)

summary["Success_Rate_%"] = (
    summary["Successful_Landings"] / EPISODES * 100
)

summary["Crash_Rate_%"] = (
    summary["Crashes"] / EPISODES * 100
)

summary.to_csv("model_comparison.csv")

print("\n========== FINAL MODEL COMPARISON ==========")
print(summary.round(2))

print("\nResults saved successfully!")
