
import gymnasium as gym
import numpy as np
import pandas as pd
import time

from stable_baselines3 import PPO


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

MODELS = {
    "Baseline": "lunar_lander_ppo",
    "Penalty_0.01": "lunar_lander_penalty_0.01",
    "Penalty_0.03": "lunar_lander_penalty_0.03",
    "Penalty_0.05": "lunar_lander_penalty_0.05",
}

EPISODES = 10
SEEDS = [1000 + i for i in range(EPISODES)]


# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

episode_results = []

for model_name, model_path in MODELS.items():

    print(f"\nEvaluating: {model_name}")

    model = PPO.load(model_path)

    env = gym.make("LunarLander-v3", render_mode="human")
    base_env = env.unwrapped

    for episode, seed in enumerate(SEEDS, start=1):

        obs, info = env.reset(seed=seed)

        total_reward = 0
        steps = 0

        # First physical contact of either leg
        touchdown_recorded = False
        touchdown_speed = np.nan
        touchdown_angle = np.nan

        terminated = False
        truncated = False

        while not (terminated or truncated):

            action, _ = model.predict(
                obs,
                deterministic=True
            )

            obs, reward, terminated, truncated, info = env.step(action)

            total_reward += reward
            steps += 1

            # Record the first leg-ground contact
            leg_contact = (
                base_env.legs[0].ground_contact
                or base_env.legs[1].ground_contact
            )

            if leg_contact and not touchdown_recorded:

                velocity = base_env.lander.linearVelocity

                touchdown_speed = np.sqrt(
                    velocity.x ** 2 + velocity.y ** 2
                )

                touchdown_angle = np.degrees(
                    base_env.lander.angle
                )

                touchdown_recorded = True

        # --------------------------------------------------
        # FINAL LANDING INFORMATION
        # --------------------------------------------------

        lander = base_env.lander

        final_x = float(lander.position.x)
        final_y = float(lander.position.y)

        pad_left = float(base_env.helipad_x1)
        pad_right = float(base_env.helipad_x2)
        pad_center = (pad_left + pad_right) / 2

        landing_error = abs(final_x - pad_center)

        within_pad = (
            pad_left <= final_x <= pad_right
        )

        both_legs_contact = (
            base_env.legs[0].ground_contact
            and base_env.legs[1].ground_contact
        )

        # --------------------------------------------------
        # CLASSIFY THE EPISODE
        # --------------------------------------------------

        if truncated:
            outcome = "Timeout"

        elif base_env.game_over:
            outcome = "Crash"

        elif abs(obs[0]) >= 1.0:
            outcome = "Out of bounds"

        elif terminated and not lander.awake:
            outcome = "Settled"

        else:
            outcome = "Other termination"

        successful_landing = outcome == "Settled"

        accurate_landing = (
            successful_landing and within_pad
        )

        # --------------------------------------------------
        # SAVE EPISODE RESULT
        # --------------------------------------------------

        episode_results.append({

            "Model": model_name,
            "Episode": episode,
            "Seed": seed,

            "Outcome": outcome,
            "Successful": successful_landing,

            "Original_Reward": total_reward,
            "Steps": steps,

            "Final_X": final_x,
            "Landing_Error": landing_error,
            "Within_Pad": within_pad,

            "Both_Legs_Contact": both_legs_contact,

            "Touchdown_Speed": touchdown_speed,
            "Touchdown_Angle_Deg": touchdown_angle,

        })

        print(
            f"Episode {episode}: "
            f"{outcome} | "
            f"Reward: {total_reward:.2f} | "
            f"Steps: {steps}"
        )

        time.sleep(0.5)

    env.close()


# --------------------------------------------------
# SAVE DETAILED RESULTS
# --------------------------------------------------

results = pd.DataFrame(episode_results)

results.to_csv(
    "episode_results.csv",
    index=False
)


# --------------------------------------------------
# CREATE MODEL COMPARISON
# --------------------------------------------------

summary = results.groupby("Model").agg(

    Success_Rate=("Successful", "mean"),

    Average_Reward=("Original_Reward", "mean"),

    Average_Steps=("Steps", "mean"),

    Crash_Rate=(
        "Outcome",
        lambda x: (x == "Crash").mean()
    ),

    Timeout_Rate=(
        "Outcome",
        lambda x: (x == "Timeout").mean()
    ),

    Accurate_Landing_Rate=("Within_Pad", "mean"),

    Average_Landing_Error=("Landing_Error", "mean"),

    Average_Touchdown_Speed=("Touchdown_Speed", "mean"),

    Average_Touchdown_Angle=("Touchdown_Angle_Deg", "mean"),

)

# Convert rates to percentages
for column in [
    "Success_Rate",
    "Crash_Rate",
    "Timeout_Rate",
    "Accurate_Landing_Rate"
]:
    summary[column] *= 100

summary.to_csv(
    "model_comparison.csv"
)

print("\n\n========== MODEL COMPARISON ==========")
print(summary.round(3))

print("\nSaved:")
print("1. episode_results.csv")
print("2. model_comparison.csv")
