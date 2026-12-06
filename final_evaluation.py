
import os
import gymnasium as gym
import numpy as np
import pandas as pd
import torch

from stable_baselines3 import PPO


# ==========================================
# 1. CONFIGURATION
# ==========================================

EPISODES = 200

MODELS = {
    "Baseline": "lunar_lander_ppo",
    "Penalty_001": "lunar_lander_penalty_0.01",
    "Penalty_003": "lunar_lander_penalty_0.03",
    "Penalty_005": "lunar_lander_penalty_0.05",
}

RESULTS_FOLDER = "results"

os.makedirs(RESULTS_FOLDER, exist_ok=True)


# ==========================================
# 2. SELECT DEVICE
# ==========================================

device = "cuda" if torch.cuda.is_available() else "cpu"

print("\nDevice selected:", device)

if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("CUDA unavailable. Using CPU.")


# ==========================================
# 3. EVALUATION FUNCTION
# ==========================================

def evaluate_model(model_name, model_path):

    print(f"\nEvaluating {model_name}...")

    model = PPO.load(model_path, device=device)

    env = gym.make("LunarLander-v3")

    results = []

    # Same seeds for every model
    seeds = range(1000, 1000 + EPISODES)

    for episode, seed in enumerate(seeds, start=1):

        obs, info = env.reset(seed=seed)

        total_reward = 0
        steps = 0

        touchdown_speed = np.nan
        touchdown_angle = np.nan
        touchdown_x = np.nan

        both_legs_touched = False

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

            # Access LunarLander physics information
            game = env.unwrapped
            lander = game.lander

            # Record the first frame where both legs touch
            legs = game.legs

            both_contact = all(
                leg.ground_contact for leg in legs
            )

            if both_contact and not both_legs_touched:

                both_legs_touched = True

                vx = float(lander.linearVelocity.x)
                vy = float(lander.linearVelocity.y)

                touchdown_speed = np.sqrt(vx**2 + vy**2)

                touchdown_angle = np.degrees(
                    float(lander.angle)
                )

                touchdown_x = float(lander.position.x)

        # ==================================
        # 4. CLASSIFY EPISODE OUTCOME
        # ==================================

        game = env.unwrapped
        lander = game.lander

        game_over = bool(game.game_over)
        lander_awake = bool(lander.awake)

        if truncated:
            outcome = "Truncated"

        elif terminated and not game_over and not lander_awake:
            outcome = "Successful"

        else:
            outcome = "Crash_or_Out_of_Bounds"

        # ==================================
        # 5. LANDING ACCURACY
        # ==================================

        landing_x = float(lander.position.x)

        pad_left = float(game.helipad_x1)
        pad_right = float(game.helipad_x2)

        pad_center = (pad_left + pad_right) / 2

        landing_error = abs(landing_x - pad_center)

        within_pad = (
            pad_left <= landing_x <= pad_right
        )

        results.append({
            "model": model_name,
            "episode": episode,
            "seed": seed,
            "outcome": outcome,
            "reward": total_reward,
            "steps": steps,
            "landing_x": landing_x,
            "landing_error": landing_error,
            "within_pad": within_pad,
            "both_legs_touched": both_legs_touched,
            "touchdown_speed": touchdown_speed,
            "touchdown_angle": touchdown_angle,
            "touchdown_x": touchdown_x
        })

        if episode % 20 == 0:
            print(f"Completed {episode}/{EPISODES} episodes")

    env.close()

    return results


# ==========================================
# 6. RUN ALL MODELS
# ==========================================

all_results = []

for model_name, model_path in MODELS.items():

    model_results = evaluate_model(
        model_name,
        model_path
    )

    all_results.extend(model_results)


# ==========================================
# 7. SAVE EPISODE RESULTS
# ==========================================

df = pd.DataFrame(all_results)

episode_file = os.path.join(
    RESULTS_FOLDER,
    "episode_results.csv"
)

df.to_csv(episode_file, index=False)


# ==========================================
# 8. CREATE MODEL COMPARISON
# ==========================================

summary = []

for model_name in MODELS:

    data = df[df["model"] == model_name]

    successful = data[
        data["outcome"] == "Successful"
    ]

    summary.append({

        "Model": model_name,

        "Success_Rate_%":
            100 * (data["outcome"] == "Successful").mean(),

        "Crash_Rate_%":
            100 * (data["outcome"] == "Crash_or_Out_of_Bounds").mean(),

        "Truncated_Rate_%":
            100 * (data["outcome"] == "Truncated").mean(),

        "In_Pad_Rate_%":
            100 * successful["within_pad"].mean()
            if len(successful) else np.nan,

        "Average_Landing_Error":
            successful["landing_error"].mean(),

        "Average_Touchdown_Speed":
            successful["touchdown_speed"].mean(),

        "Average_Touchdown_Angle":
            successful["touchdown_angle"].abs().mean(),

        "Average_Duration_Steps":
            data["steps"].mean(),

        "Average_Reward":
            data["reward"].mean()
    })


summary_df = pd.DataFrame(summary)

summary_file = os.path.join(
    RESULTS_FOLDER,
    "model_comparison.csv"
)

summary_df.to_csv(summary_file, index=False)


# ==========================================
# 9. DISPLAY RESULTS
# ==========================================

print("\n\n========== MODEL COMPARISON ==========\n")

print(summary_df.round(3).to_string(index=False))

print("\nFiles saved:")
print(episode_file)
print(summary_file)

print("\nEvaluation completed!")
