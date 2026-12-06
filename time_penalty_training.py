
import gymnasium as gym
from stable_baselines3 import PPO


# Custom reward wrapper
class TimePenaltyWrapper(gym.RewardWrapper):

    def __init__(self, env, penalty):
        super().__init__(env)
        self.penalty = penalty

    def reward(self, original_reward):
        return original_reward - self.penalty


# Three experiments
penalties = [0.01, 0.03, 0.05]

for penalty in penalties:

    print(f"\nTraining model with penalty: {penalty}")

    # Create a fresh environment
    env = gym.make("LunarLander-v3")

    # Apply time penalty
    env = TimePenaltyWrapper(env, penalty=penalty)

    # Create a fresh PPO model
    model = PPO(
        policy="MlpPolicy",
        env=env,
        verbose=1,
        seed=42
    )

    # Train
    model.learn(total_timesteps=1_000_000)

    # Save separately
    filename = f"lunar_lander_penalty_{penalty:.2f}"
    model.save(filename)

    env.close()

    print(f"Saved: {filename}.zip")

print("\nAll experiments completed!")
