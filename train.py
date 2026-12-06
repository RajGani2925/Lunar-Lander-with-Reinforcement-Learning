
import gymnasium as gym
from stable_baselines3 import PPO

# 1. Create the Lunar Lander environment
env = gym.make("LunarLander-v3")

# 2. Create the PPO model
model = PPO(
    policy="MlpPolicy",
    env=env,
    verbose=1
)

# 3. Train the AI
model.learn(total_timesteps=1_000_000)

# 4. Save the trained model
model.save("lunar_lander_ppo")

# 5. Close environment
env.close()

print("Training completed!")
