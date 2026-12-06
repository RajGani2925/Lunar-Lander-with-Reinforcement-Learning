
import gymnasium as gym
from stable_baselines3 import PPO

# 1. Create visual environment
env = gym.make(
    "LunarLander-v3",
    render_mode="human"
)

# 2. Load trained AI
model = PPO.load("lunar_lander_ppo")

# 3. Start simulation
obs, info = env.reset()

for episode in range(10):

    terminated = False
    truncated = False
    total_reward = 0

    while not (terminated or truncated):

        # AI chooses an action
        action, _ = model.predict(
            obs,
            deterministic=True
        )

        # Execute action in simulation
        obs, reward, terminated, truncated, info = env.step(action)

        total_reward += reward

    print(f"Episode {episode + 1}: Reward = {total_reward}")

    obs, info = env.reset()

env.close()
