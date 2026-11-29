"""
This evaluates SAC on the gymnasium Pendulum:
https://gymnasium.farama.org/environments/classic_control/pendulum/
"""
from sac import SACAgent

import gymnasium as gym
import torch

##################### HYPER-PARAMETERS #####################
NUM_EPISODES = 5
POLICY_UPDATES_PER_STEP = 1
MAX_REPLAY_BUFFER_SIZE = 10_000_000
BATCH_SIZE = 256
LEARNING_RATE = 3e-4
DISCOUNT_FACTOR = 0.99
ENTROPY_SCALING_FACTOR = 0.2
TARGET_SMOOTHING_COEF = 0.995
#############################################################

env = gym.make("Pendulum-v1", render_mode="human")

state_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]

sac_agent = SACAgent(state_dim, action_dim, POLICY_UPDATES_PER_STEP, MAX_REPLAY_BUFFER_SIZE, BATCH_SIZE, 
    LEARNING_RATE, DISCOUNT_FACTOR, ENTROPY_SCALING_FACTOR, TARGET_SMOOTHING_COEF)



for _ in range(NUM_EPISODES):
    observation, info = env.reset()
    next_state_tensor = torch.from_numpy(observation).float()

    episode_over = False
    total_reward = 0

    while not episode_over:
        state_tensor = next_state_tensor

        # State needs batch dimension
        action_tensor, _ = sac_agent.select_action(state_tensor.unsqueeze(0))
        action_tensor = action_tensor.detach().squeeze(0)
        action = action_tensor.cpu().numpy()

        observation, reward, terminated, truncated, info = env.step(action)

        next_state_tensor = torch.from_numpy(observation).float()
        reward_tensor = torch.tensor([reward], dtype=torch.float32)
        done_tensor = torch.tensor([terminated], dtype=torch.float32)
        
        sac_agent.update_policy(state_tensor, action_tensor, next_state_tensor, reward_tensor,
                                done_tensor)  # None of these need batch dimension

        total_reward += reward
        episode_over = terminated or truncated

    print(f"Episode finished. Total reward: {total_reward}")
env.close()