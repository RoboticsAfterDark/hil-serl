"""
This evaluates SAC on the gymnasium Pendulum:
https://gymnasium.farama.org/environments/classic_control/pendulum/
"""
from sac import SACAgent

import csv
from pathlib import Path

import gymnasium as gym
import torch

##################### HYPER-PARAMETERS #####################
NUM_EPISODES = 1000
POLICY_UPDATES_PER_STEP = 1
MAX_REPLAY_BUFFER_SIZE = 10_000_000
BATCH_SIZE = 256
LEARNING_RATE = 3e-4
DISCOUNT_FACTOR = 0.99
ENTROPY_SCALING_FACTOR = 0.2
TARGET_SMOOTHING_COEF = 0.995

####################### TRAINING LOGS #######################
CHECKPOINT_INTERVAL = 50
CHECKPOINT_DIR = Path("checkpoints")
LOG_PATH = Path("logs/sac_training.csv")
#############################################################


def train():
    env = gym.make("Pendulum-v1", render_mode=None)

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    sac_agent = SACAgent(state_dim, action_dim, POLICY_UPDATES_PER_STEP, MAX_REPLAY_BUFFER_SIZE, BATCH_SIZE,
        LEARNING_RATE, DISCOUNT_FACTOR, ENTROPY_SCALING_FACTOR, TARGET_SMOOTHING_COEF)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    with LOG_PATH.open("a", newline="") as log_file:
        log_writer = csv.writer(log_file)
        if LOG_PATH.stat().st_size == 0:
            log_writer.writerow(["episode", "steps", "total_reward"])

        for i in range(NUM_EPISODES):
            observation, info = env.reset()
            next_state_tensor = torch.from_numpy(observation).float()

            episode_over = False
            episode_steps = 0
            total_reward = 0.0

            while not episode_over:
                state_tensor = next_state_tensor

                # State needs batch dimension
                action_tensor, _ = sac_agent.select_action(state_tensor.unsqueeze(0))
                action_tensor = action_tensor.detach().squeeze(0)
                action = action_tensor.cpu().numpy()

                observation, reward, terminated, truncated, info = env.step(action)

                next_state_tensor = torch.from_numpy(observation).float()
                reward_tensor = torch.tensor([reward], dtype=torch.float32)
                done_tensor = torch.tensor([terminated or truncated], dtype=torch.float32)

                sac_agent.update_policy(
                    state_tensor,
                    action_tensor,
                    next_state_tensor,
                    reward_tensor,
                    done_tensor,
                )

                episode_steps += 1
                total_reward += reward
                episode_over = terminated or truncated

            episode_number = i + 1
            log_writer.writerow([episode_number, episode_steps, total_reward])

            print(f"Episode {episode_number} finished. "
                f"Steps: {episode_steps}. Total reward: {total_reward:.2f}")

            # Save checkpoint periodically and after the final episode.
            if episode_number % CHECKPOINT_INTERVAL  == 0 or episode_number == NUM_EPISODES:
                sac_agent.save_checkpoint(CHECKPOINT_DIR / f"sac_episode_{episode_number}.pth")


    env.close()

def rollout():
    env = gym.make("Pendulum-v1", render_mode="human")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    sac_agent = SACAgent(state_dim, action_dim, POLICY_UPDATES_PER_STEP, MAX_REPLAY_BUFFER_SIZE, BATCH_SIZE,
            LEARNING_RATE, DISCOUNT_FACTOR, ENTROPY_SCALING_FACTOR, TARGET_SMOOTHING_COEF)
    sac_agent.load_checkpoint("checkpoints/sac_episode_1000.pth")

    observation, info = env.reset()
    total_reward = 0
    while True:
        state = torch.from_numpy(observation).float().unsqueeze(0)

        with torch.no_grad():
            action_tensor, _ = sac_agent.select_action(state)

        action = action_tensor.squeeze(0).cpu().numpy()
        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        
        if terminated or truncated:
            print(f"Total reward: {total_reward}")
            total_reward = 0
            observation, info = env.reset()


if __name__ == "__main__":
    rollout()