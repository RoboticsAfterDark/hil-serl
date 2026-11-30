"""
Implementation of RLPD SAC (Soft Actor Critic)
Implementation based on:
https://spinningup.openai.com/en/latest/algorithms/sac.html
https://github.com/ikostrikov/rlpd/blob/main/rlpd/agents/sac/sac_learner.py
https://github.com/rail-berkeley/hil-serl/blob/main/serl_launcher/serl_launcher/agents/continuous/sac.py
"""

from dataclasses import dataclass
import math
from pathlib import Path
from collections import deque
import random

import torch
from torch import nn


class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim:int):
        """
        Q: Takes in state (s) and action (a) and outputs a single scalar representing the expected return
        starting in state s, taking action a, and then following the policy.

        Args:
            state_dim: len(s)
            action_dim: len(a)
        """
        super().__init__()

        self.q_value_network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(state_dim+action_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(self, state: torch.Tensor, action: torch.Tensor):
        """
        Predict Q values from states and actions.

        Args:
            state (batch_size, state_dim): States, s.
            action (batch_size, action_dim): Actions, a.

        Returns:
            (batch_size, 1) Predicted Q values, Q(s,a).
        """
        return self.q_value_network(torch.cat((state, action), dim=-1))


class ActorNetwork(nn.Module):
    def __init__(self, state_dim:int, action_dim:int):
        """
        π: Takes in state (s) and outputs mean and log standard deviation for each action.
        Each mean and standard deviation represent a Gaussian Action Distribution.
        
        Args:
            state_dim: len(s)
            action_dim: len(a)
        """
        super().__init__()

        self.backbone = nn.Sequential(
            nn.Flatten(),
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
        )

        # 2 action heads
        self.mean_head = nn.Linear(256, action_dim)
        self.log_std_head = nn.Linear(256, action_dim)

    def forward(self, state: torch.Tensor):
        """
        Predict Gaussian policy parameters from states.

        Args:
            state (batch_size, state_dim): States, s.

        Returns:
            (batch_size, action_dim) Action means.
            (batch_size, action_dim) Action log standard deviations.
        """
        shared_features = self.backbone(state)
        mean = self.mean_head(shared_features)
        log_std = self.log_std_head(shared_features)

        return mean, log_std


class QNetworkLoss(nn.Module):
    def __init__(self):
        """
        Calculates the loss of a Q network given the Q-network-prediction and the 
        target value.
        L_i = E[ ( Q_i(s,a) - y(r,s',d) )^2 ]
        """
        super().__init__()
        self.mse_loss = nn.MSELoss()

    def forward(self, q_prediction: torch.Tensor, target_value: torch.Tensor):
        """
        Calculate Q-network mean squared error.

        Args:
            q_prediction (batch_size, 1): Predicted Q values.
            target_value (batch_size, 1): Target Q values.

        Returns:
            Scalar MSE loss.
        """
        loss = self.mse_loss(q_prediction, target_value)

        return loss


class ActorLoss(nn.Module):
    def __init__(self):
        """
        Calculates the loss of the π Actor network given the weighted entropy term and both
        predicted Q values
        L  = E[ weighted_entropy - min[Q_1(s,a), Q_2(s, a)] ]
        """
        super().__init__()

    def forward(self, weighted_entropy: torch.Tensor, q1_prediction: torch.Tensor,
                q2_prediction: torch.Tensor):
        """
        Calculate the actor loss from entropy and predicted Q values.

        Args:
            weighted_entropy (batch_size, 1): Alpha-scaled policy log probabilities.
            q1_prediction (batch_size, 1): First Q-network predictions.
            q2_prediction (batch_size, 1): Second Q-network predictions.

        Returns:
            Scalar actor loss.
        """
        loss = (weighted_entropy - torch.minimum(q1_prediction, q2_prediction)).mean()

        return loss


class SACAgent():

    @dataclass
    class Transition:
        """(state_dim,)"""
        state: torch.Tensor
        """(action_dim,)"""
        action: torch.Tensor
        """(state_dim,)"""
        next_state: torch.Tensor
        """(1,)"""
        reward: torch.Tensor
        """(1,)"""
        done: torch.Tensor

    def __init__(self, state_dim:int, action_dim:int, policy_updates_per_env_step:int=1,
                 replay_buffer_size:int=10_000_000, batch_size:int=256, learning_rate:float=3e-4,
                 discount_factor:float=0.99, entropy_scaling_factor:float=0.2,
                 target_smooth_coef:float=0.995):
        """
        Initialize SAC networks, optimizers, losses, and replay buffer.

        Args:
            state_dim: Number of state features.
            action_dim: Number of action features.
            policy_updates_per_env_step: Policy and critic updates per replay update.
            replay_buffer_size: Maximum replay buffer transition count.
            batch_size (256): Replay batch size.
            learning_rate (3e-4): Adam learning rate.
            discount_factor (0.99): Discount factor, gamma.
            entropy_scaling_factor (0.2): Entropy weight, alpha.
            target_smooth_coef (0.995): Target-network retention coefficient.
        """

        self.actor = ActorNetwork(state_dim, action_dim)

        self.q1 = QNetwork(state_dim, action_dim)
        self.q2 = QNetwork(state_dim, action_dim)

        self.q1_target = QNetwork(state_dim, action_dim)
        self.q2_target = QNetwork(state_dim, action_dim)
        # Set target weights equal to Q
        self.q1_target.load_state_dict(self.q1.state_dict())
        self.q2_target.load_state_dict(self.q2.state_dict())
        # Freeze target networks bc they are not optimized directly
        self.q1_target.requires_grad_(False)
        self.q2_target.requires_grad_(False)

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=learning_rate)
        self.q1_optimizer = torch.optim.Adam(self.q1.parameters(), lr=learning_rate)
        self.q2_optimizer = torch.optim.Adam(self.q2.parameters(), lr=learning_rate)

        self.q1_loss = QNetworkLoss()
        self.q2_loss = QNetworkLoss()
        self.actor_loss = ActorLoss()

        # D: stores state transitions Transition {s,a,s',r,d}
        self.replay_buffer = deque(maxlen=replay_buffer_size)

        self.policy_updates_per_env_step = policy_updates_per_env_step

        self.batch_size = batch_size

        self.discount_factor = discount_factor

        self.entropy_scaling_factor = entropy_scaling_factor

        # ρ = 1-τ
        self.target_smooth_coef = target_smooth_coef

    def select_action(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Sample an action and calculate its log probability.

        Args:
            state (batch_size, state_dim): Current state, s.

        Returns:
            (batch_size, action_dim) The action.
            (batch_size, 1) The action's log probability.
        """

        # Reparameterization trick
        mean, log_std = self.actor(state)
        std = log_std.exp()
        noise = torch.randn_like(mean)
        u = mean + std * noise
        action = torch.tanh(u)

        # Now get logprob: https://github.com/openai/spinningup/blob/038665d62d569055401d91856abb287263096178/spinup/algos/pytorch/sac/core.py#L59
        log_prob = (torch.distributions.Normal(mean, std).log_prob(u).sum(dim=-1) 
                    - (2 * (math.log(2) - u - torch.nn.functional.softplus(-2*u))).sum(dim=1)).unsqueeze(-1)

        return action, log_prob

    def update_policy(self, state:torch.Tensor, action:torch.Tensor, next_state:torch.Tensor, 
                      reward:float, done:int):
        """
        Update the gradients of the policy based on the original state, taken action, 
        and result.

        Args:
            state (state_dim,): s
            action (action_dim,): a
            next_state (state_dim,): s'
            reward: r
            done: d
        """

        # Add transition information to replay buffer
        transition = self.Transition(
            state=state,
            action=action,
            next_state=next_state,
            reward=torch.as_tensor(reward, dtype=torch.float32).reshape(1),
            done=torch.as_tensor(done, dtype=torch.float32).reshape(1),
        )
        self.replay_buffer.append(transition)

        if len(self.replay_buffer) < self.batch_size:
            return

        for _ in range(self.policy_updates_per_env_step):

            # Randomly sample a batch of transitions
            batch = random.sample(list(self.replay_buffer), self.batch_size)
            buf_state = torch.stack([transition.state for transition in batch])
            buf_action = torch.stack([transition.action for transition in batch])
            buf_next_state = torch.stack([transition.next_state for transition in batch])
            buf_reward = torch.stack([transition.reward for transition in batch])
            buf_done = torch.stack([transition.done for transition in batch])

            # Compute target for Q function
            # y(r,s',d) =r + (1-d)( min[Q1target(s',ã'), Q2target(s',ã')] - αlogπ(ã'|s') ) 
            with torch.no_grad():
                next_pi_action, next_log_pi = self.select_action(buf_next_state)
                q_target = torch.min(self.q1_target(buf_next_state, next_pi_action), 
                                    self.q2_target(buf_next_state, next_pi_action))
                target = (buf_reward + self.discount_factor * (1 - buf_done)
                    * (q_target - self.entropy_scaling_factor * next_log_pi))

            # Update Q-function (Q(s,a)) gradients
            q1 = self.q1(buf_state, buf_action)
            q1_loss = self.q1_loss(q1, target)
            self.q1_optimizer.zero_grad()
            q1_loss.backward()
            self.q1_optimizer.step()
        
            q2 = self.q2(buf_state, buf_action)
            q2_loss = self.q2_loss(q2, target)
            self.q2_optimizer.zero_grad()
            q2_loss.backward()
            self.q2_optimizer.step()

            # Update policy gradient using Q(s, ã) and αlogπ(ã(s)|s)
            pi_action, log_pi = self.select_action(buf_state)
            weighted_entropy =  self.entropy_scaling_factor * log_pi
            actor_loss = self.actor_loss(weighted_entropy, self.q1(buf_state, pi_action),
                 self.q2(buf_state, pi_action))
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()

            # Update target networks
            with torch.no_grad():
                for target_parameter, parameter in zip(self.q1_target.parameters(),
                    self.q1.parameters()):
                    target_parameter.copy_(self.target_smooth_coef * target_parameter
                        + (1 - self.target_smooth_coef) * parameter)

                for target_parameter, parameter in zip(self.q2_target.parameters(),
                    self.q2.parameters()):
                    target_parameter.copy_(self.target_smooth_coef * target_parameter
                        + (1 - self.target_smooth_coef) * parameter)
        return

    def save_checkpoint(self, path:str):
        """
        Save model and optimizer state.

        Args:
            path: Checkpoint file path.
        """
        checkpoint_path = Path(path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "actor": self.actor.state_dict(),
            "q1": self.q1.state_dict(),
            "q2": self.q2.state_dict(),
            "q1_target": self.q1_target.state_dict(),
            "q2_target": self.q2_target.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "q1_optimizer": self.q1_optimizer.state_dict(),
            "q2_optimizer": self.q2_optimizer.state_dict(),
        }

        torch.save(checkpoint, checkpoint_path)


    def load_checkpoint(self, path: str) -> None:
        """
        Load saved network and optimizer state.

        Args:
            path: Checkpoint file path.
        """
        checkpoint = torch.load(path, map_location="cpu")

        self.actor.load_state_dict(checkpoint["actor"])
        self.q1.load_state_dict(checkpoint["q1"])
        self.q2.load_state_dict(checkpoint["q2"])
        self.q1_target.load_state_dict(checkpoint["q1_target"])
        self.q2_target.load_state_dict(checkpoint["q2_target"])

        self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
        self.q1_optimizer.load_state_dict(checkpoint["q1_optimizer"])
        self.q2_optimizer.load_state_dict(checkpoint["q2_optimizer"])

