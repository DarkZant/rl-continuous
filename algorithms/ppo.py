import numpy as np
import torch
from torch import Tensor

from typing import List, Tuple

from .reinforce import REINFORCE


class Buffer:
    def __init__(self):
        self.states_t = []
        self.actions_t = []
        self.actions_log_prob_t = []
        self.returns_t = []
        self.advantages_t = []


    def store(self, state_t: np.ndarray, action_t: Tensor, action_log_prob_t: Tensor, return_t: float, advantage_t: float):
        self.states_t.append(state_t)
        self.actions_t.append(action_t)
        self.actions_log_prob_t.append(action_log_prob_t)
        self.returns_t.append(return_t)
        self.advantages_t.append(advantage_t)


    def get_all(self) -> Tuple[List[np.ndarray], List[Tensor], List[Tensor], List[float], List[float]]:
        return self.states_t, self.actions_t, self.actions_log_prob_t, self.returns_t, self.advantages_t
    

class PPO(REINFORCE):
    """
    Implemented from the Policy Gradient Methods chapter of the book
    Algorithm 6: Proximal Policy Optimization (PPO-Clip)
    The only difference is that we did not use mini-batches. This means that there is no
    for each mini-batch B loop, computations are done on the whole batch.
    """
    def __init__(self,
                 env,
                 state_dim: int,
                 action_dim: int,
                 min_actions: float,
                 max_actions: float,
                 actor_lr: float = 3e-4,
                 critic_lr: float = 1e-3
                 ):
        
        super().__init__(env, state_dim, action_dim, min_actions, max_actions, actor_lr, critic_lr)
    

    def train(self, 
              n_iterations: int, 
              batch_size: int = 10, 
              ppo_epochs: int = 10, 
              clip_epsilon: float = 0.2, 
              gamma: float = 0.99, 
              lambda_: float = 0.95
              ):
        
        for iter in range(1, n_iterations + 1):
            buffer = Buffer()  # Initialize empty buffer D
            batch_rewards = []
            for b in range(batch_size): # For b = 1, ..., B
                # Collect trajectory tau_b using current policy pi_w(a|s)
                total_ep_reward = 0.0

                tau = []
                rewards = []
                values = []

                done = False
                state = self._get_env_reset_state()
                t = 0
                while not done:
                    # Create a state tensor of size (1, state_dim) for batch size of 1
                    state_tensor = torch.FloatTensor(state).unsqueeze(0)

                    with torch.no_grad():
                        action_sample, action_log_prob = self.actor.forward(state_tensor)
                        value = self.critic.forward(state_tensor)

                    action = self._scale_action_to_env(action_sample)

                    step_result = self.env.step(action)

                    if len(step_result) == 5:  # Gym env
                        next_state, reward, terminated, truncated, _ = step_result
                        done = terminated or truncated
                    else:  # Calciner Env
                        next_state, reward, done, _ = step_result

                    tau.append((state, action_sample, action_log_prob))
                    values.append(value.item())
                    rewards.append(reward)

                    state = next_state
                    t += 1
                    total_ep_reward += reward

                T = t
                # Set v_T+1 = 0
                values.append(0)

                # Compute residuals
                deltas = []
                for t in range(T):
                    delta_t = rewards[t] + gamma * values[t + 1] - values[t]
                    deltas.append(delta_t)

                # Compute GAE advantages backwards
                advantages = []
                advantages.append(deltas[-1]) # A_T = delta_T
                for t in reversed(range(T - 1)):
                    advantage_t = deltas[t] + (gamma * lambda_) * advantages[0]
                    advantages.insert(0, advantage_t)

                # Compute lambda-returns G_t^lambda
                returns = []
                for t in range(T):
                    return_t = advantages[t] + values[t]
                    returns.append(return_t)

                # Store tuple in buffer
                for (state_t, action_t, action_log_prob_t), advantage_t, return_t in zip(tau, advantages, returns):
                    buffer.store(state_t, action_t, action_log_prob_t, advantage_t, return_t)

                batch_rewards.append(total_ep_reward)

            # Get entire batch from buffer
            states_b, actions_b, old_log_prob_b, returns_b, advantages_b = buffer.get_all() 

            states_tensor = torch.FloatTensor(states_b)
            actions_tensor = torch.stack(actions_b)
            old_log_prob_tensor = torch.stack(old_log_prob_b).squeeze(1)
            returns_tensor = torch.FloatTensor(returns_b)
            advantages_tensor = torch.FloatTensor(advantages_b)

            # Normalize advantages
            advantages_tensor = (advantages_tensor - advantages_tensor.mean()) / (advantages_tensor.std() + 1e-8)

            for epoch in range(ppo_epochs):
                # Compute action log probabilities
                log_prob_tensor = self.actor.get_action_log_prob(states_tensor, actions_tensor)

                # Compute ratios
                ratio_rho = (log_prob_tensor - old_log_prob_tensor).exp()

                # Compute per sample objectives l^CLIP
                l_clip = torch.min(
                    ratio_rho * advantages_tensor, 
                    torch.clip(ratio_rho, 1 - clip_epsilon, 1 + clip_epsilon) * advantages_tensor
                )
                
                # Compute empirical surrogate L^^CLIP
                # In the book we add the loss, but Adam is a minimizer so here the loss is negative
                surrogate_policy_loss = - l_clip.mean()

                # Update policy parameters
                self.actor_optimizer.zero_grad()
                surrogate_policy_loss.backward()
                self.actor_optimizer.step()

                # Compute value loss
                values = self.critic.forward(states_tensor).squeeze(-1)
                value_loss = ((values - returns_tensor) ** 2).mean()

                # Update value function baseline
                self.critic_optimizer.zero_grad()
                value_loss.backward()
                self.critic_optimizer.step()

            if iter % 10 == 0:
                print(f"Iteration {iter}: Average Batch Reward = {np.mean(batch_rewards):.2f}")