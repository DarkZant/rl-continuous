import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
from torch import Tensor
from typing import List, Tuple


class Buffer:
    def __init__(self):
        self.states_t = []
        self.actions_t = []
        self.actions_log_prob_t = []
        self.returns_t = []


    def store(self, state_t: np.ndarray, action_t: Tensor, action_log_prob_t: Tensor, return_t: float):
        self.states_t.append(state_t)
        self.actions_t.append(action_t)
        self.actions_log_prob_t.append(action_log_prob_t)
        self.returns_t.append(return_t)


    def get_all(self) -> Tuple[List[np.ndarray], List[Tensor], List[Tensor], List[float]]:
        return (self.states_t, self.actions_t, self.actions_log_prob_t, self.returns_t)
    
    
    def sample(self, minibatch_size: int) -> Tuple[List[np.ndarray], List[Tensor], List[Tensor], List[float]]:
        idxs = np.random.randint(0, len(self.states_t), size=minibatch_size)
        states_mb = [self.states_t[i] for i in idxs]
        actions_mb =[self.actions_t[i] for i in idxs]
        actions_log_prob_mb = [self.actions_log_prob_t[i] for i in idxs]
        returns_mb = [self.returns_t[i] for i in idxs]
        return states_mb, actions_mb, actions_log_prob_mb, returns_mb
    
    
    def empty(self):
        self.states_t = []
        self.actions_t = []
        self.actions_log_prob_t = []
        self.returns_t = []


# Parameterized policy pi(a|s; w)
class Actor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int):
        super().__init__()

        layer_size = 128

        self.net = nn.Sequential(
            nn.Linear(state_dim, layer_size),
            nn.Tanh(),
            nn.Linear(layer_size, layer_size),
            nn.Tanh()
        )

        self.mean_layer = nn.Linear(layer_size, action_dim)
        self.log_std_layer = nn.Linear(layer_size, action_dim)
        # Initialize log_std to a fixed value
        initial_log_std = 0.0
        nn.init.constant_(self.log_std_layer.weight, 0)
        nn.init.constant_(self.log_std_layer.bias, initial_log_std)


    def forward(self, state: Tensor) -> Tuple[Tensor, Tensor]:
        s = self.net(state)
        mean = self.mean_layer(s)
        std = self.log_std_layer(s).exp()

        distribution = Normal(mean, std)

        action_sample = distribution.sample().squeeze(0)

        action_log_prob = distribution.log_prob(action_sample).sum(-1)

        return action_sample, action_log_prob
    

    def get_action_log_prob(self, states: Tensor, actions: Tensor) -> Tensor:
        s = self.net(states)
        mean = self.mean_layer(s)
        std = self.log_std_layer(s).exp()

        distribution = Normal(mean, std)

        action_log_prob = distribution.log_prob(actions).sum(-1)

        return action_log_prob
    

# Parameterized value function v(s; theta)
class Critic(nn.Module):
    def __init__(self, state_dim: int):
        super().__init__()

        layer_size = 128

        self.net = nn.Sequential(
            nn.Linear(state_dim, layer_size),
            nn.ReLU(),
            nn.Linear(layer_size, layer_size),
            nn.ReLU(),
            nn.Linear(layer_size, 1)
        )


    def forward(self, state: Tensor) -> Tensor:
        value = self.net(state)
        value = value.squeeze(1)
        
        return value
    

class REINFORCE:
    """
    Implemented from the Policy Gradient Methods chapter of the book
    Algorithm 3: Policy Gradient with Optimal Control Variate and Mini-batches
    The only difference is that we did not use mini-batches. This means that the value epoch and
    policy epoch loops are absent, and computations are done on the whole batch
    """
    def __init__(self, 
                 env,
                 state_dim: int, 
                 action_dim: int, 
                 min_actions: float, 
                 max_actions: float,
                 actor_lr: float = 1e-4,
                 critic_lr: float = 3e-3):
        
        if actor_lr >= critic_lr:
            print("Warning: Actor learning rate should be lower than Critic learning rate.")

        # Initialize policy parameters w
        self.actor = Actor(state_dim, action_dim)
        # Initialize value function baseline parameters theta 
        self.critic = Critic(state_dim)

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=critic_lr)

        self.min_actions = min_actions
        self.max_actions = max_actions
        self.actions_center = (max_actions + min_actions) / 2
        self.actions_magnitude = max_actions - self.actions_center

        self.env = env


    def _scale_action_to_env(self, action_sample: Tensor) -> np.ndarray:
        action = action_sample.clone() # Avoid modifying the original sample
        action = action.tanh() # Scale to [-1, 1]
        action = action.numpy() # Convert to numpy array
        action = self.actions_center + action * self.actions_magnitude # Scale to env

        return action
    

    def _get_env_reset_state(self) -> np.ndarray:
        state = self.env.reset()
        if isinstance(state, tuple):  # Gym env
            return state[0]
        return state


    def set_env(self, env):
        self.env = env


    def train(self, n_iterations: int, batch_size: int = 10):
        for iter in range(1, n_iterations + 1):
            buffer = Buffer()  # Initialize empty buffer D
            batch_rewards = []
            for b in range(batch_size): # For b = 1, ..., B
                # Collect trajectory tau_b using current policy pi_w(a|s)
                t = 0
                tau = []
                rewards = []
                done = False
                state = self._get_env_reset_state()
                while not done:
                    # Create a state tensor of size (1, state_dim) for batch size of 1
                    state_tensor = torch.FloatTensor(state).unsqueeze(0)

                    action_sample, action_log_prob = self.actor(state_tensor)

                    action = self._scale_action_to_env(action_sample)

                    step_result = self.env.step(action)

                    if len(step_result) == 5:  # Gym env
                        next_state, reward, terminated, truncated, _ = step_result
                        done = terminated or truncated
                    else:  # Calciner Env
                        next_state, reward, done, _ = step_result

                    tau.append((state, action_sample, action_log_prob))
                    rewards.append(reward)

                    state = next_state
                    t += 1

                T = t
                # Compute Monte Carlo returns G_t
                returns_t = []
                for t in range(T):
                    G_t = 0
                    for k in range(t, T):
                        G_t += rewards[k]
                    
                    returns_t.append(G_t)

                # Store tuple in buffer
                for (state_t, action_t, action_log_prob_t), return_t in zip(tau, returns_t):
                    buffer.store(state_t, action_t, action_log_prob_t, return_t)

                batch_rewards.append(sum(rewards))

            # Get entire batch from buffer
            states_b, actions_b, actions_log_prob_b, returns_b = buffer.get_all()   

            # Convert arrays to tensors
            states_tensor = torch.FloatTensor(states_b)
            actions_tensor = torch.stack(actions_b)
            actions_log_prob_tensor = torch.stack(actions_log_prob_b).squeeze(1)
            returns_tensor = torch.FloatTensor(returns_b)

            # Compute value loss
            values = self.critic.forward(states_tensor).squeeze(-1)
            value_loss = ((values - returns_tensor) ** 2).mean()

            # Update value function baseline
            self.critic_optimizer.zero_grad()
            value_loss.backward()
            self.critic_optimizer.step()

            # Compute Advantages
            values = self.critic.forward(states_tensor).squeeze(-1).detach()
            advantages = returns_tensor - values
            # Normalize advantages
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            # Compute policy loss 
            # We take the old saved action log probs, as they wouldn't change if we recomputed them
            # since the policy parameters haven't changed yet
            policy_loss = -(actions_log_prob_tensor * advantages).mean()

            # Update policy
            self.actor_optimizer.zero_grad()
            policy_loss.backward()
            self.actor_optimizer.step()

            if iter % 10 == 0:
                print(f"Iteration {iter}: Average Batch Reward = {np.mean(batch_rewards):.2f}")


    def test(self, n_episodes: int) -> Tuple[List[List[float]], List[List[float]], List[List[float]]]:
        test_states = []
        test_actions = []
        test_rewards = []
        for ep in range (1, n_episodes + 1):
            state = self._get_env_reset_state()
            done = False
            total_reward = 0.0
            states = []
            actions = []
            rewards = []
            while not done:
                action = self.get_action(state)

                step_result = self.env.step(action)
                if len(step_result) == 5:  # Gym env
                        next_state, reward, terminated, truncated, _ = step_result
                        done = terminated or truncated
                else:  # Calciner Env
                        next_state, reward, done, _ = step_result
                total_reward += reward
                state = next_state

                states.append(state)
                actions.append(action)
                rewards.append(reward)

            print(f"Test Episode {ep}: Total Reward = {total_reward:.2f}")
            test_states.append(states)
            test_actions.append(actions)
            test_rewards.append(rewards)

        return test_states, test_actions, test_rewards

    
    def get_action(self, state: np.ndarray) -> np.ndarray:
        state_tensor = torch.FloatTensor(state).unsqueeze(0)

        with torch.no_grad():
            action_sample, _ = self.actor(state_tensor)

        action = self._scale_action_to_env(action_sample)

        return action
    

    def save_policy(self, filepath):
        torch.save(self.actor.state_dict(), filepath + ".pt")

    
    def load_policy(self, filepath):
        self.actor.load_state_dict(torch.load(filepath + ".pt"))

                    




        
