import numpy as np
from numpy.random import normal
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch import Tensor
from typing import List, Tuple


class ReplayBuffer:
    def __init__(self, state_dim: int, action_dim: int, max_size: int):
        self.max_size = max_size

        self.ptr = 0
        self.size = 0

        self.states = np.zeros((max_size, state_dim))
        self.actions = np.zeros((max_size, action_dim))
        self.rewards = np.zeros((max_size, 1))
        self.next_states = np.zeros((max_size, state_dim))


    def store(self, state: np.ndarray, action: np.ndarray, reward: float, next_state: np.ndarray):
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = next_state

        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)


    def sample(self, batch_size: int) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        ind = np.random.randint(0, self.size, size=batch_size)
        
        return (
            torch.FloatTensor(self.states[ind]),
            torch.FloatTensor(self.actions[ind]),
            torch.FloatTensor(self.rewards[ind]),
            torch.FloatTensor(self.next_states[ind]),
        )
    
    
    def empty(self):
        self.ptr = 0
        self.size = 0

        self.states = np.zeros_like(self.states)
        self.actions = np.zeros_like(self.actions)
        self.rewards = np.zeros_like(self.rewards)
        self.next_states = np.zeros_like(self.next_states)



class Actor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int):
        super().__init__()

        layer_size = 128

        self.net = nn.Sequential(
            nn.Linear(state_dim, layer_size),
            nn.ReLU(),
            nn.Linear(layer_size, layer_size),
            nn.ReLU(),
            nn.Linear(layer_size, action_dim),
            nn.Tanh()
        )

    
    def forward(self, state: Tensor) -> Tensor:
        action = self.net(state)

        return action
    

class Critic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int):
        super().__init__()

        layer_size = 128

        self.qA = nn.Sequential(
            nn.Linear(state_dim + action_dim, layer_size),
            nn.ReLU(),
            nn.Linear(layer_size, layer_size),
            nn.ReLU(),
            nn.Linear(layer_size, action_dim),
        )

        self.qB = nn.Sequential(
            nn.Linear(state_dim + action_dim, layer_size),
            nn.ReLU(),
            nn.Linear(layer_size, layer_size),
            nn.ReLU(),
            nn.Linear(layer_size, action_dim),
        )

    
    def forward(self, state: Tensor, action: Tensor) -> Tuple[Tensor, Tensor]:
        state_action = torch.cat([state, action], 1)

        q_value_A = self.qA(state_action)
        q_value_B = self.qB(state_action)

        return q_value_A, q_value_B
    

    def get_qA(self, state: Tensor, action: Tensor) -> Tensor:
        state_action = torch.cat([state, action], 1)

        q_value_A = self.qA(state_action)

        return q_value_A


class TD3:
    """
    Implemented from the Fitted Q-Iteration for Continuous Action Spaces chapter of the book
    Algorithm 5: Twin Delayed Deep Deterministic Policy Gradient (TD3)
    The only difference is that the min of the twin targets is 0 for a terminal state
    """
    def __init__(self,
                 env,
                 state_dim: int,
                 action_dim: int,
                 min_actions: float,
                 max_actions: float,
                 actor_lr: float = 3e-4,
                 critic_lr: float = 3e-4,
                 buffer_size: int = 100000
                 ):
        
        self.env = env 
        self.min_actions = min_actions
        self.max_actions = max_actions
        self.actions_center = (max_actions + min_actions) / 2
        self.actions_magnitude = max_actions - self.actions_center
        self.action_dim = action_dim

        # Initialize replay buffer with capacity B
        self.buffer = ReplayBuffer(state_dim, action_dim, buffer_size)

        # Initialize policy parameters w
        self.actor = Actor(state_dim, action_dim)
        # Set target policy parameters to initial policy parameters w_0
        self.actor_target = copy.deepcopy(self.actor)

        # Initialize q-function parameters theta^A and theta^B
        self.critic = Critic(state_dim, action_dim)
        # Set target q-function parameters to initial q-function parameters theta_0^A and theta_0^B
        self.critic_target = copy.deepcopy(self.critic)

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=critic_lr)

    
    def set_env(self, env):
        self.env = env 


    def _scale_action_to_env(self, action: np.ndarray) -> np.ndarray:
        action = self.actions_center + action * self.actions_magnitude 

        return action
    
    
    def _get_env_reset_state(self) -> np.ndarray:
        state = self.env.reset()
        if isinstance(state, tuple):  # Gym env
            return state[0]
        return state
    

    def train(self, 
              n_episodes: int,
              gamma: float = 0.99,
              mini_batch_size: int = 256,
              policy_delay: int = 2,
              ema_rate: float = 0.005,
              target_noise: float = 0.2,
              noise_clip: float = 0.5,
              exploration_noise: float = 0.05
            ):   

        t = 0
        # Reset replay buffer (same as initialization)
        self.buffer.empty()

        for ep in range(1, n_episodes + 1):
            # Observe current state s
            state = self._get_env_reset_state()
            done = False 

            total_reward = 0

            while not done:
                state_tensor = torch.FloatTensor(state).unsqueeze(0)

                # --- Data collection with exploration noise ---
                # Select action
                with torch.no_grad():
                    action = self.actor.forward(state_tensor).squeeze(0).numpy() 

                noise = normal(0, exploration_noise, self.action_dim)

                action = (action + noise).clip(-1, 1)

                action_env = self._scale_action_to_env(action)
                # Execute action and observe next_state and reward
                step_result = self.env.step(action_env)

                if len(step_result) == 5:  # Gym env
                    next_state, reward, terminated, truncated, _ = step_result
                    done = terminated or truncated
                else:  # Calciner Env
                    next_state, reward, done, _ = step_result

                if done:
                    next_state = None
                # Store transition (s,a,r,s') (the oldest is replaced with buffer logic)
                self.buffer.store(state, action, reward, next_state)
                # ------

                state = next_state
                t += 1

                total_reward += reward

                if self.buffer.size >= mini_batch_size:
                    # Sample mini-batch of b transitions
                    states, actions, rewards, next_states = self.buffer.sample(mini_batch_size)
                    # --- Target policy smoothing ---
                    noise = normal(0, target_noise, (mini_batch_size, self.action_dim))
                    noise = noise.clip(-noise_clip, noise_clip).astype(np.float32)

                    with torch.no_grad():
                        target_actions = self.actor_target.forward(next_states)

                    target_actions += noise # a~_i
                    # ------

                    # --- Minimum of twin targets ---
                    targets_A, targets_B = self.critic_target.forward(next_states, target_actions)
                    min_targets = torch.min(targets_A, targets_B)
                    # Replace terminal next states with targets = 0
                    min_targets = torch.nan_to_num(min_targets, 0)

                    targets = rewards + gamma * min_targets
                    # ------

                    # --- Update both Q-networks toward same targets ---
                    qA, qB = self.critic.forward(states, actions)

                    qA_loss = ((qA - targets) ** 2).mean()
                    qB_loss = ((qB - targets) ** 2).mean()

                    critic_loss = qA_loss + qB_loss

                    self.critic_optimizer.zero_grad()
                    critic_loss.backward()
                    self.critic_optimizer.step()
                    # ------

                    # --- Delayed policy update and target network update ---
                    if t % policy_delay == 0:
                        # Compute a = pi_w_t(s)
                        actor_actions = self.actor.forward(states)
                        # In the book we add the loss, but Adam is a minimizer so here the loss is negative
                        actor_loss = -self.critic.get_qA(states, actor_actions).mean()

                        self.actor_optimizer.zero_grad()
                        actor_loss.backward()
                        self.actor_optimizer.step()
                        # EMA parameter update for theta^A_target and theta^B_target
                        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                            target_param.data.copy_(ema_rate * param.data + (1 - ema_rate) * target_param.data)
                        # EMA parameter update for w_target
                        for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                            target_param.data.copy_(ema_rate * param.data + (1 - ema_rate) * target_param.data)
                    # ------


            if ep % 10 == 0:
                print(f"Episode {ep}: Total reward = {total_reward:.2f}")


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
            action = self.actor.forward(state_tensor).squeeze(0).numpy() 

        action = self._scale_action_to_env(action)

        return action
    

    def save_policy(self, filepath):
        torch.save(self.actor.state_dict(), filepath + ".pt")

    
    def load_policy(self, filepath):
        self.actor.load_state_dict(torch.load(filepath + ".pt"))


            
