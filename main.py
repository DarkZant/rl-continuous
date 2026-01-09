import matplotlib
try:
    matplotlib.use('TkAgg')
except ImportError:
    pass  

import numpy as np
import torch
import matplotlib.pyplot as plt

from calciner import *
from algorithms import *

import gymnasium as gym
from gym_continuous import *

from typing import Dict


def set_seed(seed=42):
    """Set the random seed for numpy and PyTorch"""
    torch.manual_seed(seed)
    np.random.seed(seed)


def gym_env_test(agent_class, train_iters=200, env_name="CartPoleContinuous-v1"):
    """Train an test an agent on one of the continuous gymnasium environnements"""
    gym_env = gym.make(env_name)
    state_dim = gym_env.observation_space.shape[0]
    action_dim = gym_env.action_space.shape[0]
    min_actions = gym_env.action_space.low
    max_actions = gym_env.action_space.high

    agent = agent_class(gym_env, 
                        state_dim=state_dim, 
                        action_dim=action_dim, 
                        min_actions=min_actions, 
                        max_actions=max_actions,
                        )
    
    agent.train(
        train_iters,
    )
    print("Training done.")
    gym_env = gym.make(env_name, render_mode="human")
    agent.set_env(gym_env)
    input("Ready for testing. Press enter to start.")
    agent.test(5)


class TargetEnv:
    """Simple target control environnement"""
    def __init__(self, target_value=1261.15):
        self.target = target_value
        self.step_count = 0
        self.state = [1100.0]

    def reset(self):
        self.step_count = 0
        return self.state

    def step(self, action):
        if isinstance(action, (list, np.ndarray)):
            action = action[0]
        dist = abs(action - self.target)
        reward = -((dist * 0.01) ** 2)
        if dist < 10.0:
            reward += 100.0
        self.step_count += 1
        done = self.step_count >= 10 
        truncate = False
        
        return self.state, reward, done, truncate, {}
    

def target_env_test(agent_class):
    """Test an agent to see if it is implemented properly on a simple target control environnement"""
    target_env = TargetEnv()
    agent = agent_class(target_env, state_dim=1, action_dim=1, min_action=900, max_action=1300)
    agent.train(
        5000,
    )
    print("-" * 50)
    for state in range(900, 1301, 50):
        action = agent.get_action([state])
        if isinstance(action, (list, np.ndarray)):
            action = action[0]
        print(f"State: {state} => Action: {action:.2f}")


def print_evaluation_results(results: Dict):
    """Pretty printer for a dictionnary of results"""
    for key, value in results.items():
        print(key + ":", value)


def calciner_env_test():
    """
    Train an agent on the simplified environnement and evaluate it against the 
    constant temperature baseline. Plot results and save them.
    """
    EPISODE_LENGTH = 40
    GAMMA = -(1 / EPISODE_LENGTH - 1)
    calciner_env = CalcinerEnv(episode_length=EPISODE_LENGTH)
    agent = PPO(calciner_env, 
                state_dim=3, 
                action_dim=1, 
                min_actions=900, 
                max_actions=1300
                )
    
    agent.train(750,
                gamma=GAMMA
                )

    baseline = ConstantTemperatureController()
    EVALUATION_EPISODES = 10
    print("-" * 50 + "\nConstant Temperature Controller Results:")
    baseline_results = evaluate_baseline(calciner_env, baseline, EVALUATION_EPISODES)
    print_evaluation_results(baseline_results)
    print("-" * 50 + "\nRL Algorithm Results:")
    reinf_results = evaluate_baseline(calciner_env, agent, EVALUATION_EPISODES)
    print_evaluation_results(reinf_results)
    print("-" * 50)

    test_states, test_actions, test_rewards = agent.test(1)
    states, actions, rewards = np.array(test_states[0]), np.array(test_actions[0]), np.array(test_rewards[0])

    _, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
    
    # Rewards
    ax1.plot(rewards, color='#1f77b4', linewidth=1.5, label='Reward')
    ax1.set_title('Rewards', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Value')
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper right')

    # Actions
    ax2.plot(actions, color='#2ca02c', label='Action')
      
    ax2.set_title('Actions', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Action Value')
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='upper right')

    # States
    state_names = ["Conversion", "Min Conversion"]
    for i in range(2):
        ax3.plot(states[:, i], label=f'{state_names[i]}')

    ax3.set_title('States', fontsize=14, fontweight='bold')
    ax3.set_ylabel('State Value')
    ax3.set_xlabel('Steps', fontsize=12)
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc='lower right')

    # 3. Final Layout Adjustments
    plt.savefig(f'training_results_reinforce.png')
    plt.show()
    print("Plotted trajectory states, actions and rewards.")


MODELS_BASE_PATH = 'models/'

def train_ppo(env: SurrogateCalcinerEnv):
    """Training for PPO with easy to change hyperparameters"""
    ppo = PPO(env, env.state_dim, env.action_dim, env.min_actions, env.max_actions,
              
              )
    
    ppo.train(
        n_iterations=500,
        batch_size=10,
        ppo_epochs=10,
        clip_epsilon=0.2,
        gamma=0.99,
        lambda_=0.95
    )

    return ppo


def train_td3(env: SurrogateCalcinerEnv):
    """Training for TD3 with easy to change hyperparameters"""
    td3 = TD3(env, env.state_dim, env.action_dim, env.min_actions, env.max_actions,
              
              )
    
    td3.train(
        n_episodes=500,
        gamma=0.99,
        mini_batch_size=256,
        target_noise=0.2,
        noise_clip=0.5,
        exploration_noise=0.05
    )

    return td3


def train_model_on_surrogate_env():
    saved_model = torch.load("calciner/surrogate_model.pt")
    nn = SpatiallyAwareDynamics()
    nn.load_state_dict(saved_model["model_state_dict"])

    surrogate_model = SurrogateModel(nn, saved_model['norm_params'])
    EPISODE_LENGTH = 50
    env = SurrogateCalcinerEnv(surrogate_model, episode_length=EPISODE_LENGTH, control_T_s=True)

    agent = train_ppo(env)
    # agent = train_td3(env)

    print("-" * 50)
    print("Training done!\n")

    save = input("Do you want to save this policy? (<y/n>): ")
    if save == "y":
        filename = input("Enter a file name for the agent: ")
        path = MODELS_BASE_PATH + filename
        agent.save_policy(path)
        print("Agent's policy successfully saved to " + f'"{path}.pt"!\n' + "-" * 50)

    return agent


def validate_agent_on_true_physics(agent):
    env = TrueCalcinerEnv()

    agent.set_env(env)

    test_states, test_actions, test_rewards = agent.test(5)
    states, actions, rewards = np.array(test_states[0]), np.array(test_actions[0]), np.array(test_rewards[0])
    

    # TODO Plot true physics validation results


def load_agent(agent_class, filename):
    """
    Loads the agent's policy stored in filename.pt  

    Args:
        agent_class: REINFORCE, PPO or TD3
        filename: The name of the file in part2/models/, without the .pt extension  
    """
    env = TrueCalcinerEnv()

    agent = agent_class(env, env.state_dim, env.action_dim, env.min_actions, env.max_actions)
    policy_file = MODELS_BASE_PATH + filename
    try:
        agent.load_policy(policy_file)
        print(f"{filename}.pt policy loaded successfully.")
    except FileNotFoundError:
        print(f"ERROR: {filename} is not a saved model in part2/models/")
        print("Returning untrained agent.")
    print("-" * 50)

    return agent


def main():
    # set_seed(5)
    
    # Gym Tests
    # gym_env_test(TD3, 'Pendulum-v1')
    gym_env_test(PPO)

    # Easy target environnement test
    # target_env_test(PPO)

    # calciner_env_test()

    # agent = train_model_on_surrogate_env()
    # agent = load_agent(TD3, "td3")
    # validate_agent_on_true_physics(agent)
    


if __name__ == "__main__":
    main()
