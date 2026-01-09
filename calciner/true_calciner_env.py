import numpy as np

from calciner import CalcinerSimulator

from typing import Tuple, Dict


class TrueCalcinerEnv():
    """Environnement for testing (or even training) on the true calciner physics model"""
    def __init__(self, episode_length: int = 50, N_z: int = 20, d_t: float = 0.1, 
                 alpha_min: float = 0.95, start_mode: str = 'random'):
        self.N_z = 20
        self.c_in_nominal = 0.15  # Nominal kaolinite inlet concentration
        self.alpha_min = alpha_min
        self.start_mode = start_mode

        self.state_dim = 140
        self.action_dim = 2
        self.min_actions = np.array([900.0, 550.0])
        self.max_actions = np.array([1350.0, 800.0])

        self.simulator = CalcinerSimulator(N_z, d_t)
        self.episode_length = episode_length
        self.reset()


    def reset(self, start_mode: str = None) -> np.ndarray:
        """
        Resets the environnement and returns a new initial state

        Args:
            start_mode: The mode for random state sampling in the simulator
        """
        if not start_mode:
            start_mode = self.start_mode
        self.state = self.simulator.sample_random_state(start_mode)
        self.t = 0

        return self.state


    def _compute_conversion(self, state: np.ndarray) -> float:
        """
        Stolen from SurrogateCalcinerEnv

        Compute conversion from kaolinite concentration at outlet.
        """
        c_kao_out = state[self.N_z - 1]  # Last cell of first species
        alpha = 1.0 - c_kao_out / self.c_in_nominal
        return np.clip(alpha, 0, 1)


    def _compute_reward(self, state: np.ndarray, action: np.ndarray) -> float:
        """
        Stolen from SurrogateCalcinerEnv

        Reward = -energy_cost - constraint_penalty
        
        Students can modify this if they want to experiment with
        different reward shaping strategies.
        """
        T_g_in = action[0]
        
        # Energy cost (linear in temperature)
        energy = (T_g_in - 900.0) / (1350.0 - 900.0)
        
        # Constraint penalty
        alpha = self._compute_conversion(state)
        violation = max(0, self.alpha_min - alpha)
        penalty = 100.0 * violation ** 2
        
        return -energy - penalty


    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        """Step to the next state by applying actions"""
        self.state = self.simulator.step(self.state, actions)
        reward = self._compute_reward(self.state, actions)

        self.t += 1
        done = self.t >= self.episode_length

        # Info dict
        T_g_in, T_s_in = actions[0], actions[1]
        alpha = self._compute_conversion(self.state)
        info = {
            'alpha': alpha,
            'T_g_in': T_g_in,
            'T_s_in': T_s_in,
            'energy': (T_g_in - 900.0) / (1350.0 - 900.0),
            'violation': max(0, self.alpha_min - alpha),
        }

        return self.state.copy(), reward, done, info