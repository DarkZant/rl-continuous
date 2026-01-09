from gymnasium.envs.classic_control.cartpole import CartPoleEnv
from gymnasium import spaces
import numpy as np


class CartPoleContinuousEnv(CartPoleEnv):
    """
    Continuous-action version of CartPole-v1.

    Action: a 1-D float in [-max_force, max_force], representing the force applied to the cart.
    """
    metadata = CartPoleEnv.metadata

    def __init__(self, max_force=10.0, render_mode=None):
        super().__init__(render_mode=render_mode)
        self.max_force = max_force

        # Replace discrete action space with continuous
        self.action_space = spaces.Box(
            low=np.array([-self.max_force], dtype=np.float32),
            high=np.array([self.max_force], dtype=np.float32),
            dtype=np.float32,
        )

    def step(self, action):
        """
        action: np.array([force]) in [-max_force, max_force]
        """
        # Clip the action to ensure safety
        force = float(np.clip(action[0], -self.max_force, self.max_force))

        # Original CartPole expects force = +/- self.force_mag
        # We override that by directly applying our continuous value
        self.force_mag = 1.0  # keep internal consistency
        self.force = force

        # Copy of original CartPole step, with force replaced
        x, x_dot, theta, theta_dot = self.state
        costheta = np.cos(theta)
        sintheta = np.sin(theta)

        temp = (force + self.polemass_length * theta_dot * theta_dot * sintheta) / self.total_mass
        thetaacc = (self.gravity * sintheta - costheta * temp) / \
                   (self.length * (4.0/3.0 - self.masspole * costheta * costheta / self.total_mass))
        xacc = temp - self.polemass_length * thetaacc * costheta / self.total_mass

        # Update using Euler integration
        x = x + self.tau * x_dot
        x_dot = x_dot + self.tau * xacc
        theta = theta + self.tau * theta_dot
        theta_dot = theta_dot + self.tau * thetaacc

        self.state = (x, x_dot, theta, theta_dot)

        done = (
            x < -self.x_threshold
            or x > self.x_threshold
            or theta < -self.theta_threshold_radians
            or theta > self.theta_threshold_radians
        )
        terminated = bool(done)

        reward = 1.0  # same reward as original

        if self.render_mode == "human":
            self.render()

        return np.array(self.state, dtype=np.float32), reward, terminated, False, {}
