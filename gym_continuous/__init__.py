from gymnasium.envs.registration import register

register(
    id='CartPoleContinuous-v1',
    entry_point='gym_continuous.cart_pole_continuous:CartPoleContinuousEnv',
    max_episode_steps=500,
    reward_threshold=475.0,
)