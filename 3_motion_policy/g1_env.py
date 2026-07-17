
class G1Env:
    def __init__(self):
        """
        obs:
        state:
        dof pos 23
        dof vel 23
        base_ang_vel 3
        base_lin_vel 3

        # future_pos 23 * T
        """

        # state: 23 dof, base_ang_vel, base_lin_vel

        pass
    def step(self, action):
        """
        return: obs, reward, done, info
        """
        pass
    def reset(self):
        pass

    # def compute_observation(self):
    #     pass

    # def compute_reward(self):
    #     pass

    # def compute_done(self):
    #     pass
