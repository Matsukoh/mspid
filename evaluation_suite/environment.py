"""Standard, unguided ReWACS environment and observation adapter."""


def make_environment(cfg):
    from rewacs.envs import CrowdSim
    from rewacs.envs.policy.policy_factory import policy_factory
    from rewacs.envs.utils.robot import Robot

    env = CrowdSim()
    env.configure(cfg)
    robot = Robot(cfg, "robot")
    robot.time_step = env.time_step
    policy = policy_factory[cfg.robot.policy]()
    policy.safety_space = 0 if robot.visible else 0.15
    robot.set_policy(policy)
    env.set_robot(robot)
    return env


def observation_builder(cfg, device):
    from rewacs.envs.utils.state import ObservableState
    from rewacs.envs.utils.transformations import GetRobotFrameObs

    transform = GetRobotFrameObs(**cfg.transfunc.model_dump())

    def observe(robot, humans):
        if humans:
            robot_obs, human_obs = transform(robot, humans)
        else:
            robot_obs, human_obs = transform(robot, [ObservableState(0, 0, 0, 0, 0)])
            human_obs = human_obs[:0]
        return robot_obs.unsqueeze(0).to(device), human_obs.unsqueeze(0).to(device)

    return observe


def snapshot(env):
    def agent_state(agent):
        return {
            "position": list(agent.get_position()),
            "goal": list(agent.get_goal_position()),
            "velocity": [agent.vx, agent.vy],
            "radius": float(agent.radius),
            "v_pref": float(agent.v_pref),
        }

    return {
        "robot": agent_state(env.robot),
        "humans": [agent_state(h) for h in env.humans],
    }
