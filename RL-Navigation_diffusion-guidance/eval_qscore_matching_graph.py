import gym
from tqdm import tqdm
import wandb
import numpy as np

import os

from QSM.score_matching_learner_batch import ScoreMatchingLearner
from torch.utils.data import DataLoader
import configparser
import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.env import crowdsim_env, StateTransformation
from crowd_sim.envs.utils.info import *
from utils.env import convert_action
from crowd_sim.envs.utils.state import JointState
from dipo.replay_memory import ReplayMemory
from numpy.lib.function_base import average
import random
import argparse
import csv

def readParser():
    parser = argparse.ArgumentParser(description='Diffusion Policy')

    parser.add_argument('--seed', type=int, default=0, metavar='N',
                        help='random seed (default: 0)')
    parser.add_argument('--human', type=int, default=5, metavar='N',
                        help='human num (default: 0)')


    parser.add_argument("--current_scenario", type=str, default="circle_crossing", metavar='S',
                        help="current_scenario, circle_crossing or square_crossing or front_corridor or circle_front")

    return parser.parse_args()
def set_random_seeds(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return None
def evaluate(env, agent, transfunc,episodes=10,scenario='val',output_name='a'):
    ###############################
    success_times = []
    collision_times = []
    timeout_times = []
    success = 0
    collision = 0
    timeout = 0
    too_close = 0
    min_dist = []
    collision_cases = []
    timeout_cases = []
    discount=0.9
    rewards = []
    process_time = []
    sum_rewards = 0.0
    sum_cdrs = 0.0
    sum_returns = 0.0
    ###############################
    for i in tqdm(range(episodes)):
        o_r = env.reset(scenario)
        joint_obs = JointState(env.robot.get_full_state(), o_r)
        robot_obs, human_obs = transfunc(joint_obs)
        state = torch.cat([robot_obs,human_obs.view(-1)], dim=0)
        episode_reward = 0.
        done = False
        while not done:
            a,elapsed_time = agent.sample_action(state, eval=True)
            action = convert_action(a)
            #print(action)
            obs_r, reward, done, info = env.step(action)
            joint_obs = JointState(env.robot.get_full_state(), obs_r)
            robot_obs, human_obs = transfunc(joint_obs)
            next_state = torch.cat([robot_obs,human_obs.view(-1)], dim=0)
            #episode_reward += reward
            state = next_state
            sum_rewards += reward
            process_time.append(elapsed_time)
            rewards.append(reward)

        if isinstance(info, Discomfort):
            too_close += 1
            min_dist.append(info.min_dist)
        if isinstance(info, ReachGoal):
            success += 1
            # print(success,'/',i+1)
            success_times.append(env.global_time)
        elif isinstance(info, Collision_human):
            collision += 1
            collision_cases.append(i)
            collision_times.append(env.global_time)
        elif isinstance(info, Timeout):
            timeout += 1
            timeout_cases.append(i)
            timeout_times.append(env.time_limit)
        if scenario == 'val':
            cdr = sum(
                [
                    pow(discount, t * env.robot.time_step * env.robot.v_pref) * r
                    for t, r in enumerate(rewards)
                ]
            )
        step_returns = []
        for step in range(len(rewards)):
            step_return = sum(
                [
                    pow(discount, t * env.robot.time_step * env.robot.v_pref)
                    * reward
                    for t, reward in enumerate(rewards[step:])
                ]
            )
            step_returns.append(step_return)
        sum_returns += average(step_returns)
            # sum_cdrs += cdr
        env.render()
    #     if scenario == "test":
    #         if i <= 10:
    #             path = './diffusion/videos/qsm/eval/multi/large'
    #             path = './diffusion/videos/qsm/eval/square'
    #             env.render("video", path + "/" + "eval" + str(i) + ".mp4")
    #             # path = './diffusion/trajs/qsm/multi'
    #             # env.render("traj", path + "/" +" eval" + str(i) + ".png")    
    #     del rewards[:]

    # # if scenario == 'val':
    # # avg_reward = sum_rewards / episodes
    # avg_return = sum_returns / episodes
    # # avg_cdr = sum_cdrs / episodes
    # success_rate = success / episodes
    # collision_rate = collision / episodes
    # timeout_rate = timeout / episodes
    # assert success + collision + timeout == episodes
    # avg_nav_time = (
    #     sum(success_times) / len(success_times)
    #     if success_times
    #     else env.time_limit
    # )
    # average_time = sum(process_time) / len(process_time)

    # if scenario == "test":
    #     # text_path = './diffusion/result/qsm/'
    #     text_path = './diffusion/videos/qsm/eval/multi/large/'
    #     print("----------------------------")
    #     print("Scenario : " + str(env.test_scenario) + "-" + str(scenario))
    #     print("----------------------------")
    #     print(
    #         f"Success Rate {success_rate} Collision Rate: {collision_rate:.3f} Timeout Rate: {timeout_rate:.3f} Success Time: {avg_nav_time:.3f}"
    #     )
    #     print(f"Average Return: {avg_return:.3f}")
    #     print(average_time)
    #     print("----------------------------")
    #     with open(text_path + output_name + ".csv", mode="w") as f:
    #         writer = csv.writer(f)
    #         header = [
    #             "Success Rate",
    #             "Collision Rate",
    #             "Timeout Rate",
    #             "Success Time",
    #             "Average Return",
    #         ]
    #         results = [
    #             success_rate,
    #             collision_rate,
    #             timeout_rate,
    #             avg_nav_time,
    #             avg_return,
    #         ]
    #         writer.writerow(header)
    #         writer.writerow(results)

    #     with open(text_path + output_name + ".txt", mode="w") as f:
    #         f.write("----------------------------" + "\n")
    #         f.write(
    #             "Scenario : "
    #             + str(env.test_scenario)
    #             + "-"
    #             + str(scenario)
    #             + "\n"
    #         )
    #         f.write("----------------------------" + "\n")
    #         f.write(
    #             f"Success Rate {success_rate} Collision Rate: {collision_rate:.3f} Timeout Rate: {timeout_rate:.3f} Success Time: {avg_nav_time:.3f}\n"
    #         )
    #         f.write(
    #             f"Average Return: {avg_return:.3f}"
    #         )
    #         f.write("----------------------------\n")
    if scenario == 'val':
        return avg_cdr
def main(args=None):
    memory_size = 10000000
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # device = torch.device("cpu")
    config = configparser.ConfigParser()
    config_path = "configs/diffusion_config.ini"
    config.read(config_path, encoding="utf-8")
    num_steps = config.getint("Train", "itr_num_rl")#10000#12000
    start_steps = config.getint("Exploration", "total_ep")#2000
    eval_interval = config.getint("Evaluation", "eval_freq")#1000
    val_steps = config.getint("Evaluation","val_num")#100
    eval_steps = config.getint("Evaluation", "final_eval_num")#500
    seed_num = args.seed#19#config.getint("Random","seed")
    set_random_seeds(0)
    env, robot = crowdsim_env(policy="orca")
    projection_dim = config.getint("Model","projection_dim")
    max_action = config.getfloat("Environment", "max_action")
    env.set_human_num(args.human)
    env.set_current_scenario(args.current_scenario)
    if args.human==0:
        transfunc = lambda x: StateTransformation(
            env, kinematics="non-holonomic", device=device
        ).no_human_rotate(x)
    else:
        transfunc = lambda x: StateTransformation(
            env, kinematics="non-holonomic", device=device
        ).no_human_rotate(x)
    
    obs_dim = config.getint("Environment", "obs_dim")
    r_obs_dim = config.getint("Environment","r_obs_dim")
    state_dim = obs_dim*config.getint("Environment","pedestrien_num") + r_obs_dim
    #state_dim = config.getint("Environment", "obs_dim") + config.getint("Environment","r_obs_dim")
    action_dim = config.getint("Environment", "action_dim")
    lr_rl = config.getfloat("Train", "lr_rl")
    batch_size = config.getint("Train","batch_size")
    itr_num = config.getint("Train","rl_per_itr")
    M = config.getint("Train","M")
    n_timesteps = config.getint("Train","n_timesteps")
    consistent_M = config.getboolean("Train","consistent_M")
    tau = config.getfloat("Train","tau")
    use_eta = config.getboolean("Train","use_eta")
    gc = True
    # save_dir = './diffusion/model/qsm/graph/circle_100000/mini_batch/noise/seed'+str(seed_num)

    memory = ReplayMemory(state_dim, action_dim, memory_size, device)

    agent = ScoreMatchingLearner(state_dim=state_dim,
                    action_dim=action_dim,
                    obs_dim=obs_dim,
                    r_obs_dim=r_obs_dim,
                    projection_dim=projection_dim,
                    max_action=max_action,
                    device=device,
                    tau=tau,
                    memory=memory,
                    beta_schedule=config.get("Train","beta_schedule"),
                    n_timesteps=n_timesteps,
                    lr=lr_rl,
                    lr_decay=False,
                    lr_maxt=num_steps,
                    M=M,
                    consistent_M=consistent_M,
                    use_eta=use_eta,
                    gc=gc,
                    eval=True,
                    random_sample=True,
                    )
    max_cdr = float("-inf")
    agent.load_model(save_dir)
    evaluate(env, agent, transfunc ,eval_steps,scenario='test',output_name='M_'+ str(M) + '_seed' + str(seed_num) + '_human' + str(args.human))

if __name__ == "__main__":
    args = readParser()
    main(args)