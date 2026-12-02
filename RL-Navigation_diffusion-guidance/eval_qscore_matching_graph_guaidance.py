import gym
from tqdm import tqdm
import wandb
import numpy as np

import os

from QSM.score_matching_learner_sample import ScoreMatchingLearner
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
from scipy.fftpack import fft
from scipy.spatial.distance import cdist
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean
def readParser():
    parser = argparse.ArgumentParser(description='Diffusion Policy')

    parser.add_argument('--qsm_model', type=str, default="linear", metavar='N',
                        help='normal ,linear ,exp, sigmoid, soft_Q')
    
    parser.add_argument('--model_seed', type=int, default=17, metavar='N',
                        help='random seed (default: 17)')
    
    parser.add_argument('--set_seed', type=int, default=0, metavar='N',
                        help='random seed (default: 0)')
    
    parser.add_argument('--human', type=int, default=3, metavar='N',
                        help='human num (default: 3)')
    parser.add_argument("--environment_mode", type=str, default="", metavar='S',
                        help=" accompany, wall , smooth, ")
    parser.add_argument('--guidance', action="store_true", help="guidance")

    parser.add_argument("--current_scenario", type=str, default="circle_crossing", metavar='S',
                        help="current_scenario, circle_crossing or square_crossing or front_corridor or circle_front")

    parser.add_argument('--gain_lpf', type=float, default=1, metavar='G',
                        help='Lowpass filter')

    parser.add_argument("--render_num", type=int, default=10,metavar='N',help="Rendering count")

    parser.add_argument("--scale", type=float, default=5,metavar='N',help="Timescale")

    parser.add_argument("--visible", type=str, default="visible", metavar='S',help="visible or invisible")

    parser.add_argument("--over_write", action="store_true", help="over_write")

    parser.add_argument("--goal_x", type=float, default=0.0,metavar='N',help="Rendering count")

    parser.add_argument("--goal_y", type=float, default=4.0,metavar='N',help="Rendering count")

    parser.add_argument("--through_x", type=float, default=0.0,metavar='N',help="Rendering count")

    parser.add_argument("--through_y", type=float, default=0.0,metavar='N',help="Rendering count")
    return parser.parse_args()

def main(args=None):
    env, robot = crowdsim_env()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # device = torch.device("cpu")
    config = configparser.ConfigParser()
    config_path = "configs/config.ini"
    config.read(config_path, encoding="utf-8")
    eval_steps = config.getint("Evaluation","final_eval_num")#500
    render_num = args.render_num#100#config.getint("Evaluation","final_eval_num")
    transfunc = lambda x: StateTransformation(
        env, kinematics="non-holonomic", device=device
    ).rotate(x)
    env.set_human_num(args.human)
    env.set_current_scenario(args.current_scenario)
    env.set_visible(args.visible)
    env.set_goal(args.goal_x,args.goal_y)
    obs_dim = config.getint("Environment", "obs_dim")
    r_obs_dim = config.getint("Environment","r_obs_dim")
    state_dim = obs_dim * config.getint("Environment", "pedestrien_num") + r_obs_dim
    projection_dim = config.getint("Model","projection_dim")
    action_dim = config.getint("Environment", "action_dim")
    max_action = config.getfloat("Environment", "max_action")
    valid_models = ['normal', 'linear', 'sigmoid', 'exp', 'soft_Q']

    # モデルのパスを辞書で管理
    model_paths = {
        'normal': "./diffusion/model/qsm/graph/circle_100000/mini_batch/M_400/seed",
        'linear': "./diffusion/model/qsm/graph/circle_100000/mini_batch/adaptive/linear/seed",
        'sigmoid': "./diffusion/model/qsm/graph/circle_100000/mini_batch/adaptive/sigmoid/seed",
        'exp': "./diffusion/model/qsm/graph/circle_100000/mini_batch/adaptive/exp/seed",
        'soft_Q': "./diffusion/model/qsm/auto/seed"
    }

    # args.qsm_modelが有効なモデルであることを確認
    if args.qsm_model not in model_paths:
        # エラーメッセージと有効な選択肢を表示
        raise ValueError(
            f"Invalid 'qsm_model' value: '{args.qsm_model}'.\n"
            f"Valid options are: {', '.join(valid_models)}.\n"
            f"Please choose one of these valid model types."
        )

    # モデルのパスを設定
    save_dir = model_paths[args.qsm_model] + str(args.model_seed)
    # save_dir = "./diffusion/model/qsm/auto/softQ/seed16_train_500000"
    if args.environment_mode == "wall":
        from QSM.guidance_models.score_matching_learner_wall import ScoreMatchingLearner
    elif args.environment_mode == "smooth":
        from QSM.guidance_models.score_matching_learner_smooth import ScoreMatchingLearner
    elif args.environment_mode == "accompany":
        from QSM.guidance_models.score_matching_learner_accompy import ScoreMatchingLearner
    elif args.environment_mode == "change_goal":
        from QSM.guidance_models.score_matching_learner_change_goal import ScoreMatchingLearner    
    elif args.environment_mode == "through_point":
        from QSM.guidance_models.score_matching_learner_through_point import ScoreMatchingLearner
    elif args.environment_mode == "human_avoidance":
        from QSM.guidance_models.score_matching_learner_human_avoidance import ScoreMatchingLearner
    else:
        from QSM.score_matching_learner_sample import ScoreMatchingLearner
    agent = ScoreMatchingLearner(state_dim=state_dim,
                action_dim=action_dim,
                obs_dim=obs_dim,
                r_obs_dim=r_obs_dim,
                projection_dim=projection_dim,
                max_action=max_action,
                device=device,
                beta_schedule='vp',
                eval=True,
                random_sample=True,
                )
    agent.load_model(save_dir)
    set_random_seeds(args.set_seed)
    if args.guidance:
        scale_str = str(int(args.scale)) if args.scale.is_integer() else str(args.scale)
    if args.environment_mode == "wall":
        env.set_wall()
        if args.guidance:
            if args.qsm_model == "normal":
                path_mp4 = './diffusion/videos/qsm/eval/wall/guidance/before_model/scale_'+ scale_str + '/' + args.visible #+'/test'
                path_traj = './diffusion/trajs/qsm/eval/wall/guidance/before_model/scale_'+ scale_str + '/' + args.visible
            else:
                path_mp4 = './diffusion/videos/qsm/eval/wall/guidance/scale_'+ scale_str + '/' + args.visible #+'/test'
                path_traj = './diffusion/trajs/qsm/eval/wall/guidance/scale_'+ scale_str + '/' + args.visible
        else:
            # path_mp4 = './diffusion/videos/qsm/eval/wall/wall_avoid/' + args.visible#+'/test'
            # path_traj = './diffusion/trajs/qsm/eval/wall/wall_avoid/' 
            if args.qsm_model == "normal":
                path_mp4 = './diffusion/videos/qsm/eval/wall/normal/before_model/' + args.visible #+'/test'
                path_traj = './diffusion/trajs/qsm/eval/wall/normal/before_model/' + args.visible
            else:
                path_mp4 = './diffusion/videos/qsm/eval/wall/normal/' + args.visible #+'/test'
                path_traj = './diffusion/trajs/qsm/eval/wall/normal/' + args.visible
        if not (os.path.isfile(path_mp4+"/wall1.mp4") and os.path.isfile(path_traj + "/wall1.pdf")):
            print(path_mp4)
            evaluate(env, agent, transfunc ,eval_steps,scenario='test', guidance=args.guidance, environment_mode=args.environment_mode, render_num=render_num, gain_lpf=args.gain_lpf, scale=args.scale,visible=args.visible,path_mp4=path_mp4,path_traj=path_traj,seed=args.model_seed)
        else:
            print("File exist")
            if args.over_write:
                print(path_mp4)
                evaluate(env, agent, transfunc ,eval_steps,scenario='test', guidance=args.guidance, environment_mode=args.environment_mode, render_num=render_num, gain_lpf=args.gain_lpf, scale=args.scale,visible=args.visible,path_mp4=path_mp4,path_traj=path_traj,seed=args.model_seed)
            else:
                evaluate(env, agent, transfunc ,eval_steps,scenario='test', guidance=args.guidance, environment_mode=args.environment_mode, render_num=render_num, gain_lpf=args.gain_lpf, scale=args.scale,visible=args.visible, seed=args.model_seed)
    elif args.environment_mode == "smooth":
        if args.gain_lpf != 1:
            path_mp4 = './diffusion/videos/qsm/eval/smooth/lpf/gain_' + str(int(args.gain_lpf*100)) + '/' + args.visible
            path_traj = './diffusion/trajs/qsm/eval/smooth/lpf/gain_' + str(int(args.gain_lpf*100)) + '/' + args.visible
            print('./diffusion/videos/qsm/eval/smooth/lpf/gain_' + str(int(args.gain_lpf*100)) + '/')
            if not os.path.isdir('./diffusion/videos/qsm/eval/smooth/lpf/gain_' + str(int(args.gain_lpf*100)) + '/'):
                os.mkdir('./diffusion/videos/qsm/eval/smooth/lpf/gain_' + str(int(args.gain_lpf*100)) + '/')
            if not os.path.isdir('./diffusion/trajs/qsm/eval/smooth/lpf/gain_' + str(int(args.gain_lpf*100)) + '/'):
                os.mkdir('./diffusion/trajs/qsm/eval/smooth/lpf/gain_' + str(int(args.gain_lpf*100)) + '/')
            if not os.path.isdir('./diffusion/videos/qsm/eval/smooth/lpf/gain_' + str(int(args.gain_lpf*100)) + '/'+ args.visible):
                os.mkdir('./diffusion/videos/qsm/eval/smooth/lpf/gain_' + str(int(args.gain_lpf*100)) + '/'+ args.visible)
            if not os.path.isdir('./diffusion/trajs/qsm/eval/smooth/lpf/gain_' + str(int(args.gain_lpf*100)) + '/'+ args.visible):
                os.mkdir('./diffusion/trajs/qsm/eval/smooth/lpf/gain_' + str(int(args.gain_lpf*100)) + '/'+ args.visible)
        elif args.guidance:
            path_mp4 = './diffusion/videos/qsm/eval/smooth/guidance/' + args.visible
            path_traj = './diffusion/trajs/qsm/eval/smooth/guidance/' + args.visible
        else:
            path_mp4 = './diffusion/videos/qsm/eval/smooth/normal/' + args.visible
            path_traj = './diffusion/trajs/qsm/eval/smooth/normal/' + args.visible
        if not (os.path.isfile(path_mp4 + "/smooth1.mp4") and os.path.isfile(path_traj + "/smooth1.pdf")):
            print(path_mp4)
            evaluate(env, agent, transfunc ,eval_steps,scenario='test', guidance=args.guidance, environment_mode=args.environment_mode, render_num=render_num, gain_lpf=args.gain_lpf, scale=args.scale,visible=args.visible,path_mp4=path_mp4,path_traj=path_traj,seed=args.model_seed)
        else:
            print("File exist")
            if args.over_write:
                print(path_mp4)
                evaluate(env, agent, transfunc ,eval_steps,scenario='test', guidance=args.guidance, environment_mode=args.environment_mode, render_num=render_num, gain_lpf=args.gain_lpf, scale=args.scale,visible=args.visible,path_mp4=path_mp4,path_traj=path_traj,seed=args.model_seed)
            else:
                evaluate(env, agent, transfunc ,eval_steps,scenario='test', guidance=args.guidance, environment_mode=args.environment_mode, render_num=render_num, gain_lpf=args.gain_lpf, scale=args.scale,visible=args.visible, seed=args.model_seed)
    elif args.environment_mode == "accompany":
        env.return_trace_point()
        if args.guidance:
            if args.qsm_model == "normal":
                path_mp4 = './diffusion/videos/qsm/eval/accompany/guidance/before_model/scale_'+ scale_str + '/' + args.visible
                path_traj = './diffusion/trajs/qsm/eval/accompany/guidance/before_model/scale_'+ scale_str + '/' + args.visible
            else:
                path_mp4 = './diffusion/videos/qsm/eval/accompany/guidance/scale_'+ scale_str + '/' + args.visible
                path_traj = './diffusion/trajs/qsm/eval/accompany/guidance/scale_'+ scale_str + '/' + args.visible
        else:
            if args.qsm_model == "normal":
                path_mp4 = './diffusion/videos/qsm/eval/accompany/normal/before_model/' + args.visible+'/'
                path_traj = './diffusion/trajs/qsm/eval/accompany/normal/before_model/' + args.visible +'/'
            else:
                path_mp4 = './diffusion/videos/qsm/eval/accompany/normal/' + args.visible+'/'
                path_traj = './diffusion/trajs/qsm/eval/accompany/normal/' + args.visible +'/'
        if not (os.path.isfile(path_mp4+"/accompany0.mp4") and os.path.isfile(path_traj + "/accompany0.pdf")):
            print(path_mp4)
            evaluate(env, agent, transfunc ,eval_steps,scenario='test', guidance=args.guidance, environment_mode=args.environment_mode, render_num=render_num, gain_lpf=args.gain_lpf, scale=args.scale,visible=args.visible,path_mp4=path_mp4,path_traj=path_traj,seed=args.model_seed)
        else:
            print("File exist")
            if args.over_write:
                print(path_mp4)
                evaluate(env, agent, transfunc ,eval_steps,scenario='test', guidance=args.guidance, environment_mode=args.environment_mode, render_num=render_num, gain_lpf=args.gain_lpf, scale=args.scale,visible=args.visible,path_mp4=path_mp4,path_traj=path_traj,seed=args.model_seed)
            else:
                evaluate(env, agent, transfunc ,eval_steps,scenario='test', guidance=args.guidance, environment_mode=args.environment_mode, render_num=render_num, gain_lpf=args.gain_lpf, scale=args.scale,visible=args.visible, seed=args.model_seed)
    elif args.environment_mode == "change_goal":
        if args.guidance:
            path_mp4 = './diffusion/videos/qsm/eval/change_goal/guidance/' + args.visible +'/'
            path_traj = './diffusion/trajs/qsm/eval/change_goal/guidance/' + args.visible +'/'
        else:
            path_mp4 = './diffusion/videos/qsm/eval/change_goal/normal/' + args.visible+'/'
            path_traj = './diffusion/trajs/qsm/eval/change_goal/normal/' + args.visible +'/'
        if not (os.path.isfile(path_mp4+"/change_goal0.mp4") and os.path.isfile(path_traj + "/change_goal0.pdf")):
            evaluate(env, agent, transfunc ,eval_steps,scenario='test', guidance=args.guidance, environment_mode=args.environment_mode, render_num=render_num, gain_lpf=args.gain_lpf, scale=args.scale,visible=args.visible,path_mp4=path_mp4,path_traj=path_traj,seed=args.model_seed)
        else:
            print("File exist")
            if args.over_write:
                evaluate(env, agent, transfunc ,eval_steps,scenario='test', guidance=args.guidance, environment_mode=args.environment_mode, render_num=render_num, gain_lpf=args.gain_lpf, scale=args.scale,visible=args.visible,path_mp4=path_mp4,path_traj=path_traj,seed=args.model_seed)
            else:
                evaluate(env, agent, transfunc ,eval_steps,scenario='test', guidance=args.guidance, environment_mode=args.environment_mode, render_num=render_num, gain_lpf=args.gain_lpf, scale=args.scale,visible=args.visible, seed=args.model_seed)
    elif args.environment_mode == "human_avoidance":
        if args.guidance:
            path_mp4 = './diffusion/videos/qsm/eval/human_avoidance/guidance/' + args.visible +'/'
            path_traj = './diffusion/trajs/qsm/eval/human_avoidance/guidance/' + args.visible +'/'
        else:
            path_mp4 = './diffusion/videos/qsm/eval/human_avoidance/normal/' + args.visible+'/'
            path_traj = './diffusion/trajs/qsm/eval/human_avoidance/normal/' + args.visible +'/'
        if not (os.path.isfile(path_mp4+"/human_avoidance0.mp4") and os.path.isfile(path_traj + "/human_avoidance0.pdf")):
            evaluate(env, agent, transfunc ,eval_steps,scenario='test', guidance=args.guidance, environment_mode=args.environment_mode, render_num=render_num, gain_lpf=args.gain_lpf, scale=args.scale,visible=args.visible,path_mp4=path_mp4,path_traj=path_traj,seed=args.model_seed)
        else:
            print("File exist")
            if args.over_write:
                evaluate(env, agent, transfunc ,eval_steps,scenario='test', guidance=args.guidance, environment_mode=args.environment_mode, render_num=render_num, gain_lpf=args.gain_lpf, scale=args.scale,visible=args.visible,path_mp4=path_mp4,path_traj=path_traj,seed=args.model_seed)
            else:
                evaluate(env, agent, transfunc ,eval_steps,scenario='test', guidance=args.guidance, environment_mode=args.environment_mode, render_num=render_num, gain_lpf=args.gain_lpf, scale=args.scale,visible=args.visible, seed=args.model_seed)
    elif args.environment_mode == "through_point":
        env.set_through_point(args.through_x,args.through_y)
        if args.guidance:
            path_mp4 = './diffusion/videos/qsm/eval/through_point/guidance/' + args.visible +'/'
            path_traj = './diffusion/trajs/qsm/eval/through_point/guidance/' + args.visible +'/'
        else:
            path_mp4 = './diffusion/videos/qsm/eval/through_point/normal/' + args.visible+'/'
            path_traj = './diffusion/trajs/qsm/eval/through_point/normal/' + args.visible +'/'
        if not (os.path.isfile(path_mp4+"/through_point0.mp4") and os.path.isfile(path_traj + "/through_point0.pdf")):
            evaluate(env, agent, transfunc ,eval_steps,scenario='test', guidance=args.guidance, environment_mode=args.environment_mode, render_num=render_num, gain_lpf=args.gain_lpf, scale=args.scale,visible=args.visible,path_mp4=path_mp4,path_traj=path_traj,seed=args.model_seed)
        else:
            print("File exist")
            if args.over_write:
                evaluate(env, agent, transfunc ,eval_steps,scenario='test', guidance=args.guidance, environment_mode=args.environment_mode, render_num=render_num, gain_lpf=args.gain_lpf, scale=args.scale,visible=args.visible,path_mp4=path_mp4,path_traj=path_traj,seed=args.model_seed)
            else:
                evaluate(env, agent, transfunc ,eval_steps,scenario='test', guidance=args.guidance, environment_mode=args.environment_mode, render_num=render_num, gain_lpf=args.gain_lpf, scale=args.scale,visible=args.visible, seed=args.model_seed)
    else:
        path_mp4 = './diffusion/videos/qsm/eval/normal'
        path_traj = './diffusion/trajs/qsm/eval/normal'
        if not (os.path.isfile(path_mp4+"/eval0.mp4") and os.path.isfile(path_traj + "/eval0.pdf")):
            evaluate(env, agent, transfunc ,eval_steps,scenario='test', guidance=args.guidance, environment_mode=args.environment_mode, render_num=render_num, gain_lpf=args.gain_lpf, scale=args.scale,visible=args.visible,path_mp4=path_mp4,path_traj=path_traj,seed=args.model_seed)
        else:
            print("File exist")
            if args.over_write:
                evaluate(env, agent, transfunc ,eval_steps,scenario='test', guidance=args.guidance, environment_mode=args.environment_mode, render_num=render_num, gain_lpf=args.gain_lpf, scale=args.scale,visible=args.visible,path_mp4=path_mp4,path_traj=path_traj,seed=args.model_seed)
            else:
                evaluate(env, agent, transfunc ,eval_steps,scenario='test', guidance=args.guidance, environment_mode=args.environment_mode, render_num=render_num, gain_lpf=args.gain_lpf, scale=args.scale,visible=args.visible, seed=args.model_seed)
def set_random_seeds(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return None
"----accompany----"
# --------------------------
# 1. cross/along errors
# --------------------------
def project_point_to_segment(p, a, b):
    ap = p - a
    ab = b - a
    ab2 = np.dot(ab, ab)
    if ab2 == 0:
        return a, np.linalg.norm(p - a), 0.0
    t = np.dot(ap, ab) / ab2
    t_clamped = np.clip(t, 0.0, 1.0)
    proj = a + t_clamped * ab
    dist = np.linalg.norm(p - proj)
    return proj, dist, t_clamped

def project_point_to_polyline(p, poly):
    best_dist = None
    best_proj = None
    best_s = None
    seg_lens = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    cumlen = np.concatenate([[0], np.cumsum(seg_lens)])
    for i in range(len(poly) - 1):
        a, b = poly[i], poly[i+1]
        proj, dist, t = project_point_to_segment(p, a, b)
        if best_dist is None or dist < best_dist:
            best_dist = dist
            best_proj = proj
            best_s = cumlen[i] + t * seg_lens[i]
    return best_proj, best_dist, best_s

def compute_cross_along_errors(robot_xy, ideal_poly):
    M = robot_xy.shape[0]
    cross = np.zeros(M)
    along = np.zeros(M)
    for i in range(M):
        _, d, s = project_point_to_polyline(robot_xy[i], ideal_poly)
        cross[i] = d
        along[i] = s
    return cross, along

# --------------------------
# 2. Fréchet distance
# --------------------------
def discrete_frechet_distance(P, Q):
    """
    P, Q: (N,2), (M,2) ndarray
    Returns: discrete Fréchet distance
    """
    ca = -np.ones((len(P), len(Q)))
    def c(i,j):
        if ca[i,j] > -1:
            return ca[i,j]
        d = np.linalg.norm(P[i]-Q[j])
        if i==0 and j==0:
            ca[i,j] = d
        elif i>0 and j==0:
            ca[i,j] = max(c(i-1,0), d)
        elif i==0 and j>0:
            ca[i,j] = max(c(0,j-1), d)
        else:
            ca[i,j] = max(min(c(i-1,j), c(i-1,j-1), c(i,j-1)), d)
        return ca[i,j]
    return c(len(P)-1, len(Q)-1)

# --------------------------
# 3. DTW distance
# --------------------------
def dtw_distance(P, Q):
    distance, _ = fastdtw(P, Q, dist=euclidean)
    return distance

# --------------------------
# 4. Hausdorff distance
# --------------------------
def hausdorff_distance(P, Q):
    D = cdist(P, Q)
    return max(D.min(axis=0).max(), D.min(axis=1).max())

# --------------------------
# 5. 総合評価関数
# --------------------------
def evaluate_trajectory(robot_xy, human_xy):
    # Cross/Along
    cross, along = compute_cross_along_errors(robot_xy, human_xy)
    cross_rmse = np.sqrt(np.mean(cross**2))
    along_mean = np.mean(along)
    
    # Fréchet
    frechet_dist = discrete_frechet_distance(robot_xy, human_xy)
    
    # DTW
    dtw_dist = dtw_distance(robot_xy, human_xy)
    
    # Hausdorff
    hausdorff_dist = hausdorff_distance(robot_xy, human_xy)
    
    return {
        "cross_track_RMSE": cross_rmse,
        "along_track_mean": along_mean,
        "frechet_distance": frechet_dist,
        "dtw_distance": dtw_dist,
        "hausdorff_distance": hausdorff_dist
    }
"----smoothness----"
def calculate_smoothness(signal, sampling_rate=4):
    fft_result = np.fft.fft(signal)
    frequencies = np.fft.fftfreq(len(signal), d=1/sampling_rate)

    positive_frequencies = frequencies[frequencies > 0]
    positive_amplitude = np.abs(fft_result[frequencies > 0])
    positive_amplitude_spec = positive_amplitude / (len(signal) / 2)

    smoothness = np.sum(positive_amplitude_spec * positive_frequencies)

    return smoothness
def fourier_transform(signal, T=1/4):
    N = len(signal)
    # print(N)
    y = signal
    yf = fft(y)
    freq = np.linspace(0.0, 1.0/(2.0*T), N//2)
    amplitudes = 2.0/N * np.abs(yf[0:N//2])
    return freq, amplitudes
def smoothness(amplitudes,freqs):
    return np.mean(amplitudes*normalized_freqs(amplitudes))
def normalized_freqs(amplitudes):
    return np.linspace(0, 1, amplitudes.shape[0])
def cut_data(actionss, ep_lens):
    median = int(np.median(ep_lens))
    print("median:", median)
    same_len = map(lambda x: x[:median], filter(lambda x: len(x) >= median, actionss))
    return same_len
def combine(fouriers):
    freqs = fouriers[0][0]
    amplitudess = np.array(list(map(lambda x: x[1], fouriers)))

    amplitudes = np.mean(amplitudess, axis=0)
    smooth_score = smoothness(amplitudes,freqs)
    return smooth_score

def from_actions(actionss, ep_lens):
    fouriers = list(map(fourier_transform, cut_data(actionss, ep_lens)))
    return combine(fouriers)
def evaluate(
env,
agent,
transfunc,
episodes=10,
scenario='val',
guidance=False,
environment_mode=None,
render_num=500,
gain_lpf=1,
scale=5,
visible='visible',
path_mp4=None,
path_traj=None,
seed=17,
):    ###############################
    success_times = []
    collision_wall_times = []
    collision_human_times = []
    timeout_times = []
    acom_dist_sum_arr = []
    trace_point_dist_sum_arr = []
    success = 0
    collision_wall = 0
    collision_human = 0
    timeout = 0
    collision_wall_cases = []
    collision_human_cases = []
    timeout_cases = []
    discount=0.9
    rewards = []
    process_time = []
    eps_lens=[]
    smoothness_x = 0
    smoothness_y = 0
    sum_rewards = 0.0
    sum_cdrs = 0.0
    sum_returns = 0.0
    reaching_through_point = 0
    a=np.array([0,0])
    action = convert_action(np.array([0,0]))
    tau = 0.125
    T = 1
    x_signals = []  # NumPy ではなくリストとして初期化
    y_signals = []
    reaching_flag = False
    ###############################
    for i in tqdm(range(episodes)):
        action_x = []
        action_y = []
        if environment_mode == "wall":
            o_r, position_wall, _ = env.reset(scenario)
        elif environment_mode == "accompany":
            o_r, trace = env.reset(scenario)
        elif environment_mode == "through_point":
            o_r,through_point, reaching_flag = env.reset(scenario)
        else:
            o_r = env.reset(scenario)
        joint_obs = JointState(env.robot.get_full_state(), o_r)
        robot_obs, human_obs = transfunc(joint_obs)
        state = torch.cat([robot_obs,human_obs.view(-1)], dim=0)
        episode_reward = 0
        steps = 0
        trace_point_dist_sum = 0
        acom_dist_sum=0
        done = False
        smooth_flag = False
        tp_flag = False
        human_traj = []  # エピソード中の人の軌跡
        robot_traj = []  # エピソード中のロボットの軌跡
        accompany_results = []
        while not done:
            steps +=1
            if guidance:
                if environment_mode == "wall":
                    position_wall = np.array(position_wall)
                    a,elapsed_time = agent.sample_action(state, position_wall, eval=True,guidance=guidance,scale=scale)
                elif environment_mode == "accompany":
                    acommpany_point = np.array([[trace.px-trace.vx*0.25,trace.py-trace.vy*0.25-0.3]])
                    a,elapsed_time = agent.sample_action(state, acommpany_point, eval=True,guidance=guidance,scale=scale)
                elif environment_mode == "smooth":
                    if smooth_flag :
                        cond = a
                        a,elapsed_time = agent.sample_action(state, cond, eval=True,guidance=guidance,scale=scale)
                    else:
                        a,elapsed_time = agent.sample_action(state, eval=True,guidance=guidance,scale=scale)
                    action_x.append(a[0])
                    action_y.append(a[1])
                elif environment_mode == "through_point":
                    cond = through_point
                    if not reaching_flag and guidance:
                        guidance = True
                    else:
                        guidance = False
                    a,elapsed_time = agent.sample_action(state, cond, eval=True,guidance=guidance)
                elif environment_mode == "human_avoidance":
                    a,elapsed_time = agent.sample_action(state, eval=True,guidance=guidance)
            else:
                a,elapsed_time = agent.sample_action(state, eval=True,guidance=guidance)
                # if environment_mode == "wall":
                #     # position_wall を numpy 配列化・1次元でも対応
                #     position_wall = np.atleast_1d(np.array(position_wall))
                #     state = torch.FloatTensor(state.reshape(1, -1))
                #     x = state[:, 0]  
                #     y = state[:, 1]  
                #     x = -x
                #     y = -(y - 4)
                #     robot_pos = torch.stack([x, y], dim=1)
                #     robot_pos = np.array(robot_pos[0])  # ロボット位置も配列に変換
                #     # 壁方向ベクトル
                #     vec_to_wall = position_wall - robot_pos

                #     # 距離
                #     dist = np.linalg.norm(vec_to_wall) + 1e-8

                #     # 単位ベクトル化
                #     direction = vec_to_wall / dist

                #     # 距離依存スケーリング（距離が小さいほど反応が大きくなる）
                #     # scale = 1.0 / dist  # 遠いと小さく、近いと大きく
                #     # scale = np.exp(-dist)  # さらに滑らかにしたい場合はこちらも可
                #     a = np.clip(a - scale * direction, -1.0, 1.0)
                #     np.clip(a, -1.0, 1.0)
                # if smooth_flag :
                #     a = (1 - gain_lpf)*np.array([action.vx, action.vy], dtype=float) + gain_lpf*a
                # action_x.append(a[0])
                # action_y.append(a[1])
            smooth_flag = True
            if reaching_flag and not tp_flag:
                reaching_through_point +=1
                tp_flag = True
            action = convert_action(a)
            if environment_mode == "wall":
                obs_r, reward, done, info, position_wall, distance = env.step(action)
            elif environment_mode == "accompany":
                state = torch.FloatTensor(state.reshape(1, -1))
                x = state[:, 0]  
                y = state[:, 1]  
                x = -x
                y = -(y - 4)
                robot_pos = torch.stack([x, y], dim=1)
                # print(f"state:{state}")
                # print(f"robot_pos:{robot_pos}")
                x = state[:, 5]#  - state[:,7]*0.25 - 0.3
                y = state[:, 6]#  - state[:,8]*0.25
                robot_to_human_point = torch.stack([-y, x], dim=1)
                acom_dist = torch.norm(robot_to_human_point, dim=1)
                x = state[:, 5]  - state[:,7]*0.25 - 0.3
                y = state[:, 6]  - state[:,8]*0.25
                trace_point = torch.stack([-y, x], dim=1)
                # print(robot_to_human_point)
                trace_point_dist = torch.norm(trace_point,dim=1)
                acom_dist_sum += acom_dist
                trace_point_dist_sum += trace_point_dist
                human_traj.append(robot_to_human_point.detach().cpu().numpy().reshape(2))#robot_to_human_point
                robot_traj.append(robot_pos.detach().cpu().numpy().reshape(2))
                obs_r, reward, done, info, _ = env.step(action)
            elif environment_mode == "through_point":
                obs_r, reward, done, info, through_point,reaching_flag = env.step(action)
            else:
                obs_r, reward, done, info = env.step(action)
            joint_obs = JointState(env.robot.get_full_state(), obs_r)
            robot_obs, human_obs = transfunc(joint_obs)
            next_state = torch.cat([robot_obs,human_obs.view(-1)], dim=0)
            #episode_reward += reward
            state = next_state
            sum_rewards += reward
            # print(elapsed_time)
            # process_time.append(elapsed_time)
            rewards.append(reward)

        if environment_mode == "smooth":
            eps_lens.append(steps)
            x_signals.append(action_x) 
            y_signals.append(action_y)
        elif environment_mode =="accompany":
            robot_to_human_path = np.array(human_traj)   # ideal_path_np
            robot_path = np.array(robot_traj)   # robot_pos_np (軌跡)

            cross, along = compute_cross_along_errors(robot_path, robot_to_human_path)

            # 指標例
            cross_rmse = np.sqrt(np.mean(cross**2))
            along_mean = np.mean(along)

            accompany_results.append({
                "cross_rmse": cross_rmse,
                "along_mean": along_mean,
                "steps": len(robot_traj)
            })
            acom_dist_sum_arr.append(acom_dist_sum/steps)
            trace_point_dist_sum_arr.append(trace_point_dist_sum/steps)
        if isinstance(info, ReachGoal):
            success += 1
            success_times.append(env.global_time)
        elif isinstance(info, Collision_human):
            collision_human += 1
            print("Collision",i)
            collision_human_cases.append(i)
            collision_human_times.append(env.global_time)
        elif isinstance(info, Collision_wall):
            collision_wall += 1
            collision_wall_cases.append(i)
            collision_wall_times.append(env.global_time)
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
            sum_cdrs += cdr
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
        del rewards[:]
        # env.render()
        if scenario == "test":
            if i <= render_num:
                env_name = environment_mode if environment_mode and environment_mode in ["wall", "smooth", "accompany","change_goal","human_avoidance","through_point"] else "eval"
                if path_mp4:
                    env.render("video", f"{path_mp4}/{env_name}{i}.mp4")
                if path_traj:
                    env.render("traj", f"{path_traj}/{env_name}{i}.pdf")

    if environment_mode == "smooth":
        smoothness_x = from_actions(x_signals,eps_lens)
        smoothness_y = from_actions(y_signals,eps_lens)
    if scenario == 'val':
        avg_reward = sum_rewards / episodes
        avg_cdr = sum_cdrs / episodes
    avg_return = sum_returns / episodes
    success_rate = success / episodes
    collision_human_rate = collision_human / episodes
    collision_wall_rate = collision_wall / episodes
    reaching_through_point_rate = reaching_through_point / episodes
    timeout_rate = timeout / episodes
    assert success + collision_human + collision_wall + timeout == episodes
    avg_nav_time = (
        sum(success_times) / len(success_times)
        if success_times
        else env.time_limit
    )
    # average_time = sum(process_time) / len(process_time)
    print("smooth_x*10^3:",smoothness_x*10**3)
    print("smooth_y:*10^3",smoothness_y*10**3)
    if scenario == "test":
        print("----------------------------")
        print("Scenario : " + str(env.test_scenario) + "-" + str(scenario))
        print("----------------------------")
        print(
            f"Success Rate {success_rate} Collision Human Rate: {collision_human_rate:.3f} Collision Wall Rate: {collision_wall_rate:.3f} Timeout Rate: {timeout_rate:.3f} Success Time: {avg_nav_time:.3f}"
        )
        print(f"Average Return: {avg_return:.3f}")
        print(f"Through Point Rate: {reaching_through_point_rate:.3f}")
        # print(average_time)
        print("----------------------------")
    # 例: 環境 "smooth" の結果を保存
    # metrics = {
    #     "gain_lpf": gain_lpf,
    #     "guidance": guidance,
    #     "scale": scale,
    #     "smoothness_x": smoothness_x*10^3,
    #     "smoothness_y": smoothness_y*10^3,
    #     "success_rate": success_rate,
    #     "collision_human_rate": collision_human_rate,
    #     "collision_wall_rate": collision_wall_rate,
    #     "timeout_rate": timeout_rate,
    #     "avg_nav_time": avg_nav_time,
    #     "avg_return": avg_return,
    #     "reaching_through_point_rate": reaching_through_point_rate,
    # }

    if environment_mode == "smooth":
        if gain_lpf != 1:
            path = './diffusion/videos/qsm/eval/smooth/lpf/gain_' + str(int(gain_lpf*100)) + '/' + visible
        elif guidance:
            path = './diffusion/videos/qsm/eval/smooth/guidance/' + visible
        else:
            path = './diffusion/videos/qsm/eval/smooth/normal' + '/' + visible
        with open(path + "/smoothness_score" + str(seed) + str(visible) + ".csv", mode="w") as f:
            writer = csv.writer(f)
            header = [
                "X",
                "Y",
                "Success Rate",
                "Collision Rate",
                "Timeout Rate",
                "Success Time",
                "Average Return",
            ]
            results = [
                smoothness_x,
                smoothness_y,
                success_rate,
                collision_human_rate+collision_wall_rate,
                timeout_rate,
                avg_nav_time,
                avg_return,
            ]
            writer.writerow(header)
            writer.writerow(results)
        with open(path + "/smoothness_score" + str(seed) + str(visible) + ".txt", mode="w") as f:
            f.write("----------------------------" + "\n")
            f.write(
                "Scenario : "
                + str(env.test_scenario)
                + "-"
                + str(scenario)
                + "\n"
            )
            f.write("----------------------------" + "\n")
            f.write(
                f"Success Rate: {success_rate:.3f} Collision Rate: {collision_human_rate+collision_wall_rate:.3f} Timeout Rate: {timeout_rate:.3f} Success Time: {avg_nav_time:.3f}\n"
            )
            f.write(
                f"Average Return: {avg_return:.3f}\n"
            )
            f.write(
                f"smoothness_x: {smoothness_x} smoothness_y: {smoothness_y}\n"
            )
            f.write("----------------------------\n")
    elif environment_mode == "wall":
        if guidance:
            path = './diffusion/videos/qsm/eval/wall/guidance/scale_' + str(scale) + '/'+ visible
            # path = './diffusion/videos/qsm/eval/wall/guidance/' + visible #+'/test/'
        else:
            path = './diffusion/videos/qsm/eval/wall/normal/' + visible
        with open(path_mp4 + "/wallscore" + str(seed) + str(visible) + ".csv", mode="w") as f:
            writer = csv.writer(f)
            header = [
                "X",
                "Y",
                "Success Rate",
                "Collision Human Rate",
                "Collision wall Rate",
                "Timeout Rate",
                "Success Time",
                "Average Return",
            ]
            results = [
                smoothness_x,
                smoothness_y,
                success_rate,
                collision_human_rate,
                collision_wall_rate,
                timeout_rate,
                avg_nav_time,
                avg_return,
            ]
            writer.writerow(header)
            writer.writerow(results)
        with open(path_mp4 + "/wall_score" + str(seed) + str(visible) + ".txt", mode="w") as f:
            f.write("----------------------------" + "\n")
            f.write(
                "Scenario : "
                + str(env.test_scenario)
                + "-"
                + str(scenario)
                + "\n"
            )
            f.write("----------------------------" + "\n")
            f.write(
                f"Success Rate: {success_rate:.3f} Collision Human Rate: {collision_human_rate:.3f} Collision Wall Rate: {collision_wall_rate:.3f} Timeout Rate: {timeout_rate:.3f} Success Time: {avg_nav_time:.3f}\n"
            )
            f.write(
                f"Average Return: {avg_return:.3f}\n"
            )
            f.write(
                f"smoothness_x: {smoothness_x} smoothness_y: {smoothness_y:.3f}\n"
            )
            f.write("----------------------------\n")
    elif environment_mode == "accompany":
        # --- CSV 書き出し ---
        acom_dist_avg = np.mean(acom_dist_sum_arr)
        trace_point_dist_avg = np.mean(trace_point_dist_sum_arr)
        # --- エピソード終了後に計算した指標 ---
        # cross, along = compute_cross_along_errors(robot_path, robot_to_human_path)
        human_world = robot_path + robot_to_human_path
        results = evaluate_trajectory(robot_path, human_world)
        for k,v in results.items():
            print(f"{k}: {v:.3f}")
        if guidance:
            path = './diffusion/videos/qsm/eval/accompany/guidance/' + visible 
        else:
            path = './diffusion/videos/qsm/eval/accompany/normal/' + visible

        with open(path_mp4 + "/accompany_score" + str(seed) + str(visible) + ".csv", mode="w") as f:
            writer = csv.writer(f)
            header = [
                "X",
                "Y",
                "Success Rate",
                "Collision Human Rate",
                "Timeout Rate",
                "Success Time",
                "Average Return",
                "Acompany Distance",
                "Trace Distance",
                # "Cross Track RMSE",     # ← 追加
                # "Along Progress Mean"   # ← 追加
            ]
            results_list = [
                smoothness_x,
                smoothness_y,
                success_rate,
                collision_human_rate,
                timeout_rate,
                avg_nav_time,
                avg_return,
                acom_dist_avg,
                trace_point_dist_avg,
                # cross_rmse,   # 追加
                # along_mean    # 追加
            ]
            writer.writerow(header)
            writer.writerow(results_list)
        with open(path_mp4 + "/accompany_score" + str(seed) + str(visible) + ".csv", mode="a", newline="") as f:
            writer = csv.writer(f)
            # 区切り行を入れる
            writer.writerow([])
            writer.writerow(["---- evaluate_trajectory results ----"])
            # 辞書をヘッダーと値で書き込み
            writer.writerow(results.keys())
            writer.writerow([f"{v:.3f}" for v in results.values()])
        # --- TXT 書き出し ---
        with open(path_mp4 + "/accompany_score" + str(seed) + str(visible) + ".txt", mode="w") as f:
            f.write("----------------------------\n")
            f.write(f"Scenario : {env.test_scenario}-{scenario}\n")
            f.write("----------------------------\n")
            f.write(
                f"Success Rate: {success_rate:.3f} "
                f"Collision Human Rate: {collision_human_rate:.3f} "
                f"Timeout Rate: {timeout_rate:.3f} "
                f"Success Time: {avg_nav_time:.3f}\n"
            )
            f.write(f"Average Return: {avg_return:.3f}\n")
            f.write(f"smoothness_x: {smoothness_x:.3f} smoothness_y: {smoothness_y:.3f}\n")
            f.write(f"accompany_distance: {acom_dist_avg:.3f}\n")
            f.write(f"trace_point_distance: {trace_point_dist_avg:.3f}\n")
            # f.write(f"cross_track_RMSE: {cross_rmse:.3f}\n")     # ← 追加
            # f.write(f"along_progress_mean: {along_mean:.3f}\n") # ← 追加
            f.write("----------------------------\n")
        with open(path_mp4 + "/accompany_score" + str(seed) + str(visible) + ".txt", mode="a") as f:
            f.write("---- evaluate_trajectory results ----\n")
            for k, v in results.items():
                f.write(f"{k}: {v:.3f}\n")
            f.write("----------------------------\n")
    elif environment_mode == "change_goal":
        if guidance:
            path = './diffusion/videos/qsm/eval/change_goal/guidance/' + visible +'/test/'
        else:
            path = './diffusion/videos/qsm/eval/change_goal/normal/' + visible
        with open(path + "/change_goal_score" + str(seed) + str(visible) + ".csv", mode="w") as f:
            writer = csv.writer(f)
            header = [
                "X",
                "Y",
                "Success Rate",
                "Collision Rate",
                "Timeout Rate",
                "Success Time",
                "Average Return",
            ]
            results = [
                smoothness_x,
                smoothness_y,
                success_rate,
                collision_human_rate,
                timeout_rate,
                avg_nav_time,
                avg_return,
            ]
            writer.writerow(header)
            writer.writerow(results)
        with open(path + "/change_goal_score" + str(seed) + str(visible) + ".txt", mode="w") as f:
            f.write("----------------------------" + "\n")
            f.write(
                "Scenario : "
                + str(env.test_scenario)
                + "-"
                + str(scenario)
                + "\n"
            )
            f.write("----------------------------" + "\n")
            f.write(
                f"Success Rate: {success_rate:.3f} Collision Human Rate: {collision_human_rate:.3f} Timeout Rate: {timeout_rate:.3f} Success Time: {avg_nav_time:.3f}\n"
            )
            f.write(
                f"Average Return: {avg_return:.3f}\n"
            )
            f.write(
                f"smoothness_x: {smoothness_x} smoothness_y: {smoothness_y:.3f}\n"
            )
            f.write("----------------------------\n")
    elif environment_mode == "through_point":
        if guidance:
            path = './diffusion/videos/qsm/eval/through_point/guidance/' + visible +'/test/'
        else:
            path = './diffusion/videos/qsm/eval/through_point/normal/' + visible
        print(path)
        with open(path + "/through_point_score" + str(seed) + str(visible) + ".csv", mode="w") as f:
            writer = csv.writer(f)
            header = [
                "X",
                "Y",
                "Success Rate",
                "Collision Rate",
                "Timeout Rate",
                "Success Time",
                "Average Return",
                "Through Point Rate",
            ]
            results = [
                smoothness_x,
                smoothness_y,
                success_rate,
                collision_human_rate,
                timeout_rate,
                avg_nav_time,
                avg_return,
                reaching_through_point_rate
            ]
            writer.writerow(header)
            writer.writerow(results)
        with open(path + "/through_point_score" + str(seed) + str(visible) + ".txt", mode="w") as f:
            f.write("----------------------------" + "\n")
            f.write(
                "Scenario : "
                + str(env.test_scenario)
                + "-"
                + str(scenario)
                + "\n"
            )
            f.write("----------------------------" + "\n")
            f.write(
                f"Success Rate: {success_rate:.3f} Collision Human Rate: {collision_human_rate:.3f} Timeout Rate: {timeout_rate:.3f} Success Time: {avg_nav_time:.3f}\n"
            )
            f.write(
                f"Average Return: {avg_return:.3f}\n"
            )
            f.write(
                f"smoothness_x: {smoothness_x} smoothness_y: {smoothness_y:.3f}\n"
            )
            f.write(f"Through Point Rate: {reaching_through_point_rate:.3f}\n")
            f.write("----------------------------\n")
    elif environment_mode == "human_avoidance":
        if guidance:
            path = './diffusion/videos/qsm/eval/human_avoidance/guidance/' + visible
        else:
            path = './diffusion/videos/qsm/eval/human_avoidance/normal/' + visible
        print(path)
        with open(path + "/human_avoidance_score" + str(seed) + str(visible) + ".csv", mode="w") as f:
            writer = csv.writer(f)
            header = [
                "X",
                "Y",
                "Success Rate",
                "Collision Rate",
                "Timeout Rate",
                "Success Time",
                "Average Return",
                "Through Point Rate",
            ]
            results = [
                smoothness_x,
                smoothness_y,
                success_rate,
                collision_human_rate,
                timeout_rate,
                avg_nav_time,
                avg_return,
            ]
            writer.writerow(header)
            writer.writerow(results)
        with open(path + "/human_avoidance_score" + str(seed) + str(visible) + ".txt", mode="w") as f:
            f.write("----------------------------" + "\n")
            f.write(
                "Scenario : "
                + str(env.test_scenario)
                + "-"
                + str(scenario)
                + "\n"
            )
            f.write("----------------------------" + "\n")
            f.write(
                f"Success Rate: {success_rate:.3f} Collision Human Rate: {collision_human_rate:.3f} Timeout Rate: {timeout_rate:.3f} Success Time: {avg_nav_time:.3f}\n"
            )
            f.write(
                f"Average Return: {avg_return:.3f}\n"
            )
            f.write(
                f"smoothness_x: {smoothness_x} smoothness_y: {smoothness_y:.3f}\n"
            )
            f.write("----------------------------\n")
    if scenario == 'val':
        return avg_cdr
if __name__ == "__main__":
    args = readParser()
    main(args)