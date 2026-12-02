import gym
from tqdm import tqdm
import wandb
import numpy as np

import os

from QSM.score_matching_learner import ScoreMatchingLearner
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
import matplotlib.pyplot as plt
import random
import argparse
import csv
from matplotlib.animation import FuncAnimation
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import matplotlib.lines as mlines
from scipy.interpolate import griddata
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.ndimage import gaussian_filter
import matplotlib.cm as cm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import patches
from scipy.signal import find_peaks
from scipy.stats import gaussian_kde
from sklearn.mixture import GaussianMixture
def readParser():
    parser = argparse.ArgumentParser(description='Diffusion Policy')
    parser.add_argument('--env_name', default="Hopper-v3",
                        help='Mujoco Gym environment (default: Hopper-v3)')
    parser.add_argument('--seed', type=int, default=0, metavar='N',
                        help='random seed (default: 0)')

    parser.add_argument('--num_steps', type=int, default=1000000, metavar='N',
                        help='env timesteps (default: 1000000)')

    parser.add_argument('--batch_size', type=int, default=256, metavar='N',
                        help='batch size (default: 256)')
    parser.add_argument('--gamma', type=float, default=0.99, metavar='G',
                        help='discount factor for reward (default: 0.99)')
    parser.add_argument('--tau', type=float, default=0.005, metavar='G',
                        help='target smoothing coefficient(τ) (default: 0.005)')
    parser.add_argument('--update_actor_target_every', type=int, default=1, metavar='N',
                        help='update actor target per iteration (default: 1)')

    parser.add_argument("--policy_type", type=str, default="Diffusion", metavar='S',
                        help="Diffusion, VAE or MLP")
    parser.add_argument('--diffusion_model', type=str, default="linear", metavar='N',
                        help='normal ,linear ,exp, sigmoid, soft_Q, dipo, qvpo, qvpo_w/o_q')
    parser.add_argument("--beta_schedule", type=str, default="cosine", metavar='S',
                        help="linear, cosine or vp")
    parser.add_argument('--n_timesteps', type=int, default=20, metavar='N',
                        help='diffusion timesteps (default: 20)')
    parser.add_argument('--diffusion_lr', type=float, default=0.0001, metavar='G',
                        help='diffusion learning rate (default: 0.0001)')
    parser.add_argument('--critic_lr', type=float, default=0.0003, metavar='G',
                        help='critic learning rate (default: 0.0003)')
    parser.add_argument('--action_lr', type=float, default=0.03, metavar='G',
                        help='diffusion learning rate (default: 0.03)')
    parser.add_argument('--noise_ratio', type=float, default=1.0, metavar='G',
                        help='noise ratio in sample process (default: 1.0)')

    parser.add_argument('--action_gradient_steps', type=int, default=20, metavar='N',
                        help='action gradient steps (default: 20)')
    parser.add_argument('--ratio', type=float, default=0.1, metavar='G',
                        help='the ratio of action grad norm to action_dim (default: 0.1)')
    parser.add_argument('--ac_grad_norm', type=float, default=2.0, metavar='G',
                        help='actor and critic grad norm (default: 1.0)')

    parser.add_argument('--cuda', default='cuda:0',
                        help='run on CUDA (default: cuda:0)')

    parser.add_argument('--alpha_mean', type=float, default=0.001, metavar='G',
                        help='running mean update weight (default: 0.1)')

    parser.add_argument('--alpha_std', type=float, default=0.001, metavar='G',
                        help='running std update weight (default: 0.001)')

    parser.add_argument('--beta', type=float, default=1.0, metavar='G',
                        help='expQ weight (default: 1.0)')

    parser.add_argument('--weighted', action="store_true", help="weighted training")

    parser.add_argument('--aug', action="store_true", help="augmentation")

    parser.add_argument('--train_sample', type=int, default=64, metavar='N',
                        help='train_sample (default: 64)')

    parser.add_argument('--chosen', type=int, default=1, metavar='N', help="chosen actions (default:1)")

    parser.add_argument('--q_neg', type=float, default=0.0, metavar='G', help="q_neg (default: 0.0)")

    parser.add_argument('--behavior_sample', type=int, default=4, metavar='N', help="behavior_sample (default: 1)")
    parser.add_argument('--target_sample', type=int, default=4, metavar='N', help="target_sample (default: behavior sample)")

    parser.add_argument('--eval_sample', type=int, default=32, metavar='N', help="eval_sample (default: 512)")

    parser.add_argument('--deterministic', action="store_true", help="deterministic mode")

    parser.add_argument('--q_transform', type=str, default='qadv', metavar='S', help="q_transform (default: qrelu)")

    parser.add_argument('--gradient', action="store_true", help="aug gradient")

    parser.add_argument('--policy_freq', type=int, default=1, metavar='N', help="policy_freq (default: 1)")

    parser.add_argument('--cut', type=float, default=1.0, metavar='G', help="cut (default: 1.0)")
    parser.add_argument('--times', type=int, default=1, metavar='N', help="times (default: 1)")

    parser.add_argument('--epsilon', type=float, default=0.0, metavar='G', help="eps greedy (default: 0.0)")
    parser.add_argument('--entropy_alpha', type=float, default=0.02, metavar='G', help="entropy_alpha (default: 0.02)")
    parser.add_argument('--model_seed', type=int, default=17, metavar='N',
                        help='random seed (default: 17)')
    
    parser.add_argument('--set_seed', type=int, default=0, metavar='N',
                        help='random seed (default: 0)')
    
    parser.add_argument('--human', type=int, default=5, metavar='N',
                        help='human num (default: 5)')
    parser.add_argument("--environment_mode", type=str, default="", metavar='S',
                        help=" accompany, wall , smooth, ")
    parser.add_argument('--guidance', action="store_true", help="guidance")

    parser.add_argument("--current_scenario", type=str, default="circle_crossing", metavar='S',
                        help="current_scenario, circle_crossing or square_crossing or front_corridor or circle_front")

    parser.add_argument('--gain_lpf', type=float, default=1, metavar='G',
                        help='Lowpass filter')

    parser.add_argument("--render_num", type=int, default=10,metavar='N',help="Rendering count")

    parser.add_argument("--scale", type=int, default=5,metavar='N',help="Timescale")

    parser.add_argument("--visible", type=str, default="visible", metavar='S',help="visible or invisible")

    parser.add_argument("--over_write", action="store_true", help="over_write")

    parser.add_argument("--goal_x", type=float, default=0.0,metavar='N',help="Rendering count")

    parser.add_argument("--goal_y", type=float, default=4.0,metavar='N',help="Rendering count")

    parser.add_argument("--through_x", type=float, default=0.0,metavar='N',help="Rendering count")

    parser.add_argument("--through_y", type=float, default=0.0,metavar='N',help="Rendering count")
    return parser.parse_args()

def plot_heatmap(data, data_ref=None, sigma=0.3,filename="histogram_1d.png"):
    """
    2Dのデータをヒストグラムにし、ガウスカーネルで平滑化して表示するヒートマッププロット関数

    :param data: (N, 2) の numpy 配列
    :param data_ref: 任意で参照データ (デフォルトでは使用しない)
    :param sigma: ガウスカーネルの標準偏差 (平滑化の強さ)
    """
    data = np.array(data)
    data_ref = np.array(data_ref) if data_ref is not None else None

    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(1, 1, 1)
    ax.tick_params(labelsize=16)
    ax.set_aspect("equal", adjustable="box")

    # カラーバー用の軸を追加
    divider = make_axes_locatable(ax)
    ax_cb = divider.append_axes("right", size="5%", pad=0.05)
    fig.add_axes(ax_cb)

    # ヒストグラムの作成
    bins = int(10 / 0.3)
    H, xedges, yedges = np.histogram2d(
        data[:, 0],
        data[:, 1],
        bins=[np.linspace(-5, 5, bins), np.linspace(-5, 5, bins)],
    )

    # ヒストグラムをガウスカーネルで平滑化
    H_smooth = gaussian_filter(H.T, sigma=sigma)

    # ヒートマップ表示 (ガウス補間を使用)
    im = ax.imshow(
        H_smooth,
        interpolation="gaussian",  # "nearest" や "gaussian" を指定
        origin="lower",
        extent=[-5, 5, -5, 5],
        cmap='viridis',
    )

    ax.set_xlim(-2, 2)
    ax.set_ylim(-2, 2)
    ax.set_xlabel("vx [m/s]", fontsize=16)
    ax.set_ylabel("vy [m/s]", fontsize=16)

    # カラーバーの設定
    plt.colorbar(im, cax=ax_cb)
    ax_cb.yaxis.tick_right()

    fig.savefig(filename, dpi=300, bbox_inches='tight')
    # print(f"Saved: {os.path.abspath(filename)}")

    plt.close(fig)

    # plt.close()
# 1D ヒストグラムの保存
def set_random_seeds(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return None
def save_histogram_1d(data, filename="histogram_1d.png"):
    bins = np.arange(-1.05, 1.05, 0.05)
    hist, bin_edges = np.histogram(data, bins=bins)

    plt.bar(bin_edges[:-1], hist, width=np.diff(bin_edges), align='edge', color='skyblue', edgecolor='black')
    plt.xlabel('Action range')
    plt.ylabel('N')

    # 図を保存
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
def evaluate_multimodality_1d(samples, height_ratio=0.01, prominence_ratio=0.05, distance_ratio=0.01):
    """
    1次元データの多峰性を自動評価 (KDE + Peak detection)
    
    Parameters
    ----------
    samples : array-like
        1次元データのサンプル
    height_ratio : float
        KDE 最大値に対する最小ピーク高さの割合
    prominence_ratio : float
        KDE 最大値に対するピークの目立ち度の割合
    distance_ratio : float
        KDE グリッドの長さに対するピーク間の最小距離の割合
    
    Returns
    -------
    n_modes : int
        推定されたモード数（最低1）
    """
    samples = np.array(samples, dtype=float)
    if len(samples) < 2 or np.allclose(samples, samples[0]):
        return 1  # サンプルが少ない or 同じ値なら単峰

    # KDE による分布推定
    kde = gaussian_kde(samples)
    x_grid = np.linspace(min(samples), max(samples), 1000)
    kde_values = kde(x_grid)
    
    # 自動調整パラメータ
    max_kde = np.max(kde_values)
    height = max_kde * height_ratio
    prominence = max_kde * prominence_ratio
    distance = int(len(x_grid) * distance_ratio)
    distance = max(distance, 1)  # 最小1

    # ピーク検出
    peaks, _ = find_peaks(kde_values, height=height, prominence=prominence, distance=distance)
    
    return max(len(peaks), 1)

# def evaluate_multimodality_2d(samples, max_components=5):
#     """2次元行動の多峰性を評価 (GMM + BIC)"""
#     X = np.array(samples, dtype=float)
    
#     # サンプルが少なすぎる or 全て同じ値の場合
#     if len(X) < 2 or np.all(X == X[0]):
#         return 1  # モードは1とみなす

#     bic_scores = []
#     for n_components in range(1, min(max_components, len(X)) + 1):
#         try:
#             gmm = GaussianMixture(n_components=n_components, covariance_type='full').fit(X)
#             bic_scores.append(gmm.bic(X))
#         except np.linalg.LinAlgError:
#             print("error")
#             bic_scores.append(np.inf)  # 共分散特異で失敗した場合はスコアを無限大に
#     best_n = np.argmin(bic_scores) + 1
#     return best_n
def evaluate_multimodality_2d(samples, max_components=5):
    """2次元行動の多峰性を評価 (GMM + BIC)"""
    X = np.array(samples, dtype=float)

    # データ整形（1次元のとき強制的に (N,1)、2次元のとき (N,2)）
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    elif X.ndim > 2:
        raise ValueError("samples must be 1D or 2D array-like")

    # サンプルが少なすぎる or 全て同じ値の場合
    if len(X) < 2 or np.allclose(X, X[0]):
        return 1  # モードは1とみなす

    bic_scores = []
    for n_components in range(1, min(max_components, len(X)) + 1):
        try:
            gmm = GaussianMixture(
                n_components=n_components,
                covariance_type='full',
                random_state=0
            ).fit(X)
            bic_scores.append(gmm.bic(X))
        except Exception as e:
            print(f"GMM error with {n_components} components: {e}")
            bic_scores.append(np.inf)

    best_n = np.argmin(bic_scores) + 1
    return best_n
# --- 保存先ディレクトリ ---
# 2D ヒストグラムの保存
#青バージョン
# def save_histogram_2d(data_x, data_y, filename="heatmap_2d.png", sigma=1):
#     bins = np.arange(-1, 1.05, 0.05)  # -1から1の範囲で0.05刻み
#     hist, x_edges, y_edges = np.histogram2d(data_x, data_y, bins=[bins, bins])

#     # ヒストグラムをぼかす
#     hist_blurred = gaussian_filter(hist, sigma=sigma)

#     # 淡い青とオレンジのカラーマップを作成
#     colors = [(0.6, 0.8, 1), (1, 0.9, 0.6)]  # 淡い青から淡いオレンジ
#     cmap = LinearSegmentedColormap.from_list("light_blue_orange", colors)

#     plt.figure(figsize=(8, 6))
#     plt.imshow(hist_blurred.T, origin='lower', extent=[-1.1, 1.1, -1.1, 1.1],, cmap=cmap, aspect='auto')
#     plt.colorbar(label='Frequency')
#     plt.xlabel('Action X')
#     plt.ylabel('Action Y')

#     # 図を保存
#     plt.savefig(filename, dpi=300, bbox_inches='tight')
#     plt.close()
#紫バージョン
# def save_histogram_2d(data_x, data_y, filename="heatmap_2d.png", sigma=1):
#     bins = np.arange(-1, 1.05, 0.05)  # -1から1の範囲で0.05刻み
#     hist, x_edges, y_edges = np.histogram2d(data_x, data_y, bins=[bins, bins])

#     # ヒストグラムをぼかす
#     hist_blurred = gaussian_filter(hist, sigma=sigma)

#     # 淡い紫とオレンジのカラーマップを作成
#     colors = [(0.7, 0.7, 1), (1.0, 0.5, 0)]  # 淡い紫から淡いオレンジ
#     cmap = LinearSegmentedColormap.from_list("light_purple_orange", colors)

#     plt.figure(figsize=(8, 6))
#     plt.imshow(hist_blurred.T, origin='lower', extent=[-1.5, 1.5, -1.5, 1.5], cmap=cmap, aspect='auto')
#     plt.colorbar(label='Frequency')
#     plt.xlabel('Action X')
#     plt.ylabel('Action Y')

#     # 図を保存
#     plt.savefig(filename, dpi=300, bbox_inches='tight')
#     plt.close()
def save_histogram_2d(data, data_ref=None, sigma=0, filename="histogram_2d.png", use_smoothing=True):
    """
    2Dヒストグラムをヒートマップ表示する関数

    :param data: (N, 2) の numpy 配列
    :param data_ref: 任意で参照データ (デフォルトでは使用しない)
    :param sigma: ガウスカーネルの標準偏差 (平滑化の強さ)
    :param use_smoothing: Trueならガウス平滑化、Falseなら平滑化なし
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    from scipy.ndimage import gaussian_filter
    import os

    data = np.array(data)
    data_ref = np.array(data_ref) if data_ref is not None else None

    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(1, 1, 1)
    ax.tick_params(labelsize=16)
    ax.set_aspect("equal", adjustable="box")

    divider = make_axes_locatable(ax)
    ax_cb = divider.append_axes("right", size="5%", pad=0.05)
    fig.add_axes(ax_cb)

    bins = int(10 / 0.1)
    H, xedges, yedges = np.histogram2d(
        data[:, 0],
        data[:, 1],
        bins=[np.linspace(-5, 5, bins), np.linspace(-5, 5, bins)],
    )

    # ガウス平滑化
    if use_smoothing and sigma > 0:
        H_display = gaussian_filter(H.T, sigma=sigma)
    else:
        H_display = H.T  # 平滑化なし

    im = ax.imshow(
        H_display,
        interpolation="nearest",  # 平滑化なしなら nearest が自然
        origin="lower",
        extent=[-5, 5, -5, 5],
        cmap='viridis',
    )

    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    ax.set_xlabel("vx [m/s]", fontsize=16)
    ax.set_ylabel("vy [m/s]", fontsize=16)

    plt.colorbar(im, cax=ax_cb)
    ax_cb.yaxis.tick_right()

    fig.savefig(filename, dpi=300, bbox_inches='tight')
    # print(f"Saved: {os.path.abspath(filename)}")
    plt.close(fig)


def create_situation(env,filename="situation.png"):
    x_offset = 0.2
    y_offset = 0.4
    n_samples = 100
    n_frames = 100
    cmap = plt.cm.get_cmap("hsv", 10)
    robot_color = "black"

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.tick_params(labelsize=16)
    ax.set_xlim(-5, 5)
    ax.set_ylim(-5, 5)
    ax.set_xlabel("x[m]", fontsize=16)
    ax.set_ylabel("y[m]", fontsize=16)
    show_human_start_goal = False
    display_numbers = True


    # add robot start position
    robot_start = mlines.Line2D(
        [env.robot.get_start_position()[0]],
        [env.robot.get_start_position()[1]],
        color=robot_color,
        marker="s",
        linestyle="None",
        markersize=8,
    )
    robot_start_position = [
        env.robot.get_start_position()[0],
        env.robot.get_start_position()[1],
    ]
    ax.add_artist(robot_start)
    # add robot and its goal
    states = []
    states.append(
        [
            env.robot.get_full_state(),
            [human.get_full_state() for human in env.humans],
            [human.id for human in env.humans],
        ]
    )
    robot_positions = [state[0].position for state in states]
    goal = mlines.Line2D(
        [env.robot.get_goal_position()[0]],
        [env.robot.get_goal_position()[1]],
        color=robot_color,
        marker="*",
        linestyle="None",
        markersize=15,
        label="Goal",
    )
    robot = plt.Circle(
        robot_positions[0],
        env.robot.radius,
        fill=False,
        color=robot_color,
    )
    robot_legend_marker = mlines.Line2D(
        [robot_positions[0][0]],
        [robot_positions[0][1]],
        color=robot_color,
        marker="o",
        fillstyle="none",
        linestyle="none",
        markersize=10,
    )
    ax.add_artist(robot)
    ax.add_artist(goal)
    orientations = []
    radius = env.robot.radius
    human_colors = [cmap(i) for i in range(len(env.humans))]
    arrow_style = patches.ArrowStyle("-|>", head_length=8, head_width=8)
    for i in range(env.human_num + 1):
        orientation = []
        for state in states:
            agent_state = state[0] if i == 0 else state[1][i - 1]
            if env.robot.kinematics == "unicycle" and i == 0:
                direction = (
                    (agent_state.px, agent_state.py),
                    (
                        agent_state.px + radius * np.cos(agent_state.theta),
                        agent_state.py + radius * np.sin(agent_state.theta),
                    ),
                )
            else:
                theta = np.arctan2(agent_state.vy, agent_state.vx)
                direction = (
                    (agent_state.px, agent_state.py),
                    (
                        agent_state.px + radius * np.cos(theta),
                        agent_state.py + radius * np.sin(theta),
                    ),
                )
            orientation.append(direction)
        orientations.append(orientation)
        if i == 0:
            arrow_color = "black"
            arrows = [
                patches.FancyArrowPatch(
                    *orientation[0], color=arrow_color, arrowstyle=arrow_style
                )
            ]
        else:
            arrows.extend(
                [
                    patches.FancyArrowPatch(
                        *orientation[0],
                        color=human_colors[i - 1],
                        arrowstyle=arrow_style
                    )
                ]
            )

    for arrow in arrows:
        ax.add_artist(arrow)
    plt.legend([robot_legend_marker, goal], ["Robot", "Goal"], fontsize=14)
    # add humans and their numbers
    human_positions = [
        [state[1][j].position for j in range(len(env.humans))]
        for state in states
    ]

    if show_human_start_goal:
        for i in range((len(env.humans))):
            human = env.humans[i]
            human_goal = mlines.Line2D(
                [human.get_goal_position()[0]],
                [human.get_goal_position()[1]],
                color=human_colors[i],
                marker="*",
                linestyle="None",
                markersize=8,
            )
            ax.add_artist(human_goal)
            human_start = mlines.Line2D(
                [human.get_start_position()[0]],
                [human.get_start_position()[1]],
                color=human_colors[i],
                marker="o",
                linestyle="None",
                markersize=8,
            )
            ax.add_artist(human_start)

    humans = [
        plt.Circle(
            human_positions[0][i],
            env.humans[i].radius,
            fill=False,
            color=cmap(i),
        )
        for i in range(len(env.humans))
    ]

    # disable showing human numbers
    if display_numbers:
        human_numbers = [
            plt.text(
                humans[i].center[0] - x_offset,
                humans[i].center[1] + y_offset,
                str(i),
                color="black",
            )
            for i in range(len(env.humans))
        ]

    for i, human in enumerate(humans):
        ax.add_artist(human)

    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
def evaluate(env, agent, transfunc, episodes=10, sample_num=10, scenario='val', device=None, save_dir=None,args=None):
    ###############################
    all_episode_scores = []
    all_episode_scores_2d = []
    step_scores_record = []
    ###############################
    for i in tqdm(range(episodes)):
        step = 0
        o_r = env.reset(scenario)
        joint_obs = JointState(env.robot.get_full_state(), o_r)
        robot_obs, human_obs = transfunc(joint_obs)
        state = torch.cat([robot_obs, human_obs.view(-1)], dim=0)
        done = False
        step_scores = []
        step_scores_2d = []
        while not done:
            # --- 高速化: サンプル生成 ---
            state_tensor = torch.FloatTensor(state.reshape(1, -1)).to(device)
            batch_size = state_tensor.shape[0]

            shape = (sample_num, 2)  # (sample_num, 行動次元)
            x0 = torch.randn(shape, device=device)
            state_batch = state_tensor.repeat(sample_num, 1)  # (sample_num, state_dim)
            if args.diffusion_model == "qvpo":
                a_batch = agent.actor.noise_sample_loop(
                    state_batch, shape, x=x0, eval=True, q_func=agent.critic,
                )
            else:
                a_batch = agent.actor.noise_sample_loop(state_batch, shape, x=x0)

            a_batch = torch.clamp(a_batch, min=-1.0, max=1.0).cpu().data.numpy()  # (sample_num, 2)

            action_x = a_batch[:, 0].tolist()
            action_y = a_batch[:, 1].tolist()
            action = a_batch.tolist()

            # --- 多峰性評価 ---
            num_modes_x = evaluate_multimodality_1d(action_x)
            num_modes_y = evaluate_multimodality_1d(action_y)
            num_modes_2d = evaluate_multimodality_2d(action)

            # 元のステップスコア（1D + 2D平均）
            step_score = (num_modes_x + num_modes_y + num_modes_2d) / 3.0
            step_scores.append(step_score)

            # 2D単体ステップスコア
            step_scores_2d.append(num_modes_2d)

            # ステップごとの記録（1D/2D）
            step_scores_record.append({
                "episode": i,
                "step": step,
                "num_modes_x": num_modes_x,
                "num_modes_y": num_modes_y,
                "num_modes_2d": num_modes_2d,
                "step_score": step_score
            })

            # --- 可視化 ---
            # if args.diffusion_model == "qvpo":
            #     print(save_dir + f"/sample_q/multi/heatmap1D/heatmap1D_episode{i}step{step}.pdf")
            #     save_histogram_1d(action_x, save_dir + f"/sample_q/multi/heatmap1D/heatmap1D_episode{i}step{step}.pdf")
            #     create_situation(env, save_dir + f"/sample_q/multi/situation/situation_episode{i}step{step}.pdf")
            #     plot_heatmap(action, filename=save_dir + f"/sample_q/multi/gausian_heatmap2D/heatmap2D_episode{i}step{step}.pdf")
            #     save_histogram_2d(action, filename=save_dir + f"/sample_q/multi/heatmap2D/heatmap2D_episode{i}step{step}.pdf")
            # else:
            #     save_histogram_1d(action_x, save_dir + f"/multi/heatmap1D/heatmap1D_episode{i}step{step}.pdf")
            #     create_situation(env, save_dir + f"/multi/situation/situation_episode{i}step{step}.pdf")
            #     plot_heatmap(action, filename=save_dir + f"/multi/gausian_heatmap2D/heatmap2D_episode{i}step{step}.pdf")
            #     save_histogram_2d(action, filename=save_dir + f"/multi/heatmap2D/heatmap2D_episode{i}step{step}.pdf")

            # --- 環境ステップ ---
            action_converted = convert_action(a_batch[-1])  # 最後のサンプルを適用
            obs_r, reward, done, info = env.step(action_converted)
            joint_obs = JointState(env.robot.get_full_state(), obs_r)
            robot_obs, human_obs = transfunc(joint_obs)
            state = torch.cat([robot_obs, human_obs.view(-1)], dim=0)
            step += 1

        # エピソード総合スコア
        episode_total_score = np.mean(step_scores)
        all_episode_scores.append(episode_total_score)

        # 2D単体のエピソード総合スコア
        episode_total_score_2d = np.mean(step_scores_2d)
        all_episode_scores_2d.append(episode_total_score_2d)

    # --- 全エピソード統計 ---
    all_mean = np.mean(all_episode_scores)
    all_std = np.std(all_episode_scores)

    all_mean_2d = np.mean(all_episode_scores_2d)
    all_std_2d = np.std(all_episode_scores_2d)
    # # 全エピソード総合スコアの統計
    # print("全エピソード総合スコアの統計")
    # print(f"エピソード数: {episodes}")
    # print(f"平均スコア: {all_mean:.4f}")
    # print(f"標準偏差: {all_std:.4f}\n")

    # print("エピソード別総合スコア")
    # print("episode,total_score")
    # for ep_idx, score in enumerate(all_episode_scores):
    #     print(f"{ep_idx},{score:.4f}")
    # print("")

    # # 全エピソード2D単体総合スコアの統計
    # print("全エピソード2D単体総合スコアの統計")
    # print(f"平均スコア: {all_mean_2d:.4f}")
    # print(f"標準偏差: {all_std_2d:.4f}")

    # print("エピソード別2Dスコア")
    # print("episode,total_score_2d")
    # for ep_idx, score in enumerate(all_episode_scores_2d):
    #     print(f"{ep_idx},{score:.4f}")
    # print("")

    # # X,Y方向統計
    # mean_x = np.mean([np.mean([rec['num_modes_x'] for rec in step_scores_record if rec['episode']==ep]) for ep in range(episodes)])
    # std_x  = np.std([np.mean([rec['num_modes_x'] for rec in step_scores_record if rec['episode']==ep]) for ep in range(episodes)])
    # mean_y = np.mean([np.mean([rec['num_modes_y'] for rec in step_scores_record if rec['episode']==ep]) for ep in range(episodes)])
    # std_y  = np.std([np.mean([rec['num_modes_y'] for rec in step_scores_record if rec['episode']==ep]) for ep in range(episodes)])

    # print("全エピソードX方向総合スコアの統計")
    # print(f"平均スコア: {mean_x:.4f}")
    # print(f"標準偏差: {std_x:.4f}\n")

    # print("全エピソードY方向総合スコアの統計")
    # print(f"平均スコア: {mean_y:.4f}")
    # print(f"標準偏差: {std_y:.4f}\n")

    # # ステップ単位スコア
    # print("ステップ単位スコア")
    # print("episode,step,num_modes_x,num_modes_y,num_modes_2d,step_score")
    # for rec in step_scores_record:
    #     print(f"{rec['episode']},{rec['step']},{rec['num_modes_x']},{rec['num_modes_y']},{rec['num_modes_2d']},{rec['step_score']:.4f}")

    # print("全エピソード総合スコアと2Dスコア、ステップスコアを表示しました。")
    # TXT に保存（元の1D+2D平均スコア）
    if args.diffusion_model == "qvpo":
        with open(save_dir + "/sample_q/multi/total_multimodality_all_score.txt", "w") as f:
            f.write("全エピソード総合スコアの統計\n")
            f.write(f"エピソード数: {episodes}\n")
            f.write(f"平均スコア: {all_mean:.4f}\n")
            f.write(f"標準偏差: {all_std:.4f}\n\n")
            f.write("エピソード別総合スコア\n")
            f.write("episode,total_score\n")
            for ep_idx, score in enumerate(all_episode_scores):
                f.write(f"{ep_idx},{score:.4f}\n")
            f.write("\n")
            f.write("全エピソード2D単体総合スコアの統計\n")
            f.write(f"平均スコア: {all_mean_2d:.4f}\n")
            f.write(f"標準偏差: {all_std_2d:.4f}\n")
            f.write("エピソード別2Dスコア\n")
            f.write("episode,total_score_2d\n")
            for ep_idx, score in enumerate(all_episode_scores_2d):
                f.write(f"{ep_idx},{score:.4f}\n")
            f.write("\n")
            # X,Y方向統計
            mean_x = np.mean([np.mean([rec['num_modes_x'] for rec in step_scores_record if rec['episode']==ep]) for ep in range(episodes)])
            std_x  = np.std([np.mean([rec['num_modes_x'] for rec in step_scores_record if rec['episode']==ep]) for ep in range(episodes)])
            mean_y = np.mean([np.mean([rec['num_modes_y'] for rec in step_scores_record if rec['episode']==ep]) for ep in range(episodes)])
            std_y  = np.std([np.mean([rec['num_modes_y'] for rec in step_scores_record if rec['episode']==ep]) for ep in range(episodes)])

            f.write("全エピソードX方向総合スコアの統計\n")
            f.write(f"平均スコア: {mean_x:.4f}\n")
            f.write(f"標準偏差: {std_x:.4f}\n\n")
            f.write("全エピソードY方向総合スコアの統計\n")
            f.write(f"平均スコア: {mean_y:.4f}\n")
            f.write(f"標準偏差: {std_y:.4f}\n\n")
        # TXT にステップ単位スコアも保存
        with open(save_dir + "/sample_q/multi/step_multimodality_score.txt", "w") as f:
            f.write("episode,step,num_modes_x,num_modes_y,num_modes_2d,step_score\n")
            for rec in step_scores_record:
                f.write(f"{rec['episode']},{rec['step']},{rec['num_modes_x']},{rec['num_modes_y']},{rec['num_modes_2d']},{rec['step_score']:.4f}\n")

        print("全エピソード総合スコアと2Dスコア、ステップスコアを保存しました。")

        # --- 総合スコア CSV 保存 ---
        with open(save_dir + "/sample_q/multi/total_multimodality_all_score.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)

            # ヘッダ的な情報（上部メタデータ）
            writer.writerow(["全エピソード総合スコアの統計"])
            writer.writerow(["エピソード数", episodes])
            writer.writerow(["平均スコア", f"{all_mean:.4f}"])
            writer.writerow(["標準偏差", f"{all_std:.4f}"])
            writer.writerow([])

            # エピソード別総合スコア
            writer.writerow(["episode", "total_score"])
            for ep_idx, score in enumerate(all_episode_scores):
                writer.writerow([ep_idx, f"{score:.4f}"])
            writer.writerow([])

            # 2Dスコア統計
            writer.writerow(["全エピソード2D単体総合スコアの統計"])
            writer.writerow(["平均スコア", f"{all_mean_2d:.4f}"])
            writer.writerow(["標準偏差", f"{all_std_2d:.4f}"])
            writer.writerow([])

            # エピソード別2Dスコア
            writer.writerow(["episode", "total_score_2d"])
            for ep_idx, score in enumerate(all_episode_scores_2d):
                writer.writerow([ep_idx, f"{score:.4f}"])
            writer.writerow([])

            # X, Y方向統計
            writer.writerow(["全エピソードX方向総合スコアの統計"])
            writer.writerow(["平均スコア", f"{mean_x:.4f}"])
            writer.writerow(["標準偏差", f"{std_x:.4f}"])
            writer.writerow([])
            writer.writerow(["全エピソードY方向総合スコアの統計"])
            writer.writerow(["平均スコア", f"{mean_y:.4f}"])
            writer.writerow(["標準偏差", f"{std_y:.4f}"])
            writer.writerow([])

        # --- ステップ単位スコア CSV 保存 ---
        with open(save_dir + "/sample_q/multi/step_multimodality_score.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["episode", "step", "num_modes_x", "num_modes_y", "num_modes_2d", "step_score"])
            for rec in step_scores_record:
                writer.writerow([
                    rec['episode'],
                    rec['step'],
                    rec['num_modes_x'],
                    rec['num_modes_y'],
                    rec['num_modes_2d'],
                    f"{rec['step_score']:.4f}"
                ])
    else:
        with open(save_dir + "/multi/total_multimodality_all_score.txt", "w") as f:
            f.write("全エピソード総合スコアの統計\n")
            f.write(f"エピソード数: {episodes}\n")
            f.write(f"平均スコア: {all_mean:.4f}\n")
            f.write(f"標準偏差: {all_std:.4f}\n\n")
            f.write("エピソード別総合スコア\n")
            f.write("episode,total_score\n")
            for ep_idx, score in enumerate(all_episode_scores):
                f.write(f"{ep_idx},{score:.4f}\n")
            f.write("\n")
            f.write("全エピソード2D単体総合スコアの統計\n")
            f.write(f"平均スコア: {all_mean_2d:.4f}\n")
            f.write(f"標準偏差: {all_std_2d:.4f}\n")
            f.write("エピソード別2Dスコア\n")
            f.write("episode,total_score_2d\n")
            for ep_idx, score in enumerate(all_episode_scores_2d):
                f.write(f"{ep_idx},{score:.4f}\n")
            f.write("\n")
            # X,Y方向統計
            mean_x = np.mean([np.mean([rec['num_modes_x'] for rec in step_scores_record if rec['episode']==ep]) for ep in range(episodes)])
            std_x  = np.std([np.mean([rec['num_modes_x'] for rec in step_scores_record if rec['episode']==ep]) for ep in range(episodes)])
            mean_y = np.mean([np.mean([rec['num_modes_y'] for rec in step_scores_record if rec['episode']==ep]) for ep in range(episodes)])
            std_y  = np.std([np.mean([rec['num_modes_y'] for rec in step_scores_record if rec['episode']==ep]) for ep in range(episodes)])

            f.write("全エピソードX方向総合スコアの統計\n")
            f.write(f"平均スコア: {mean_x:.4f}\n")
            f.write(f"標準偏差: {std_x:.4f}\n\n")
            f.write("全エピソードY方向総合スコアの統計\n")
            f.write(f"平均スコア: {mean_y:.4f}\n")
            f.write(f"標準偏差: {std_y:.4f}\n\n")
        # TXT にステップ単位スコアも保存
        with open(save_dir + "/multi/step_multimodality_score.txt", "w") as f:
            f.write("episode,step,num_modes_x,num_modes_y,num_modes_2d,step_score\n")
            for rec in step_scores_record:
                f.write(f"{rec['episode']},{rec['step']},{rec['num_modes_x']},{rec['num_modes_y']},{rec['num_modes_2d']},{rec['step_score']:.4f}\n")

        print("全エピソード総合スコアと2Dスコア、ステップスコアを保存しました。")

        # --- 総合スコア CSV 保存 ---
        with open(save_dir + "/multi/total_multimodality_all_score.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)

            # ヘッダ的な情報（上部メタデータ）
            writer.writerow(["全エピソード総合スコアの統計"])
            writer.writerow(["エピソード数", episodes])
            writer.writerow(["平均スコア", f"{all_mean:.4f}"])
            writer.writerow(["標準偏差", f"{all_std:.4f}"])
            writer.writerow([])

            # エピソード別総合スコア
            writer.writerow(["episode", "total_score"])
            for ep_idx, score in enumerate(all_episode_scores):
                writer.writerow([ep_idx, f"{score:.4f}"])
            writer.writerow([])

            # 2Dスコア統計
            writer.writerow(["全エピソード2D単体総合スコアの統計"])
            writer.writerow(["平均スコア", f"{all_mean_2d:.4f}"])
            writer.writerow(["標準偏差", f"{all_std_2d:.4f}"])
            writer.writerow([])

            # エピソード別2Dスコア
            writer.writerow(["episode", "total_score_2d"])
            for ep_idx, score in enumerate(all_episode_scores_2d):
                writer.writerow([ep_idx, f"{score:.4f}"])
            writer.writerow([])

            # X, Y方向統計
            writer.writerow(["全エピソードX方向総合スコアの統計"])
            writer.writerow(["平均スコア", f"{mean_x:.4f}"])
            writer.writerow(["標準偏差", f"{std_x:.4f}"])
            writer.writerow([])
            writer.writerow(["全エピソードY方向総合スコアの統計"])
            writer.writerow(["平均スコア", f"{mean_y:.4f}"])
            writer.writerow(["標準偏差", f"{std_y:.4f}"])
            writer.writerow([])

        # --- ステップ単位スコア CSV 保存 ---
        with open(save_dir + "/multi/step_multimodality_score.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["episode", "step", "num_modes_x", "num_modes_y", "num_modes_2d", "step_score"])
            for rec in step_scores_record:
                writer.writerow([
                    rec['episode'],
                    rec['step'],
                    rec['num_modes_x'],
                    rec['num_modes_y'],
                    rec['num_modes_2d'],
                    f"{rec['step_score']:.4f}"
                ])

    print("全エピソード総合スコアと2Dスコア、ステップスコアを TXT & CSV で保存しました。")


def main(args=None):
    memory_size = 1000000
    num_steps = 12000#12000
    start_steps = 2000
    eval_interval = 1000
    val_steps = 100
    eval_steps = 10
    sample_num = 1000
    env, robot = crowdsim_env()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # device = torch.device("cpu")
    config = configparser.ConfigParser()
    config_path = "configs/config.ini"
    config.read(config_path, encoding="utf-8")
    transfunc = lambda x: StateTransformation(
        env, kinematics="non-holonomic", device=device
    ).rotate(x)
    obs_dim = config.getint("Environment", "obs_dim")
    r_obs_dim = config.getint("Environment","r_obs_dim")
    state_dim = obs_dim * config.getint("Environment", "pedestrien_num") + r_obs_dim
    projection_dim = config.getint("Model","projection_dim")
    #state_dim = config.getint("Environment", "obs_dim") + config.getint("Environment","r_obs_dim")
    action_dim = config.getint("Environment", "action_dim")
    max_action = config.getfloat("Environment", "max_action")
    env.set_current_scenario("circle_crossing")

    valid_models = ['normal', 'linear', 'sigmoid', 'exp', 'linear_clip','dipo','qvpo','qvpo_w/o_q']

    model_paths = {
        'normal': "./diffusion/model/qsm/graph/circle_100000/mini_batch/M_400/seed",
        'linear': "./diffusion/model/qsm/graph/circle_100000/mini_batch/adaptive/linear/seed",
        'sigmoid': "./diffusion/model/qsm/graph/circle_100000/mini_batch/adaptive/sigmoid/seed",
        'exp': "./diffusion/model/qsm/graph/circle_100000/mini_batch/adaptive/exp/seed",
        'linear_clip': "./diffusion/model/qsm/graph/circle_100000/mini_batch/adaptive/linear_clip/seed",
        'dipo':"./diffusion/model/dipo/graph/seed",
        'qvpo':"./diffusion/model/qvpo/graph/circle_100000/seed",
        'qvpo_w/o_q':"./diffusion/model/qvpo/graph/circle_100000/seed",
    }

    # args.diffusion_modelが有効なモデルであることを確認
    if args.diffusion_model not in model_paths:
        # エラーメッセージと有効な選択肢を表示
        raise ValueError(
            f"Invalid 'diffusion_model' value: '{args.diffusion_model}'.\n"
            f"Valid options are: {', '.join(valid_models)}.\n"
            f"Please choose one of these valid model types."
        )

    # モデルのパスを設定
    save_dir = model_paths[args.diffusion_model] + str(args.model_seed)    # save_dir = "./diffusion/model/qsm/graph/circle_100000/mini_batch/seed18"
    set_random_seeds(0)
    env.set_human_num(human_num=5)
    memory = ReplayMemory(state_dim, action_dim, memory_size, device)
    if args.diffusion_model == "qvpo":
        from qvpo.qvpo_simple import QVPO
        agent = QVPO(args, state_dim=state_dim,
                        action_dim=action_dim,
                        obs_dim=obs_dim,
                        r_obs_dim=r_obs_dim,
                        projection_dim=projection_dim,
                        device=device,
                        n_timesteps=100,
                        eval=True)
    else:
        agent = ScoreMatchingLearner(state_dim=state_dim,
                    action_dim=action_dim,
                    obs_dim=obs_dim,
                    r_obs_dim=r_obs_dim,
                    projection_dim=projection_dim,
                    max_action=max_action,
                    device=device,
                    tau=0.005,
                    memory=memory,
                    beta_schedule='vp',
                    n_timesteps=100,
                    lr=3e-4,
                    lr_decay=False,
                    lr_maxt=num_steps,
                    eval=True,
                    random_sample=True,
                    )
    max_cdr = float("-inf")
    agent.load_model(save_dir)
    evaluate(env, agent, transfunc ,eval_steps,sample_num,scenario='test',device=device,save_dir=save_dir,args=args)

if __name__ == "__main__":
    args = readParser()
    main(args)
