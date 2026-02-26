#!/usr/bin/python
# -*- coding: utf-8 -*-
# Time: 2026-2-25

import random

import matplotlib.pyplot as plt
import numpy as np
import torch

from APF_RL_3D_dynamic.Multi_obstacle_environment_test import Environment

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def getReward(obsCenter, qNext, q, qBefore, apf):
    distance = apf.distanceCost(qNext, obsCenter)
    if distance <= apf.obsR:
        return -2.5

    reward = 0.0
    if distance < apf.obsR + 0.4:
        tempR = apf.obsR + 0.4
        reward += 0.5 * (distance - tempR) / tempR

    dist_prev = apf.distanceCost(q, apf.goal)
    dist_next = apf.distanceCost(qNext, apf.goal)
    dist_ref = max(apf.distanceCost(apf.start, apf.goal), 1e-6)
    reward += 6.0 * (dist_prev - dist_next) / dist_ref
    reward -= 0.01
    if dist_next <= apf.threshold:
        reward += 3.0
    return reward


def get_reward_multiple(env, qNext, q, dic):
    distance = env.distanceCost(qNext, dic["obsCenter"])
    if distance <= dic["obs_r"]:
        return -2.5

    reward = 0.0
    if distance < dic["obs_r"] + 0.4:
        tempR = dic["obs_r"] + 0.4
        reward += 0.5 * (distance - tempR) / tempR

    dist_prev = env.distanceCost(env.goal, qNext)
    dist_ref = max(env.distanceCost(env.start, env.goal), 1e-6)
    dist_now = env.distanceCost(env.goal, q)
    reward += 6.0 * (dist_now - dist_prev) / dist_ref
    reward -= 0.01
    if dist_prev <= env.threshold:
        reward += 3.0
    return reward


def drawActionCurve(actionCurveList):
    plt.figure()
    for i in range(actionCurveList.shape[1]):
        array = actionCurveList[:, i]
        if i == 0:
            label = "epsilon"
        if i == 1:
            label = "eta"
        if i == 2:
            label = "kappa"
        plt.plot(np.arange(array.shape[0]), array, linewidth=2, label=label)
    plt.title("Action variation")
    plt.grid()
    plt.xlabel("time")
    plt.ylabel("value")
    plt.legend(loc="best")


def transformAction(actionBefore, actionBound, actionDim):
    actionAfter = []
    for i in range(actionDim):
        action_i = float(actionBefore[i])
        action_bound_i = actionBound[i]
        actionAfter.append((action_i + 1) / 2 * (action_bound_i[1] - action_bound_i[0]) + action_bound_i[0])
    return actionAfter


def test(apf, pi, conf):
    apf.reset()
    q = apf.start
    qBefore = [None, None, None]
    rewardSum = 0
    for _ in range(500):
        dic = apf.updateObs(if_test=True)
        vObs, obsCenter, obsCenterNext = dic["v"], dic["obsCenter"], dic["obsCenterNext"]
        obs = apf.calDynamicState(q, obsCenter)
        obs = torch.as_tensor(obs, dtype=torch.float, device=device)
        action = pi(obs).cpu().detach().numpy()
        action = transformAction(action, conf.actionBound, conf.act_dim)
        qNext = apf.getqNext(q, obsCenter, vObs, action[0], action[1], action[2], qBefore)
        rewardSum += getReward(obsCenterNext, qNext, q, qBefore, apf)
        qBefore = q
        q = qNext
        if getattr(conf, "collision_done", False) and apf.distanceCost(q, obsCenterNext) <= apf.obsR:
            break
        if apf.distanceCost(q, apf.goal) < apf.threshold:
            break
    return rewardSum


def test_multiple(pi, conf):
    reward_list = []
    for index in range(1, 7):
        env = Environment(index)
        env.reset()
        q = env.start
        qBefore = [None, None, None]
        rewardSum = 0
        for _ in range(500):
            data_dic = env.update_obs_pos(q)
            v_obs, obs_center, obs_R = data_dic["v"], data_dic["obsCenter"], data_dic["obs_r"]
            state = env.calDynamicState(q, obs_center, obs_R, v_obs)
            state = torch.as_tensor(state, dtype=torch.float, device=device)
            action = pi(state).cpu().detach().numpy()
            a = transformAction(action, conf.actionBound, conf.act_dim)
            qNext = env.getqNext(q, obs_center, v_obs, obs_R, a[0], a[1], a[2], qBefore)
            rewardSum += get_reward_multiple(env, qNext, q, data_dic)
            qBefore = q
            q = qNext
            if getattr(conf, "collision_done", False) and env.distanceCost(q, obs_center) <= obs_R:
                break
            if env.distanceCost(q, env.goal) < env.threshold:
                break
        reward_list.append(rewardSum)
    return reward_list


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
