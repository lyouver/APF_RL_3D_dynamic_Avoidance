#!/usr/bin/python
# -*- coding: utf-8 -*-

import os
import sys
from pathlib import Path

import numpy as np
import torch

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parents[1]
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PPOModel import AgentPPO
from APF_RL_3D_dynamic.APF import APF
from APF_RL_3D_dynamic.Method import getReward, setup_seed, test_multiple, transformAction
from APF_RL_3D_dynamic.config import Config


if __name__ == "__main__":
    setup_seed(0)
    conf = Config()
    apf = APF()
    obs_dim = conf.obs_dim
    act_dim = conf.act_dim

    dynamicController = AgentPPO(obs_dim, act_dim)
    if conf.if_load_weights and os.path.exists("TrainedModel/act_weights.pkl") and os.path.exists(
        "TrainedModel/cri_weights.pkl"
    ):
        dynamicController.act.load_state_dict(torch.load("TrainedModel/act_weights.pkl"))
        dynamicController.cri.load_state_dict(torch.load("TrainedModel/cri_weights.pkl"))

    actionBound = conf.actionBound
    MAX_EPISODE = conf.MAX_EPISODE
    MAX_STEP = conf.MAX_STEP
    batch_size = conf.batch_size
    rewardList = {1: [], 2: [], 3: [], 4: [], 5: [], 6: []}
    model_dir = CURRENT_DIR / "TrainedModel"
    model_dir.mkdir(parents=True, exist_ok=True)
    best_reward_file = model_dir / "best_avg_reward.txt"
    actor_model_file = model_dir / "dynamicActor.pkl"
    if best_reward_file.exists():
        try:
            historical_best = float(best_reward_file.read_text(encoding="utf-8").strip())
        except ValueError:
            historical_best = -np.inf
    elif actor_model_file.exists():
        try:
            eval_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            historical_actor = torch.load(actor_model_file, map_location=eval_device)
            historical_actor.eval()
            historical_best = float(np.mean(test_multiple(historical_actor, conf)))
            best_reward_file.write_text(f"{historical_best:.10f}\n", encoding="utf-8")
            print(f"Loaded historical baseline reward: {historical_best:.6f}")
        except Exception:
            historical_best = -np.inf
    else:
        historical_best = -np.inf
    maxReward = historical_best

    for episode in range(MAX_EPISODE):
        dynamicController.buffer.storage_list = list()
        step_counter = 0
        while step_counter < dynamicController.buffer.max_memo:
            q = apf.start + np.random.random(3) * 3
            qBefore = [None, None, None]
            apf.reset()
            for step_sum in range(MAX_STEP):
                dic = apf.updateObs()
                vObs, obsCenter, obsCenterNext = dic["v"], dic["obsCenter"], dic["obsCenterNext"]
                obs = apf.calDynamicState(q, obsCenter)
                action, log_prob = dynamicController.select_action((obs,))
                actionAfter = transformAction(np.tanh(action), actionBound, act_dim)
                qNext = apf.getqNext(q, obsCenter, vObs, actionAfter[0], actionAfter[1], actionAfter[2], qBefore)
                reward = getReward(obsCenterNext, qNext, q, qBefore, apf)
                done = True if apf.distanceCost(apf.goal, qNext) < apf.threshold else False
                mask = 0.0 if done else dynamicController.gamma
                dynamicController.buffer.push(reward, mask, obs, action, log_prob)
                if done:
                    break
                qBefore = q
                q = qNext
            step_counter += step_sum + 1

        dynamicController.update_policy(batch_size, 8)
        testReward = test_multiple(dynamicController.act, conf)
        avg_reward = np.mean(testReward)
        print(
            "Episode:",
            episode,
            "Reward1:%2f" % testReward[0],
            "Reward2:%2f" % testReward[1],
            "Reward3:%2f" % testReward[2],
            "Reward4:%2f" % testReward[3],
            "Reward5:%2f" % testReward[4],
            "Reward6:%2f" % testReward[5],
            "average reward:%2f" % avg_reward,
        )
        for index, data in enumerate(testReward):
            rewardList[index + 1].append(data)
        if episode > MAX_EPISODE / 2 and avg_reward > maxReward:
            maxReward = avg_reward
            best_reward_file.write_text(f"{maxReward:.10f}\n", encoding="utf-8")
            print("Historical best average reward improved, model saved.")
            torch.save(dynamicController.act, model_dir / "dynamicActor.pkl")
            torch.save(dynamicController.act.state_dict(), model_dir / "act_weights.pkl")
            torch.save(dynamicController.cri.state_dict(), model_dir / "cri_weights.pkl")
