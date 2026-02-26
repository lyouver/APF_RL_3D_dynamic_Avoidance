#!/usr/bin/python
# -*- coding: utf-8 -*-

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parents[1]
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from APF_RL_3D_dynamic.APF import APF
from APF_RL_3D_dynamic.Method import drawActionCurve, getReward, transformAction
from APF_RL_3D_dynamic.config import Config

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


if __name__ == "__main__":
    conf = Config()
    actionBound = conf.actionBound

    apf = APF()
    dynamicController = torch.load("TrainedModel/dynamicActor.pkl", map_location=device)
    actionCurve = np.array([])

    q = apf.start
    qBefore = [None, None, None]
    path = apf.start.reshape(1, -1)
    rewardSum = 0
    for _ in range(500):
        dic = apf.updateObs(if_test=True)
        vObs, obsCenter, obsCenterNext = dic["v"], dic["obsCenter"], dic["obsCenterNext"]
        obs = apf.calDynamicState(q, obsCenter)
        obs = torch.as_tensor(obs, dtype=torch.float, device=device)
        action = dynamicController(obs).cpu().detach().numpy()
        action = transformAction(action, actionBound, conf.act_dim)
        actionCurve = np.append(actionCurve, action)
        qNext = apf.getqNext(q, obsCenter, vObs, action[0], action[1], action[2], qBefore)
        rewardSum += getReward(obsCenterNext, qNext, q, qBefore, apf)

        qBefore = q
        q = qNext

        if apf.distanceCost(q, apf.goal) < apf.threshold:
            path = np.vstack((path, apf.goal))
            _ = apf.updateObs(if_test=True)
            break
        path = np.vstack((path, q))

    drawActionCurve(actionCurve.reshape(-1, 3))
    np.savetxt("./data_csv/pathMatrix.csv", path, delimiter=",")
    apf.save_data()
    routeLen = apf.calPathLen(path)
    print("Path reward:%f, path length:%f" % (rewardSum, routeLen))
    plt.show()
