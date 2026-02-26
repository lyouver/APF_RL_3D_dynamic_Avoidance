#!/usr/bin/python
# -*- coding: utf-8 -*-
# Time: 2026-2-25

import sys
from pathlib import Path

import numpy as np
import torch

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from APF_RL_3D_dynamic.dynamic_obstacle_environment import obs_list

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PPO_DIR = CURRENT_DIR / "APF-PPO-random_start"
PPO_DATA_DIR = PPO_DIR / "data_csv"


class Environment:
    """Multi-dynamic-obstacle 3D APF test environment."""

    def __init__(self, index=5):
        self.V0 = 1.0
        self.threshold = 0.2
        self.step_size = 0.1
        self.repulsiveRange = 3.0
        self.start = np.array([0, 2, 5], dtype=float)
        self.goal = np.array([10, 10, 5.5], dtype=float)

        self.time_log = 0.0
        self.time_step = 0.1

        self.xmax = 10 / 180 * np.pi
        self.gammax = 10 / 180 * np.pi
        self.maximumClimbingAngle = 100 / 180 * np.pi
        self.maximumSubductionAngle = -75 / 180 * np.pi

        self.obs_num = 4
        self.obs_r = [1, 1, 1, 1]
        self.path = {}
        for i in range(self.obs_num):
            self.path[i] = np.array([[]]).reshape(-1, 3)

        if index == 1:
            self.obs = obs_list[0:4]
        elif index == 2:
            self.obs = obs_list[4:8]
        elif index == 3:
            self.obs = [obs_list[i] for i in [0, 1, 4, 5]]
        elif index == 4:
            self.obs = [obs_list[i] for i in [0, 1, 6, 7]]
        elif index == 5:
            self.obs = [obs_list[i] for i in [2, 3, 4, 5]]
        elif index == 6:
            self.obs = [obs_list[i] for i in [2, 3, 6, 7]]
        else:
            raise ValueError("index must be in [1, 6]")

    def reset(self):
        self.time_log = 0.0
        for i in range(self.obs_num):
            self.path[i] = np.array([[]]).reshape(-1, 3)

    def update_obs_pos(self, uav_pos):
        distance = np.inf
        temp_dic = None
        for i in range(self.obs_num):
            self.time_log, dic = self.obs[i](self.time_log, self.time_step)
            self.path[i] = np.vstack((self.path[i], dic["obsCenter"]))
            self.time_log -= self.time_step
            d = self.distanceCost(dic["obsCenter"], uav_pos) - self.obs_r[i]
            if d < distance:
                distance = d
                temp_dic = dict(dic)
                temp_dic["obs_r"] = self.obs_r[i]
                temp_dic["d"] = d
        self.time_log += self.time_step
        return temp_dic

    def calDynamicState(self, uav_pos, obs_center, obs_R, v_obs):
        distance = max(self.distanceCost(obs_center, uav_pos), 1e-6)
        s1 = (obs_center - uav_pos) * (distance - obs_R) / distance
        s2 = self.goal - uav_pos
        s3 = v_obs
        return np.append(s1, [s2, s3])

    def _apfVelocity(self, uav_pos, obs_center, v_obs, obs_r, epsilon, eta, kappa):
        goal_vec = self.goal - uav_pos
        goal_dist = max(self.calVecLen(goal_vec), 1e-6)
        f_att = epsilon * goal_vec / goal_dist

        obs_vec = uav_pos - obs_center
        center_dist = max(self.calVecLen(obs_vec), 1e-6)
        surface_dist = max(center_dist - obs_r, 1e-3)
        if surface_dist < self.repulsiveRange:
            scale = eta * (1.0 / surface_dist - 1.0 / self.repulsiveRange) / (surface_dist**2)
            f_rep = scale * (obs_vec / center_dist)
        else:
            f_rep = np.zeros(3, dtype=float)

        f_dyn = -kappa * v_obs
        field = f_att + f_rep + f_dyn
        norm_field = self.calVecLen(field)
        if norm_field < 1e-8:
            field = goal_vec
            norm_field = max(self.calVecLen(field), 1e-6)

        velocity = self.V0 * field / norm_field
        speed = self.calVecLen(velocity)
        if speed > 5.0:
            velocity = velocity / speed * 5.0
        return velocity

    def getqNext(self, uav_pos, obs_center, v_obs, obs_r, epsilon, eta, kappa, qBefore):
        velocity = self._apfVelocity(uav_pos, obs_center, v_obs, obs_r, epsilon, eta, kappa)
        qNext = uav_pos + velocity * self.step_size
        if qBefore[0] is not None:
            _, _, _, _, qNext = self.kinematicConstrant(uav_pos, qBefore, qNext)
        return qNext

    def kinematicConstrant(self, q, qBefore, qNext):
        qBefore2q = q - qBefore
        if qBefore2q[0] != 0 or qBefore2q[1] != 0:
            x1 = np.arcsin(np.abs(qBefore2q[1] / np.sqrt(qBefore2q[0] ** 2 + qBefore2q[1] ** 2)))
            gam1 = np.arcsin(qBefore2q[2] / np.sqrt(np.sum(qBefore2q ** 2)))
        else:
            return None, None, None, None, qNext
        q2qNext = qNext - q
        x2 = np.arcsin(np.abs(q2qNext[1] / np.sqrt(q2qNext[0] ** 2 + q2qNext[1] ** 2)))
        gam2 = np.arcsin(q2qNext[2] / np.sqrt(np.sum(q2qNext ** 2)))

        if qBefore2q[0] > 0 and qBefore2q[1] > 0:
            x1 = x1
        if qBefore2q[0] < 0 and qBefore2q[1] > 0:
            x1 = np.pi - x1
        if qBefore2q[0] < 0 and qBefore2q[1] < 0:
            x1 = np.pi + x1
        if qBefore2q[0] > 0 and qBefore2q[1] < 0:
            x1 = 2 * np.pi - x1
        if qBefore2q[0] > 0 and qBefore2q[1] == 0:
            x1 = 0
        if qBefore2q[0] == 0 and qBefore2q[1] > 0:
            x1 = np.pi / 2
        if qBefore2q[0] < 0 and qBefore2q[1] == 0:
            x1 = np.pi
        if qBefore2q[0] == 0 and qBefore2q[1] < 0:
            x1 = np.pi * 3 / 2

        if q2qNext[0] > 0 and q2qNext[1] > 0:
            x2 = x2
        if q2qNext[0] < 0 and q2qNext[1] > 0:
            x2 = np.pi - x2
        if q2qNext[0] < 0 and q2qNext[1] < 0:
            x2 = np.pi + x2
        if q2qNext[0] > 0 and q2qNext[1] < 0:
            x2 = 2 * np.pi - x2
        if q2qNext[0] > 0 and q2qNext[1] == 0:
            x2 = 0
        if q2qNext[0] == 0 and q2qNext[1] > 0:
            x2 = np.pi / 2
        if q2qNext[0] < 0 and q2qNext[1] == 0:
            x2 = np.pi
        if q2qNext[0] == 0 and q2qNext[1] < 0:
            x2 = np.pi * 3 / 2

        deltax1x2 = self.angleVec(q2qNext[0:2], qBefore2q[0:2])
        if deltax1x2 < self.xmax:
            xres = x2
        elif x1 - x2 > 0 and x1 - x2 < np.pi:
            xres = x1 - self.xmax
        elif x1 - x2 > 0 and x1 - x2 > np.pi:
            xres = x1 + self.xmax
        elif x1 - x2 < 0 and x2 - x1 < np.pi:
            xres = x1 + self.xmax
        else:
            xres = x1 - self.xmax

        if np.abs(gam1 - gam2) <= self.gammax:
            gamres = gam2
        elif gam2 > gam1:
            gamres = gam1 + self.gammax
        else:
            gamres = gam1 - self.gammax
        if gamres > self.maximumClimbingAngle:
            gamres = self.maximumClimbingAngle
        if gamres < self.maximumSubductionAngle:
            gamres = self.maximumSubductionAngle

        Rq2qNext = self.distanceCost(q, qNext)
        deltax = Rq2qNext * np.cos(gamres) * np.cos(xres)
        deltay = Rq2qNext * np.cos(gamres) * np.sin(xres)
        deltaz = Rq2qNext * np.sin(gamres)
        qNext = q + np.array([deltax, deltay, deltaz])
        return x1, gam1, xres, gamres, qNext

    def save_data(self, output_dir=None):
        out_dir = Path(output_dir) if output_dir is not None else PPO_DATA_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savetxt(out_dir / "start.csv", self.start, delimiter=",")
        np.savetxt(out_dir / "goal.csv", self.goal, delimiter=",")
        np.savetxt(out_dir / "obs_r_list.csv", self.obs_r, delimiter=",")
        for i in range(self.obs_num):
            np.savetxt(out_dir / "obs{}_trace.csv".format(i), self.path[i], delimiter=",")

    @staticmethod
    def distanceCost(point1, point2):
        return np.sqrt(np.sum((point1 - point2) ** 2))

    @staticmethod
    def angleVec(vec1, vec2):
        temp = np.dot(vec1, vec2) / np.sqrt(np.sum(vec1 ** 2)) / np.sqrt(np.sum(vec2 ** 2))
        temp = np.clip(temp, -1, 1)
        return np.arccos(temp)

    @staticmethod
    def calVecLen(vec):
        return np.sqrt(np.sum(vec**2))

    def calPathLen(self, path):
        pathLen = 0.0
        for i in range(path.shape[0] - 1):
            pathLen += self.distanceCost(path[i, :], path[i + 1, :])
        return pathLen

    @staticmethod
    def load_model():
        model_path = PPO_DIR / "TrainedModel" / "dynamicActor.pkl"
        if str(PPO_DIR) not in sys.path:
            sys.path.insert(0, str(PPO_DIR))
        return torch.load(model_path, map_location=device)


if __name__ == "__main__":
    from APF_RL_3D_dynamic.Method import get_reward_multiple, transformAction
    from APF_RL_3D_dynamic.config import Config

    scene_index = 5
    if len(sys.argv) > 1:
        scene_index = int(sys.argv[1])

    conf = Config()
    env = Environment(scene_index)
    controller = env.load_model()

    uav_pos = env.start
    uav_path = env.start.reshape(1, -1)
    action_trace = np.array([]).reshape(-1, 3)
    d_list = np.array([])
    qBefore = [None, None, None]
    reward_sum = 0.0
    threat_index = 0.0

    for _ in range(500):
        data_dic = env.update_obs_pos(uav_pos)
        v_obs, obs_center, obs_R = data_dic["v"], data_dic["obsCenter"], data_dic["obs_r"]

        state = env.calDynamicState(uav_pos, obs_center, obs_R, v_obs)
        state = torch.as_tensor(state, dtype=torch.float, device=device)
        action = controller(state).cpu().detach().numpy()
        a = transformAction(action, conf.actionBound, conf.act_dim)
        action_trace = np.append(action_trace, np.array(a).reshape(-1, 3), axis=0)

        if data_dic["d"] <= 0:
            threat_index = np.inf
        elif data_dic["d"] <= 0.4:
            threat_index += 1.0 / data_dic["d"]
        d_list = np.append(d_list, data_dic["d"])

        uav_next_pos = env.getqNext(uav_pos, obs_center, v_obs, obs_R, a[0], a[1], a[2], qBefore)
        reward_sum += get_reward_multiple(env, uav_next_pos, uav_pos, data_dic)

        qBefore = uav_pos
        uav_pos = uav_next_pos
        if env.distanceCost(uav_pos, env.goal) < env.threshold:
            uav_path = np.vstack((uav_path, env.goal))
            _ = env.update_obs_pos(uav_pos)
            break
        uav_path = np.vstack((uav_path, uav_pos))

    PPO_DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savetxt(PPO_DATA_DIR / "pathMatrix.csv", uav_path, delimiter=",")
    np.savetxt(PPO_DATA_DIR / "actionTrace_PPO.csv", action_trace, delimiter=",")
    np.savetxt(PPO_DATA_DIR / "d_list.csv", d_list, delimiter=",")
    env.save_data(PPO_DATA_DIR)

    print(
        "Scene {}, path length {}, reward {}, threat {}".format(
            scene_index, env.calPathLen(uav_path), reward_sum, threat_index
        )
    )
