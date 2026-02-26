#!/usr/bin/python
# -*- coding: utf-8 -*-
# Time: 2026-2-25
# Name: APF dynamic obstacle avoidance environment

import numpy as np

from APF_RL_3D_dynamic.dynamic_obstacle_environment import obs_list


class APF:
    """Single-dynamic-obstacle 3D APF environment."""

    def __init__(self):
        self.V0 = 1.0
        self.threshold = 0.2
        self.stepSize = 0.1
        self.repulsiveRange = 3.0

        self.start = np.array([0.0, 2.0, 5.0], dtype=float)
        self.goal = np.array([10.0, 10.0, 5.5], dtype=float)
        self.obsR = 1.5

        self.timelog = 0.0
        self.timeStep = 0.1
        self.vObs = np.zeros(3, dtype=float)

        self.xmax = 10 / 180 * np.pi
        self.gammax = 10 / 180 * np.pi
        self.maximumClimbingAngle = 100 / 180 * np.pi
        self.maximumSubductionAngle = -75 / 180 * np.pi

        self.path = np.array([[]]).reshape(-1, 3)
        self.env_num = len(obs_list)
        self.env = obs_list[0]

    def reset(self):
        self.timelog = 0.0
        self.path = np.array([[]]).reshape(-1, 3)
        self.env = obs_list[np.random.randint(0, self.env_num)]

    def updateObs(self, if_test=False):
        if if_test:
            self.timelog, dic = obs_list[4](self.timelog, self.timeStep)
        else:
            self.timelog, dic = self.env(self.timelog, self.timeStep)
        self.vObs = dic["v"]
        self.path = np.vstack((self.path, dic["obsCenter"]))
        return dic

    def calDynamicState(self, uavPos, obsCenter):
        distance = max(self.distanceCost(obsCenter, uavPos), 1e-6)
        s1 = (obsCenter - uavPos) * (distance - self.obsR) / distance
        s2 = self.goal - uavPos
        s3 = self.vObs
        return np.append(s1, [s2, s3])

    def _apfVelocity(self, uavPos, obsCenter, vObs, epsilon, eta, kappa):
        goalVec = self.goal - uavPos
        goalDist = max(self.calVecLen(goalVec), 1e-6)
        f_att = epsilon * goalVec / goalDist

        obsVec = uavPos - obsCenter
        centerDist = max(self.calVecLen(obsVec), 1e-6)
        surfaceDist = max(centerDist - self.obsR, 1e-3)
        if surfaceDist < self.repulsiveRange:
            scale = eta * (1.0 / surfaceDist - 1.0 / self.repulsiveRange) / (surfaceDist**2)
            f_rep = scale * (obsVec / centerDist)
        else:
            f_rep = np.zeros(3, dtype=float)

        # Dynamic obstacle velocity compensation.
        f_dyn = -kappa * vObs
        field = f_att + f_rep + f_dyn
        normField = self.calVecLen(field)
        if normField < 1e-8:
            field = goalVec
            normField = max(self.calVecLen(field), 1e-6)

        velocity = self.V0 * field / normField
        speed = self.calVecLen(velocity)
        if speed > 5.0:
            velocity = velocity / speed * 5.0
        return velocity

    def getqNext(self, uavPos, obsCenter, vObs, epsilon, eta, kappa, qBefore):
        velocity = self._apfVelocity(uavPos, obsCenter, vObs, epsilon, eta, kappa)
        qNext = uavPos + velocity * self.stepSize
        if qBefore[0] is not None:
            _, _, _, _, qNext = self.kinematicConstrant(uavPos, qBefore, qNext)
        return qNext

    def kinematicConstrant(self, q, qBefore, qNext):
        qBefore2q = q - qBefore
        if qBefore2q[0] != 0 or qBefore2q[1] != 0:
            x1 = np.arcsin(np.abs(qBefore2q[1] / np.sqrt(qBefore2q[0] ** 2 + qBefore2q[1] ** 2)))
            gam1 = np.arcsin(qBefore2q[2] / np.sqrt(np.sum(qBefore2q**2)))
        else:
            return None, None, None, None, qNext

        q2qNext = qNext - q
        x2 = np.arcsin(np.abs(q2qNext[1] / np.sqrt(q2qNext[0] ** 2 + q2qNext[1] ** 2)))
        gam2 = np.arcsin(q2qNext[2] / np.sqrt(np.sum(q2qNext**2)))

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

    def calPathLen(self, path):
        routeLen = 0.0
        for i in range(path.shape[0] - 1):
            routeLen += self.distanceCost(path[i, :], path[i + 1, :])
        return routeLen

    def save_data(self):
        np.savetxt("./data_csv/start.csv", self.start, delimiter=",")
        np.savetxt("./data_csv/goal.csv", self.goal, delimiter=",")
        np.savetxt("./data_csv/obs_r.csv", np.array([self.obsR]), delimiter=",")
        np.savetxt("./data_csv/obs_trace.csv", self.path, delimiter=",")

    @staticmethod
    def distanceCost(point1, point2):
        return np.sqrt(np.sum((point1 - point2) ** 2))

    @staticmethod
    def calVecLen(vec):
        return np.sqrt(np.sum(vec**2))

    @staticmethod
    def angleVec(vec1, vec2):
        temp = np.dot(vec1, vec2) / np.sqrt(np.sum(vec1**2)) / np.sqrt(np.sum(vec2**2))
        temp = np.clip(temp, -1, 1)
        return np.arccos(temp)
