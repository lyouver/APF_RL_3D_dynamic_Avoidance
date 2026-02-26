#!/usr/bin/python
# -*- coding: utf-8 -*-


class Config:
    def __init__(self):
        self.obs_dim = 9
        self.act_dim = 3
        self.actionBound = [[0.05, 3.0], [0.05, 3.0], [0.0, 2.0]]

        self.MAX_EPISODE = 80
        self.MAX_STEP = 500
        self.batch_size = 128

        self.update_every = 50
        self.noise = 0.3
        self.warmup_episode = 30

        self.seed = None
        self.collision_done = True
        self.if_load_weights = False
