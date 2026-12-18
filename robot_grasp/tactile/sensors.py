"""Noisy 20 Hz tactile bus for the carry controller. The inner servo is unchanged."""
from robot_grasp.paths import WEIGHTS_DIR
from collections import deque

import numpy as np

from robot_grasp.tactile.tactile import Carry, MODEL
from robot_grasp.core.train_ppo import Net

ROBUST = WEIGHTS_DIR / "robust_ppo.npz"
# Noise scale and latency in 50 ms frames.
PROFILES = {"clean": (0., 0), "noise": (1., 0), "delay": (0., 2),
            "mixed": (1., 2), "stress": (2., 3)}
# Left N, right N, tangential N, compression mm, wrist-object gap mm.
STD = np.array([.055, .055, .09, .28, .20])


def network(path=ROBUST):
    net = Net(np.random.default_rng(0))
    with np.load(path, allow_pickle=False) as f:
        for i, w in enumerate(net.params):
            w[:] = f[f"p{i}"]
    return net


class TactileBus:
    def __init__(self, seed, scale, delay, smooth):
        self.rng = np.random.default_rng(seed)
        self.scale = scale
        self.bias = self.rng.normal(size=5)*STD*scale*.4
        self.queue = deque([None]*delay)
        self.smooth = smooth
        self.last = None

    def receive(self, truth):
        raw = truth+self.bias+self.rng.normal(size=5)*STD*self.scale
        raw[:4] = np.maximum(raw[:4], 0)
        self.queue.append(raw)
        packet = self.queue.popleft()
        if packet is None:
            return None
        if self.smooth and self.last is not None:
            packet = .45*packet+.55*self.last
        self.last = packet
        return packet


class SensorCarry(Carry):
    settings = (0, 0., 0, False)

    def prepare(self, rng, target=None, policy=None):
        super().prepare(rng)
        self.bus = TactileBus(*self.settings)
        self.previous_mm = None
        self.packets = []

    def sense(self):
        clean = super().sense()
        truth = np.array([*self.force, self.shear, self.compression, self.distance()*1000])
        packet = self.bus.receive(truth)
        # No new sensor data during startup. Keep the known target feature only.
        x = np.zeros(5)
        x[4] = clean[4]
        if packet is not None:
            left, right, shear, mm, gap = packet
            delta = 0. if self.previous_mm is None else gap-self.previous_mm
            self.previous_mm = gap
            x[:4] = [(shear/max(left+right, .1)-.75)*3, (left-right)*6, mm/4-1, delta*3]
            if not self.bus.smooth and not self.bus.scale and not self.settings[2]:
                x = clean  # preserve bitwise identity for the original policy
        self.packets.append(None if packet is None else np.round(packet, 5).tolist())
        return np.clip(x, -3, 3)

    def evaluate(self):
        score = super().evaluate()
        if self.strategy in ("filtered", "robust"):
            score["policy"] = self.strategy
        return score
