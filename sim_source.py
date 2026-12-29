"""
Synthetic camera for testing the app without hardware (python main.py --simulate).

Renders a flat belt at --sim-height mm with noise, a few holes, and half-ellipsoid "rocks"
that travel along the image vertical (rows) at the simulated belt speed. Depth is ray-cast
through a pinhole model, so perspective (tall objects look bigger and shift) is realistic.
Exposes the same interface as the DepthAI source (see camera_worker.py).
"""
import time

import numpy as np

from volume import Intrinsics


class SimSource:
    def __init__(self, res=800, fps=30, height_mm=450.0, speed_mps=1.0, seed=1, rocks_per_s=2.0,
                 noise_mm=1.2, hole_frac=0.01):
        self.w, self.h = (1280, 800) if res == 800 else (640, 400)
        s = self.w / 1280.0
        self.K = Intrinsics(fx=790.0 * s, fy=790.0 * s, cx=self.w / 2 + 3 * s, cy=self.h / 2 - 2 * s)
        self.fps = fps
        self.noise_mm = noise_mm
        self.hole_frac = hole_frac
        self.belt_z = float(height_mm)
        self.speed_mm_s = speed_mps * 1000.0
        self.rng = np.random.default_rng(seed)
        self.rocks = []                     # [y0_mm, x_mm, a, b, c] (half-axes), y = along flow
        self.rocks_per_s = rocks_per_s
        self.true_volume_mm3 = 0.0          # volume of rocks that fully passed the axis
        self._t0 = time.monotonic()
        self._t_sim = 0.0
        self._next_frame = time.monotonic()
        self._last_spawn = 0.0
        self.temp = 45.0
        u = np.arange(self.w, dtype=np.float32)
        v = np.arange(self.h, dtype=np.float32)
        self.xn = (u - self.K.cx) / self.K.fx
        self.yn = (v - self.K.cy) / self.K.fy

    # -- scene ---------------------------------------------------------------------------
    def _spawn(self):
        a = self.rng.uniform(12, 30)        # half-length along flow
        b = self.rng.uniform(12, 30)        # half-width
        c = self.rng.uniform(10, 35)        # height
        x = self.rng.uniform(-90 + b, 90 - b)
        self.rocks.append([-170.0 - a, x, a, b, c, 0.0])   # last = already counted flag

    def _heightfield(self, X, Y):
        H = np.zeros_like(X)
        for y0, x0, a, b, c, _ in self.rocks:
            q = 1.0 - ((X - x0) / b) ** 2 - ((Y - y0) / a) ** 2
            H = np.maximum(H, c * np.sqrt(np.clip(q, 0, None)))
        return H

    def _render(self):
        z = np.full((self.h, self.w), self.belt_z, np.float32)
        if self.rocks:
            for _ in range(3):                  # fixed-point ray cast onto the height field
                X = self.xn[None, :] * z
                Y = self.yn[:, None] * z
                z = self.belt_z - self._heightfield(X, Y)
        if self.noise_mm > 0:
            z += self.rng.normal(0, self.noise_mm, z.shape).astype(np.float32)
        if self.hole_frac > 0:
            z[self.rng.random(z.shape) < self.hole_frac] = 0.0         # sparse holes
        return np.clip(z, 0, 65535).astype(np.uint16)

    # -- interface used by the worker -----------------------------------------------------
    def read(self):
        """Block until the next frame is due, return a list with one frame dict."""
        now = time.monotonic()
        wait = self._next_frame - now
        if wait > 0:
            time.sleep(wait)
        self._next_frame = max(self._next_frame + 1.0 / self.fps, time.monotonic() - 0.2)
        t = time.monotonic() - self._t0
        dt = t - self._t_sim
        self._t_sim = t
        for r in self.rocks:
            r[0] += self.speed_mm_s * dt
            if r[5] == 0.0 and r[0] - r[2] > 170.0:
                r[5] = 1.0
        # count volume of rocks that left the visible area, then drop them
        for r in list(self.rocks):
            if r[0] - r[2] > 200.0:
                self.true_volume_mm3 += 2.0 / 3.0 * np.pi * r[2] * r[3] * r[4]
                self.rocks.remove(r)
        if self.rocks_per_s > 1e-3 and t - self._last_spawn > 1.0 / self.rocks_per_s and self.speed_mm_s > 0:
            self._last_spawn = t
            self._spawn()
        depth = self._render()
        g = (np.random.default_rng(0).random((self.h, self.w)) * 60 + 40).astype(np.uint8)
        return [dict(depth=depth, left=g, right=np.roll(g, 6, axis=1), ts=t, K=self.K)]

    def temperature(self):
        self.temp = min(55.0, self.temp + 0.01)
        return self.temp, self.temp + 3.0

    def set_ir(self, v):
        pass

    def close(self):
        pass
