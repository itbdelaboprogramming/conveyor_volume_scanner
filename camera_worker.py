"""
Camera + measurement thread.

  DepthAISource   builds the DepthAI v3 pipeline (same settings as the earlier cvs.py script)
                  and returns frames. SimSource (sim_source.py) has the same interface.
  ScannerWorker   thread: reads frames, handles reset (tare), integrates the volume of the
                  material that passes the optical axis (see volume.py), monitors the chip
                  temperature, and publishes the newest state as a Snapshot for the GUI.

The GUI never touches the camera. It writes live parameters into `Params`, calls
request_tare() / clear_total(), and reads snapshot() on a timer. Nothing in the GUI thread
can slow the frame loop except the GIL, and all heavy GUI work (colouring, 3D) is throttled.
"""
import os
import queue
import threading
import time
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass, field

import numpy as np

import volume as V
from volume import Belt, Intrinsics

HERE = os.path.dirname(os.path.abspath(__file__))
RES = {400: (640, 400), 800: (1280, 800)}
PRESET_NAMES = {"accuracy": "ACCURACY", "density": "DENSITY", "fast_accuracy": "FAST_ACCURACY",
                "fast_density": "FAST_DENSITY", "default": "DEFAULT", "robotics": "ROBOTICS",
                "high_detail": "HIGH_DETAIL"}


def available_presets():
    try:
        import depthai as dai
        return [k for k, v in PRESET_NAMES.items() if hasattr(dai.node.StereoDepth.PresetMode, v)]
    except Exception:
        return ["accuracy"]


def resolve_calib(path):
    """Find the calibration file: as given, else next to this script. '' = device EEPROM."""
    if not path:
        return None
    for p in (path, os.path.join(HERE, path), os.path.join(os.path.dirname(HERE), path)):
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"calibration file not found: {path}")


# ------------------------------------------------------------------------------ settings
@dataclass
class CameraConfig:
    """Needs a camera restart to change."""
    res: int = 800
    fps: int = 60
    preset: str = "accuracy"
    subpixel_bits: object = 5          # None = preset default, 0 = off, 3/4/5 bits
    disparity_shift: int = 80
    speckle: bool = False              # on-device speckle filter: can cost a lot of FPS at 800p
    speckle_range: int = 50
    calib: str = "dynamic_calib.json"
    raw_streams: bool = True           # also stream raw left/right to the GUI (costs USB bandwidth)
    tuning: bool = True                # XLink chunk 0 + pool 16 (found in the benchmark)
    xlink_chunk: int = 0
    pool: int = 16
    temp_limit: float = 70.0           # C; 0 = off
    simulate: bool = False
    sim_height: float = 450.0
    sim_rocks_per_s: float = 2.0       # 0 = empty belt


@dataclass
class Params:
    """Live parameters: the GUI may change these while the camera runs."""
    roi_frac: float = 0.35
    belt_height_mm: float = 450.0      # used until the first reset (tare)
    auto_threshold: bool = True
    threshold_mm: float = 8.0          # used when auto threshold is off / not tared yet
    max_height_mm: float = 150.0       # pixels higher than this above the belt are ignored (spikes)
    flow_axis: str = "rows"            # "rows" = flow runs vertically in the image, "cols" = horizontally
    ir_intensity: float = 1.0
    tare_frames: int = 30


@dataclass
class Snapshot:
    seq: int = 0
    t_wall: float = 0.0
    depth: object = None               # uint16 mm (copy)
    left: object = None                # uint8 or None
    right: object = None
    K: object = None
    depth_ts: float = 0.0
    # accumulation
    total_mm3: float = 0.0
    rate_mm3_s: float = 0.0
    speed_mps: float = 0.0
    speed_valid: bool = False
    speed_text: str = ""
    strip_mm: float = 0.0
    accumulating: bool = False
    overrun: bool = False
    max_speed_mps: float = 0.0         # largest speed that still covers the whole ROI at this FPS
    # belt / reset
    belt: object = None
    threshold_mm: float = 8.0
    tare_progress: tuple = (0, 0)      # (collected, wanted) while a reset is running
    # health
    fps: float = 0.0
    temp_avg: object = None
    temp_max: object = None
    frames: int = 0
    proc_ms: float = 0.0               # host time spent per frame (read+maths+publish)
    running: bool = True


# ------------------------------------------------------------------------------ DepthAI
class DepthAISource:
    """DepthAI v3 pipeline: mono pair -> StereoDepth on the camera -> host. (From cvs.py.)"""

    def __init__(self, cfg: CameraConfig, params: Params):
        import depthai as dai
        self.dai = dai
        self.cfg = cfg
        self._stack = ExitStack()
        size = RES[cfg.res]
        pipeline = self._stack.enter_context(dai.Pipeline())
        self.pipeline = pipeline

        calib_path = resolve_calib(cfg.calib)
        self.calib_override = None
        if calib_path:
            self.calib_override = dai.CalibrationHandler(calib_path)
            pipeline.setCalibrationData(self.calib_override)
        self.calib_text = calib_path or "device EEPROM"

        if cfg.tuning:
            try:
                pipeline.setXLinkChunkSize(cfg.xlink_chunk)
            except Exception as e:
                print(f"warning: setXLinkChunkSize failed: {e}")

        left = self._cam(pipeline, dai.CameraBoardSocket.CAM_B, size, cfg.fps)
        right = self._cam(pipeline, dai.CameraBoardSocket.CAM_C, size, cfg.fps)
        if cfg.tuning:
            for cam in (left, right):
                for setter in ("setRawNumFramesPool", "setIspNumFramesPool"):
                    try:
                        getattr(cam, setter)(cfg.pool)
                    except Exception as e:
                        print(f"warning: {setter}({cfg.pool}) failed: {e}")
        left_out = left.requestOutput(size, type=dai.ImgFrame.Type.GRAY8, fps=cfg.fps)
        right_out = right.requestOutput(size, type=dai.ImgFrame.Type.GRAY8, fps=cfg.fps)

        stereo = pipeline.create(dai.node.StereoDepth)
        stereo.setDefaultProfilePreset(getattr(dai.node.StereoDepth.PresetMode, PRESET_NAMES[cfg.preset]))
        bits = cfg.subpixel_bits
        if bits == 0:
            stereo.setSubpixel(False)
        elif bits is not None:
            stereo.setSubpixel(True)
            try:
                stereo.setSubpixelFractionalBits(int(bits))
            except Exception:
                try:
                    stereo.initialConfig.setSubpixelFractionalBits(int(bits))
                except Exception as e:
                    print(f"warning: could not set subpixel bits: {e}")
        try:
            stereo.initialConfig.setDisparityShift(int(cfg.disparity_shift))
        except Exception as e:
            print(f"warning: could not set disparity shift: {e}")
        if cfg.speckle:
            try:
                sf = stereo.initialConfig.postProcessing.speckleFilter
                sf.enable = True
                sf.speckleRange = int(cfg.speckle_range)
            except Exception as e:
                print(f"warning: could not enable the speckle filter: {e}")
        self.stereo_text = self._describe(stereo)
        print(self.stereo_text, flush=True)
        left_out.link(stereo.left)
        right_out.link(stereo.right)
        self.q_depth = stereo.depth.createOutputQueue(maxSize=4, blocking=False)

        self.q_left = self.q_right = None
        if cfg.raw_streams:
            self.q_left = left_out.createOutputQueue(maxSize=1, blocking=False)
            self.q_right = right_out.createOutputQueue(maxSize=1, blocking=False)

        self.q_sys = None
        try:
            sys_log = pipeline.create(dai.node.SystemLogger)
            sys_log.setRate(1.0)
            self.q_sys = sys_log.out.createOutputQueue(maxSize=1, blocking=False)
        except Exception as e:
            print(f"WARNING: temperature monitor could not be created ({e}). Protection NOT active!")

        pipeline.start()
        self.device = pipeline.getDefaultDevice()
        self.device.setIrLaserDotProjectorIntensity(float(params.ir_intensity))
        self.device.setIrFloodLightIntensity(0.0)
        try:
            self.stereo_text += f" | usb={self.device.getUsbSpeed().name}"
        except Exception:
            pass
        self._ir = float(params.ir_intensity)
        self.calib = self.calib_override if self.calib_override is not None else self.device.readCalibration()
        self.size = size
        self._K = None
        self._last_left = self._last_right = None

    @staticmethod
    def _describe(stereo):
        """Same 'stereo config:' line as cvs.py: what the preset + overrides really set."""
        ic = stereo.initialConfig

        def g(fn):
            try:
                return fn()
            except Exception:
                return "?"
        items = {
            "subpixel": g(lambda: ic.getSubpixel()), "bits": g(lambda: ic.getSubpixelFractionalBits()),
            "lr_check": g(lambda: ic.getLeftRightCheck()), "lr_thr": g(lambda: ic.getLeftRightCheckThreshold()),
            "extended": g(lambda: ic.getExtendedDisparity()), "conf_thr": g(lambda: ic.getConfidenceThreshold()),
            "median": g(lambda: ic.getMedianFilter()), "disp_shift": g(lambda: ic.algorithmControl.disparityShift),
            "decimation": g(lambda: ic.postProcessing.decimationFilter.decimationFactor),
            "speckle": g(lambda: ic.postProcessing.speckleFilter.enable),
            "temporal": g(lambda: ic.postProcessing.temporalFilter.enable),
            "spatial": g(lambda: ic.postProcessing.spatialFilter.enable),
        }
        return "stereo config: " + ", ".join(f"{k}={v}" for k, v in items.items())

    @staticmethod
    def _cam(pipeline, socket, size, fps):
        cam = pipeline.create(__import__("depthai").node.Camera)
        try:
            return cam.build(socket, sensorResolution=size, sensorFps=fps)
        except TypeError:
            return cam.build(socket, sensorFps=fps)

    def _intrinsics(self, msg, w):
        try:
            K = msg.getTransformation().getIntrinsicMatrix()
            return Intrinsics(float(K[0][0]), float(K[1][1]), float(K[0][2]), float(K[1][2]))
        except Exception:
            pass
        dai = self.dai
        K = self.calib.getCameraIntrinsics(dai.CameraBoardSocket.CAM_B, self.size[0], self.size[1])
        s = w / self.size[0]
        return Intrinsics(float(K[0][0]) * s, float(K[1][1]) * s, float(K[0][2]) * s, float(K[1][2]) * s)

    def read(self):
        msgs = []
        while (m := self.q_depth.tryGet()) is not None:
            msgs.append(m)
        if self.q_left is not None:
            while (m := self.q_left.tryGet()) is not None:
                self._last_left = m.getFrame()
            while (m := self.q_right.tryGet()) is not None:
                self._last_right = m.getFrame()
        if not msgs:
            time.sleep(0.0005)
            return []
        out = []
        for m in msgs:
            depth = m.getFrame()
            if self._K is None or self._K_shape != depth.shape:
                self._K = self._intrinsics(m, depth.shape[1])
                self._K_shape = depth.shape
                print(f"depth frame {depth.shape[1]}x{depth.shape[0]} | fx={self._K.fx:.1f} fy={self._K.fy:.1f} "
                      f"cx={self._K.cx:.1f} cy={self._K.cy:.1f} | calibration: {self.calib_text}")
            try:
                ts = m.getTimestampDevice().total_seconds()
            except Exception:
                ts = time.monotonic()
            out.append(dict(depth=depth, left=None, right=None, ts=ts, K=self._K))
        out[-1]["left"], out[-1]["right"] = self._last_left, self._last_right
        return out

    def temperature(self):
        if self.q_sys is None:
            return None
        info = None
        while (m := self.q_sys.tryGet()) is not None:
            info = m
        if info is None:
            return None
        t = info.chipTemperature
        return float(t.average), float(max(t.css, t.mss, t.upa, t.dss))

    def set_ir(self, v):
        if abs(v - self._ir) > 1e-3:
            self._ir = v
            self.device.setIrLaserDotProjectorIntensity(float(v))

    def close(self):
        self._stack.close()


# ------------------------------------------------------------------------------ worker
class ScannerWorker(threading.Thread):
    PUBLISH_HZ = 30.0

    def __init__(self, cfg: CameraConfig, params: Params, speed_state):
        super().__init__(daemon=True, name="scanner-worker")
        self.cfg, self.params, self.speed = cfg, params, speed_state
        self.messages = queue.Queue()          # (level, text) for the GUI
        self._stop_evt = threading.Event()
        self._tare_req = False
        self._clear_req = False
        self._snap = Snapshot(running=True)
        self.overtemp = False

    # -- called from the GUI thread ---------------------------------------------------------
    def request_tare(self):
        self._tare_req = True

    def clear_total(self):
        self._clear_req = True

    def stop(self):
        self._stop_evt.set()

    def snapshot(self):
        return self._snap

    def _msg(self, level, text):
        self.messages.put((level, text))

    # -- thread -----------------------------------------------------------------------------
    def run(self):
        try:
            if self.cfg.simulate:
                from sim_source import SimSource
                src = SimSource(res=self.cfg.res, fps=min(self.cfg.fps, 60), height_mm=self.cfg.sim_height,
                                rocks_per_s=max(self.cfg.sim_rocks_per_s, 1e-6))
            else:
                src = DepthAISource(self.cfg, self.params)
        except Exception as e:
            self._msg("error", f"Camera start failed: {e}")
            self._snap = Snapshot(running=False)
            return
        self._msg("info", "Camera running" + (" (SIMULATED)" if self.cfg.simulate else ""))
        if getattr(src, "stereo_text", ""):
            self._msg("info", src.stereo_text)
        try:
            self._loop(src)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self._msg("error", f"Worker crashed: {e}")
        finally:
            try:
                src.close()
            except Exception as e:
                print(f"warning: closing the camera failed: {e}")
            s = self._snap
            s.running = False
            self._snap = s
            self._msg("stopped", "Camera stopped")

    def _loop(self, src):
        p, cfg = self.params, self.cfg
        belt = Belt.flat(p.belt_height_mm)
        total = 0.0
        window = deque()                 # (ts, vol_mm3) for the flow-rate estimate
        last_ts = None
        tare_buf, tare_left, tare_geom = [], 0, None
        fps, n_win, t_win = 0.0, 0, time.monotonic()
        frames_total = 0
        temp_avg = temp_max = None
        last_pub = 0.0
        seq = 0
        speed_mps, speed_valid, speed_text = 0.0, False, ""
        strip_mm, accumulating, overrun = 0.0, False, False
        thr = p.threshold_mm
        last_fr = None
        last_pos = None                  # encoder mode: belt position at the previous frame [mm]
        proc_ms = 0.0
        off_win = deque()                # (arrival, arrival - device_ts) for the clock offset

        while not self._stop_evt.is_set():
            frames = src.read()
            t_p0 = time.perf_counter()
            now = time.monotonic()

            # temperature + over-temperature stop
            tr = src.temperature()
            if tr is not None:
                temp_avg, temp_max = tr
                if cfg.temp_limit > 0 and temp_max > cfg.temp_limit:
                    self.overtemp = True
                    self._msg("overtemp", f"Chip {temp_max:.1f} C > limit {cfg.temp_limit:.0f} C - camera stopped")
                    break
            try:
                src.set_ir(p.ir_intensity)
            except Exception:
                pass
            if hasattr(src, "speed_mm_s"):                       # simulator follows the GUI speed
                sv, ok, _ = self.speed.get()
                src.speed_mm_s = sv * 1000.0 if ok else 0.0

            if self._clear_req:
                self._clear_req = False
                total = 0.0
                window.clear()
            if self._tare_req:
                self._tare_req = False
                tare_buf, tare_left, tare_geom = [], max(5, int(p.tare_frames)), None
                total = 0.0
                window.clear()
                self._msg("info", f"Reset: collecting {tare_left} frames of the EMPTY belt...")

            for fr in frames:
                depth, K, ts = fr["depth"], fr["K"], fr["ts"]
                off_win.append((now, now - ts))
                while off_win and now - off_win[0][0] > 10.0:
                    off_win.popleft()
                t_mono = ts + min(o for _, o in off_win)       # frame time on the host clock
                h, w = depth.shape
                rs, cs = V.roi_slices(h, w, p.roi_frac)
                frames_total += 1
                n_win += 1
                last_fr = fr

                if not belt.tared and abs(belt.z_center_mm - p.belt_height_mm) > 1e-6:
                    belt = Belt.flat(p.belt_height_mm)       # default belt follows the height box

                # ---- reset (tare): collect, then fit ----
                if tare_left > 0:
                    if tare_geom is None:
                        tare_geom = (rs, cs, K, depth.shape)
                    if tare_geom[3] == depth.shape and tare_geom[0] == rs:
                        tare_buf.append(depth[tare_geom[0], tare_geom[1]].copy())
                        tare_left -= 1
                    if tare_left == 0:
                        rs0, cs0, K0, _ = tare_geom
                        nb = V.fit_belt(tare_buf, rs0, cs0, K0)
                        tare_buf = []
                        if nb is None:
                            self._msg("warn", "Reset failed: not enough valid depth in the ROI")
                        else:
                            belt = nb
                            self._msg("info", f"Reset done: belt {nb.z_center_mm:.1f} mm, empty-belt noise "
                                              f"p99.9 = {nb.noise_p999_mm:.1f} mm, auto threshold "
                                              f"{nb.auto_threshold_mm:.1f} mm")
                        total = 0.0
                        window.clear()
                    last_ts = ts
                    last_pos = None
                    continue

                thr = belt.auto_threshold_mm if (p.auto_threshold and belt.tared) else p.threshold_mm

                # ---- accumulate the slab that crossed the optical axis since the last frame ----
                speed_mps, speed_valid, speed_text = self.speed.get()
                accumulating = False
                dt = None if last_ts is None else ts - last_ts
                last_ts = ts
                if self.speed.mode == "encoder":
                    pos = self.speed.position_mm(t_mono)
                    if pos is not None and last_pos is not None and dt is not None and 0 < dt < 2.0:
                        pos = max(pos, last_pos)                # never go backwards
                        strip_mm = pos - last_pos
                        accumulating = True
                        if strip_mm > 0:
                            vol, overrun = V.strip_volume_mm3(depth, rs, cs, K, belt, thr, p.max_height_mm,
                                                              strip_mm, p.flow_axis)
                            total += vol
                            window.append((ts, vol))
                    else:
                        strip_mm, overrun = 0.0, False
                    if pos is not None:
                        last_pos = pos if last_pos is None else max(pos, last_pos)
                    else:
                        last_pos = None
                elif dt is not None and 0 < dt < 2.0 and speed_valid and speed_mps > 0:
                    strip_mm = speed_mps * 1000.0 * dt
                    vol, overrun = V.strip_volume_mm3(depth, rs, cs, K, belt, thr, p.max_height_mm,
                                                      strip_mm, p.flow_axis)
                    total += vol
                    window.append((ts, vol))
                    accumulating = True
                else:
                    strip_mm = 0.0
                    overrun = False
                while window and ts - window[0][0] > 2.0:
                    window.popleft()

            if now - t_win >= 1.0:
                fps, n_win, t_win = n_win / (now - t_win), 0, now

            # ---- publish for the GUI ----
            if last_fr is not None and now - last_pub >= 1.0 / self.PUBLISH_HZ and frames:
                last_pub = now
                seq += 1
                rate = 0.0
                if len(window) >= 2:
                    span = window[-1][0] - window[0][0]
                    if span > 0.2:
                        rate = sum(v for _, v in window) / span
                f_flow = last_fr["K"].fy if p.flow_axis == "rows" else last_fr["K"].fx
                hh, ww = last_fr["depth"].shape
                roi_len_px = (V.roi_slices(hh, ww, p.roi_frac)[0 if p.flow_axis == "rows" else 1])
                roi_len_mm = (roi_len_px.stop - roi_len_px.start) * belt.z_center_mm / f_flow
                max_speed = (roi_len_mm / 1000.0) * max(fps, 1.0)
                self._snap = Snapshot(
                    seq=seq, t_wall=now,
                    depth=last_fr["depth"].copy(),
                    left=None if last_fr["left"] is None else last_fr["left"].copy(),
                    right=None if last_fr["right"] is None else last_fr["right"].copy(),
                    K=last_fr["K"], depth_ts=last_fr["ts"],
                    total_mm3=total, rate_mm3_s=rate, speed_mps=speed_mps, speed_valid=speed_valid,
                    speed_text=speed_text, strip_mm=strip_mm, accumulating=accumulating,
                    overrun=overrun, max_speed_mps=max_speed,
                    belt=belt, threshold_mm=thr, tare_progress=(len(tare_buf), len(tare_buf) + tare_left),
                    fps=fps, temp_avg=temp_avg, temp_max=temp_max, frames=frames_total,
                    proc_ms=proc_ms, running=True)
            if frames:
                proc_ms = 0.95 * proc_ms + 0.05 * (time.perf_counter() - t_p0) * 1000.0 / len(frames)