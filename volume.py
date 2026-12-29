"""
Pure-numpy volume maths for the conveyor scanner (no camera, no GUI).

COORDINATES
  Depth frame: uint16 millimetres, 0 = invalid pixel (hole), aligned to the rectified
  left camera. Intrinsics fx, fy, cx, cy are in pixels of that depth frame.
  Normalised image coordinates: x = (u - cx) / fx, y = (v - cy) / fy.

BELT MODEL  (flat belt, camera may be slightly tilted)
  A plane seen by a pinhole camera has 1/Z linear in the normalised coordinates:
      1/Z_belt(x, y) = p0 + p1*x + p2*y
  Before the first reset this is the constant 1/belt_height. Reset (tare) fits it to an
  empty belt. Because x, y are normalised, the parameters do not depend on the resolution.

VOLUME MODEL
  height    = Z_belt - Z                  [mm]  (only pixels with Z > 0 and height >= threshold)
  footprint = (Z/fx) * (Z/fy)             [mm^2] ground area of one pixel at its own depth
  volume    = sum(height * footprint)     [mm^3]

MOVING BELT  (strip / slit integration)
  Every frame, the material that crossed the optical axis since the previous frame is a slab
  of length L = v * dt along the flow direction. Summing the volume of that slab, frame by
  frame, counts every piece of material exactly once (dt comes from the device timestamps,
  so dropped frames just make the slab longer). The slab is selected per pixel in PHYSICAL
  units: a pixel at depth Z whose offset from the principal point along the flow axis is
  d pixels sits at |d|*Z/f mm from the axis, so tall objects (smaller Z) are not shortened
  by perspective. Pixels on the slab border get a fractional weight, so no rounding bias.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Belt:
    """Belt plane in normalised image coordinates plus the noise level measured at reset."""
    p0: float = 1.0 / 450.0
    p1: float = 0.0
    p2: float = 0.0
    tared: bool = False
    auto_threshold_mm: float = 8.0      # from the empty-belt residual (only meaningful if tared)
    noise_p999_mm: float = 0.0          # 99.9th percentile of the empty-belt residual
    z_center_mm: float = 450.0          # belt distance on the optical axis

    @staticmethod
    def flat(height_mm):
        b = Belt()
        b.p0 = 1.0 / float(height_mm)
        b.z_center_mm = float(height_mm)
        return b

    def z_at(self, x, y):
        """Belt depth [mm] at normalised coordinates (broadcasts)."""
        return 1.0 / (self.p0 + self.p1 * x + self.p2 * y)


@dataclass
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float


def roi_slices(h, w, roi_frac):
    """Square ROI centred on the frame, side = roi_frac * width (even, >= 8 px)."""
    side = max(8, int(w * roi_frac)) // 2 * 2
    half = side // 2
    cy, cx = h // 2, w // 2
    return slice(cy - half, cy + half), slice(cx - half, cx + half)


def _norm_axes(rs, cs, K):
    """Normalised x (columns) and y (rows) vectors for an ROI slice pair."""
    u = np.arange(cs.start, cs.stop, dtype=np.float32)
    v = np.arange(rs.start, rs.stop, dtype=np.float32)
    return (u - K.cx) / K.fx, (v - K.cy) / K.fy


def height_map(depth, rs, cs, K, belt):
    """Height above the belt for every ROI pixel.

    Returns (z, height, holes) with z float32 mm, height float32 mm (0 where invalid),
    holes bool mask (depth == 0). height can be negative (below the belt plane).
    """
    z = depth[rs, cs].astype(np.float32)
    x, y = _norm_axes(rs, cs, K)
    zb = 1.0 / (belt.p0 + belt.p1 * x[None, :] + belt.p2 * y[:, None])
    holes = z == 0
    height = np.where(holes, 0.0, zb - z).astype(np.float32)
    return z, height, holes


def counted_mask(height, threshold_mm, max_height_mm):
    """Pixels that count as load: threshold <= height (<= max_height if max_height > 0)."""
    m = height >= threshold_mm
    if max_height_mm > 0:
        m &= height <= max_height_mm
    return m


def snapshot_volume_cm3(depth, rs, cs, K, belt, threshold_mm, max_height_mm):
    """Volume of everything inside the whole ROI right now (for static objects), in cm^3.

    Returns (volume_cm3, holes_pct, height_map_mm, counted_mask).
    """
    z, height, holes = height_map(depth, rs, cs, K, belt)
    m = counted_mask(height, threshold_mm, max_height_mm)
    vol = float(np.sum(height[m] * z[m] ** 2)) / (K.fx * K.fy) / 1000.0
    return vol, 100.0 * float(holes.mean()), height, m


def strip_volume_mm3(depth, rs, cs, K, belt, threshold_mm, max_height_mm, length_mm, axis):
    """Volume [mm^3] of the slab of material of length `length_mm` centred on the optical axis.

    axis = "rows": the belt flows along the image rows direction (vertical in the image),
    so the slab is a band of rows. axis = "cols": flow is horizontal, the slab is a band of
    columns. The flow direction sign does not matter (the slab is centred).

    Returns (volume_mm3, overrun) where overrun is True when the slab is longer than the ROI
    (some material is skipped, i.e. speed * dt is too large for the ROI).
    """
    if length_mm <= 0:
        return 0.0, False
    if axis == "cols":
        # Work on the transposed view so the code below always sees "flow along rows".
        d = depth.T
        rs, cs = cs, rs
        K = Intrinsics(fx=K.fy, fy=K.fx, cx=K.cy, cy=K.cx)
        belt = Belt(p0=belt.p0, p1=belt.p2, p2=belt.p1)
    else:
        d = depth

    f_flow = K.fy                                   # focal length along the flow axis
    z_ref = 1.0 / belt.p0 if belt.p0 > 0 else 450.0
    # Lowest depth of interest -> widest band in pixels (higher points sit closer to the camera).
    z_min = max(0.5 * z_ref, z_ref - max_height_mm) if max_height_mm > 0 else 0.6 * z_ref
    half_px = 0.5 * length_mm * f_flow / z_min + 1.0
    r0 = max(rs.start, int(np.floor(K.cy - half_px)))
    r1 = min(rs.stop, int(np.ceil(K.cy + half_px)) + 1)
    roi_half_px = 0.5 * (rs.stop - rs.start)
    overrun = (0.5 * length_mm * f_flow / z_ref) > roi_half_px
    if r1 <= r0:
        return 0.0, overrun

    band = d[r0:r1, cs].astype(np.float32)
    u = np.arange(cs.start, cs.stop, dtype=np.float32)
    v = np.arange(r0, r1, dtype=np.float32)
    x = (u - K.cx) / K.fx
    y = (v - K.cy) / K.fy
    zb = 1.0 / (belt.p0 + belt.p1 * x[None, :] + belt.p2 * y[:, None])
    height = zb - band
    valid = (band > 0) & (height >= threshold_mm)
    if max_height_mm > 0:
        valid &= height <= max_height_mm
    if not valid.any():
        return 0.0, overrun

    # Slab weight per pixel (physical): offset from the axis = |v - cy| * Z / f, the pixel
    # pitch at that depth is Z / f, so the covered fraction is a clipped linear ramp.
    off_px = np.abs(v - K.cy)[:, None]
    half_len_px = 0.5 * length_mm * f_flow / np.maximum(band, 1.0)
    w = np.clip(0.5 + half_len_px - off_px, 0.0, 1.0)
    contrib = np.where(valid, height * band * band * w, 0.0)
    return float(contrib.sum()) / (K.fx * K.fy), overrun


# --------------------------------------------------------------------------- tare (reset)
def fit_belt(frames, rs, cs, K, thr_floor=5.0, thr_cap=25.0, sample_step=2):
    """Fit the belt plane from several depth ROI crops of an EMPTY belt.

    Args:
        frames: list of 2-D uint16 arrays, the ROI crop of N frames (0 = invalid).
        rs, cs: the ROI slices the crops were taken with (for the normalised coordinates).
    Steps: per-pixel median over frames (valid samples only) -> robust plane fit of 1/Z
    (iterated least squares with MAD clipping) -> residual of every sample against the plane
    -> auto threshold = 99.9th percentile of the positive residual, clipped to [thr_floor, thr_cap].
    Returns a Belt, or None when there is not enough valid depth.
    """
    st = max(1, int(sample_step))
    stack = np.stack([f[::st, ::st] for f in frames]).astype(np.float32)   # N,h,w
    stack[stack == 0] = np.nan
    valid_frac = np.mean(~np.isnan(stack), axis=0)
    med = np.nanmedian(stack, axis=0)
    ok = (valid_frac >= 0.5) & np.isfinite(med)
    if ok.sum() < 200:
        return None

    u = np.arange(cs.start, cs.stop, dtype=np.float32)[::st]
    v = np.arange(rs.start, rs.stop, dtype=np.float32)[::st]
    x = (u - K.cx) / K.fx
    y = (v - K.cy) / K.fy
    X, Y = np.meshgrid(x, y)
    A = np.stack([np.ones(ok.sum()), X[ok], Y[ok]], axis=1).astype(np.float64)
    b = (1.0 / med[ok]).astype(np.float64)
    keep = np.ones(len(b), bool)
    coef = np.array([float(b.mean()), 0.0, 0.0])
    for _ in range(6):
        coef, *_ = np.linalg.lstsq(A[keep], b[keep], rcond=None)
        r = b - A @ coef
        mad = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep]))) + 1e-12
        keep = np.abs(r) < 3.0 * mad
        if keep.sum() < 100:
            break

    belt = Belt(p0=float(coef[0]), p1=float(coef[1]), p2=float(coef[2]), tared=True)
    belt.z_center_mm = float(belt.z_at(0.0, 0.0))
    zb = 1.0 / (belt.p0 + belt.p1 * X + belt.p2 * Y)
    res = (zb[None, :, :] - stack)                      # N,h,w ; NaN where invalid
    res = res[np.isfinite(res)]
    p999 = float(np.percentile(res, 99.9)) if res.size else 0.0
    belt.noise_p999_mm = p999
    belt.auto_threshold_mm = float(np.clip(p999, thr_floor, thr_cap))
    return belt
