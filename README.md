# OAK-D Pro Conveyor Volume Measurement

Tools for measuring object volume on a conveyor belt with a downward-looking **OAK-D Pro (RVC2)** stereo camera, plus the benchmark and thermal-test scripts used to choose and validate the camera settings.

All scripts use the **DepthAI v3** API.

| Script | Purpose |
|---|---|
| `conveyor_volume_scanner.py` | Procss stereo depth on the camera, calculate volume integration on the host |
| `oak_internal_bench.py` | Finds how many FPS the camera, the stereo node and the USB link can really deliver. |
| `oak_thermal_test.py` | Thermal evaluation. |

> **Status:** the scanner measures **static objects only**. Accumulating volume for objects moving through the ROI on a running belt is not implemented yet (see [Limitations](#limitations)).

---

## Requirements

- OAK-D Pro (RVC2) connected over USB (USB 3 recommended)
- Python 3.9+
- Packages:

```bash
pip install depthai numpy opencv-python
pip install psutil       # optional: host CPU columns in the benchmark
pip install matplotlib   # optional: only for --plot3d
```
---

## 1. Conveyor volume scanner

### Assumptions

- Camera mounted vertically, optical axis perpendicular to the belt
- Flat belt at a single known distance (`--baseline`)
- IR dot projector on (full power), IR flood light off

### Quick start

```bash
python conveyor_volume_scanner.py                       # GUI, 400P, 60 fps
python conveyor_volume_scanner.py --res 800 --disparity-shift 80
python conveyor_volume_scanner.py --subpixel-bits 3 --median 5 --fps 60
```

### GUI
colour depth map with ROI box, valid-pixel mask window, chip temperature, optional RGB (`--rgb`) and 3D plot (`--plot3d`).
  Keys: `q` quit, `t` tare (sets the baseline to the median ROI depth; belt must be empty).

### Options

| Group | Option | Default | Notes |
|---|---|---|---|
| Camera | `--res {400,800}` | 400 | At 800P the minimum distance is ~70 cm, farther than the default baseline, so use `--disparity-shift` |
| | `--fps` | 60 | Requested mono/stereo FPS |
| Stereo | `--preset` | `accuracy` (or `fast_accuracy`) | Base config; overrides below modify it |
| | `--no-subpixel`, `--subpixel-bits {0,3,4,5}` | preset | 0 = off |
| | `--disparity-shift` | preset | Lowers the minimum distance |
| | `--median {0,3,5,7}` | preset | Device only applies it with 3 subpixel bits |
| | `--confidence` | preset | 0–255, lower = stricter |
| | `--calib FILE.json` | `dynamic_calib.json` | Calibration for this run only, nothing is flashed. See note below |
| Throughput | `--xlink-chunk` | 0 | XLink chunk size in bytes, 0 = no splitting |
| | `--pool` | 16 | Frame buffers per mono camera |
| | `--no-tuning` | off | Skip both of the above |
| Measurement | `--baseline` | 451 mm | Distance to the empty belt |
| | `--threshold` | 15 mm | Minimum height to count as load |
| | `--roi-frac` | 0.35 | ROI side as a fraction of depth frame width |
| | `--tare-on-start`, `--tare-frames` | off, 30 | Auto-tare from the first N frames |
| Thermal | `--temp-limit` | 70 °C | Hottest chip sensor; 0 disables the cut-off |
| | `--temp-rate` | 1 Hz | Report rate |
| Run control | `--duration` | 0 | Seconds, 0 = until Ctrl+C or `q` |
| | `--display-fps` | 60 | GUI redraw rate only; the math runs on every frame |
| Extras (GUI) | `--rgb`, `--rgb-fps`, `--plot3d`, `--plot-every` | off | |

> **Calibration note:** `--calib` defaults to `dynamic_calib.json`.

### Temperature protection

The camera reports chip temperature through a `SystemLogger` node. The scanner shuts down when the **hottest** of the css / mss / upa / dss sensors exceeds `--temp-limit`.

- Exit code **0**: normal exit (`q`, Ctrl+C, `--duration`)
- Exit code **1**: over-temperature stop, so a supervisor such as systemd can tell the difference
- If the logger node cannot be created, the scanner still runs but prints a loud warning that protection is **not active**
- This is a software cut-off only. It ends the program, does not power the camera down, and cannot act if the host hangs

Measure the real steady-state temperature in your configuration (run headless for 20–30 minutes) before relying on 70 °C as the only margin. Use `oak_thermal_test.py` below.

### Verifying the numbers

1. **Empty belt:** volume should be about 0. Log it for a minute: the mean is the bias, the standard deviation is the noise floor. Keep `--threshold` above that noise.
2. **Known box fully inside the ROI** (e.g. 12 × 8 × 5.5 cm = 528 cm³), at several sizes. Error that grows with perimeter × height is an edge problem; error that grows with volume is a scale or baseline problem.
3. The startup line `stereo config:` shows what the preset really set. The `calibration:` line shows which calibration is active (baseline and left intrinsics).

### Limitations

- **Moving objects:** the ROI sum is a snapshot. Accumulation over a moving belt is not written yet (idea: cross-section area × belt speed × device timestamps).
- **Single flat baseline:** belt tilt or sag shows up as height error. Re-tare after moving the camera or belt.
- **Holes:** invalid pixels count as belt (height 0). Holes on the object itself (edges, dark or shiny spots) make the volume read low. There is no hole filling.
- **Belt noise** above `--threshold` adds phantom volume.
- **Depth steps:** with subpixel off, one disparity step is about 10 mm at 58 cm; with 3 subpixel bits about 1.3 mm (estimate for ~440 px focal length and 7.5 cm baseline, check calibration).
- **Minimum distance:** with the default 96-pixel disparity search, anything closer than about 35 cm returns holes (an object ~23 cm tall on a 58 cm belt). `--disparity-shift` lowers this limit.

---

## 2. Internal benchmark (`oak_internal_bench.py`)

Uses Luxonis's own `BenchmarkIn` node to count frames.

| Stage | Pipeline | `BenchmarkIn` runs on |
|---|---|---|
| A `mono-device` | cameras → ISP | device (no USB) |
| B `mono-host` | cameras → ISP → USB | host |
| C `stereo-device` | cameras → StereoDepth | device |
| D `stereo-host` | cameras → StereoDepth → USB | host |

**Verdict:** a point passes if delivered FPS ≥ 98 % of requested. Drops and jitter are not measurable here.

```bash
python oak_internal_bench.py                          # all 4 stages, 800P
python oak_internal_bench.py --tuned                  # with --xlink-chunk 0 --pool 16
```

Main options: `--stages`, `--res {400,800}`, `--fps` (mono list), `--stereo-fps`, `--stereo-preset` (default `fast_density_nosubpixel`), `--duration` (30 s per point), `--cooldown`, `--exposure {manual,auto}`, `--xlink-chunk`, `--pool`, `--tuned`, `--csv`, `--ref-csv`.

The `--xlink-chunk 0 --pool 16` tuning found here is what the scanner and thermal test use by default.

---

## 3. Thermal test (`oak_thermal_test.py`)

Separates the heat from the **IR dot projector** from the heat of the **VPU stereo compute**, using a 10-run matrix:

| Runs | Mode | IR levels |
|---|---|---|
| R01–R05 | RAW (mono pair to host) | 0, 0.25, 0.5, 0.75, 1.0 |
| R06–R10 | STEREO (depth to host) | 0, 0.25, 0.5, 0.75, 1.0 |

Defaults are worst-case recording load (800P, 120 FPS). Use `--res 400 --fps 60` for the light-load matrix. Stereo settings, tuning and calibration match the scanner.

```bash
python oak_thermal_test.py --mode raw --ir 0.00       # one run
python oak_thermal_test.py --mode stereo --ir 1.00
python oak_thermal_test.py --runs R05,R06,R10         # selected runs (id prefixes)
python oak_thermal_test.py --all                      # whole matrix in one process
```

Before each run the script waits for the chip to cool to `--t-init-max` (default 50 °C).

**Definitions**

- **Sampling:** every 5 s
- **Steady state:** |linear-regression slope| over the last 120 s (25 samples) below `--slope-limit` (default 0.10 °C/min)
- **Spike:** a rise of more than 2 °C within one sample
- **Cutoff:** run aborted as unstable at the temperature limit
- **Stable:** steady state reached and cutoff not hit
- A run also ends, as not stable, on `--max-duration` (default 1800 s), Ctrl+C or pipeline stop

---

## Typical workflow

1. Run `oak_internal_bench.py` to find the FPS and tuning the hardware can sustain.
2. Run `oak_thermal_test.py` at the intended resolution and FPS to learn the real steady-state temperature.
3. Run `conveyor_volume_scanner.py`, tare on an empty belt, and verify with an empty belt and known boxes.