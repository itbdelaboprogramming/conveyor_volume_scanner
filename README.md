# Conveyor Volume Scanner

Live volume measurement of material on a moving conveyor, using a Luxonis OAK-D Pro depth camera and a Raspberry Pi 5.

The setup is to have camera looks down at the belt. This app measures height above an empty-belt reference, adds up the volume as material passes, and shows the total with a live 3D view.

> **Status:** Tested on prototype belt for a feasibility study and for flat belt only.

![Main window](docs/images/gui-overview.png)

[Recorded tests](https://drive.google.com/drive/u/0/folders/1_8X1d4VS_iX7il_NWhSItB_L5oWPN-pj)

## Features

- Live depth map, raw left/right images, and a coloured 3D height surface
- Auto tare button (**RESET**) for reference of the empty belt
- Measures running total (cm³ and L) and flow rate (cm³/s)
- Works for fixed belt speed value and for serial speed field from the conveyor
- Chip temperature cut-off (70 °C by default)
- Simulation mode that needs no camera or conveyor

## System overview

![System diagram](docs/images/system-diagram.png)

## Hardware

| Part | Notes |
|---|---|
| Raspberry Pi 5 | Raspberry Pi OS 64-bit with desktop (Bookworm or newer, Python 3.11 to 3.13) |
| Luxonis OAK-D Pro | Connect to a blue USB 3 port |
| Conveyor controller | Optional. Sends speed and encoder count over USB serial |

Use a power supply that can feed both the Pi and the camera (the official 27 W supply is recommended).

## Libraries

| Library | Purpose |
|---|---|
| [DepthAI](https://github.com/luxonis/depthai-core) 3.10.0 | OAK-D Pro pipeline, stereo depth and chip temperature |
| [NumPy](https://numpy.org/) | Belt plane fitting, height maps and volume calculation |
| [OpenCV](https://opencv.org/) (headless) | Depth colour maps and image processing for display |
| [PySide6](https://doc.qt.io/qtforpython-6/) 6.8.0.2 | Desktop GUI |
| [pyqtgraph](https://www.pyqtgraph.org/) | Live 3D height view |
| [PyOpenGL](https://pyopengl.sourceforge.net/) | OpenGL backend for the 3D view |
| [pySerial](https://github.com/pyserial/pyserial) | Speed and encoder data from the conveyor |

Exact versions are locked in `uv.lock`.

## Installation (Raspberry Pi 5)

### 1. System packages

```bash
sudo apt update
sudo apt install -y git curl libgl1 libegl1 libxkbcommon-x11-0 libxcb-cursor0
```

### 2. Install uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
```

### 3. Clone the code and install dependencies

```bash
git clone -b live-scanner https://github.com/itbdelaboprogramming/conveyor_volume_scanner.git
cd conveyor_volume_scanner
uv sync
```

### 4. Allow access to the camera and serial port

```bash
echo 'SUBSYSTEM=="usb", ATTRS{idVendor}=="03e7", MODE="0666"' | sudo tee /etc/udev/rules.d/80-movidius.rules
sudo udevadm control --reload-rules && sudo udevadm trigger
sudo usermod -aG dialout $USER
```

Reboot, then unplug and replug the camera.

### 5. Test without hardware, then run

```bash
uv run main.py --simulate --autostart   # synthetic belt and rocks
uv run main.py                          # real camera
```

The app is a GUI, so run it from the Pi desktop (or remote desktop).

## Usage

1. Click **Start camera**.
2. Adjust ROI fraction to fit the belt.
3. With the belt **empty**, click **RESET**. It collects 30 frames, fits the belt and sets the noise threshold.
4. Choose the speed source.
5. Run material and read **TOTAL** and **RATE**.

Before running, run the empty belt and RESET: **TOTAL** should stay near 0. If it increases, press **RESET** again or raise the threshold.

### Command line options

| Option | Effect |
|---|---|
| `--simulate` | Synthetic camera |
| `--autostart` | Start the camera when the window opens |
| `--reset-settings` | Delete the saved GUI settings and use defaults |

### Default settings

| Setting | Default |
|---|---|
| Resolution / FPS | 800p / 60 |
| Stereo preset / subpixel | accuracy / 5 bits |
| Disparity shift | 80 |
| Speckle filter | off |
| Belt height (before RESET) | 450 mm |
| ROI fraction | 0.35 |
| Max object height | 150 mm |
| IR dot projector | 1.0 |

Camera settings apply at **Start**. Measurement, speed and 3D settings apply immediately. The GUI saves settings to `scanner_settings.json` on exit.

### Calibration

The app loads `dynamic_calib.json` from the project folder. That file belongs to **one specific camera**. For another OAK-D Pro, replace it with that camera's calibration, or clear the **Calibration** field to use the one stored on the device.

## Conveyor serial protocol

Default: 115200 baud

```
D,17427,1,1,0,749.69,395.29,234.45,354.41,992
```

| Field (from 0) | Meaning |
|---|---|
| 0 | Prefix `D` |
| 1 | Controller time in ms |
| 5 | Target speed |
| 6 | Measured speed |
| 9 | Encoder count |

Field numbers, prefix and baud rate can be changed in the GUI. Lines without the prefix are logged and ignored. If the controller needs a start command, enter it in **Send on connect**.

## How it works

1. RESET fits a plane to the empty belt.
2. Calculate height = belt depth − measured depth. Pixels below the threshold or above the maximum height are ignored.
3. Each pixel contributes its height times the belt area it covers at its depth.
4. Each frame adds only the slice of belt that passed the camera centre since the previous frame, so material is counted once.

With speed 0 nothing accumulates, and **ROI now** shows the volume currently in view (useful for static tests).

## Project structure

| File | Purpose |
|---|---|
| `main.py` | GUI |
| `camera_worker.py` | DepthAI pipeline and measurement thread |
| `volume.py` | Volume maths |
| `speed_source.py` | Fixed and serial speed or encoder input |
| `sim_source.py` | Synthetic camera |
| `dynamic_calib.json` | Camera calibration |
| `pyproject.toml`, `uv.lock` | Dependencies |

## Limitations

- Flat belt only. V- or U-shaped belts are not supported.
- Only the visible top surface is measured, so gaps under objects count as material.
- Depth holes count as empty belt, which can lower the result.
