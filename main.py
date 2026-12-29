#!/usr/bin/env python3
"""
Conveyor volume scanner - GUI (PySide6, falls back to PyQt6).  OAK-D Pro, DepthAI v3.

    python main.py                 # real camera
    python main.py --simulate      # synthetic camera + synthetic rocks, no hardware needed

Flat belt only. Defaults: camera 45 cm above the belt, 800p, disparity shift 80, ROI 0.35.
See README.md for how the volume is accumulated and how to set up the speed input.
"""
import argparse
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

try:
    from PySide6 import QtCore, QtGui, QtWidgets
    BINDING = "PySide6"
except ImportError:                                   # pragma: no cover
    from PyQt6 import QtCore, QtGui, QtWidgets
    BINDING = "PyQt6"

import cv2
import numpy as np

# opencv-python (non-headless) points Qt at its own plugin folder, which breaks PySide6/PyQt6
# on Linux ("could not load the Qt platform plugin xcb"). Undo that before QApplication exists.
for _k in ("QT_QPA_PLATFORM_PLUGIN_PATH", "QT_QPA_FONTDIR"):
    if "cv2" in os.environ.get(_k, ""):
        os.environ.pop(_k, None)

import volume as V
from camera_worker import CameraConfig, Params, ScannerWorker, available_presets
from speed_source import DEFAULT_REGEX, UNIT_TO_MPS, SerialSpeedReader, SpeedState, list_ports

Qt = QtCore.Qt
SETTINGS_FILE = os.path.join(HERE, "scanner_settings.json")

# JET colour table (BGR from OpenCV -> RGB) used by the 3D view
_LUT_BGR = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(-1, 1), cv2.COLORMAP_JET).reshape(256, 3)
LUT_RGB = _LUT_BGR[:, ::-1].astype(np.float32) / 255.0

DEPTH_SPAN_UP_MM = 150.0        # depth colour scale: red = this far above the belt
DEPTH_SPAN_DOWN_MM = 60.0       # blue end = this far below the belt


# ===================================================================== small widgets
class ImagePanel(QtWidgets.QWidget):
    """Shows one image scaled to fit (aspect kept), with a title and optional overlay lines."""

    def __init__(self, title):
        super().__init__()
        self.title = title
        self._img = None
        self._keep = None
        self.size_px = (1, 1)          # coordinate system of the overlay (original image size)
        self.overlay = None            # dict(roi=(x0,y0,x1,y1), lines=[(x0,y0,x1,y1),...])
        self.setMinimumSize(160, 120)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding,
                           QtWidgets.QSizePolicy.Policy.Expanding)

    def sizeHint(self):
        return QtCore.QSize(320, 240)

    def set_array(self, arr, orig_size):
        """arr: uint8 gray (H,W) or BGR (H,W,3). orig_size=(W,H) of the full-resolution frame."""
        if arr.ndim == 2:
            arr = np.ascontiguousarray(arr)
            fmt, bpl = QtGui.QImage.Format.Format_Grayscale8, arr.shape[1]
        else:
            arr = np.ascontiguousarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))
            fmt, bpl = QtGui.QImage.Format.Format_RGB888, arr.shape[1] * 3
        self._keep = arr
        self._img = QtGui.QImage(arr.data, arr.shape[1], arr.shape[0], bpl, fmt)
        self.size_px = orig_size
        self.update()

    def paintEvent(self, _ev):
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), QtGui.QColor(20, 20, 24))
        top = 20
        if self._img is not None:
            avail_w, avail_h = self.width(), self.height() - top
            iw, ih = self.size_px
            s = min(avail_w / iw, avail_h / ih)
            w, h = iw * s, ih * s
            x0, y0 = (avail_w - w) / 2, top + (avail_h - h) / 2
            p.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform, True)
            p.drawImage(QtCore.QRectF(x0, y0, w, h), self._img)
            ov = self.overlay
            if ov:
                if ov.get("roi"):
                    p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255), 2))
                    a, b, c, d = ov["roi"]
                    p.drawRect(QtCore.QRectF(x0 + a * s, y0 + b * s, (c - a) * s, (d - b) * s))
                p.setPen(QtGui.QPen(QtGui.QColor(255, 230, 0), 2))
                for a, b, c, d in ov.get("lines", []):
                    p.drawLine(QtCore.QPointF(x0 + a * s, y0 + b * s), QtCore.QPointF(x0 + c * s, y0 + d * s))
        p.setPen(QtGui.QColor(220, 220, 220))
        p.drawText(8, 14, self.title)
        p.end()


class Surface3D(QtWidgets.QWidget):
    """Coloured 3D height surface of the ROI (pyqtgraph OpenGL). GPU drawn, ~110x110 grid."""

    def __init__(self):
        super().__init__()
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.ok = False
        self.err = ""
        self._shape = None
        self._item = None
        self._grid = None
        try:
            import pyqtgraph.opengl as gl
            self.gl = gl
            self.view = gl.GLViewWidget()
            self.view.setBackgroundColor((20, 20, 24, 255))
            self.view.setMinimumSize(160, 120)
            self.view.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding,
                                    QtWidgets.QSizePolicy.Policy.Expanding)
            lay.addWidget(self.view)
            self.ok = True
        except Exception as e:
            self.err = str(e)
            lay.addWidget(QtWidgets.QLabel(f"3D view unavailable:\n{e}\n\npip install pyqtgraph PyOpenGL"))

    def set_view(self, mode):
        if not self.ok:
            return
        if mode == "Top":
            self.view.setCameraPosition(elevation=90, azimuth=-90)
        else:
            self.view.setCameraPosition(elevation=38, azimuth=-90)

    def _build(self, ny, nx, pitch, view_mode):
        gl = self.gl
        if self._item is not None:
            self.view.removeItem(self._item)
        if self._grid is not None:
            self.view.removeItem(self._grid)
        x = (np.arange(nx) - (nx - 1) / 2.0) * pitch
        y = ((ny - 1) / 2.0 - np.arange(ny)) * pitch
        self._item = gl.GLSurfacePlotItem(x=x, y=y, z=np.zeros((nx, ny), np.float32),
                                          colors=np.ones((nx * ny, 4), np.float32),
                                          computeNormals=False, smooth=False)
        self.view.addItem(self._item)
        extent = max(nx, ny) * pitch
        self._grid = gl.GLGridItem()
        self._grid.setSize(extent, extent)
        self._grid.setSpacing(10, 10)
        self._grid.setColor((90, 90, 100, 120))
        self.view.addItem(self._grid)
        self.view.opts["distance"] = extent * 1.7
        self.set_view(view_mode)
        self._shape = (ny, nx)

    def update_surface(self, height, counted, holes, pitch, zscale, color_max, view_mode):
        """height/counted/holes: (ny,nx) arrays, already sub-sampled. pitch = mm per sample."""
        if not self.ok:
            return
        ny, nx = height.shape
        if self._shape != (ny, nx) or self._item is None:
            self._build(ny, nx, pitch, view_mode)
        else:
            # pitch can change with belt height: rescale x/y without rebuilding the mesh
            pass
        idx = np.clip(height * (255.0 / max(color_max, 1.0)), 0, 255).astype(np.uint8)
        col = np.empty((ny, nx, 4), np.float32)
        col[..., :3] = LUT_RGB[idx]
        col[..., 3] = 1.0
        belt = ~counted
        col[belt] = (0.27, 0.29, 0.33, 1.0)
        col[holes & belt] = (0.08, 0.08, 0.08, 1.0)
        z = np.where(counted, height, 0.0).astype(np.float32) * float(zscale)
        self._item.setData(z=np.ascontiguousarray(z.T), colors=np.ascontiguousarray(col.transpose(1, 0, 2)).reshape(-1, 4))


# ===================================================================== main window
class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.setWindowTitle("Conveyor Volume Scanner - OAK-D Pro (flat belt)")
        self.params = Params()
        self.speed = SpeedState()
        self.worker = None
        self.serial = None
        self._last_seq = -1
        self._snap = None
        self._t_img = self._t_3d = self._t_txt = 0.0
        self._ui_ms = 0.0
        self._roi_now = (0.0, 0.0)
        self._roi_peak = 0.0
        self._reg = {}                    # name -> widget, for saving settings
        self._banner_msgs = {}

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        self.setMinimumSize(640, 480)
        root = QtWidgets.QHBoxLayout(central)
        root.setContentsMargins(6, 6, 6, 6)
        root.addWidget(self._build_controls(), 0)
        root.addLayout(self._build_display(), 1)

        self._load_settings()
        if args.simulate:
            self.chk_sim.setChecked(True)
        self._refresh_ports()
        self._sync_params()

        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(15)
        self.timer.timeout.connect(self._tick)
        self.timer.start()
        if args.autostart:
            QtCore.QTimer.singleShot(300, self.toggle_camera)

    # ------------------------------------------------------------------ builders
    def _reg_w(self, name, w):
        self._reg[name] = w
        return w

    def _spin(self, name, lo, hi, val, step=1, dec=0, suffix=""):
        w = QtWidgets.QDoubleSpinBox() if dec else QtWidgets.QSpinBox()
        if dec:
            w.setDecimals(dec)
        w.setRange(lo, hi)
        w.setSingleStep(step)
        w.setValue(val)
        if suffix:
            w.setSuffix(suffix)
        return self._reg_w(name, w)

    def _combo(self, name, items, current=None, editable=False):
        w = QtWidgets.QComboBox()
        w.addItems(items)
        w.setEditable(editable)
        if current is not None:
            w.setCurrentText(current)
        return self._reg_w(name, w)

    def _build_controls(self):
        panel = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(panel)

        # --- actions
        self.btn_start = QtWidgets.QPushButton("Start camera")
        self.btn_start.setMinimumHeight(34)
        self.btn_start.clicked.connect(self.toggle_camera)
        self.btn_reset = QtWidgets.QPushButton("RESET  (tare - belt must be EMPTY)")
        self.btn_reset.setMinimumHeight(40)
        self.btn_reset.setStyleSheet("QPushButton{background:#b3261e;color:white;font-weight:bold;}"
                                     "QPushButton:disabled{background:#555;color:#999;}")
        self.btn_reset.clicked.connect(self.do_reset)
        self.btn_reset.setEnabled(False)
        self.btn_clear = QtWidgets.QPushButton("Clear total")
        self.btn_clear.clicked.connect(self.do_clear)
        self.btn_clear.setEnabled(False)
        lay.addWidget(self.btn_start)
        lay.addWidget(self.btn_reset)
        lay.addWidget(self.btn_clear)

        # --- camera (needs restart)
        g = QtWidgets.QGroupBox("Camera (applies at Start)")
        f = QtWidgets.QFormLayout(g)
        self.cmb_res = self._combo("res", ["800", "400"], "800")
        self.sp_fps = self._spin("fps", 5, 120, 60)
        self.cmb_preset = self._combo("preset", available_presets(), "accuracy")
        self.cmb_sub = self._combo("subpixel", ["5 bits", "4 bits", "3 bits", "off", "preset default"], "5 bits")
        self.sp_shift = self._spin("disp_shift", 0, 190, 80)
        self.chk_speckle = self._reg_w("speckle", QtWidgets.QCheckBox("speckle filter (removes spikes, may cost FPS)"))
        self.chk_speckle.setChecked(False)
        self.sp_speckle = self._spin("speckle_range", 1, 200, 50)
        self.chk_raw = self._reg_w("raw_streams", QtWidgets.QCheckBox("stream raw left/right (USB bandwidth)"))
        self.chk_raw.setChecked(True)
        self.ed_calib = self._reg_w("calib", QtWidgets.QLineEdit("dynamic_calib.json"))
        self.ed_calib.setToolTip("Empty = use the calibration stored on the device")
        b = QtWidgets.QPushButton("...")
        b.setMaximumWidth(30)
        b.clicked.connect(self._browse_calib)
        h = QtWidgets.QHBoxLayout()
        h.addWidget(self.ed_calib)
        h.addWidget(b)
        self.sp_temp = self._spin("temp_limit", 0, 100, 70, suffix=" C")
        self.sp_temp.setToolTip("Camera stops above this chip temperature. 0 = off")
        self.chk_sim = QtWidgets.QCheckBox("simulate camera (no hardware)")   # not saved on purpose
        f.addRow("Resolution", self.cmb_res)
        f.addRow("FPS", self.sp_fps)
        f.addRow("Preset", self.cmb_preset)
        f.addRow("Subpixel", self.cmb_sub)
        f.addRow("Disparity shift", self.sp_shift)
        f.addRow(self.chk_speckle)
        f.addRow("  speckle range", self.sp_speckle)
        f.addRow(self.chk_raw)
        f.addRow("Calibration", h)
        f.addRow("Temp limit", self.sp_temp)
        f.addRow(self.chk_sim)
        lay.addWidget(g)

        # --- measurement (live)
        g = QtWidgets.QGroupBox("Measurement (live)")
        f = QtWidgets.QFormLayout(g)
        self.sp_belt = self._spin("belt_height", 100, 3000, 450, 5, 0, " mm")
        self.sp_belt.setToolTip("Camera-to-belt distance, used until you press RESET")
        self.sp_roi = self._spin("roi_frac", 0.05, 1.0, 0.35, 0.01, 2)
        self.chk_auto = self._reg_w("auto_thr", QtWidgets.QCheckBox("auto threshold (from RESET)"))
        self.chk_auto.setChecked(True)
        self.sp_thr = self._spin("thr_manual", 0, 100, 8, 0.5, 1, " mm")
        self.sp_maxh = self._spin("max_height", 0, 1000, 150, 10, 0, " mm")
        self.sp_maxh.setToolTip("Pixels higher than this above the belt are ignored (spike guard). 0 = off")
        self.cmb_axis = self._combo("flow_axis", ["vertical in image", "horizontal in image"], "vertical in image")
        self.sp_ir = self._spin("ir", 0.0, 1.0, 1.0, 0.05, 2)
        f.addRow("Belt height", self.sp_belt)
        f.addRow("ROI fraction", self.sp_roi)
        f.addRow(self.chk_auto)
        f.addRow("Manual threshold", self.sp_thr)
        f.addRow("Max height", self.sp_maxh)
        f.addRow("Belt flows", self.cmb_axis)
        f.addRow("IR dots", self.sp_ir)
        lay.addWidget(g)

        # --- conveyor speed
        g = QtWidgets.QGroupBox("Conveyor speed / distance")
        f = QtWidgets.QFormLayout(g)
        self.rb_fixed = self._reg_w("mode_fixed", QtWidgets.QRadioButton("fixed number"))
        self.rb_serial = self._reg_w("mode_serial", QtWidgets.QRadioButton("serial: speed field"))
        self.rb_enc = self._reg_w("mode_enc", QtWidgets.QRadioButton("serial: encoder distance (best)"))
        self.rb_fixed.setChecked(True)
        for r in (self.rb_fixed, self.rb_serial, self.rb_enc):
            f.addRow(r)
        self.sp_speed = self._spin("speed_fixed", 0, 100000, 0.0, 10, 3)
        self.sp_speed.setToolTip("0 = belt not moving: nothing accumulates, only 'ROI now' is shown")
        self.cmb_unit = self._combo("unit", list(UNIT_TO_MPS), "mm/s")
        h = QtWidgets.QHBoxLayout()
        h.addWidget(self.sp_speed)
        h.addWidget(self.cmb_unit)
        f.addRow("Fixed value", h)
        self.sp_scale = self._spin("scale", -1e6, 1e6, 1.0, 0.1, 6)
        self.sp_scale.setToolTip("serial speed field x scale = speed in the unit selected above")
        f.addRow("Speed field scale", self.sp_scale)
        self.sp_mmc = self._spin("mm_per_count", 0.000001, 1000, 0.026, 0.001, 6)
        self.sp_mmc.setToolTip("belt travel per encoder count [mm]. Use the calibration below to measure it")
        f.addRow("mm per count", self.sp_mmc)
        self.sp_stale = self._spin("stale", 0.2, 60, 2.0, 0.5, 1, " s")
        self.sp_stale.setToolTip("No new serial value for this long -> accumulation pauses")
        f.addRow("Stale after", self.sp_stale)

        # distance calibration
        self.btn_mark = QtWidgets.QPushButton("Mark start")
        self.btn_mark.clicked.connect(self._mark_count)
        self.lbl_mark = QtWidgets.QLabel("counts since mark: -")
        self.sp_known = self._spin("known_mm", 1, 1000000, 1000, 10, 1, " mm")
        self.btn_calc = QtWidgets.QPushButton("Compute mm/count")
        self.btn_calc.clicked.connect(self._calc_mmc)
        self._mark_c = None
        f.addRow("Calibrate:", self.btn_mark)
        f.addRow(self.lbl_mark)
        h = QtWidgets.QHBoxLayout()
        h.addWidget(self.sp_known)
        h.addWidget(self.btn_calc)
        f.addRow("run belt this far", h)

        # serial connection
        self.cmb_port = self._combo("port", [], None, editable=True)
        b = QtWidgets.QPushButton("refresh")
        b.clicked.connect(self._refresh_ports)
        h = QtWidgets.QHBoxLayout()
        h.addWidget(self.cmb_port, 1)
        h.addWidget(b)
        f.addRow("Port", h)
        self.cmb_baud = self._combo("baud", ["9600", "19200", "38400", "57600", "115200", "230400", "460800", "921600"],
                                    "115200", editable=True)
        f.addRow("Baudrate", self.cmb_baud)
        self.chk_csv = self._reg_w("csv", QtWidgets.QCheckBox("CSV mode (D,time,...)"))
        self.chk_csv.setChecked(True)
        f.addRow(self.chk_csv)
        self.ed_prefix = self._reg_w("prefix", QtWidgets.QLineEdit("D"))
        f.addRow("Line prefix", self.ed_prefix)
        self.sp_ispeed = self._spin("idx_speed", -1, 50, 6)
        self.sp_icount = self._spin("idx_count", -1, 50, 9)
        self.sp_itime = self._spin("idx_time", -1, 50, 1)
        f.addRow("Field: speed", self.sp_ispeed)
        f.addRow("Field: encoder count", self.sp_icount)
        f.addRow("Field: time (ms)", self.sp_itime)
        self.ed_regex = self._reg_w("regex", QtWidgets.QLineEdit(DEFAULT_REGEX))
        self.ed_regex.setToolTip("Only used when CSV mode is off: regex picking the speed number")
        f.addRow("Regex (non-CSV)", self.ed_regex)
        self.chk_noterm = self._reg_w("no_term", QtWidgets.QCheckBox("records have no line terminator"))
        f.addRow(self.chk_noterm)
        self.ed_send = self._reg_w("send", QtWidgets.QLineEdit(""))
        self.ed_send.setToolTip("Optional text sent after connecting, e.g.  s\\n   (\\n = newline)")
        f.addRow("Send on connect", self.ed_send)
        self.btn_serial = QtWidgets.QPushButton("Connect")
        self.btn_serial.clicked.connect(self.toggle_serial)
        f.addRow(self.btn_serial)
        self.lbl_serial = QtWidgets.QLabel("not connected")
        self.lbl_serial.setWordWrap(True)
        f.addRow(self.lbl_serial)
        self.txt_serial = QtWidgets.QPlainTextEdit()
        self.txt_serial.setReadOnly(True)
        self.txt_serial.setMaximumBlockCount(150)
        self.txt_serial.setMinimumHeight(110)
        self.txt_serial.setStyleSheet("font-family:monospace;font-size:10px;")
        f.addRow(self.txt_serial)
        lay.addWidget(g)

        # --- 3D view
        g = QtWidgets.QGroupBox("3D view")
        f = QtWidgets.QFormLayout(g)
        self.sp_zscale = self._spin("zscale", 0.5, 20, 2.0, 0.5, 1)
        self.sp_cmax = self._spin("color_max", 5, 300, 60, 5, 0, " mm")
        self.sp_3dhz = self._spin("hz3d", 1, 30, 10, 1, 0, " Hz")
        self.cmb_view = self._combo("view3d", ["Iso", "Top"], "Iso")
        self.cmb_view.currentTextChanged.connect(lambda t: self.view3d.set_view(t))
        f.addRow("Height exaggeration", self.sp_zscale)
        f.addRow("Colour range", self.sp_cmax)
        f.addRow("Update rate", self.sp_3dhz)
        f.addRow("View", self.cmb_view)
        lay.addWidget(g)
        lay.addStretch(1)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        screen = QtWidgets.QApplication.primaryScreen().availableGeometry()
        want = panel.minimumSizeHint().width() + 34
        scroll.setFixedWidth(min(want, int(screen.width() * 0.38)))   # never eat the whole screen
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        return scroll

    def _build_display(self):
        col = QtWidgets.QVBoxLayout()
        P = QtWidgets.QSizePolicy.Policy
        big = "font-size:19px;font-weight:bold;"
        self.lbl_total = QtWidgets.QLabel("TOTAL  0.0 cm³")
        self.lbl_rate = QtWidgets.QLabel("RATE  0.0 cm³/s")
        self.lbl_now = QtWidgets.QLabel("ROI now  0.0 cm³")
        self.lbl_speed = QtWidgets.QLabel("SPEED  -")
        for l, c in ((self.lbl_total, "#0277bd"), (self.lbl_rate, "#2e7d32"),
                     (self.lbl_now, "#b26a00"), (self.lbl_speed, None)):
            l.setStyleSheet(big + (f"color:{c};" if c else ""))
            l.setSizePolicy(P.Ignored, P.Fixed)       # text length must never resize the window
            l.setMinimumWidth(0)
            l.setFixedHeight(30)
        stats = QtWidgets.QGridLayout()               # 2x2 so it fits narrow windows
        stats.addWidget(self.lbl_total, 0, 0)
        stats.addWidget(self.lbl_rate, 0, 1)
        stats.addWidget(self.lbl_now, 1, 0)
        stats.addWidget(self.lbl_speed, 1, 1)
        stats.setColumnStretch(0, 1)
        stats.setColumnStretch(1, 1)
        col.addLayout(stats)

        self.lbl_info = QtWidgets.QLabel("camera stopped")
        self.lbl_info.setStyleSheet("font-size:12px;")
        self.lbl_info.setWordWrap(True)
        self.lbl_info.setSizePolicy(P.Ignored, P.Fixed)
        self.lbl_info.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.lbl_info.setFixedHeight(64)              # fixed height: no jumping when text wraps
        col.addWidget(self.lbl_info)

        self.lbl_warn = QtWidgets.QLabel("")
        self.lbl_warn.setStyleSheet("font-size:13px;font-weight:bold;color:#ff8a65;")
        self.lbl_warn.setWordWrap(True)
        self.lbl_warn.setSizePolicy(P.Ignored, P.Preferred)
        self.lbl_warn.setMaximumHeight(90)
        self.lbl_warn.setVisible(False)
        col.addWidget(self.lbl_warn)

        grid = QtWidgets.QGridLayout()
        self.p_depth = ImagePanel("Depth")
        self.view3d = Surface3D()
        self.p_left = ImagePanel("Raw left")
        self.p_right = ImagePanel("Raw right")
        grid.addWidget(self.p_depth, 0, 0)
        grid.addWidget(self.view3d, 0, 1)
        grid.addWidget(self.p_left, 1, 0)
        grid.addWidget(self.p_right, 1, 1)
        grid.setRowStretch(0, 1)
        grid.setRowStretch(1, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        col.addLayout(grid, 1)

        self.txt_log = QtWidgets.QPlainTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setMaximumBlockCount(200)
        self.txt_log.setMaximumHeight(80)
        self.txt_log.setStyleSheet("font-family:monospace;font-size:11px;")
        col.addWidget(self.txt_log)
        return col

    # ------------------------------------------------------------------ settings file
    def _load_settings(self):
        try:
            with open(SETTINGS_FILE) as fh:
                d = json.load(fh)
        except Exception:
            return
        for name, w in self._reg.items():
            if name not in d:
                continue
            v = d[name]
            try:
                if isinstance(w, (QtWidgets.QSpinBox, QtWidgets.QDoubleSpinBox)):
                    w.setValue(v)
                elif isinstance(w, QtWidgets.QComboBox):
                    w.setCurrentText(str(v))
                elif isinstance(w, (QtWidgets.QCheckBox, QtWidgets.QRadioButton)):
                    w.setChecked(bool(v))
                elif isinstance(w, QtWidgets.QLineEdit):
                    w.setText(str(v))
            except Exception:
                pass
        if d.get("mode_enc"):
            self.rb_enc.setChecked(True)
        elif d.get("mode_serial"):
            self.rb_serial.setChecked(True)
        else:
            self.rb_fixed.setChecked(True)

    def _save_settings(self):
        d = {}
        for name, w in self._reg.items():
            if isinstance(w, (QtWidgets.QSpinBox, QtWidgets.QDoubleSpinBox)):
                d[name] = w.value()
            elif isinstance(w, QtWidgets.QComboBox):
                d[name] = w.currentText()
            elif isinstance(w, (QtWidgets.QCheckBox, QtWidgets.QRadioButton)):
                d[name] = w.isChecked()
            elif isinstance(w, QtWidgets.QLineEdit):
                d[name] = w.text()
        try:
            with open(SETTINGS_FILE, "w") as fh:
                json.dump(d, fh, indent=1)
        except Exception as e:
            print(f"could not save settings: {e}")

    # ------------------------------------------------------------------ actions
    def _browse_calib(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Calibration JSON", HERE, "JSON (*.json)")
        if path:
            self.ed_calib.setText(path)

    def _refresh_ports(self):
        cur = self.cmb_port.currentText()
        ports = list_ports()
        self.cmb_port.clear()
        self.cmb_port.addItems(ports)
        if cur:
            self.cmb_port.setCurrentText(cur)

    def _log(self, text):
        self.txt_log.appendPlainText(f"{time.strftime('%H:%M:%S')}  {text}")

    def _camera_config(self):
        sub = {"5 bits": 5, "4 bits": 4, "3 bits": 3, "off": 0, "preset default": None}[self.cmb_sub.currentText()]
        return CameraConfig(
            res=int(self.cmb_res.currentText()), fps=self.sp_fps.value(), preset=self.cmb_preset.currentText(),
            subpixel_bits=sub, disparity_shift=self.sp_shift.value(), speckle=self.chk_speckle.isChecked(),
            speckle_range=self.sp_speckle.value(), calib=self.ed_calib.text().strip(),
            raw_streams=self.chk_raw.isChecked(), tuning=not self.args.no_tuning,
            temp_limit=float(self.sp_temp.value()), simulate=self.chk_sim.isChecked(),
            sim_height=float(self.sp_belt.value()))

    def toggle_camera(self):
        if self.worker is None:
            self._sync_params()
            cfg = self._camera_config()
            self.worker = ScannerWorker(cfg, self.params, self.speed)
            self._banner_msgs.clear()
            self._last_seq = -1
            self.worker.start()
            self.btn_start.setText("Stop camera")
            self._log(f"starting camera: {cfg.res}p {cfg.fps} fps, preset {cfg.preset}, shift {cfg.disparity_shift}")
            self._set_camera_widgets(False)
        elif self.worker.is_alive():
            self.worker.stop()
            self.btn_start.setEnabled(False)
            self.btn_start.setText("Stopping...")

    def _set_camera_widgets(self, enabled):
        for w in (self.cmb_res, self.sp_fps, self.cmb_preset, self.cmb_sub, self.sp_shift, self.chk_speckle,
                  self.sp_speckle, self.chk_raw, self.ed_calib, self.sp_temp, self.chk_sim):
            w.setEnabled(enabled)
        self.btn_reset.setEnabled(not enabled)
        self.btn_clear.setEnabled(not enabled)

    def do_reset(self):
        self._roi_peak = 0.0
        if self.worker is not None:
            self.worker.request_tare()

    def do_clear(self):
        self._roi_peak = 0.0
        if self.worker is not None:
            self.worker.clear_total()

    def _mark_count(self):
        c = self.speed.latest_count()
        if c is None:
            self.lbl_mark.setText("no encoder data: connect first (field 'encoder count')")
            return
        self._mark_c = c
        self.lbl_mark.setText("counts since mark: 0  (now run the belt)")

    def _calc_mmc(self):
        c = self.speed.latest_count()
        if self._mark_c is None or c is None or abs(c - self._mark_c) < 10:
            self.lbl_mark.setText("press Mark start, run the belt a known distance, then Compute")
            return
        self.sp_mmc.setValue(self.sp_known.value() / abs(c - self._mark_c))

    def toggle_serial(self):
        if self.serial is not None:
            self.serial.stop()
            self.serial = None
            self.btn_serial.setText("Connect")
            self.lbl_serial.setText("not connected")
            return
        port = self.cmb_port.currentText().strip()
        if not port:
            self.lbl_serial.setText("choose a port first")
            return
        try:
            baud = int(self.cmb_baud.currentText())
            send = self.ed_send.text().encode("latin-1", "replace").decode("unicode_escape")
            self.serial = SerialSpeedReader(
                self.speed, port, baud, self.ed_regex.text().strip(), self.chk_noterm.isChecked(),
                csv=self.chk_csv.isChecked(), prefix=self.ed_prefix.text().strip(),
                speed_idx=self.sp_ispeed.value(), count_idx=self.sp_icount.value(),
                time_idx=self.sp_itime.value(), send_on_connect=send)
        except (ValueError, re.error, UnicodeError) as e:
            self.lbl_serial.setText(f"bad baud, regex or send text: {e}")
            return
        self.serial.start()
        self.btn_serial.setText("Disconnect")
        if self.rb_fixed.isChecked():
            self.rb_enc.setChecked(True)
        self.txt_serial.clear()

    # ------------------------------------------------------------------ periodic work
    def _sync_params(self):
        p = self.params
        p.roi_frac = float(self.sp_roi.value())
        p.belt_height_mm = float(self.sp_belt.value())
        p.auto_threshold = self.chk_auto.isChecked()
        p.threshold_mm = float(self.sp_thr.value())
        p.max_height_mm = float(self.sp_maxh.value())
        p.flow_axis = "rows" if self.cmb_axis.currentText().startswith("vertical") else "cols"
        p.ir_intensity = float(self.sp_ir.value())
        mode = "encoder" if self.rb_enc.isChecked() else ("serial" if self.rb_serial.isChecked() else "fixed")
        self.speed.configure(mode=mode, fixed_value=float(self.sp_speed.value()), unit=self.cmb_unit.currentText(),
                             scale=float(self.sp_scale.value()), stale_s=float(self.sp_stale.value()),
                             mm_per_count=float(self.sp_mmc.value()))

    def _tick(self):
        t0 = time.perf_counter()
        now = time.monotonic()
        self._sync_params()
        self._pump_messages()
        self._pump_serial()

        w = self.worker
        if w is not None and not w.is_alive():            # worker finished
            self.worker = None
            self.btn_start.setEnabled(True)
            self.btn_start.setText("Start camera")
            self._set_camera_widgets(True)
            self._pump_messages()
        snap = w.snapshot() if w is not None else None
        if snap is not None and snap.depth is not None and snap.seq != self._last_seq:
            self._last_seq = snap.seq
            self._snap = snap
            if now - self._t_img >= 1 / 20.0:
                self._t_img = now
                self._draw_images(snap)
            if self.view3d.ok and now - self._t_3d >= 1.0 / max(self.sp_3dhz.value(), 1):
                self._t_3d = now
                self._update_3d(snap)
        if snap is not None and snap.belt is not None and now - self._t_txt >= 0.1:
            self._t_txt = now
            self._update_texts(snap)
        self._ui_ms = 0.9 * self._ui_ms + 0.1 * (time.perf_counter() - t0) * 1000.0

    def _pump_messages(self):
        if self.worker is None:
            return
        while not self.worker.messages.empty():
            level, text = self.worker.messages.get()
            self._log(f"[{level}] {text}")
            if level in ("error", "overtemp"):
                self._banner_msgs["fatal"] = text
            if level == "warn":
                self._banner_msgs["warn"] = text

    def _pump_serial(self):
        s = self.serial
        if s is None:
            return
        n = 0
        while n < 40 and not s.log.empty():
            self.txt_serial.appendPlainText(s.log.get())
            n += 1
        if s.error and not s.connected:
            self.lbl_serial.setText(f"ERROR: {s.error}")
            self.btn_serial.setText("Connect")
            self.serial = None
        else:
            v, ok, txt = self.speed.get()
            enc = self.speed.encoder_speed_mm_s()
            fld = s.last_speed_field
            cmp_ = ""
            if enc is not None and fld:
                cmp_ = f"\nencoder {enc:.1f} mm/s vs speed field {fld:g} (ratio {enc / fld:.3f})"
            self.lbl_serial.setText(f"rx {s.bytes_rx} B | ok {s.records_ok} | bad {s.records_bad} | {txt}{cmp_}")
            c = self.speed.latest_count()
            if self._mark_c is not None and c is not None:
                self.lbl_mark.setText(f"counts since mark: {c - self._mark_c:.0f}")

    def _draw_images(self, s):
        depth = s.depth
        h, w = depth.shape
        zc = s.belt.z_center_mm
        st = 2 if w >= 1000 else 1
        d = depth[::st, ::st].astype(np.float32)
        lo, hi = zc - DEPTH_SPAN_UP_MM, zc + DEPTH_SPAN_DOWN_MM
        idx = np.clip((hi - d) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
        img = cv2.applyColorMap(idx, cv2.COLORMAP_JET)
        img[d == 0] = 0
        self.p_depth.title = (f"Depth {w}x{h}  (blue = belt level, red = {DEPTH_SPAN_UP_MM:.0f} mm above, "
                              f"black = no depth)")
        self.p_depth.set_array(img, (w, h))

        # overlays: ROI box and the integration strip (slab crossing the optical axis)
        rs, cs = V.roi_slices(h, w, self.params.roi_frac)
        roi = (cs.start, rs.start, cs.stop, rs.stop)
        lines = []
        K = s.K
        if self.params.flow_axis == "rows":
            f = K.fy
        else:
            f = K.fx
        L = s.strip_mm if s.strip_mm > 0 else (s.speed_mps * 1000.0 / max(s.fps, 1.0) if s.speed_valid else 0.0)
        if L > 0:
            half = 0.5 * L * f / zc
            if self.params.flow_axis == "rows":
                for yy in (K.cy - half, K.cy + half):
                    lines.append((cs.start, yy, cs.stop, yy))
            else:
                for xx in (K.cx - half, K.cx + half):
                    lines.append((xx, rs.start, xx, rs.stop))
        ov = {"roi": roi, "lines": lines}
        self.p_depth.overlay = ov
        for panel, arr, name in ((self.p_left, s.left, "Raw left"), (self.p_right, s.right, "Raw right")):
            panel.overlay = None
            if arr is None:
                panel.title = f"{name} (off)"
                continue
            small = cv2.resize(arr, (arr.shape[1] // 2, arr.shape[0] // 2), interpolation=cv2.INTER_AREA) \
                if arr.shape[1] >= 1000 else arr
            panel.title = f"{name} {arr.shape[1]}x{arr.shape[0]} (unrectified)"
            panel.set_array(small, (arr.shape[1], arr.shape[0]))

    def _update_3d(self, s):
        h, w = s.depth.shape
        K = s.K
        rs, cs = V.roi_slices(h, w, self.params.roi_frac)
        thr = s.threshold_mm
        vol, holes_pct, height, counted = V.snapshot_volume_cm3(
            s.depth, rs, cs, K, s.belt, thr, self.params.max_height_mm)
        self._roi_now = (vol, holes_pct)
        self._roi_peak = max(self._roi_peak, vol)
        side = height.shape[0]
        st = max(1, side // 110)
        hs, cs_ = height[::st, ::st], counted[::st, ::st]
        holes = (s.depth[rs, cs][::st, ::st] == 0)
        pitch = s.belt.z_center_mm / K.fx * st
        self.view3d.update_surface(hs, cs_, holes, pitch, self.sp_zscale.value(), self.sp_cmax.value(),
                                   self.cmb_view.currentText())

    def _update_texts(self, s):
        self.lbl_total.setText(f"TOTAL  {s.total_mm3 / 1000.0:,.1f} cm³  ({s.total_mm3 / 1e6:.3f} L)")
        self.lbl_rate.setText(f"RATE  {s.rate_mm3_s / 1000.0:,.1f} cm³/s")
        self.lbl_now.setText(f"ROI now  {self._roi_now[0]:,.1f} cm³  (peak {self._roi_peak:,.0f})")
        self.lbl_speed.setText(f"SPEED  {s.speed_mps:.3f} m/s" if s.speed_valid else "SPEED  invalid")

        b = s.belt
        belt_txt = (f"belt {b.z_center_mm:.1f} mm (reset OK, empty-belt noise p99.9 {b.noise_p999_mm:.1f} mm)"
                    if b.tared else f"belt {b.z_center_mm:.0f} mm (NOT reset)")
        temp = f"{s.temp_max:.1f} C" if s.temp_max is not None else "n/a"
        d = s.depth
        self.lbl_info.setText(
            f"{d.shape[1]}x{d.shape[0]} | {s.fps:.1f} fps (host {s.proc_ms:.1f} ms/frame) | holes in ROI {self._roi_now[1]:.1f}% | {belt_txt} | "
            f"threshold {s.threshold_mm:.1f} mm{' (auto)' if self.params.auto_threshold and b.tared else ''} | "
            f"chip {temp} | UI {self._ui_ms:.1f} ms/tick | {s.speed_text}")

        warn = []
        if s.tare_progress[1] > 0:
            warn.append(f"RESET running: {s.tare_progress[0]}/{s.tare_progress[1]} frames - keep the belt EMPTY")
        if not b.tared:
            warn.append("Belt not reset yet: using the default belt height. Press RESET with an empty belt.")
        if (self.rb_serial.isChecked() or self.rb_enc.isChecked()) and not s.speed_valid:
            warn.append(f"Speed invalid ({s.speed_text}): not accumulating")
        if b.tared and b.noise_p999_mm > 15.0:
            warn.append(f"The RESET data is noisy (p99.9 {b.noise_p999_mm:.0f} mm): was the belt really empty? "
                        f"Press RESET again on a clean belt.")
        if s.overrun:
            warn.append(f"Belt moves more than the ROI length per frame - material is skipped. At {s.fps:.0f} fps "
                        f"the maximum is about {s.max_speed_mps:.2f} m/s. Lower the speed, raise FPS or enlarge the ROI.")
        if s.temp_max is not None and self.sp_temp.value() > 0 and s.temp_max > self.sp_temp.value() - 10:
            warn.append(f"Chip is hot: {s.temp_max:.1f} C (limit {self.sp_temp.value()} C)")
        for key in ("fatal", "warn"):
            if key in self._banner_msgs:
                warn.append(self._banner_msgs[key])
        self.lbl_warn.setText("\n".join(warn))
        self.lbl_warn.setVisible(bool(warn))

    # ------------------------------------------------------------------ shutdown
    def closeEvent(self, ev):
        self._save_settings()
        self.timer.stop()
        if self.serial is not None:
            self.serial.stop()
        if self.worker is not None:
            self.worker.stop()
            self.worker.join(8)
        super().closeEvent(ev)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--simulate", action="store_true", help="synthetic camera and rocks, no hardware")
    ap.add_argument("--autostart", action="store_true", help="start the camera right after the window opens")
    ap.add_argument("--no-tuning", action="store_true", help="do not apply XLink chunk 0 / pool 16")
    ap.add_argument("--reset-settings", action="store_true", help="ignore and delete the saved GUI settings")
    args = ap.parse_args()
    if args.reset_settings and os.path.exists(SETTINGS_FILE):
        os.remove(SETTINGS_FILE)
    app = QtWidgets.QApplication(sys.argv)
    win = MainWindow(args)
    avail = app.primaryScreen().availableGeometry()
    win.resize(min(1500, int(avail.width() * 0.95)), min(950, int(avail.height() * 0.92)))
    win.move(avail.x() + (avail.width() - win.width()) // 2,
             avail.y() + (avail.height() - win.height()) // 2)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()