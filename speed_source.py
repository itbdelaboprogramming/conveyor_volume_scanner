"""
Conveyor speed / distance: a fixed number, the speed field of the serial stream, or the
encoder count of the serial stream (distance based, preferred for accuracy).

Your conveyor sends lines like
    D,17427,1,1,0,749.69,395.29,234.45,354.41,992
         ^t ms         ^target ^speed ^?     ^error ^encoder count
so the default CSV settings are: prefix "D", time = field 1 (ms), speed = field 6,
count = field 9 (fields are numbered from 0, the "D" is field 0). Lines that do not start
with the prefix (e.g. "Ignored (source is POT, send 's' first)") are shown in the log and skipped.

Modes (SpeedState.mode)
  fixed    speed = fixed number x unit
  serial   speed = parsed field x scale x unit
  encoder  the belt distance between two camera frames is taken from the encoder count
           (count x mm_per_count), interpolated at the frame times. Exact, no speed estimate.
           Clocks: the conveyor time field and the host clock are related by a running-minimum
           offset filter, so USB/serial latency jitter does not matter.

If the format is different, untick CSV mode and use the regex (first number of each record).
"""
import queue
import re
import threading
import time
from collections import deque

UNIT_TO_MPS = {"m/s": 1.0, "cm/s": 0.01, "mm/s": 0.001, "km/h": 1.0 / 3.6}
DEFAULT_REGEX = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


class PositionTracker:
    """Encoder count vs host time, with interpolation."""

    def __init__(self):
        self.samples = deque(maxlen=600)       # (t_mono, count)
        self._off = deque()                    # (rx_mono, rx_mono - dev_s)
        self.last_count = None
        self.last_rx = 0.0

    def clear(self):
        self.samples.clear()
        self._off.clear()
        self.last_count = None

    def push(self, count, dev_s, rx):
        if self.last_count is not None and count < self.last_count - 1000:
            self.clear()                       # counter was reset / wrapped
        if dev_s is None:
            t = rx
        else:
            self._off.append((rx, rx - dev_s))
            while self._off and rx - self._off[0][0] > 10.0:
                self._off.popleft()
            t = dev_s + min(o for _, o in self._off)
        self.samples.append((t, count))
        self.last_count = count
        self.last_rx = rx

    def count_at(self, t):
        """Interpolated (or short-term extrapolated) count at host time t; None if unknown."""
        s = self.samples
        if len(s) < 2:
            return None
        if t <= s[0][0]:
            return None
        if t >= s[-1][0]:
            t1, c1 = s[-1]
            t0, c0 = s[-2]
            if t - t1 > 0.12 or t1 <= t0:
                return None
            return c1 + (c1 - c0) / (t1 - t0) * (t - t1)
        # binary-free scan from the end (frames ask for recent times)
        for i in range(len(s) - 1, 0, -1):
            if s[i - 1][0] <= t:
                t0, c0 = s[i - 1]
                t1, c1 = s[i]
                return c0 + (c1 - c0) * (t - t0) / (t1 - t0) if t1 > t0 else c1
        return None

    def rate_counts_s(self, window=0.4):
        s = self.samples
        if len(s) < 2:
            return None
        t1, c1 = s[-1]
        for t0, c0 in reversed(s):
            if t1 - t0 >= window:
                return (c1 - c0) / (t1 - t0)
        t0, c0 = s[0]
        return (c1 - c0) / (t1 - t0) if t1 > t0 else None


class SpeedState:
    """Thread-safe conveyor state; read by the worker every frame."""

    def __init__(self):
        self._lock = threading.Lock()
        self.mode = "fixed"            # "fixed" | "serial" | "encoder"
        self.fixed_value = 0.0         # in `unit`
        self.unit = "mm/s"
        self.scale = 1.0               # applied to the serial speed field
        self.mm_per_count = 0.026
        self.use_abs = True
        self.stale_s = 2.0
        self._raw = None
        self._raw_t = 0.0
        self.serial_ok = False
        self.tracker = PositionTracker()

    def configure(self, **kw):
        with self._lock:
            for k, v in kw.items():
                setattr(self, k, v)

    def push_serial(self, raw_value):
        with self._lock:
            self._raw = float(raw_value)
            self._raw_t = time.monotonic()

    def push_count(self, count, dev_s, rx):
        with self._lock:
            self.tracker.push(float(count), dev_s, rx)

    def latest_count(self):
        with self._lock:
            return self.tracker.last_count

    def position_mm(self, t_mono):
        """Belt position [mm] at host time t (encoder mode), or None."""
        with self._lock:
            c = self.tracker.count_at(t_mono)
            return None if c is None else c * self.mm_per_count

    def encoder_speed_mm_s(self):
        with self._lock:
            r = self.tracker.rate_counts_s()
            return None if r is None else r * self.mm_per_count

    def get(self):
        """Return (speed_m_per_s, valid, text). valid=False means "do not accumulate"."""
        with self._lock:
            f = UNIT_TO_MPS.get(self.unit, 1.0)
            if self.mode == "fixed":
                v = self.fixed_value * f
                return (abs(v) if self.use_abs else v), True, f"fixed {self.fixed_value:g} {self.unit}"
            if self.mode == "encoder":
                tr = self.tracker
                age = time.monotonic() - tr.last_rx
                r = tr.rate_counts_s()
                if tr.last_count is None or r is None:
                    return 0.0, False, "encoder: no data yet"
                if age > self.stale_s:
                    return 0.0, False, f"encoder: STALE ({age:.1f}s old)"
                v = r * self.mm_per_count / 1000.0
                return (abs(v) if self.use_abs else v), True, f"encoder {v * 1000:.1f} mm/s"
            if self._raw is None:
                return 0.0, False, "serial: no value yet"
            age = time.monotonic() - self._raw_t
            if age > self.stale_s:
                return 0.0, False, f"serial: STALE ({age:.1f}s old)"
            v = self._raw * self.scale * f
            return (abs(v) if self.use_abs else v), True, f"serial {self._raw * self.scale:g} {self.unit}"


class SerialSpeedReader(threading.Thread):
    """Reads a serial port in the background and feeds SpeedState."""

    def __init__(self, state, port, baud, regex="", no_terminator=False, csv=True, prefix="D",
                 speed_idx=6, count_idx=9, time_idx=1, send_on_connect=""):
        super().__init__(daemon=True, name="serial-speed")
        self.state, self.port, self.baud = state, port, int(baud)
        self.pattern = re.compile(regex or DEFAULT_REGEX)       # raises re.error on a bad pattern
        self.no_terminator = no_terminator
        self.csv, self.prefix = csv, prefix
        self.speed_idx, self.count_idx, self.time_idx = speed_idx, count_idx, time_idx
        self.send_on_connect = send_on_connect
        self.log = queue.Queue(maxsize=2000)
        self.error = None
        self.connected = False
        self._stop_evt = threading.Event()
        self.bytes_rx = 0
        self.records_ok = 0
        self.records_bad = 0
        self.last_speed_field = None

    def stop(self):
        self._stop_evt.set()

    def _log(self, s):
        try:
            self.log.put_nowait(s)
        except queue.Full:
            pass

    def _handle_csv(self, text, rx):
        if self.prefix and not text.startswith(self.prefix + ","):
            self._log(f"{text!r}   ->  ignored (no '{self.prefix},' prefix)")
            return
        parts = [p.strip() for p in text.split(",")]
        try:
            speed = float(parts[self.speed_idx]) if self.speed_idx >= 0 else None
            count = float(parts[self.count_idx]) if self.count_idx >= 0 else None
            dev_s = float(parts[self.time_idx]) / 1000.0 if self.time_idx >= 0 else None
        except (ValueError, IndexError):
            self.records_bad += 1
            self._log(f"{text!r}   ->  field index/number error")
            return
        self.records_ok += 1
        if speed is not None:
            self.state.push_serial(speed)
            self.last_speed_field = speed
        if count is not None:
            self.state.push_count(count, dev_s, rx)
        self._log(f"{text!r}   ->  speed {speed} count {count}")

    def _process_record(self, rec: bytes):
        if not rec.strip():
            return
        rx = time.monotonic()
        text = rec.decode("latin-1").strip()
        if self.csv:
            self._handle_csv(text, rx)
            return
        m = self.pattern.search(text)
        val = None
        if m:
            try:
                val = float(m.group(1) if m.groups() else m.group(0))
            except (ValueError, IndexError):
                val = None
        if val is None:
            self.records_bad += 1
            self._log(f"{rec!r}   ->  no number")
        else:
            self.records_ok += 1
            self.state.push_serial(val)
            self.last_speed_field = val
            self._log(f"{rec!r}   ->  {val:g}")

    def run(self):
        try:
            import serial
        except ImportError:
            self.error = "pyserial is not installed (pip install pyserial)"
            return
        try:
            ser = serial.Serial(self.port, self.baud, timeout=0.05)
        except Exception as e:
            self.error = f"cannot open {self.port}: {e}"
            return
        self.connected = True
        self.state.serial_ok = True
        self._log(f"--- opened {self.port} @ {self.baud} ---")
        if self.send_on_connect:
            try:
                ser.write(self.send_on_connect.encode("latin-1"))
                self._log(f"--- sent {self.send_on_connect!r} ---")
            except Exception as e:
                self._log(f"--- send failed: {e} ---")
        buf = b""
        try:
            while not self._stop_evt.is_set():
                try:
                    chunk = ser.read(ser.in_waiting or 1)
                except Exception as e:
                    self.error = f"serial read failed: {e}"
                    break
                if not chunk:
                    continue
                if self.no_terminator:
                    time.sleep(0.02)
                    try:
                        chunk += ser.read(ser.in_waiting)
                    except Exception:
                        pass
                    self.bytes_rx += len(chunk)
                    self._process_record(chunk)
                    continue
                self.bytes_rx += len(chunk)
                buf += chunk
                parts = re.split(rb"[\r\n]+", buf)
                buf = parts.pop()
                for rec in parts:
                    self._process_record(rec)
                if len(buf) > 256:
                    self._process_record(buf)
                    buf = b""
        finally:
            self.connected = False
            self.state.serial_ok = False
            try:
                ser.close()
            except Exception:
                pass
            self._log("--- closed ---")


def list_ports():
    try:
        from serial.tools import list_ports as lp
        return [p.device for p in sorted(lp.comports(), key=lambda p: p.device)]
    except Exception:
        return []