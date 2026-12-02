"""Direct zero-PyTorch Feetech STS3215 serial driver & 1-click Home calibration for SO-101."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from jetrua.brain import default_cache_path

SO101_MOTOR_IDS: dict[str, int] = {
    "shoulder_pan": 1,
    "shoulder_lift": 2,
    "elbow_flex": 3,
    "wrist_flex": 4,
    "wrist_roll": 5,
    "gripper": 6,
}

# Upright L-shape pointing straight forward, gripper closed (matches MuJoCo zero / -10 deg jaw).
L_POSE_DEG: dict[str, float] = {
    "shoulder_pan": 0.0,
    "shoulder_lift": 0.0,
    "elbow_flex": 0.0,
    "wrist_flex": 0.0,
    "wrist_roll": 0.0,
    "gripper": -10.0,
}

DEFAULT_BAUDRATE = 1_000_000
BROADCAST_ID = 0xFE
INST_PING = 0x01
INST_READ = 0x02
INST_WRITE = 0x03
INST_SYNC_READ = 0x82
INST_SYNC_WRITE = 0x83

# STS3215 control table (address, byte_length)
STS_CTRL: dict[str, tuple[int, int]] = {
    "Return_Delay_Time": (7, 1),
    "Min_Position_Limit": (9, 2),
    "Max_Position_Limit": (11, 2),
    "Max_Torque_Limit": (16, 2),
    "P_Coefficient": (21, 1),
    "D_Coefficient": (22, 1),
    "I_Coefficient": (23, 1),
    "Protection_Current": (28, 2),
    "Homing_Offset": (31, 2),
    "Operating_Mode": (33, 1),
    "Overload_Torque": (36, 1),
    "Torque_Enable": (40, 1),
    "Acceleration": (41, 1),
    "Goal_Position": (42, 2),
    "Lock": (55, 1),
    "Present_Position": (56, 2),
    "Maximum_Acceleration": (85, 1),
}

_SIGN_BITS: dict[str, int] = {
    "Homing_Offset": 11,
    "Goal_Position": 15,
    "Present_Position": 15,
}

LEROBOT_CALIB_DIR = Path.home() / ".cache" / "huggingface" / "lerobot" / "calibration" / "robots" / "so_follower"


def _encode_sign_mag(value: int, sign_bit: int) -> int:
    mag = min(abs(int(value)), (1 << sign_bit) - 1)
    return ((1 << sign_bit) | mag) if value < 0 else mag


def _decode_sign_mag(raw: int, sign_bit: int) -> int:
    mag = int(raw) & ((1 << sign_bit) - 1)
    return -mag if ((int(raw) >> sign_bit) & 1) else mag


def _checksum(body: bytes | bytearray | list[int]) -> int:
    return (~sum(body) & 0xFF)


def build_packet(servo_id: int, inst: int, params: list[int] | tuple[int, ...] = ()) -> bytes:
    """Build a Feetech Protocol 0 instruction packet with FF FF header and inverted checksum."""
    length = len(params) + 2
    core = [servo_id & 0xFF, length & 0xFF, inst & 0xFF, *(int(p) & 0xFF for p in params)]
    return bytes([0xFF, 0xFF, *core, _checksum(core)])


def _unpack_word(lo: int, hi: int) -> int:
    return (lo & 0xFF) | ((hi & 0xFF) << 8)


def _pack_word(val: int) -> list[int]:
    v = int(val) & 0xFFFF
    return [v & 0xFF, (v >> 8) & 0xFF]


class _SerialTransport:
    """Thin pyserial wrapper imported lazily so unit tests & sim CI need zero extra packages."""

    def __init__(self, port: str, baudrate: int = DEFAULT_BAUDRATE, timeout: float = 0.04) -> None:
        try:
            import serial  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Missing 'pyserial' for USB arm control — install with: pip install -e \".[hw]\"") from exc
        self._ser = serial.Serial(port=port, baudrate=baudrate, bytesize=8, timeout=timeout)
        try:
            self._ser.reset_input_buffer()
        except Exception:
            pass

    def write(self, data: bytes) -> int:
        try:
            self._ser.reset_input_buffer()
        except Exception:
            pass
        return int(self._ser.write(data))

    def read(self, n: int) -> bytes:
        return bytes(self._ser.read(n))

    def close(self) -> None:
        try:
            self._ser.close()
        except Exception:
            pass


def find_existing_calibration_paths() -> tuple[Path, Path | None]:
    """Return (native jetrua calib path, newest HuggingFace lerobot calibration JSON if present)."""
    native = default_cache_path("so101_servo_calib")
    hf: Path | None = None
    if LEROBOT_CALIB_DIR.is_dir():
        cands = sorted(LEROBOT_CALIB_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        hf = cands[0] if cands else None
    return native, hf


def has_any_servo_calibration() -> bool:
    native, hf = find_existing_calibration_paths()
    return native.exists() or (hf is not None and hf.exists())


class FeetechSO101:
    """Zero-PyTorch Feetech STS3215 controller for SO-101 (implements .bus & batch degree I/O)."""

    def __init__(
        self,
        port: str,
        baudrate: int = DEFAULT_BAUDRATE,
        motors: dict[str, int] | None = None,
        transport: Any = None,
        calib_path: str | Path | None = None,
    ) -> None:
        self.port = str(port)
        self.baudrate = int(baudrate)
        self.motors = dict(motors or SO101_MOTOR_IDS)
        self._id_to_name = {mid: name for name, mid in self.motors.items()}
        self._transport_override = transport
        self._ser: Any = None
        self._calib_override = Path(calib_path) if calib_path is not None else None
        self.calibration: dict[str, Any] = {}
        self.calibrated: bool = False
        self.bus = self  # Compatible with existing `.bus.enable_torque()` / `.bus.disable_torque()` callers

    def connect(self, configure: bool = True) -> None:
        if self._ser is None:
            self._ser = self._transport_override if self._transport_override is not None else _SerialTransport(self.port, self.baudrate)
        self.load_calibration()
        if configure:
            self.configure()
        self.disable_torque()

    def disconnect(self) -> None:
        try:
            if self._ser is not None:
                self.disable_torque()
        except Exception:
            pass
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass
            self._ser = None

    def _read_status_packet(self, expected_id: int, timeout_s: float = 0.06) -> tuple[int, bytes]:
        deadline = time.perf_counter() + timeout_s
        buf = bytearray()
        while time.perf_counter() < deadline:
            chunk = self._ser.read(64)
            if chunk:
                buf.extend(chunk)
            while len(buf) >= 6:
                if buf[0] != 0xFF or buf[1] != 0xFF:
                    del buf[0]
                    continue
                pkt_id = buf[2]
                pkt_len = buf[3]
                total = pkt_len + 4
                if pkt_id > 0xFD or pkt_len < 2 or pkt_len > 240:
                    del buf[0]
                    continue
                if len(buf) < total:
                    break
                pkt = bytes(buf[:total])
                del buf[:total]
                if (_checksum(pkt[2:-1]) == pkt[-1]) and pkt_id == expected_id:
                    return pkt[4], pkt[5:-1]
        raise TimeoutError(f"Servo {expected_id} timed out on {self.port}")

    def ping(self, servo_id: int) -> bool:
        self._ser.write(build_packet(servo_id, INST_PING))
        try:
            err, _ = self._read_status_packet(servo_id, timeout_s=0.05)
            return err == 0
        except TimeoutError:
            return False

    def read_reg(self, name: str, reg: str, decode_sign: bool = True) -> int:
        addr, nbytes = STS_CTRL[reg]
        mid = self.motors[name]
        self._ser.write(build_packet(mid, INST_READ, [addr, nbytes]))
        _, data = self._read_status_packet(mid)
        if len(data) < nbytes:
            raise TimeoutError(f"Short read for {name}.{reg}")
        val = data[0] if nbytes == 1 else _unpack_word(data[0], data[1])
        if decode_sign and reg in _SIGN_BITS:
            return _decode_sign_mag(val, _SIGN_BITS[reg])
        return int(val)

    def write_reg(self, name: str, reg: str, value: int, encode_sign: bool = True, wait_ack: bool = False) -> None:
        addr, nbytes = STS_CTRL[reg]
        mid = self.motors[name]
        v = _encode_sign_mag(int(value), _SIGN_BITS[reg]) if (encode_sign and reg in _SIGN_BITS) else int(value)
        payload = [v & 0xFF] if nbytes == 1 else _pack_word(v)
        self._ser.write(build_packet(mid, INST_WRITE, [addr, *payload]))
        if wait_ack:
            try:
                self._read_status_packet(mid, timeout_s=0.03)
            except TimeoutError:
                pass
        else:
            time.sleep(0.001)

    def sync_read_positions_raw(self) -> dict[str, int]:
        addr, nbytes = STS_CTRL["Present_Position"]
        names = list(self.motors)
        ids = [self.motors[n] for n in names]
        self._ser.write(build_packet(BROADCAST_ID, INST_SYNC_READ, [addr, nbytes, *ids]))
        out: dict[str, int] = {}
        bit = _SIGN_BITS["Present_Position"]
        for name, mid in zip(names, ids):
            try:
                _, data = self._read_status_packet(mid, timeout_s=0.04)
                if len(data) >= 2:
                    out[name] = _decode_sign_mag(_unpack_word(data[0], data[1]), bit)
                    continue
            except TimeoutError:
                pass
            out[name] = self.read_reg(name, "Present_Position", decode_sign=True)
        return out

    def sync_write_positions_raw(self, raw_ticks: dict[str, int]) -> None:
        addr, nbytes = STS_CTRL["Goal_Position"]
        bit = _SIGN_BITS["Goal_Position"]
        params: list[int] = [addr, nbytes]
        for name, mid in self.motors.items():
            if name not in raw_ticks:
                continue
            enc = _encode_sign_mag(int(raw_ticks[name]), bit)
            params.extend([mid, *_pack_word(enc)])
        if len(params) > 2:
            self._ser.write(build_packet(BROADCAST_ID, INST_SYNC_WRITE, params))

    def disable_torque(self) -> None:
        for name in self.motors:
            self.write_reg(name, "Torque_Enable", 0, encode_sign=False)
            self.write_reg(name, "Lock", 0, encode_sign=False)

    def enable_torque(self) -> None:
        for name in self.motors:
            self.write_reg(name, "Torque_Enable", 1, encode_sign=False)
            self.write_reg(name, "Lock", 1, encode_sign=False)

    def configure(self) -> None:
        self.disable_torque()
        mode = str(self.calibration.get("mode") or "")
        if mode == "lerobot":
            motors_cal = self.calibration.get("motors") or {}
            for name, cal in motors_cal.items():
                if name in self.motors:
                    self.write_reg(name, "Homing_Offset", int(cal.get("homing_offset", 0)))
                    self.write_reg(name, "Min_Position_Limit", int(cal.get("range_min", 0)), encode_sign=False)
                    self.write_reg(name, "Max_Position_Limit", int(cal.get("range_max", 4095)), encode_sign=False)
        for name in self.motors:
            self.write_reg(name, "Return_Delay_Time", 0, encode_sign=False)
            self.write_reg(name, "Maximum_Acceleration", 254, encode_sign=False)
            self.write_reg(name, "Acceleration", 254, encode_sign=False)
            self.write_reg(name, "Operating_Mode", 0, encode_sign=False)
            self.write_reg(name, "P_Coefficient", 16, encode_sign=False)
            self.write_reg(name, "I_Coefficient", 0, encode_sign=False)
            self.write_reg(name, "D_Coefficient", 32, encode_sign=False)
            if name == "gripper":
                self.write_reg(name, "Max_Torque_Limit", 500, encode_sign=False)
                self.write_reg(name, "Protection_Current", 250, encode_sign=False)
                self.write_reg(name, "Overload_Torque", 25, encode_sign=False)

    def _calib_save_path(self) -> Path:
        return self._calib_override if self._calib_override is not None else default_cache_path("so101_servo_calib")

    def load_calibration(self) -> bool:
        native = self._calib_save_path()
        _, hf = find_existing_calibration_paths()
        if native.exists():
            try:
                data = json.loads(native.read_text())
                if isinstance(data, dict) and isinstance(data.get("zero_ticks"), dict):
                    self.calibration = data
                    self.calibrated = True
                    return True
            except Exception:
                pass
        if hf is not None and hf.exists() and self._calib_override is None:
            try:
                raw_hf = json.loads(hf.read_text())
                if isinstance(raw_hf, dict) and all(j in raw_hf for j in self.motors):
                    self.calibration = {"mode": "lerobot", "motors": raw_hf, "source": str(hf)}
                    self.calibrated = True
                    return True
            except Exception:
                pass
        self.calibration = {}
        self.calibrated = False
        return False

    def calibrate_zero_pose(self, reference_deg: dict[str, float] | None = None) -> dict[str, Any]:
        """1-click calibration: record upright L-pose (jaw closed) -> center STS3215 offsets & save zero ticks."""
        ref = dict(L_POSE_DEG if reference_deg is None else reference_deg)
        self.disable_torque()
        for name in self.motors:
            self.write_reg(name, "Operating_Mode", 0, encode_sign=False)
            self.write_reg(name, "Homing_Offset", 0, encode_sign=True)
            self.write_reg(name, "Min_Position_Limit", 0, encode_sign=False)
            self.write_reg(name, "Max_Position_Limit", 4095, encode_sign=False)
        time.sleep(0.015)

        raw_now = self.sync_read_positions_raw()
        homing_offsets: dict[str, int] = {}
        for name in self.motors:
            target_tick = 2048 + int(round(float(ref.get(name, 0.0)) * 4096.0 / 360.0))
            offset = ((int(raw_now[name]) - target_tick + 2048) % 4096) - 2048
            offset = int(max(-2047, min(2047, offset)))
            homing_offsets[name] = offset
            self.write_reg(name, "Homing_Offset", offset, encode_sign=True)
        time.sleep(0.015)

        centered = self.sync_read_positions_raw()
        zero_ticks = {
            name: int(centered[name]) - int(round(float(ref.get(name, 0.0)) * 4096.0 / 360.0))
            for name in self.motors
        }
        cal = {
            "mode": "jetrua_deg",
            "reference_deg": ref,
            "homing_offsets": homing_offsets,
            "zero_ticks": zero_ticks,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        p = self._calib_save_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(cal, indent=2) + "\n")
        self.calibration = cal
        self.calibrated = True
        return cal

    def _raw_to_deg(self, name: str, raw_tick: int) -> float:
        mode = str(self.calibration.get("mode") or "")
        if mode == "jetrua_deg":
            z0 = float((self.calibration.get("zero_ticks") or {}).get(name, 2048))
            return float((raw_tick - z0) * 360.0 / 4096.0)
        if mode == "lerobot":
            mc = (self.calibration.get("motors") or {}).get(name) or {}
            rmin, rmax = float(mc.get("range_min", 0)), float(mc.get("range_max", 4095))
            if name == "gripper" and rmax > rmin:
                frac = max(0.0, min(1.0, (raw_tick - rmin) / (rmax - rmin)))
                if mc.get("drive_mode"):
                    frac = 1.0 - frac
                return float(-10.0 + frac * 70.0)
            mid = 0.5 * (rmin + rmax)
            return float((raw_tick - mid) * 360.0 / 4095.0)
        return float((raw_tick - 2048) * 360.0 / 4096.0)

    def _deg_to_raw(self, name: str, deg: float) -> int:
        mode = str(self.calibration.get("mode") or "")
        if mode == "jetrua_deg":
            z0 = float((self.calibration.get("zero_ticks") or {}).get(name, 2048))
            tick = int(round(z0 + float(deg) * 4096.0 / 360.0))
            return int(max(0, min(4095, tick)))
        if mode == "lerobot":
            mc = (self.calibration.get("motors") or {}).get(name) or {}
            rmin, rmax = float(mc.get("range_min", 0)), float(mc.get("range_max", 4095))
            if name == "gripper" and rmax > rmin:
                frac = max(0.0, min(1.0, (float(deg) + 10.0) / 70.0))
                if mc.get("drive_mode"):
                    frac = 1.0 - frac
                return int(round(rmin + frac * (rmax - rmin)))
            mid = 0.5 * (rmin + rmax)
            return int(max(round(rmin), min(round(rmax), round(float(deg) * 4095.0 / 360.0 + mid))))
        return int(max(0, min(4095, round(2048.0 + float(deg) * 4096.0 / 360.0))))

    def read_positions_deg(self) -> dict[str, float]:
        raw = self.sync_read_positions_raw()
        return {f"{name}.pos": self._raw_to_deg(name, raw[name]) for name in self.motors}

    def write_positions_deg(self, action: dict[str, float]) -> None:
        raw_out = {
            name: self._deg_to_raw(name, float(action[f"{name}.pos"]))
            for name in self.motors
            if f"{name}.pos" in action
        }
        self.sync_write_positions_raw(raw_out)
