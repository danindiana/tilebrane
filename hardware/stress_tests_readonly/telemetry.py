#!/usr/bin/env python3
"""Lock-free kernel sysfs/hwmon telemetry monitor for Tenstorrent Grayskull cards.

Hardened per audit1 (#13-#15) and audit2 (#2, #4, #15, #21):
  - Numerical sorting of device IDs
  - Fail-closed start(): raises if any device lacks a readable temperature
  - Runtime consecutive-None fault detection (trips after max_consecutive_none)
  - Soft thermal guard on watched devices + ALWAYS-ON hard limit (default 75.0 C) on ALL devices
  - Strict verify_device_mapping(devs): rejects swapped OR unknown card types
  - Sampling-health diagnostics (effective_hz, max_gap_s)
  - Optional out-of-process sampler (ProcessTelemetryRecorder) immune to Python GIL starvation
"""

from __future__ import annotations

import csv
import glob
import multiprocessing as mp
import os
import signal
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set


@dataclass
class DeviceTelemetryPaths:
    device_id: int
    card_type: str
    sysfs_dir: Path
    hwmon_dir: Optional[Path]


def _read_int(path: Optional[Path]) -> Optional[int]:
    if path is None or not path.exists():
        return None
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def _read_str(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return "unknown"


def discover_devices() -> List[DeviceTelemetryPaths]:
    devices: List[DeviceTelemetryPaths] = []
    for entry in glob.glob("/sys/class/tenstorrent/tenstorrent!*"):
        p = Path(entry)
        try:
            dev_id = int(p.name.split("!")[-1])
        except ValueError:
            continue
        card_type = _read_str(p / "tt_card_type")
        hwmons = sorted((p / "device" / "hwmon").glob("hwmon*"))
        hwmon_dir = hwmons[0] if hwmons else None
        devices.append(
            DeviceTelemetryPaths(
                device_id=dev_id,
                card_type=card_type,
                sysfs_dir=p,
                hwmon_dir=hwmon_dir,
            )
        )
    devices.sort(key=lambda d: d.device_id)
    return devices


def verify_device_mapping(devs: Dict[int, object]) -> Dict[int, str]:
    """Verify sysfs device enumeration matches live ttnn core grids (audit1 #15, audit2 #21)."""
    expected_cores = {"e150": 108, "e75": 88}
    sys_devs = {d.device_id: d.card_type for d in discover_devices()}
    verified: Dict[int, str] = {}
    for dev_id, dev in devs.items():
        ct = sys_devs.get(dev_id, "unknown")
        if ct not in expected_cores:
            raise RuntimeError(
                f"Unknown card_type '{ct}' on device_id={dev_id}; expected one of {sorted(expected_cores)}."
            )
        grid = dev.compute_with_storage_grid_size()
        cores = int(grid.x) * int(grid.y)
        exp = expected_cores[ct]
        if cores != exp:
            raise RuntimeError(
                f"Device mapping mismatch on device_id={dev_id}: sysfs reports '{ct}' "
                f"(expected {exp} worker cores) but ttnn grid is {grid.x}x{grid.y} ({cores} cores)."
            )
        verified[dev_id] = ct
    return verified


def sample_device(dev: DeviceTelemetryPaths) -> Dict[str, Optional[float]]:
    temp_mc = _read_int(dev.hwmon_dir / "temp1_input" if dev.hwmon_dir else None)
    power_uw = _read_int(dev.hwmon_dir / "power1_input" if dev.hwmon_dir else None)
    curr_ma = _read_int(dev.hwmon_dir / "curr1_input" if dev.hwmon_dir else None)
    vcore_mv = _read_int(dev.hwmon_dir / "in0_input" if dev.hwmon_dir else None)
    aiclk_mhz = _read_int(dev.sysfs_dir / "tt_aiclk")
    return {
        "device_id": dev.device_id,
        "card_type": dev.card_type,
        "temp_c": round(temp_mc / 1000.0, 3) if temp_mc is not None else None,
        "power_w": round(power_uw / 1_000_000.0, 3) if power_uw is not None else None,
        "current_a": round(curr_ma / 1000.0, 3) if curr_ma is not None else None,
        "vcore_v": round(vcore_mv / 1000.0, 4) if vcore_mv is not None else None,
        "aiclk_mhz": float(aiclk_mhz) if aiclk_mhz is not None else None,
    }


def compute_sampling_health(rows: List[Dict[str, object]]) -> Dict[str, object]:
    """Compute effective sample rate and worst inter-sample gap (audit2 #2)."""
    if not rows:
        return {"samples": 0, "effective_hz": 0.0, "max_gap_s": None}
    dev0 = rows[0]["device_id"]
    ts = sorted(float(r["elapsed_s"]) for r in rows if r["device_id"] == dev0)
    if len(ts) < 2:
        return {"samples": len(ts), "effective_hz": 0.0, "max_gap_s": None}
    span = max(ts[-1] - ts[0], 1e-9)
    gaps = [b - a for a, b in zip(ts, ts[1:])]
    return {
        "samples": len(ts),
        "span_s": round(span, 3),
        "effective_hz": round(len(ts) / span, 2),
        "max_gap_s": round(max(gaps), 3),
    }


class TelemetryRecorder:
    """Background 4Hz sysfs/hwmon sampler with soft watched limit + hard all-card limit."""

    def __init__(
        self,
        csv_path: Path,
        interval_s: float = 0.25,
        thermal_limit_c: float = 72.0,
        hard_limit_c: float = 75.0,
        max_consecutive_none: int = 8,
        hard_exit_grace_s: float = 20.0,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.interval_s = interval_s
        self.thermal_limit_c = thermal_limit_c
        self.hard_limit_c = hard_limit_c
        self.max_consecutive_none = max_consecutive_none
        self.hard_exit_grace_s = hard_exit_grace_s
        self.devices = discover_devices()
        self._watch_ids: Set[int] = {d.device_id for d in self.devices}
        self._phase = "init"
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thermal_tripped = threading.Event()
        self._trip_reason: Optional[str] = None
        self._trip_time: Optional[float] = None
        self._sigint_sent = False
        self._t0 = time.monotonic()
        self._rows: List[Dict[str, object]] = []
        self._none_streak: Dict[int, int] = {d.device_id: 0 for d in self.devices}
        self._thread: Optional[threading.Thread] = None

    @property
    def thermal_tripped(self) -> bool:
        return self._thermal_tripped.is_set()

    @property
    def trip_reason(self) -> Optional[str]:
        return self._trip_reason

    def now_elapsed(self) -> float:
        return round(time.monotonic() - self._t0, 3)

    def snapshot_rows(self) -> List[Dict[str, object]]:
        with self._lock:
            return list(self._rows)

    def sampling_health(self) -> Dict[str, object]:
        return compute_sampling_health(self.snapshot_rows())

    def set_phase(self, phase: str) -> None:
        with self._lock:
            self._phase = phase

    def set_watch_devices(self, device_ids: Optional[Iterable[int]]) -> None:
        """Set devices subject to the soft limit. Hard limit remains active on ALL devices."""
        with self._lock:
            if device_ids is None:
                self._watch_ids = {d.device_id for d in self.devices}
            else:
                self._watch_ids = set(device_ids)

    def current_temps(self) -> Dict[int, float]:
        out: Dict[int, float] = {}
        for dev in self.devices:
            s = sample_device(dev)
            if s["temp_c"] is not None:
                out[dev.device_id] = float(s["temp_c"])
        return out

    def start(self) -> None:
        if not self.devices:
            raise RuntimeError("No Tenstorrent devices found in sysfs; refusing to run without thermal guard.")
        for dev in self.devices:
            s = sample_device(dev)
            if s["temp_c"] is None:
                raise RuntimeError(
                    f"Device {dev.device_id} ({dev.card_type}): hwmon temperature unreadable at start; "
                    "refusing to run fail-open."
                )
        self._t0 = time.monotonic()
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _trip(self, reason: str) -> None:
        if not self._thermal_tripped.is_set():
            self._trip_reason = reason
            self._trip_time = time.monotonic()
            self._thermal_tripped.set()

    def _run(self) -> None:
        while not self._stop_evt.is_set():
            elapsed = round(time.monotonic() - self._t0, 3)
            with self._lock:
                phase = self._phase
                watch_ids = set(self._watch_ids)

            batch_rows: List[Dict[str, object]] = []
            for dev in self.devices:
                s = sample_device(dev)
                batch_rows.append({"elapsed_s": elapsed, "phase": phase, **s})
                temp = s["temp_c"]
                if temp is None:
                    self._none_streak[dev.device_id] = self._none_streak.get(dev.device_id, 0) + 1
                    if self._none_streak[dev.device_id] >= self.max_consecutive_none:
                        self._trip(
                            f"Device {dev.device_id} ({dev.card_type}) lost hwmon temperature for "
                            f"{self._none_streak[dev.device_id]} consecutive samples (fail-closed trip)"
                        )
                else:
                    self._none_streak[dev.device_id] = 0
                    if temp >= self.hard_limit_c:
                        self._trip(
                            f"HARD LIMIT: Device {dev.device_id} ({dev.card_type}) reached {temp:.1f} C >= {self.hard_limit_c:.1f} C"
                        )
                    elif dev.device_id in watch_ids and temp >= self.thermal_limit_c:
                        self._trip(
                            f"Device {dev.device_id} ({dev.card_type}) reached {temp:.1f} C >= {self.thermal_limit_c:.1f} C"
                        )

            with self._lock:
                self._rows.extend(batch_rows)

            if (
                self._thermal_tripped.is_set()
                and not self._sigint_sent
                and self._trip_time is not None
                and self.hard_exit_grace_s > 0
                and (time.monotonic() - self._trip_time) >= self.hard_exit_grace_s
            ):
                self._sigint_sent = True
                os.kill(os.getpid(), signal.SIGINT)

            self._stop_evt.wait(self.interval_s)

    def stop_and_save(self) -> List[Dict[str, object]]:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        rows = self.snapshot_rows()
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "elapsed_s",
            "phase",
            "device_id",
            "card_type",
            "temp_c",
            "power_w",
            "current_a",
            "vcore_v",
            "aiclk_mhz",
        ]
        with self.csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        return rows


def _proc_sampler_main(
    parent_pid: int,
    csv_path_str: str,
    interval_s: float,
    soft_limit_val,
    hard_limit_c: float,
    max_none: int,
    grace_s: float,
    stop_evt,
    tripped_evt,
    trip_msg_q,
    phase_q,
    watch_q,
    t0_mono: float,
) -> None:
    """Out-of-process telemetry loop (immune to parent GIL starvation, audit2 #2/#15)."""
    devs = discover_devices()
    watch_ids = {d.device_id for d in devs}
    phase = "init"
    none_streak = {d.device_id: 0 for d in devs}
    trip_time: Optional[float] = None
    sigint_sent = False
    csv_path = Path(csv_path_str)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["elapsed_s", "phase", "device_id", "card_type", "temp_c", "power_w", "current_a", "vcore_v", "aiclk_mhz"]
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        while not stop_evt.is_set():
            while not phase_q.empty():
                try:
                    phase = phase_q.get_nowait()
                except Exception:
                    break
            while not watch_q.empty():
                try:
                    w = watch_q.get_nowait()
                    watch_ids = {d.device_id for d in devs} if w is None else set(w)
                except Exception:
                    break
            elapsed = round(time.monotonic() - t0_mono, 3)
            soft_lim = float(soft_limit_val.value)
            for dev in devs:
                s = sample_device(dev)
                writer.writerow({"elapsed_s": elapsed, "phase": phase, **s})
                temp = s["temp_c"]
                reason = None
                if temp is None:
                    none_streak[dev.device_id] += 1
                    if none_streak[dev.device_id] >= max_none:
                        reason = f"Device {dev.device_id} ({dev.card_type}) lost hwmon temperature for {none_streak[dev.device_id]} consecutive samples (fail-closed)"
                else:
                    none_streak[dev.device_id] = 0
                    if temp >= hard_limit_c:
                        reason = f"HARD LIMIT: Device {dev.device_id} ({dev.card_type}) reached {temp:.1f} C >= {hard_limit_c:.1f} C"
                    elif dev.device_id in watch_ids and temp >= soft_lim:
                        reason = f"Device {dev.device_id} ({dev.card_type}) reached {temp:.1f} C >= {soft_lim:.1f} C"
                if reason and not tripped_evt.is_set():
                    trip_time = time.monotonic()
                    tripped_evt.set()
                    try:
                        trip_msg_q.put_nowait((reason, trip_time))
                    except Exception:
                        pass
            f.flush()
            if tripped_evt.is_set() and trip_time is not None and grace_s > 0:
                since = time.monotonic() - trip_time
                if since >= grace_s and not sigint_sent:
                    sigint_sent = True
                    try:
                        os.kill(parent_pid, signal.SIGINT)
                    except ProcessLookupError:
                        break
                elif since >= grace_s * 2.0:
                    try:
                        os.kill(parent_pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    break
            stop_evt.wait(interval_s)


class ProcessTelemetryRecorder:
    """Drop-in out-of-process telemetry recorder (zero GIL starvation + external kill watchdog)."""

    def __init__(
        self,
        csv_path: Path,
        interval_s: float = 0.25,
        thermal_limit_c: float = 72.0,
        hard_limit_c: float = 75.0,
        max_consecutive_none: int = 8,
        hard_exit_grace_s: float = 20.0,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.interval_s = interval_s
        self.hard_limit_c = hard_limit_c
        self.max_consecutive_none = max_consecutive_none
        self.hard_exit_grace_s = hard_exit_grace_s
        self.devices = discover_devices()
        self._ctx = mp.get_context("spawn")
        self._soft_limit = self._ctx.Value("d", float(thermal_limit_c))
        self._stop_evt = self._ctx.Event()
        self._tripped_evt = self._ctx.Event()
        self._trip_msg_q = self._ctx.Queue()
        self._phase_q = self._ctx.Queue()
        self._watch_q = self._ctx.Queue()
        self._trip_reason: Optional[str] = None
        self._trip_time: Optional[float] = None
        self._t0 = time.monotonic()
        self._proc: Optional[mp.Process] = None

    @property
    def thermal_limit_c(self) -> float:
        return float(self._soft_limit.value)

    @thermal_limit_c.setter
    def thermal_limit_c(self, val: float) -> None:
        self._soft_limit.value = float(val)

    @property
    def thermal_tripped(self) -> bool:
        if self._tripped_evt.is_set() and self._trip_reason is None:
            try:
                self._trip_reason, self._trip_time = self._trip_msg_q.get_nowait()
            except Exception:
                pass
        return self._tripped_evt.is_set()

    @property
    def trip_reason(self) -> Optional[str]:
        _ = self.thermal_tripped
        return self._trip_reason

    def now_elapsed(self) -> float:
        return round(time.monotonic() - self._t0, 3)

    def set_phase(self, phase: str) -> None:
        self._phase_q.put(phase)

    def set_watch_devices(self, device_ids: Optional[Iterable[int]]) -> None:
        self._watch_q.put(None if device_ids is None else list(device_ids))

    def current_temps(self) -> Dict[int, float]:
        out: Dict[int, float] = {}
        for dev in self.devices:
            s = sample_device(dev)
            if s["temp_c"] is not None:
                out[dev.device_id] = float(s["temp_c"])
        return out

    def start(self) -> None:
        if not self.devices:
            raise RuntimeError("No Tenstorrent devices found in sysfs; refusing to run without thermal guard.")
        for dev in self.devices:
            if sample_device(dev)["temp_c"] is None:
                raise RuntimeError(f"Device {dev.device_id} ({dev.card_type}): hwmon temperature unreadable at start.")
        self._t0 = time.monotonic()
        self._stop_evt.clear()
        self._proc = self._ctx.Process(
            target=_proc_sampler_main,
            args=(
                os.getpid(),
                str(self.csv_path),
                self.interval_s,
                self._soft_limit,
                self.hard_limit_c,
                self.max_consecutive_none,
                self.hard_exit_grace_s,
                self._stop_evt,
                self._tripped_evt,
                self._trip_msg_q,
                self._phase_q,
                self._watch_q,
                self._t0,
            ),
            daemon=True,
        )
        self._proc.start()

    def snapshot_rows(self) -> List[Dict[str, object]]:
        if not self.csv_path.exists():
            return []
        rows: List[Dict[str, object]] = []
        with self.csv_path.open() as f:
            for r in csv.DictReader(f):
                try:
                    rows.append(
                        {
                            "elapsed_s": float(r["elapsed_s"]),
                            "phase": r["phase"],
                            "device_id": int(r["device_id"]),
                            "card_type": r["card_type"],
                            "temp_c": float(r["temp_c"]) if r["temp_c"] != "" else None,
                            "power_w": float(r["power_w"]) if r["power_w"] != "" else None,
                            "current_a": float(r["current_a"]) if r["current_a"] != "" else None,
                            "vcore_v": float(r["vcore_v"]) if r["vcore_v"] != "" else None,
                            "aiclk_mhz": float(r["aiclk_mhz"]) if r["aiclk_mhz"] != "" else None,
                        }
                    )
                except (ValueError, KeyError):
                    continue
        return rows

    def sampling_health(self) -> Dict[str, object]:
        return compute_sampling_health(self.snapshot_rows())

    def stop_and_save(self) -> List[Dict[str, object]]:
        self._stop_evt.set()
        if self._proc is not None:
            self._proc.join(timeout=5.0)
            if self._proc.is_alive():
                self._proc.terminate()
        _ = self.thermal_tripped
        return self.snapshot_rows()


if __name__ == "__main__":
    for d in discover_devices():
        print(sample_device(d))
