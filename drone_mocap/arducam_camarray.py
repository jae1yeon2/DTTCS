from __future__ import annotations

import threading
import time
import subprocess
import re
from collections import deque
from typing import Optional

import cv2
import numpy as np

from .camera import CamArrayLayout
from .camera_provider import CameraProvider, CameraStatus, FramePacket
from .profiling import StageProfiler


class ArducamCamArrayProvider(CameraProvider):
    """Non-blocking latest-frame provider for a horizontal B0267 combined stream.

    One V4L2 read produces all four views and one shared capture-cycle ID. This
    is useful synchronization evidence, but it is not claimed to be a hardware
    timestamp because OpenCV/V4L2 does not expose one here.
    """

    def __init__(self, config: dict):
        self.config = config
        self.camera_ids = list(config.get("camera_order", ["cam0", "cam1", "cam2", "cam3"]))
        self.layout = CamArrayLayout(
            sensor_width=int(config["sensor_width"]),
            sensor_height=int(config["sensor_height"]),
            camera_count=int(config.get("camera_count", len(self.camera_ids))),
        )
        if len(self.camera_ids) != self.layout.camera_count:
            raise ValueError("camera_order length must match camera_count")
        self._capture: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._latest: dict[str, FramePacket] = {}
        self._statuses = {
            camera_id: CameraStatus(camera_id, width=self.layout.sensor_width, height=self.layout.sensor_height)
            for camera_id in self.camera_ids
        }
        self._cycle_id = 0
        self._capture_times: deque[float] = deque(maxlen=120)
        self._read_failures = 0
        self._provider_error: Optional[str] = None
        self._actual_input_shape: list[int] | None = None
        self._actual_processing_shape: list[int] | None = None
        self._negotiated: dict = {}
        self._control_apply_status: dict = {"requested": {}, "applied": False}
        self._profiler = StageProfiler(
            max_samples=int(config.get("profile_samples", 1000)),
            warmup_samples=int(config.get("profile_warmup", 50)),
        )
        self._monochrome_path = {
            "requested": bool(config.get("prefer_native_monochrome", True)),
            "validated": False,
            "mode": "unknown",
            "channel_max_difference": None,
        }

    def _device_arg(self):
        value = self.config.get("aggregate_device", "/dev/video0")
        if isinstance(value, int):
            return value
        if isinstance(value, str) and value.isdigit():
            return int(value)
        return value

    def _open(self) -> cv2.VideoCapture:
        capture = cv2.VideoCapture(self._device_arg(), cv2.CAP_V4L2)
        # Negotiate native 8-bit monochrome before dimensions/FPS. Leaving the
        # B0267 at its Y16 default makes OpenCV expand each 5120x800 frame into
        # three equal BGR channels, wasting capture bandwidth and memory copies.
        pixel_format = self.config.get("pixel_format")
        if pixel_format:
            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*str(pixel_format)[:4]))
        if not bool(self.config.get("convert_rgb", False)):
            capture.set(cv2.CAP_PROP_CONVERT_RGB, 0)
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.layout.aggregate_width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.layout.sensor_height)
        capture.set(cv2.CAP_PROP_FPS, float(self.config.get("target_fps", 30)))
        # Two CSI buffers allow the driver to fill the next frame while this
        # one is dequeued. One buffer halves measured B0267 throughput. The
        # application still publishes only ONE latest synchronized frame set.
        capture.set(cv2.CAP_PROP_BUFFERSIZE, int(self.config.get("capture_buffers", 2)))
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"cannot open aggregate camera device {self._device_arg()}")
        return capture

    def _apply_configured_controls(self) -> None:
        controls = dict(self.config.get("v4l2_controls") or {})
        self._control_apply_status = {"requested": controls, "applied": False}
        if not controls:
            return
        device = self._device_arg()
        device_path = f"/dev/video{device}" if isinstance(device, int) else str(device)
        assignment = ",".join(f"{name}={value}" for name, value in controls.items())
        try:
            result = subprocess.run(
                ["/usr/bin/v4l2-ctl", "-d", device_path, "--set-ctrl", assignment],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            self._control_apply_status = {
                "requested": controls,
                "applied": result.returncode == 0,
                "returncode": result.returncode,
                "error": result.stderr.strip() or None,
            }
            if result.returncode == 0:
                actual = self._read_controls(device_path, controls)
                self._control_apply_status["actual"] = actual
                self._control_apply_status["verified"] = bool(actual) and all(
                    actual.get(name) == int(value) for name, value in controls.items()
                )
        except (OSError, subprocess.SubprocessError) as exc:
            self._control_apply_status = {
                "requested": controls,
                "applied": False,
                "error": str(exc),
            }

    @staticmethod
    def _read_controls(device_path: str, requested: dict[str, int]) -> dict[str, int]:
        if not requested:
            return {}
        try:
            result = subprocess.run(
                ["/usr/bin/v4l2-ctl", "-d", device_path, "--get-ctrl", ",".join(requested)],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            if result.returncode != 0:
                return {}
            actual: dict[str, int] = {}
            for name, value in re.findall(r"(?m)^\s*([A-Za-z0-9_]+)\s*:\s*(-?\d+)\s*$", result.stdout):
                actual[name] = int(value)
            return actual
        except (OSError, subprocess.SubprocessError):
            return {}

    def set_v4l2_controls(self, controls: dict[str, int]) -> dict:
        current = dict(self.config.get("v4l2_controls") or {})
        current.update(controls)
        self.config["v4l2_controls"] = current
        self._apply_configured_controls()
        return dict(self._control_apply_status)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._capture = self._open()
        fourcc_value = int(self._capture.get(cv2.CAP_PROP_FOURCC))
        self._negotiated = {
            "width": int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps_reported": float(self._capture.get(cv2.CAP_PROP_FPS)),
            "fourcc": "".join(chr((fourcc_value >> (8 * i)) & 0xFF) for i in range(4)).rstrip("\x00"),
            "convert_rgb": bool(self.config.get("convert_rgb", False)),
            "target_fps": float(self.config.get("target_fps", 30)),
            "capture_buffers": int(self.config.get("capture_buffers", 2)),
            "latest_frame_sets": 1,
        }
        self._provider_error = None
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._capture_loop, name="arducam-capture", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=3.0)
        if self._capture:
            self._capture.release()
        self._capture = None
        with self._lock:
            for status in self._statuses.values():
                status.connected = False

    def _capture_loop(self) -> None:
        assert self._capture is not None
        controls_applied_after_stream_start = False
        while not self._stop_event.is_set():
            total_started = time.perf_counter()
            capture_started = time.perf_counter()
            ok, aggregate = self._capture.read()
            self._profiler.add_ms("T_capture", (time.perf_counter() - capture_started) * 1000.0)
            monotonic = time.monotonic()
            unix_time = time.time()
            if not ok or aggregate is None:
                self._read_failures += 1
                self._provider_error = "V4L2 read failed"
                time.sleep(0.01)
                continue
            if not controls_applied_after_stream_start:
                # This driver restores its default exposure when streaming begins,
                # so configured V4L2 controls must be applied after the first read.
                self._apply_configured_controls()
                controls_applied_after_stream_start = True
            try:
                self._actual_input_shape = list(aggregate.shape)
                format_started = time.perf_counter()
                processing_aggregate = aggregate
                if aggregate.ndim == 3 and aggregate.shape[2] >= 3 and self._monochrome_path["requested"]:
                    if not self._monochrome_path["validated"]:
                        sample = aggregate[::16, ::16, :3].astype(np.int16, copy=False)
                        difference = int(max(np.abs(sample[..., 0] - sample[..., 1]).max(), np.abs(sample[..., 0] - sample[..., 2]).max()))
                        self._monochrome_path.update(
                            validated=True,
                            channel_max_difference=difference,
                            mode="channel0_view" if difference <= int(self.config.get("monochrome_channel_tolerance", 1)) else "bgr_to_gray",
                        )
                    if self._monochrome_path["mode"] == "channel0_view":
                        processing_aggregate = aggregate[..., 0]
                    else:
                        processing_aggregate = cv2.cvtColor(aggregate, cv2.COLOR_BGR2GRAY)
                elif aggregate.ndim == 2:
                    self._monochrome_path.update(validated=True, mode="native_gray", channel_max_difference=0)
                self._actual_processing_shape = list(processing_aggregate.shape)
                self._profiler.add_ms("T_format_convert", (time.perf_counter() - format_started) * 1000.0)
                split_started = time.perf_counter()
                frames = self.layout.split(processing_aggregate)
                self._profiler.add_ms("T_camarray_split", (time.perf_counter() - split_started) * 1000.0)
            except ValueError as exc:
                self._provider_error = str(exc)
                self._read_failures += 1
                time.sleep(0.02)
                continue
            self._cycle_id += 1
            self._capture_times.append(monotonic)
            measured_fps = 0.0
            if len(self._capture_times) >= 2:
                elapsed = self._capture_times[-1] - self._capture_times[0]
                measured_fps = (len(self._capture_times) - 1) / elapsed if elapsed > 0 else 0.0
            publish_started = time.perf_counter()
            with self._lock:
                for camera_id, frame in zip(self.camera_ids, frames):
                    packet = FramePacket(camera_id, frame, self._cycle_id, self._cycle_id, monotonic, unix_time)
                    self._latest[camera_id] = packet
                    status = self._statuses[camera_id]
                    status.connected = True
                    status.frame_id = packet.frame_id
                    status.capture_cycle_id = packet.capture_cycle_id
                    status.timestamp_unix_s = packet.timestamp_unix_s
                    status.fps = measured_fps
                    status.error = None
            self._profiler.add_ms("T_capture_publish", (time.perf_counter() - publish_started) * 1000.0)
            self._profiler.add_ms("T_capture_total", (time.perf_counter() - total_started) * 1000.0)
            self._provider_error = None

    def get_latest_frame(self, camera_id: str) -> Optional[FramePacket]:
        with self._lock:
            packet = self._latest.get(camera_id)
            if packet is None:
                return None
            return FramePacket(**packet.__dict__)

    def get_latest_frame_set(self) -> dict[str, FramePacket]:
        with self._lock:
            return {
                camera_id: FramePacket(**packet.__dict__)
                for camera_id, packet in self._latest.items()
            }

    def get_status(self) -> dict:
        with self._lock:
            cameras = {key: value.to_dict() for key, value in self._statuses.items()}
            cycle_ids = [item["capture_cycle_id"] for item in cameras.values() if item["connected"]]
            timestamps = [item["timestamp_unix_s"] for item in cameras.values() if item["connected"]]
        same_cycle = len(cycle_ids) == self.layout.camera_count and len(set(cycle_ids)) == 1
        skew_ms = (max(timestamps) - min(timestamps)) * 1000.0 if len(timestamps) > 1 else None
        return {
            "provider": "ArducamCamArrayProvider",
            "device": str(self._device_arg()),
            "input_shape_expected": [self.layout.sensor_height, self.layout.aggregate_width],
            "input_shape_actual": self._actual_input_shape,
            "processing_shape_actual": self._actual_processing_shape,
            "monochrome_path": dict(self._monochrome_path),
            "negotiated": dict(self._negotiated),
            "v4l2_controls": dict(self._control_apply_status),
            "camera_order": self.camera_ids,
            "layout": self.config.get("layout", "horizontal_linear"),
            "cameras": cameras,
            "capture_read_failures": self._read_failures,
            "latest_frame_queue_depth": 1,
            "profiling": self._profiler.summary(),
            "frame_drop_measurement": "not exposed by OpenCV/V4L2; read failures counted separately",
            "error": self._provider_error,
            "sync": {
                "same_capture_cycle": same_cycle,
                "max_software_timestamp_skew_ms": skew_ms,
                "basis": "one combined-frame read; no per-sensor hardware timestamps exposed",
                "hardware_sync_verified": False,
            },
        }

    def get_camera_count(self) -> int:
        return self.layout.camera_count
