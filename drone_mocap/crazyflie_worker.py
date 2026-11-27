from __future__ import annotations

import argparse
import json
import os
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from .paths import PROJECT_ROOT
from .transport import configured_uri
from .active_marker_model import ActiveMarkerConfigError, ActiveMarkerModel
from .crazyflie_link import CrazyflieLink
from .flight import FlightSimulation, SafetyGate, SafetyInputs
from .flight_recorder import FlightExperimentRecorder
from .flight_session import FlightSessionController
from .pose_ipc import LatestPoseReceiver
from .trajectory import FlightVolume, PRESET_NAMES, TrajectoryLimits, generate_preset, generate_spline, validate_trajectory


class WorkerState:
    def __init__(self, config_path: str | Path | None = None):
        path = Path(config_path or PROJECT_ROOT / "config" / "default.yaml")
        self.config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        cf = self.config.get("crazyflie", {})
        safety = cf.get("safety", {})
        volume = safety.get("flight_volume_m", {})
        limits = safety.get("trajectory_limits", {})
        self.volume = FlightVolume(**{key: value for key, value in volume.items() if key in FlightVolume.__dataclass_fields__})
        self.limits = TrajectoryLimits(**{key: value for key, value in limits.items() if key in TrajectoryLimits.__dataclass_fields__})
        self.gate = SafetyGate(float(safety.get("max_pose_age_s", 0.15)))
        pose_ipc = cf.get("pose_ipc", {})
        self.pose_receiver = LatestPoseReceiver(
            str(pose_ipc.get("host", "127.0.0.1")),
            int(pose_ipc.get("port", 8091)),
        )
        self.minimum_pose_rate_hz = float(safety.get("minimum_pose_rate_hz", 10.0))
        self.minimum_valid_ratio = float(safety.get("minimum_recent_valid_ratio", 0.8))
        self.link = CrazyflieLink(
            cache_directory=str(PROJECT_ROOT / "artifacts" / "cflib-cache"),
            battery_policy=safety.get("battery", {}),
            # Do not start PARAM reads while cflib is finishing BLE TOC setup.
            # Marker writes use bounded direct transactions when requested.
            runtime_parameter_readback=False,
        )
        self.flight_controller = FlightSessionController(self.link, self.pose_receiver)
        recording = cf.get("flight_recording", {})
        recording_directory = Path(recording.get("directory", "flight_recordings"))
        if not recording_directory.is_absolute():
            recording_directory = PROJECT_ROOT / recording_directory
        self.experiment_recorder = FlightExperimentRecorder(recording_directory, self._experiment_snapshot)
        sim = cf.get("simulation", {})
        self.simulation = FlightSimulation(float(sim.get("lag_s", 0.22)), float(sim.get("noise_std_m", 0.002)))
        self.plan = None
        self.validation = None
        self.lock = threading.RLock()
        marker_path = PROJECT_ROOT / str(cf.get("active_marker_config", "config/active_marker.yaml"))
        try:
            ActiveMarkerModel.load_verified(marker_path)
            self.marker_verified = True
            self.marker_reason = None
        except ActiveMarkerConfigError as exc:
            self.marker_verified = False
            self.marker_reason = str(exc)

    def safety_inputs(
        self,
        *,
        simulation: bool = False,
        link_status: dict | None = None,
        pose_status: dict | None = None,
        latest_pose=None,
    ) -> SafetyInputs:
        cf = self.config.get("crazyflie", {})
        flight_frame = cf.get("flight_frame", {})
        live = cf.get("active_marker", {})
        status = link_status or self.link.status()
        battery = status.get("battery", {})
        pose_status = pose_status or self.pose_receiver.status()
        if latest_pose is None:
            latest_pose = self.pose_receiver.latest()
        pose_age = None if latest_pose is None else latest_pose.age_s()
        checks = status.get("checks", {})
        return SafetyInputs(
            radio_connected=bool(status["connected"]),
            battery_ready=bool(battery.get("flight_start_allowed", False)),
            battery_reason=str(battery.get("reason") or "fresh battery telemetry is unavailable"),
            active_marker_config_verified=self.marker_verified,
            live_tracking_enabled=bool(live.get("live_enabled", False)),
            pose_valid=bool(latest_pose and latest_pose.valid),
            pose_age_s=pose_age,
            pose_rate_hz=float(pose_status.get("recent_rate_hz", 0.0)),
            minimum_pose_rate_hz=self.minimum_pose_rate_hz,
            recent_valid_ratio=float(pose_status.get("recent_valid_ratio", 0.0)),
            minimum_valid_ratio=self.minimum_valid_ratio,
            ble_link_acceptable=bool(status.get("connected") and checks.get("crtp_echo")),
            compatibility_contract_verified=bool(checks.get("compatibility_contract", False)),
            # This remains false until firmware log variables have been read
            # and the external-measurement convergence check is implemented.
            estimator_ready=False,
            flight_frame_verified=bool(flight_frame.get("verified", False)),
            external_pose_enabled=bool(cf.get("send_external_pose", False)),
            command_output_enabled=bool(cf.get("send_setpoints", False)),
            trajectory_valid=bool(self.validation and self.validation.valid),
            hardware_validation_complete=bool(cf.get("hardware_validation_complete", False)),
            simulation=simulation,
        )

    @staticmethod
    def _value(values: dict, key: str):
        value = values.get(key)
        try:
            return None if value is None else float(value)
        except (TypeError, ValueError):
            return value

    def _experiment_snapshot(self, now: float) -> dict:
        link = self.link.status()
        pose_status = self.pose_receiver.status()
        pose = self.pose_receiver.latest()
        inputs = self.safety_inputs(link_status=link, pose_status=pose_status, latest_pose=pose)
        external_gate = self.gate.external_pose(inputs)
        takeoff_gate = self.gate.takeoff(inputs)
        trajectory_gate = self.gate.trajectory(inputs)
        telemetry = link.get("telemetry", {})
        desired = [None, None, None]
        desired_yaw = None
        if self.plan is not None and self.experiment_recorder.started_monotonic is not None:
            sample = self.plan.sample_at(max(0.0, now - self.experiment_recorder.started_monotonic))
            desired = list(sample.get("position_m") or desired)
            desired_yaw = sample.get("yaw_deg")
        position = [None, None, None] if pose is None else pose.position_m.tolist()
        quaternion = [None, None, None, None] if pose is None else pose.quaternion_xyzw.tolist()
        return {
            "desired_x_m": desired[0], "desired_y_m": desired[1], "desired_z_m": desired[2],
            "desired_yaw_deg": desired_yaw,
            "mocap_valid": int(bool(pose and pose.valid)),
            "mocap_age_s": None if pose is None else round(pose.age_s(now), 6),
            "mocap_x_m": position[0], "mocap_y_m": position[1], "mocap_z_m": position[2],
            "mocap_qx": quaternion[0], "mocap_qy": quaternion[1],
            "mocap_qz": quaternion[2], "mocap_qw": quaternion[3],
            "visible_cameras": 0 if pose is None else pose.visible_cameras,
            "pose_rate_hz": pose_status.get("recent_rate_hz", 0.0),
            "pose_valid_ratio": pose_status.get("recent_valid_ratio", 0.0),
            "cf_vbat_v": self._value(telemetry, "pm.vbat"),
            "cf_power_state": telemetry.get("pm.state"),
            "cf_x_m": self._value(telemetry, "stateEstimate.x"),
            "cf_y_m": self._value(telemetry, "stateEstimate.y"),
            "cf_z_m": self._value(telemetry, "stateEstimate.z"),
            "cf_roll_deg": self._value(telemetry, "stabilizer.roll"),
            "cf_pitch_deg": self._value(telemetry, "stabilizer.pitch"),
            "cf_yaw_deg": self._value(telemetry, "stabilizer.yaw"),
            "link_connected": int(bool(link.get("connected"))),
            "link_transport": link.get("transport"),
            "link_latency_ms": link.get("latency_p95_ms"),
            "external_pose_gate": int(external_gate.allowed),
            "takeoff_gate": int(takeoff_gate.allowed),
            "trajectory_gate": int(trajectory_gate.allowed),
        }

    def preflight(self, link: dict | None = None, pose_status: dict | None = None, pose=None) -> dict:
        link = link or self.link.status()
        pose_status = pose_status or self.pose_receiver.status()
        if pose is None:
            pose = self.pose_receiver.latest()
        inputs = self.safety_inputs(link_status=link, pose_status=pose_status, latest_pose=pose)
        return {
            "ready_for_motor_output": self.gate.takeoff(inputs).allowed,
            "recording_ready": not self.experiment_recorder.recording,
            "checks": {
                "link": bool(link.get("connected")),
                "battery": inputs.battery_ready,
                "active_marker_config": inputs.active_marker_config_verified,
                "live_pose": bool(inputs.pose_valid and inputs.pose_age_s is not None and inputs.pose_age_s <= self.gate.max_pose_age_s),
                "pose_rate": inputs.pose_rate_hz >= inputs.minimum_pose_rate_hz,
                "valid_ratio": inputs.recent_valid_ratio >= inputs.minimum_valid_ratio,
                "frame_transform": inputs.flight_frame_verified,
                "estimator": inputs.estimator_ready,
                "external_pose_output": inputs.external_pose_enabled,
                "command_output": inputs.command_output_enabled,
            },
            "first_flight_plan": {
                "planned_airborne_s": 68,
                "takeoff": {"height_m": 0.25, "duration_s": 3},
                "hover_1_s": 10,
                "micro_square": {"edge_m": 0.15, "duration_s": 32, "speed_mps": 0.05},
                "hover_recovery_s": 15,
                "land_s": 8,
                "battery_margin_policy": "land immediately on battery gate, stale pose, or operator abort",
            },
        }

    def status(self) -> dict:
        simulation = self.simulation.tick()
        link_status = self.link.status()
        pose_ipc_status = self.pose_receiver.status()
        latest_pose = self.pose_receiver.latest()
        inputs = self.safety_inputs(link_status=link_status, pose_status=pose_ipc_status, latest_pose=latest_pose)
        external_gate = self.gate.external_pose(inputs)
        takeoff_gate = self.gate.takeoff(inputs)
        trajectory_gate = self.gate.trajectory(inputs)
        actual = simulation["actual_position_m"]
        return {
            "worker": {"ready": True, "mode": "hardware-gated", "actual_flight_enabled": False},
            "radio": link_status,
            "link": link_status,
            "ble": {
                "supported": True,
                "last_scan": self.link.last_ble_scan,
                "service_uuid_required": "00000201-1c7f-4f9e-947b-43b7c00a9a08",
                "motor_commands_enabled": False,
            },
            "active_marker": {
                "source": "simulation" if simulation["running"] else "camera_ipc" if latest_pose is not None else "none",
                "hardware_connected": latest_pose is not None,
                "coordinates_verified": self.marker_verified,
                "reason": self.marker_reason,
                "pose_valid": bool(simulation["running"] or (latest_pose and latest_pose.valid)),
                "position_m": actual if simulation["running"] else None if latest_pose is None else latest_pose.position_m.tolist(),
                "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0] if simulation["running"] else None if latest_pose is None else latest_pose.quaternion_xyzw.tolist(),
            },
            "pose_ipc": pose_ipc_status,
            "trajectory": {
                "presets": list(PRESET_NAMES),
                "plan": None if self.plan is None else self.plan.to_dict(max_points=360),
                "validation": None if self.validation is None else self.validation.to_dict(),
            },
            "simulation": simulation,
            "safety": {
                "external_pose": external_gate.to_dict(),
                "takeoff": takeoff_gate.to_dict(),
                "trajectory": trajectory_gate.to_dict(),
                "actual_outputs_locked": not bool(self.config.get("crazyflie", {}).get("hardware_validation_complete", False)),
            },
            "experiment": self.experiment_recorder.status(),
            "flight_session": self.flight_controller.status(),
            "preflight": self.preflight(link_status, pose_ipc_status, latest_pose),
        }

    def preview(self, payload: dict) -> dict:
        name = str(payload.get("preset", "circle"))
        parameters = payload.get("parameters", {})
        sample_hz = float(payload.get("sample_hz", 50.0))
        if name == "custom":
            plan = generate_spline(
                payload.get("control_points_m", []),
                float(parameters.get("duration_s", 10.0)),
                sample_hz,
                closed=bool(payload.get("closed", False)),
                name="custom",
            )
        else:
            plan = generate_preset(name, parameters, sample_hz)
        validation = validate_trajectory(plan, self.volume, self.limits)
        with self.lock:
            self.plan = plan
            self.validation = validation
        return {"plan": plan.to_dict(max_points=360), "validation": validation.to_dict()}

    def start_simulation(self) -> dict:
        with self.lock:
            if self.plan is None or self.validation is None:
                raise ValueError("preview and validate a trajectory first")
            if not self.validation.valid:
                raise ValueError("trajectory validation failed: " + "; ".join(self.validation.reasons))
            self.simulation.start(self.plan)
        return self.status()


class WorkerHandler(BaseHTTPRequestHandler):
    server: "WorkerHTTPServer"

    def log_message(self, format: str, *args) -> None:
        return

    def _json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if not length:
            return {}
        value = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(value, dict):
            raise ValueError("JSON body must be an object")
        return value

    def _send(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/api/internal/health":
            self._send(200, {"ready": True})
        elif path in {"/api/status", "/api/flight/status"}:
            self._send(200, self.server.state.status())
        elif path == "/api/trajectory/presets":
            self._send(200, {"presets": list(PRESET_NAMES)})
        else:
            self._send(404, {"detail": "not found"})

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        try:
            payload = self._json_body()
            if path == "/api/scan":
                transport = str(payload.get("transport", configured_uri().split(':', 1)[0]))
                response = self.server.state.link.scan_ble(float(payload.get("timeout_s", 6.0))) if transport == "ble" else self.server.state.link.scan().to_dict()
            elif path == "/api/connect":
                response = self.server.state.link.connect(str(payload.get("uri") or configured_uri()))
            elif path == "/api/disconnect":
                response = self.server.state.link.disconnect()
            elif path == "/api/active-marker/profile":
                profile = str(payload.get("profile", ""))
                if payload.get("expected_uri") is None:
                    response = self.server.state.link.configure_active_marker(profile)
                else:
                    response = self.server.state.link.configure_active_marker(profile, expected_uri=payload["expected_uri"])
            elif path == "/api/airframe-led/profile":
                response = self.server.state.link.configure_airframe_leds(str(payload.get("profile", "")))
            elif path == "/api/trajectory/preview":
                response = self.server.state.preview(payload)
            elif path == "/api/simulation/start":
                response = self.server.state.start_simulation()
            elif path == "/api/simulation/stop":
                self.server.state.simulation.stop()
                response = self.server.state.status()
            elif path == "/api/experiment/start":
                response = self.server.state.experiment_recorder.start(
                    payload.get("session_id"),
                    rate_hz=float(payload.get("rate_hz", 10.0)),
                    metadata=dict(payload.get("metadata") or {}),
                )
            elif path == "/api/experiment/stop":
                response = self.server.state.experiment_recorder.stop()
            elif path == "/api/experiment/event":
                response = self.server.state.experiment_recorder.mark_event(
                    str(payload.get("name", "operator_note")), dict(payload.get("details") or {})
                )
            elif path == "/api/experiment/phase":
                response = self.server.state.experiment_recorder.set_phase(
                    str(payload.get("phase", "unknown")), payload.get("command")
                )
            elif path in {"/api/flight/takeoff", "/api/flight/land", "/api/flight/abort", "/api/flight/emergency"}:
                response = self._flight_command(path, payload)
            else:
                self._send(404, {"detail": "not found"})
                return
            self._send(200, response)
        except (ValueError, PermissionError) as exc:
            self._send(HTTPStatus.CONFLICT, {"detail": str(exc)})
        except Exception as exc:
            self._send(HTTPStatus.SERVICE_UNAVAILABLE, {"detail": f"{type(exc).__name__}: {exc}"})

    def _blocked_actual_command(self, path: str) -> dict:
        inputs = self.server.state.safety_inputs()
        decision = self.server.state.gate.takeoff(inputs) if path.endswith("/takeoff") else self.server.state.gate.trajectory(inputs)
        if not decision.allowed:
            raise PermissionError("; ".join(decision.reasons))
        if path.endswith("/takeoff") and not self.server.state.experiment_recorder.recording:
            raise PermissionError("synchronized flight recording must be active before takeoff")
        raise PermissionError("actual motor output remains locked until hardware validation is explicitly completed")

    def _flight_command(self, path: str, payload: dict) -> dict:
        command = path.rsplit("/", 1)[-1]
        if command in {"abort", "emergency"}:
            return self.server.state.flight_controller.web_command(command, payload)
        # Takeoff and normal landing remain behind the existing full-system
        # gates. When the bounded profile is validated they will still enter
        # through FlightSessionController rather than a second command path.
        return self._blocked_actual_command(path)


class WorkerHTTPServer(ThreadingHTTPServer):
    def __init__(self, address, state: WorkerState):
        super().__init__(address, WorkerHandler)
        self.state = state


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8082)
    parser.add_argument("--config", default=os.environ.get("DRONE_MOCAP_CONFIG"))
    args = parser.parse_args()
    server = WorkerHTTPServer((args.host, args.port), WorkerState(args.config))
    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        server.state.experiment_recorder.stop()
        server.state.link.disconnect()
        server.state.pose_receiver.close()
        server.server_close()


if __name__ == "__main__":
    main()
