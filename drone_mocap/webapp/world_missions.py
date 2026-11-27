"""Point capture and mission preparation UI, sharing the existing flight owner."""

from __future__ import annotations
import asyncio
import json
import os
from pathlib import Path
import secrets
import time

import yaml
import httpx
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from .mission_trail import MissionTrail
from .setup_status import saved_setup_status

from ..flight_authorization import WORLD_MISSION_PROFILE, issue_authorization
from ..flight_envelope import FlightEnvelope
from ..flight_frame import GravityAlignedFlightFrame, load_world_mission_frame
from ..world_live_session import live_start_blocker
from ..processes.endpoints import CAMERA_WORKER_URL
from ..world_missions import (
    SCHEMA,
    FRAME_FILE,
    ENVELOPE_FILE,
    CALIBRATION_FILE,
    sha,
    identity,
    xyz,
    plan_nodes,
    compile_calibrated_mission,
    mission_plan_preview,
    optical_blocker,
    authorization_conditions,
    load_mission,
    camera_path_center,
)
from ..world_mission_library import LIBRARY_SCHEMA, MAX_POINTS, point_number, validate_saved, list_saved, library_paths


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def captured_point(tracking, *, point_id, name, calibration_sha256, now=None):
    """Read -> validate -> return value. Never mutate a tracking target here."""
    now = time.time() if now is None else now
    pose = tracking.get("pose") or {}
    age = now - float(pose.get("timestamp_unix_s", 0))
    capture_age = tracking.get("pose_processing", {}).get("capture_age_s")
    if (
        tracking.get("target") not in {"single_blob", "two_led", "active_marker"}
        or pose.get("valid") is not True
        or pose.get("frame_name") != "world"
        or not 0 <= age <= 0.3
        or capture_age is None
        or not 0 <= capture_age <= 0.3
        or pose.get("visible_cameras", 0) < 2
    ):
        raise ValueError(
            "fresh tracking point required; check current detection and tracking source; "
            f"target={tracking.get('target')}, valid={pose.get('valid')}, "
            f"cameras={pose.get('visible_cameras')}, pose_age_s={age:.3f}, capture_age_s={capture_age}"
        )
    return {
        "id": point_id,
        "name": str(name or point_id)[:64],
        "world_xyz_m": xyz([pose.get(k) for k in ("x", "y", "z")]).tolist(),
        "source": tracking["target"],
        "captured_at_unix_s": pose["timestamp_unix_s"],
        "frame_id": pose.get("frame_id"),
        "visible_cameras": pose["visible_cameras"],
        "orientation_valid": pose.get("orientation_valid", True),
        "calibration_sha256": calibration_sha256,
    }


class WorldMissionService:
    def __init__(self, root, gateway, runner):
        self.root, self.gateway, self.runner = Path(root), gateway, runner
        self.store = self.root / "artifacts/world_missions/points.json"
        self.state_file = self.root / "artifacts/world_missions/session.json"
        self.current = None
        self._preparing = False
        self._prepare_cancelled = False
        self.trail = MissionTrail(self.root)
        # A restarted service never silently re-enables a previously prepared Start.
        if self.state_file.exists():
            try:
                self.current = json.loads(self.state_file.read_text(encoding="utf-8"))
                if not isinstance(self.current, dict):
                    raise ValueError("invalid mission session")
            except (ValueError, OSError):
                self.current = {
                    "blocked_reason": "saved mission session is invalid; prepare again"
                }
            self.current["ready"] = False
            self.current["restart_requires_prepare"] = True

    def running(self):
        return self._preparing or (
            self.runner.process is not None and self.runner.process.returncode is None
        )

    def points(self):
        data = (
            json.loads(self.store.read_text(encoding="utf-8"))
            if self.store.exists()
            else {"points": []}
        )
        setup = saved_setup_status(self.root)
        current = setup['calibration_sha256']
        return {
            'setup_status': setup,
            "points": data["points"],
            "next_number": max(data.get("next_number", 1), max((point_number(p) for p in data["points"]), default=0) + 1),
            "draft_request": data.get("draft_request"),
            "draft_name": data.get("draft_name"),
            "provenance": data.get("provenance"),
            "calibration_sha256": current,
            "points_current": bool(current) and all(
                p.get("calibration_sha256") == current for p in data["points"]
            ),
        }

    async def tracking(self):
        return await self.gateway.worker_json(
            "GET", CAMERA_WORKER_URL + "/api/tracking/snapshot", timeout=3.0
        )

    async def source(self, request):
        async with self.runner.lock:
            if self.running():
                raise ValueError(
                    "cannot switch tracking source during preparation or flight"
                )
            target = request.get("target")
            if target not in {"single_blob", "two_led", "active_marker"}:
                raise ValueError("unsupported point source")
            await self.gateway.control.start()
            await self.gateway.wait_for_camera()
            await self.gateway.worker_json(
                "POST", CAMERA_WORKER_URL + "/api/tracking/target", {"target": target}
            )
            await self.gateway.worker_json(
                "POST", CAMERA_WORKER_URL + "/api/mode", {"mode": "tracking"}
            )
            self.invalidate()
            return {"target": target, "mode": "tracking", "motor_output_sent": False}

    async def capture(self, request):
        async with self.runner.lock:
            return await self._capture(request)

    async def _capture(self, request):
        if self.running():
            raise ValueError(
                "cannot change mission points during preparation or flight"
            )
        data = self.points()
        new_draft = request.get("new_draft") is True
        if new_draft:
            if request.get("id") is not None:
                raise ValueError("a new route cannot replace an old coordinate")
            data = {"points": [], "next_number": 1,
                    "calibration_sha256": data["calibration_sha256"]}
        points = data["points"]
        replacing = request.get("id") is not None
        if replacing and request["id"] not in {p["id"] for p in points}:
            raise ValueError("coordinate to replace no longer exists")
        if not replacing and len(points) >= MAX_POINTS:
            raise ValueError("20 points maximum; replace or delete an existing point")
        point_id = request["id"] if replacing else f"P{data['next_number']}"
        before = data["calibration_sha256"]
        tracking = await self.tracking()
        if before != sha(self.root / CALIBRATION_FILE):
            raise ValueError("calibration changed while capturing; retry")
        point = captured_point(
            tracking,
            point_id=point_id,
            name=f"지점 {point_number({'id': point_id})}",
            calibration_sha256=before,
        )
        if replacing:
            points = [point if p["id"] == point_id else p for p in points]
        else:
            points = points + [point]
        # Preserve the prior draft until the first NEW point has been validated.
        if new_draft and self.store.exists():
            save_json(self.store.with_name("previous_points.json"),
                      json.loads(self.store.read_text(encoding="utf-8")))
        save_json(self.store, {**data, "points": points, "next_number": data["next_number"] + (not replacing)})
        self.invalidate()
        return self.points()

    async def remove(self, point_id):
        async with self.runner.lock:
            if self.running():
                raise ValueError("preparation or flight is running")
            data = self.points()
            save_json(self.store, {**data, "points": [p for p in data["points"] if p["id"] != point_id]})
            self.invalidate()
            return self.points()

    def resolve_request(self, request):
        resolved = dict(request)
        if resolved.get("mode") == "preset":
            calibration = yaml.safe_load((self.root / CALIBRATION_FILE).read_text(encoding="utf-8"))
            resolved["preset_center_world_m"] = camera_path_center(calibration, resolved.get("height_m", 0.35))
        return resolved

    async def save_route(self, body):
        async with self.runner.lock:
            if self.running():
                raise ValueError("preparation or flight is running")
            data = self.points()
            request = self.resolve_request(body["request"])
            doc = {"schema": LIBRARY_SCHEMA, "name": str(body.get("name") or time.strftime("경로 %m-%d %H:%M"))[:80], "request": request,
                   "points": [] if request.get("mode") == "preset" else data["points"], "calibration_sha256": data["calibration_sha256"],
                   "saved_at_unix_s": time.time(), "provenance": data.get("provenance")}
            validate_saved(doc, data["calibration_sha256"])
            key = time.strftime("%Y%m%d_%H%M%S_") + secrets.token_hex(4)
            save_json(self.root / "artifacts/world_missions/library" / (key + ".json"), doc)
            return {"id": "saved:" + key, "library": list_saved(self.root)}

    async def load_route(self, body):
        async with self.runner.lock:
            if self.running():
                raise ValueError("preparation or flight is running")
            path = library_paths(self.root).get(body.get("id"))
            if path is None:
                raise ValueError("saved route does not exist")
            doc = validate_saved(json.loads(path.read_text(encoding="utf-8")), sha(self.root / CALIBRATION_FILE))
            # Keep the current draft recoverable; never import readiness/authorization.
            if self.store.exists():
                save_json(self.store.with_name("previous_points.json"), json.loads(self.store.read_text(encoding="utf-8")))
            save_json(self.store, {"points": doc["points"], "draft_request": doc["request"], "draft_name": doc["name"], "provenance": doc.get("provenance")})
            self.invalidate()
            return self.points()

    def invalidate(self):
        if self.current:
            self.current["ready"] = False
            save_json(self.state_file, self.current)

    def mission_document(self, request):
        """Validate saved inputs without connecting hardware or requiring readiness."""
        request = self.resolve_request(request)
        data = self.points()
        if request.get("mode") == "preset":
            data["points"] = []
        elif not data["points_current"]:
            raise ValueError(
                "world origin/calibration changed; capture the points again"
            )
        plan_nodes(request, data["points"])
        return {
            "schema": SCHEMA,
            "request": request,
            "points": data["points"],
            "identity": identity(self.root),
            "trial_status": "unverified_single_flight",
        }

    async def preview(self, request):
        document = self.mission_document(request)
        nodes, _, _ = plan_nodes(document['request'], document['points'])
        result = {
            "document": document,
            "world_nodes_m": [p.tolist() for p, _ in nodes],
            "launch_ready": False,
        }
        try:
            tracking = await self.tracking()
            launch = captured_point(
                tracking,
                point_id="launch",
                name="launch",
                calibration_sha256=document['identity'][CALIBRATION_FILE],
            )
            if tracking["target"] != "active_marker" or not launch["orientation_valid"]:
                raise ValueError(
                    "switch to Active Marker to measure the aircraft launch position"
                )
            result['launch_observed'] = True
            frame = load_world_mission_frame(self.root, FRAME_FILE)
            calibration = yaml.safe_load(
                (self.root / CALIBRATION_FILE).read_text(encoding="utf-8")
            )
            trajectory = compile_calibrated_mission(
                document,
                launch_world=launch["world_xyz_m"],
                frame=frame,
                calibration=calibration,
                require_coverage=False,
            )
            coverage = trajectory['optical_coverage']
            result.update(
                **mission_plan_preview(trajectory, coverage),
                launch=launch,
                launch_ready=True,
                launch_blocker=None if coverage['geometric_coverage'] else optical_blocker(
                    trajectory, coverage, document),
            )
        except (ValueError, RuntimeError, OSError, httpx.HTTPError) as exc:
            result["launch_blocker"] = str(exc)
        return result

    def status(self):
        current = dict(self.current or {})
        current["running"] = self.running()
        if current.get("report_path"):
            path = Path(current["report_path"])
            if path.exists():
                stat = path.stat()
                key = (str(path), stat.st_mtime_ns, stat.st_size)
                cached = getattr(self, '_report_status_cache', None)
                if cached is None or cached[0] != key:
                    report = json.loads(path.read_text(encoding="utf-8"))
                    preparation = report.get('preparation') or {}
                    summary = {
                        'result': {'outcome': report.get('outcome'), 'failure': report.get('failure')},
                        'last_battery': (preparation.get('authorization_safety_snapshot') or {}).get('battery') or preparation.get('final_battery') or preparation.get('initial_battery'),
                    }
                    self._report_status_cache = (key, summary)
                summary = self._report_status_cache[1]
                current['result'] = dict(summary['result'])
                current['last_battery'] = dict(summary['last_battery']) if summary['last_battery'] else None
                if not current['running']:
                    current['phase'] = 'failed' if current['result'].get('failure') else 'finished'
                    current['ready'] = False
                    current['blocked_reason'] = current['result'].get('failure')
        if current.get('live_prepare') and current.get('report_path'):
            output = Path(current['report_path'])
            plan_path = output.with_suffix('.plan.json')
            if plan_path.is_file():
                try:
                    plan = json.loads(plan_path.read_text(encoding='utf-8'))
                    if plan.pop('session_id', None) == current.get('session_id'):
                        current['preview'] = {**(current.get('preview') or {}), **plan,
                                              'from_preparation': True}
                except (OSError, ValueError, TypeError, AttributeError):
                    pass
            runtime_path = output.with_suffix('.runtime.json')
            if runtime_path.exists():
                try:
                    runtime = json.loads(runtime_path.read_text(encoding='utf-8'))
                    if runtime.get('session_id') == current.get('session_id'):
                        current['live'] = runtime
                        current['progress_message'] = runtime.get('message')
                        current['live_age_s'] = max(0, time.time() - runtime.get('updated_at', 0))
                except (OSError, ValueError):
                    pass
            receipt = output.with_suffix('.ready.json')
            current['ready'] = False
            if (current['running'] and not current.get('restart_requires_prepare')
                    and not current.get('start_requested') and receipt.exists()):
                try:
                    proof = json.loads(receipt.read_text(encoding='utf-8'))
                    if proof['session_id'] != current['session_id'] or not all(proof['checks'].values()):
                        raise ValueError('preparation receipt mismatch')
                    load_mission(current['mission_path'], self.root)
                    current.update(expires_at=proof['expires_at'], checks=proof['checks'],
                                   preparation_sha256=sha(receipt), phase='prepared')
                    blocker = live_start_blocker(current.get('live') or {})
                    current['ready'] = (not blocker and time.time() < proof['expires_at']
                                        and current.get('live', {}).get('phase') == 'ready')
                    current['blocked_reason'] = blocker
                    if time.time() >= proof['expires_at']:
                        current['blocked_reason'] = '준비 대기 시간이 끝났습니다. 무모터 준비를 다시 누르세요.'
                except (OSError, ValueError, KeyError) as exc:
                    current['blocked_reason'] = str(exc)
        if current.get("ready") and time.time() > current.get("expires_at", 0):
            current["ready"] = False
            current["blocked_reason"] = "preparation expired; prepare again"
        if current.get("ready"):
            try:
                load_mission(current["mission_path"], self.root)
                evidence_path = (Path(current['report_path']).with_suffix('.ready.json')
                                 if current.get('live_prepare') else current['report_path'])
                if sha(evidence_path) != current['preparation_sha256']:
                    raise ValueError('preparation evidence changed')
            except (ValueError, OSError, KeyError, TypeError) as exc:
                current["ready"] = False
                current["blocked_reason"] = str(exc)
        current['ready_remaining_s'] = max(0, int(current.get('expires_at', 0) - time.time()))
        current['elapsed_s'] = max(0, int(time.time() - current.get('started_at', time.time())))
        if current.get('running') and current.get('report_path'):
            report = Path(current['report_path'])
            log = report.with_name(report.stem + '_web_console.log')
            if log.exists():
                with log.open('rb') as handle:
                    handle.seek(max(0, log.stat().st_size - 8192))
                    lines = handle.read().decode('utf-8', errors='replace').splitlines()
                stages = [line.removeprefix('[first-hover] ') for line in lines if line.startswith('[first-hover] ')]
                current['progress_message'] = stages[-1] if stages else None
        if (
            self.runner.output is not None
            and current.get("session_id") == self.runner.session_id
        ):
            live = self.runner.output.with_name(self.runner.output.stem + "_live.jsonl")
            if live.exists():
                events = []
                with live.open('rb') as handle:
                    handle.seek(max(0, live.stat().st_size - 180000))
                    lines = handle.read().decode('utf-8', errors='replace').splitlines()[-500:]
                for line in lines:
                    try:
                        events.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
                current["events"] = events
        return current

    def command(self, *, session, path, output, prepare):
        from ..transport import configured_uri, preparation_windows
        python = self.root / ".venv-crazyflie/bin/python"
        uri = configured_uri(self.root)
        stress_s, logs_s = preparation_windows(uri)
        command = [
            str(python),
            "tools/first_hover.py",
            "--uri",
            uri,
            "--manage-camera",
            "--flight-frame",
            FRAME_FILE,
            "--envelope",
            ENVELOPE_FILE,
            "--world-mission",
            str(path),
            "--capture-fps",
            "45",
            "--record-fps",
            "15",
            "--session-id",
            session,
            "--output",
            str(output),
            "--lift-m",
            ".20",
            "--takeoff-s",
            "4",
            "--hover-s",
            ".5",
            "--land-s",
            "4",
            "--stress-s",
            str(stress_s),
            "--flight-log-window-s",
            str(logs_s),
        ]
        command += [
                "--hover-20cm",
                "--clearance",
                "CLEAR_60CM",
                "--world-live-prepare",
                "--authorization-wait-s", "300",
                "--authorization-file",
                str(output.with_suffix(".auth.json")),
        ]
        return command

    async def launch(self, *, command, session, output):
        """Hand the transport from the web worker to the mission process."""
        if not self.runner._host_supports_flight():
            raise ValueError("hardware execution is available on Jetson only")
        await self.runner.crazyflie.close()
        await self.runner._release_transport_for_cli(Path(command[0]), command[command.index('--uri')+1])
        log = output.with_name(output.stem + "_web_console.log")
        with log.open("xb") as handle:
            process = await asyncio.create_subprocess_exec(
                *command,
                cwd=str(self.root),
                stdout=handle,
                stderr=asyncio.subprocess.STDOUT,
            )
        self.runner.process, self.runner.session_id, self.runner.output = (
            process,
            session,
            output,
        )
        self.runner.profile = WORLD_MISSION_PROFILE
        self.runner.returncode = None
        return process

    async def prepare(self, request):
        """Requires operator preparation request; produces motor-free evidence only."""
        async with self.runner.lock:
            envelope_path = self.root / ENVELOPE_FILE
            if not envelope_path.is_file():
                raise ValueError("Configure this site's measured flight envelope in " + ENVELOPE_FILE)
            FlightEnvelope.load(envelope_path)
            document = self.mission_document(request)
            current = self.status()
            same = document == (current.get('preview') or {}).get('document')
            # Repeated clicks neither discard a valid receipt nor extend its lifetime.
            if same and (current.get('ready') or
                         (self._preparing and current.get('phase') in {'priming', 'preparing'})):
                return current
            if self.running():
                raise ValueError("another experiment or preparation is running")
            preview = await self.preview(request)
            needs_prime = not preview.get('launch_observed', preview['launch_ready'])
            if not needs_prime and not preview['launch_ready']:
                raise ValueError(preview.get('launch_blocker'))
            session = (
                "WM_" + time.strftime("%Y%m%d_%H%M%S") + "_" + secrets.token_hex(3)
            )
            directory = self.root / "artifacts/flight"
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / (session + ".mission.json")
            output = directory / (session + ".json")
            save_json(path, preview["document"])
            self.current = {
                "session_id": session,
                "mission_path": str(path),
                "report_path": str(output),
                "ready": False,
                "phase": "preparing",
                "started_at": time.time(),
                "preview": preview,
                "nonce": secrets.token_hex(16),
                "live_prepare": True,
            }
            if not needs_prime and not preview['coverage']['geometric_coverage']:
                self.current.update(phase='blocked', blocked_reason=preview['launch_blocker'])
                save_json(self.state_file, self.current)
                self.event('geometry_blocked', reason=preview['launch_blocker'])
                return self.status()
            self._preparing = True
            self._prepare_cancelled = False
            save_json(self.state_file, self.current)
            self.event('prepare_requested')
            # The staged CLI owns camera/IR setup and validates geometry after
            # obtaining a fresh pose. A missing preview pose must not open a
            # second BLE owner just to disconnect and repeat the same setup.
            command = self.command(
                    session=session, path=path, output=output, prepare=True
                )
            try:
                process = await self.launch(command=command,
                session=session,
                output=output,
                )
            except Exception as exc:
                self._preparing = False
                self.current.update(phase='blocked', blocked_reason=str(exc))
                save_json(self.state_file, self.current)
                raise
            asyncio.create_task(self.finish_prepare(process, session, output))
            return self.status()

    async def finish_prime(self, process, session, output, request):
        """Prime IR/cameras before geometry; never starts or authorizes flight."""
        code = await process.wait()
        if not self.current or self.current['session_id'] != session:
            return
        try:
            if code or self._prepare_cancelled:
                raise ValueError('IR/camera/transport preparation cancelled or failed; see preparation log')
            preview = await self.preview(request)
            if self._prepare_cancelled:
                raise ValueError('IR/camera/transport preparation cancelled')
            if not preview['launch_ready']:
                raise ValueError(preview.get('launch_blocker'))
            if not preview['coverage']['geometric_coverage']:
                raise ValueError(preview['launch_blocker'])
            path = Path(self.current['mission_path'])
            save_json(path, preview['document'])
            log = output.with_name(output.stem + '_web_console.log')
            log.rename(output.with_name(output.stem + '_prime_console.log'))
            self.current.update(phase='preparing', preview=preview)
            save_json(self.state_file, self.current)
            child = await self.launch(command=self.command(session=session,path=path,output=output,prepare=True),
                                      session=session,output=output)
            await self.finish_prepare(child,session,output)
        except Exception as exc:
            self._preparing = False
            self.current.update(ready=False,phase='blocked',blocked_reason=str(exc))
            save_json(self.state_file,self.current)

    async def finish_prepare(self, process, session, output):
        code = await process.wait()
        self.runner.returncode = code
        self._preparing = False
        if not self.current or self.current["session_id"] != session:
            return
        if self.current.get('live_prepare'):
            try:
                report = json.loads(output.read_text(encoding='utf-8'))
                failure = report.get('failure')
                self.current.update(ready=False, phase='failed' if failure else 'finished',
                                    blocked_reason=failure, result={'outcome': report.get('outcome'), 'failure': failure})
            except (OSError, ValueError) as exc:
                log = output.with_name(output.stem + '_web_console.log')
                tail = ''
                if log.exists():
                    with log.open('rb') as handle:
                        handle.seek(max(0, log.stat().st_size - 3000))
                        tail = handle.read().decode('utf-8', errors='replace').strip()
                self.current.update(ready=False, phase='failed', blocked_reason=f'CLI exit {code}: {tail or exc}')
            self.event('process_finished', returncode=code, result=self.current.get('result'),
                       reason=self.current.get('blocked_reason'))
            save_json(self.state_file, self.current)
            return
        try:
            report = json.loads(output.read_text(encoding="utf-8"))
            p = report.get("preparation") or {}
            checks = {
                "exit": code == 0 and not self._prepare_cancelled,
                "motor_free": report.get("prepare_only") is True
                and report.get("outcome") == "prepared_no_flight",
                "stress": p.get("transport_stress", {}).get("passed") is True,
                "logs": p.get("flight_log_window", {}).get("passed") is True,
                "paired": p.get("paired_flight_log_window", {}).get("passed") is True,
                "coverage": p.get("world_mission_coverage", {}).get(
                    "geometric_coverage"
                )
                is True,
                "unplugged": p.get("usb_disconnect_required") is False,
            }
            self.current.update(
                ready=all(checks.values()),
                checks=checks,
                phase="prepared" if all(checks.values()) else "blocked",
                expires_at=time.time() + 300,
                preparation_sha256=sha(output),
            )
        except (OSError, ValueError) as exc:
            self.current.update(ready=False, phase="blocked", blocked_reason=str(exc))
        save_json(self.state_file, self.current)

    async def abort(self):
        self.event('operator_abort_requested')
        if self._preparing:
            self._prepare_cancelled = True
        return await self.runner.abort()

    async def start(self, request):
        """Only an operator click issues/consumes a fresh session authorization."""
        async with self.runner.lock:
            current = self.status()
            if (not current.get("ready") or
                    (self.running() and not current.get('live_prepare'))):
                raise ValueError(
                    current.get("blocked_reason")
                    or "complete motor-free preparation first"
                )
            if (
                request.get("nonce") != current.get("nonce")
                or request.get("operator_confirmed") is not True
            ):
                raise ValueError(
                    "explicit operator confirmation for this preparation is required"
                )
            path = Path(current["mission_path"])
            document = load_mission(path, self.root)
            proof_path = (Path(current['report_path']).with_suffix('.ready.json')
                          if current.get('live_prepare') else Path(current['report_path']))
            if sha(proof_path) != current["preparation_sha256"]:
                raise ValueError("preparation evidence changed")
            session = current["session_id"]
            output = self.root / "artifacts/flight" / (session + ".json")
            if output.exists():
                raise ValueError("session has already run")
            envelope = FlightEnvelope.load(self.root / ENVELOPE_FILE)
            self.current.update(ready=False, phase="starting", report_path=str(output), start_requested=True)
            save_json(
                self.state_file, self.current
            )  # never auto-retry a consumed click
            issue_authorization(
                output.with_suffix(".auth.json"),
                session_id=session,
                lift_m=0.20,
                ttl_s=300,
                profile=WORLD_MISSION_PROFILE,
                conditions=authorization_conditions(document, envelope),
            )
            self.event('operator_start_issued', preparation_sha256=current['preparation_sha256'])
            if current.get('live_prepare'):
                # Wake the already-connected, already-uploaded CLI. No process,
                # camera/LED setup, EKF reset or stress is repeated here.
                return self.status()
            process = await self.launch(
                command=self.command(
                    session=session, path=path, output=output, prepare=False
                ),
                session=session,
                output=output,
            )
            asyncio.create_task(self.runner._watch(process))
            return self.status()

    def event(self, kind, **values):
        directory = self.root / 'artifacts/world_missions'
        directory.mkdir(parents=True, exist_ok=True)
        value = {'event': kind, 'unix_s': time.time(), 'session_id': (self.current or {}).get('session_id'), **values}
        with (directory / 'requests.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(value, ensure_ascii=False, default=str) + '\n')


def create_router(root, gateway, runner, *, service=None):
    service = service if service is not None else WorldMissionService(root, gateway, runner)
    from .battery_display import header_battery
    router = APIRouter()

    @router.get("/missions")
    async def page():
        return FileResponse(Path(root) / "web/missions.html", headers={"Cache-Control": "no-cache"})

    @router.get('/api/drone/battery')
    async def battery():
        return await header_battery(gateway, service)

    @router.get("/api/world-missions")
    async def status():
        return {**service.points(), "session": service.status(), "library": list_saved(service.root)}

    @router.get('/api/world-missions/trail')
    async def trail():
        current = service.current or {}
        return await asyncio.to_thread(service.trail.read, current.get('session_id'),
                                       running=service.running())

    @router.get('/api/world-missions/evidence/{kind}')
    async def evidence(kind: str):
        current = service.current or {}
        output = Path(current['report_path']) if current.get('report_path') else None
        paths = {'requests': service.root / 'artifacts/world_missions/requests.jsonl',
                 'report': output,
                 'runtime': output.with_name(output.stem + '_runtime.jsonl') if output else None}
        path = paths.get(kind)
        if path is None or not path.is_file():
            raise HTTPException(404, '이 기록은 아직 생성되지 않았습니다.')
        return FileResponse(path, filename=path.name)

    async def call(action, *args):
        service.event('request', action=action.__name__)
        try:
            return await action(*args)
        except (ValueError, RuntimeError, OSError, KeyError, TypeError, httpx.HTTPError) as exc:
            service.event('request_failed', action=action.__name__, reason=str(exc))
            raise HTTPException(409, str(exc)) from exc

    @router.post("/api/world-missions/source")
    async def source(body: dict):
        return await call(service.source, body)

    @router.post("/api/world-missions/capture")
    async def capture(body: dict):
        return await call(service.capture, body)

    @router.delete("/api/world-missions/points/{point_id}")
    async def remove(point_id: str):
        return await call(service.remove, point_id)

    @router.post("/api/world-missions/library/save")
    async def save_route(body: dict):
        return await call(service.save_route, body)

    @router.post("/api/world-missions/library/load")
    async def load_route(body: dict):
        return await call(service.load_route, body)

    @router.post("/api/world-missions/preview")
    async def preview(body: dict):
        return await call(service.preview, body)

    @router.post("/api/world-missions/prepare")
    async def prepare(body: dict):
        return await call(service.prepare, body)

    @router.post("/api/world-missions/start")
    async def start(body: dict):
        return await call(service.start, body)

    @router.post("/api/world-missions/abort")
    async def abort():
        return await service.abort()

    return router
