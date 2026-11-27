"""World-fixed point missions. Pure geometry, no camera/BLE side effects.

Requires calibrated world points and a frozen launch transform. Produces an
absolute estimator-frame Poly4D path. Must not require flight authorization,
connected hardware or future tracking results to compile a preview.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from itertools import combinations
from pathlib import Path

import numpy as np
from .flight_frame import GravityAlignedFlightFrame
from .poly4d import encode_poly4d

SCHEMA = "drone-mocap.world-mission.v1"
# Short legs are retimed to the acceleration and jerk limits.
DEFAULT_SPEED_MPS = 0.50
DEFAULT_HOLD_S = 0.50
RETURN_SPEED_MPS = 0.35
RETURN_HOLD_S = 0.50
MIN_PATH_CAMERAS = 2
FRAME_FILE = "config/flight_frame.yaml"
ENVELOPE_FILE = "config/flight_envelope.json"
CALIBRATION_FILE = "config/camera_calibration.yaml"
IDENTITY_FILES = (
    FRAME_FILE,
    CALIBRATION_FILE,
    "drone_mocap/world_missions.py",
    "drone_mocap/world_mission_execution.py",
    "drone_mocap/world_live_session.py",
    "drone_mocap/webapp/mission_process.py",
    "drone_mocap/webapp/world_missions.py",
    "drone_mocap/poly4d.py",
    "drone_mocap/trajectory_memory.py",
    "tools/first_hover_ble.py",
    "tools/check_world_mission_geometry.py",
    "drone_mocap/crazyflie_link.py",
    "drone_mocap/crazyflie_ble.py",
    "drone_mocap/crazyflie_radio.py",
    "drone_mocap/crazyflie_compatibility.py",
    "drone_mocap/nrf_evidence.py",
    "drone_mocap/transport.py",
    "config/crazyflie_transport.json",
    "tools/first_hover.py",
    "drone_mocap/flight_session.py",
    "drone_mocap/battery_voltage_filter.py",
    "drone_mocap/start_heading.py",
    "drone_mocap/flight_frame.py",
    "drone_mocap/firmware_feedback.py",
    "drone_mocap/external_pose.py",
    "drone_mocap/active_marker_tracking.py",
    "drone_mocap/active_marker.py",
    "drone_mocap/geometry.py",
    "drone_mocap/runtime.py",
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity(root):
    result = {name: sha(Path(root) / name) for name in IDENTITY_FILES}
    for optional in (ENVELOPE_FILE, "config/full_pose_validation.json", "config/crazyflie_radio_identity.json"):
        path = Path(root) / optional
        result[optional] = sha(path) if path.is_file() else None
    return result


def xyz(value):
    point = np.asarray(value, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("XYZ must be three finite numbers in metres")
    return point


def number(value, low, high, name):
    result = float(value)
    if (
        isinstance(value, bool)
        or not math.isfinite(result)
        or not low <= result <= high
    ):
        raise ValueError(f"{name} must be within {low}..{high}")
    return result


def plan_nodes(request, captured):
    """Return ordered world positions, explicit holds and pass-through policy."""
    points = {p["id"]: xyz(p["world_xyz_m"]) for p in captured}
    mode = request.get("mode", "hover")
    speed = number(request.get("speed_mps", DEFAULT_SPEED_MPS), 0.02, DEFAULT_SPEED_MPS, "speed_mps")
    hold = number(request.get("hold_s", DEFAULT_HOLD_S), 0, 60, "hold_s")
    repeats = number(request.get("repeats", 1), 1, 10, "repeats")
    if not repeats.is_integer():
        raise ValueError("repeats must be an integer")

    def point(key):
        if key not in points:
            raise ValueError(f"captured point does not exist: {key}")
        return points[key].copy()

    nodes, smooth = [], False
    if mode == "hover":
        if hold <= 0:
            raise ValueError("hover duration must be positive")
        nodes = [(point(request.get("point_id")), hold)]
    elif mode == "waypoints":
        order = request.get("order", [])
        if not 1 <= len(order) <= 20:
            raise ValueError("choose 1..20 visits from the captured points")
        nodes = [(point(key), hold) for key in order]
    elif mode == "two_point":
        a, b = point(request.get("point_a")), point(request.get("point_b"))
        if np.linalg.norm(a - b) < 0.02:
            raise ValueError("the two endpoints must be at least 2 cm apart")
        shape = request.get("shape", "line")
        if shape == "line":
            nodes = [(a, hold)] + [
                (p, hold) for _ in range(int(repeats)) for p in (b, a)
            ]
        elif shape == "circle":
            center, u = (a + b) / 2, (a - b) / 2
            # Plane contains the supplied 3D diameter and a horizontal tangent.
            v = np.cross([0.0, 0.0, 1.0], u)
            if np.linalg.norm(v) < 1e-6:
                v = np.cross([0.0, 1.0, 0.0], u)
            v *= np.linalg.norm(u) / np.linalg.norm(v)
            nodes = [
                (center + u * np.cos(t) + v * np.sin(t), 0.0)
                for t in np.linspace(0, 2 * np.pi * repeats, 8 * int(repeats) + 1)
            ]
            smooth = True
        else:
            raise ValueError("two-point shape must be line or circle")
    elif mode == "curve":
        center = point(request.get("point_id"))
        scale = number(request.get("scale_m", 0.20), 0.04, 1.0, "scale_m")
        preset = request.get("preset", "figure_eight")
        if preset not in {"figure_eight", "spatial_loop"}:
            raise ValueError("unknown curve preset")
        for t in np.linspace(0, 2 * np.pi, 17):
            offset = np.array(
                [
                    0.5 * np.sin(t),
                    0.3 * np.sin(2 * t),
                    0.0 if preset == "figure_eight" else 0.15 * (1 - np.cos(3 * t)),
                ]
            )
            nodes.append((center + scale * offset, 0.0))
        smooth = True
    elif mode == "preset":
        center = xyz(request.get("preset_center_world_m"))
        scale = number(request.get("scale_m", 0.20), 0.04, 1.0, "scale_m")
        preset = request.get("preset", "clover")
        if preset not in {"clover", "wave_loop"}:
            raise ValueError("unknown preset path")
        for t in np.linspace(0, 2 * np.pi, 17):
            if preset == "clover":
                radius = 0.5 * np.cos(2 * t)
                offset = [radius * np.cos(t), radius * np.sin(t), 0.0]
            else:
                offset = [0.5 * np.cos(t), 0.35 * np.sin(t), 0.20 * np.sin(2 * t)]
            nodes.append((center + scale * np.asarray(offset), 0.0))
        smooth = True
    else:
        raise ValueError("unknown mission mode")
    return nodes, speed, smooth


def camera_path_center(calibration, height_m):
    """Fixed world placement from camera optical axes, independent of aircraft pose.

    Requires current camera/world calibration; produces a geometric center only.
    Full path/approach/return projection remains a separate existing check.
    """
    from .world import WorldFrame

    height = number(height_m, 0.0, 20.0, "height_m")
    if not WorldFrame.is_set(calibration):
        raise ValueError("set world origin first")
    rig_from_world = np.asarray(calibration["world"]["T_rig_from_world"], dtype=float)
    intersections = []
    for camera in calibration.get("cameras", {}).values():
        if camera.get("T_cam_from_rig") is None:
            continue
        world_from_cam = np.linalg.inv(np.asarray(camera["T_cam_from_rig"]) @ rig_from_world)
        origin, ray = world_from_cam[:3, 3], world_from_cam[:3, 2]
        if abs(ray[2]) < 1e-8 or (height - origin[2]) / ray[2] <= 0:
            raise ValueError("preset height is not in front of the calibrated cameras")
        intersections.append(origin + ray * ((height - origin[2]) / ray[2]))
    if len(intersections) != 4:
        raise ValueError("four calibrated cameras are required for preset placement")
    return xyz(np.mean(intersections, axis=0)).tolist()


def compile_calibrated_mission(document, *, launch_world, frame, calibration, yaw_rad=0.0,
                               require_coverage=True):
    """Use current camera frusta, not a previous rig's radius/height constants.

    Requires applied calibration/world and current launch. Produces an optical
    trial workspace; this is not a survey of obstacles or a physical cage.
    Full distorted LED projection remains the independent optical_check step.
    """
    import cv2
    from scipy.optimize import linprog

    launch = xyz(launch_world)
    nodes, _, _ = plan_nodes(document['request'], document['points'])
    heights = [launch[2] + .20] + [float(p[2]) for p, _ in nodes]
    low, high = min(heights), max(heights)
    world = calibration.get('world') or {}
    if world.get('is_set') is not True:
        raise ValueError('set world origin first')
    rig_from_world = np.asarray(world['T_rig_from_world'], dtype=float)
    ceiling = float('inf')
    used, constraints, offsets = [], [], []
    for name, camera in calibration.get('cameras', {}).items():
        if camera.get('T_cam_from_rig') is None:
            continue
        transform = np.asarray(camera['T_cam_from_rig'], dtype=float) @ rig_from_world
        ceiling = min(ceiling, float(np.linalg.inv(transform)[2, 3]) - .10)
        k = np.asarray(camera['K'], dtype=float)
        size = camera.get('image_size') or camera.get('resolution')
        width = size[0] if size else camera.get('image_width', calibration.get('image_width'))
        height = size[1] if size else camera.get('image_height', calibration.get('image_height'))
        if width is None or height is None:
            raise ValueError('current calibration is missing camera image dimensions')
        perimeter = np.array([[x,y] for x,y in (
            (15,15),(15,height/2),(15,height-15),
            (width-15,15),(width-15,height/2),(width-15,height-15),
            (width/2,15),(width/2,height-15))], dtype=float)
        normalized = cv2.undistortPoints(perimeter.reshape(-1,1,2),k,
                         np.asarray(camera.get('distortion',[0]*5),dtype=float)).reshape(-1,2)
        left, right = normalized[:3,0].max(), normalized[3:6,0].min()
        top, bottom = normalized[[0,3,6],1].max(), normalized[[2,5,7],1].min()
        for edge in ([1,0,-left],[-1,0,right],[0,1,-top],[0,-1,bottom],[0,0,1]):
            edge = np.asarray(edge)
            normal = edge @ transform[:3, :3]
            offset = float(edge @ transform[:3, 3])
            norm = float(np.linalg.norm(normal[:2]))
            for z in (low, high):
                constraints.append([-normal[0],-normal[1],norm])
                offsets.append(float(normal[2]*z+offset))
        used.append(name)
    if len(used) != 4:
        raise ValueError('four calibrated cameras are required to assess the current workspace')
    fit = linprog([0,0,-1], A_ub=constraints, b_ub=offsets,
                  bounds=[(None,None),(None,None),(0,None)], method='highs')
    # A long rectangular overlap has many equal-radius centers. Prefer the
    # calibrated optical-axis center rather than an arbitrary extreme LP vertex.
    reference=np.asarray(camera_path_center(calibration,(low+high)/2))
    tied_constraints=[list(row)+[0,0] for row in constraints]
    tied_offsets=list(offsets)
    for axis in (0,1):
        for sign in (-1,1):
            row=[0.]*5;row[axis]=sign;row[3+axis]=-1
            tied_constraints.append(row);tied_offsets.append(sign*reference[axis])
    center, radius = reference, None
    if fit.success and fit.x[2] > .03:
        tied = linprog([0,0,0,1,1], A_ub=tied_constraints, b_ub=tied_offsets,
                       bounds=[(None,None),(None,None),(fit.x[2]-1e-7,fit.x[2]),(0,None),(0,None)], method='highs')
        if tied.success:
            fit = tied
        center = np.array([fit.x[0],fit.x[1],(low+high)/2])
        radius = float(fit.x[2])
    maximum_height = ceiling - launch[2]
    result = compile_mission(document, launch_world=launch, frame=frame, yaw_rad=yaw_rad,
                             hard_radius_m=None, workspace_center_world_m=center,
                             maximum_height_m=maximum_height)
    # This inscribed disk is useful to display camera overlap. It is not the
    # physical cage, nor the full height-dependent camera field of view.
    # Admission uses the actual distorted projection of the complete path.
    coverage = optical_check(result, calibration)
    if require_coverage and not coverage['geometric_coverage']:
        raise ValueError(optical_blocker(result, coverage, document))
    result['workspace'].update(source='current_calibration_camera_frusta',
                               inscribed_radius_m=radius,
                               definition='current full-path camera projection; inscribed circle advisory only',
                               maximum_height_m=maximum_height,
                               calibration_date=calibration.get('calibration_date'),
                               physical_clearance_verified=False)
    result['optical_coverage'] = coverage
    return result


def _polynomial(a, b, va, vb, duration):
    # Rest-to-rest: same no-jerk seventh-order profile as firmware 2024.10
    # pptraj.c poly7_nojerk with v0=v1=a0=a1=0. This removes jerk steps when
    # entering/leaving a hold, while every axis follows the same straight line.
    # Keep existing nonzero-tangent curves geometrically unchanged.
    t = duration
    if np.all(va == 0) and np.all(vb == 0):
        delta = b - a
        return np.vstack((a, np.zeros((3, 3)),
                          35 * delta / t**4, -84 * delta / t**5,
                          70 * delta / t**6, -20 * delta / t**7)).T
    # Quintic Hermite for the established continuous-tangent curve segments.
    matrix = np.array(
        [
            [t**3, t**4, t**5],
            [3 * t**2, 4 * t**3, 5 * t**4],
            [6 * t, 12 * t**2, 20 * t**3],
        ]
    )
    tail = np.linalg.solve(matrix, np.stack((b - a - va * t, vb - va, np.zeros(3))))
    return np.vstack((a, va, np.zeros(3), tail, np.zeros((2, 3)))).T


def evaluate(piece, times, derivative=0):
    values = []
    for coefficients in piece["coefficients"][:3]:
        c = np.polynomial.polynomial.polyder(coefficients, derivative)
        values.append(np.polynomial.polynomial.polyval(times, c))
    return np.asarray(values).T


def _timed_circle_pieces(document, launch, frame, yaw_rad, speed):
    """C2 circle with smooth angular ramps, preserving points and lap count.

    Requires fixed geometry and explicit total-flight time. Produces ordinary
    Poly4D pieces, measured derivative bounds and planning times. Never sends
    commands, changes PID, or raises the existing 0.5m/s² / 2m/s³ limits.
    """
    request = document['request']
    total = number(request['flight_time_s'], 20., 120., 'flight_time_s')
    points = {p['id']: xyz(p['world_xyz_m']) for p in document['points']}
    a, b = points[request['point_a']], points[request['point_b']]
    center, u = (a+b)/2, (a-b)/2
    v = np.cross([0.,0.,1.], u)
    if np.linalg.norm(v) < 1e-6:
        v = np.cross([0.,1.,0.], u)
    v *= np.linalg.norm(u)/np.linalg.norm(v)
    center = frame.position_local(center, launch)
    u, v = frame.rotation_local_from_world @ u, frame.rotation_local_from_world @ v
    first = center + u
    staging = np.array([0.,0.,.2])
    return_speed = min(speed, RETURN_SPEED_MPS)

    def rest(start, end, limit):
        distance = float(np.linalg.norm(end-start))
        if distance <= 1e-6:
            return None
        duration = max(1., 2.1875*distance/limit,
                       math.sqrt(7.51319*distance/.5), (52.5*distance/2.)**(1/3))
        return {'duration_s': duration,
                'coefficients': _polynomial(start,end,np.zeros(3),np.zeros(3),duration).tolist()
                                + [[yaw_rad]+[0.]*7]}

    approach, returning = rest(staging,first,speed), rest(first,staging,return_speed)
    # Existing 4s TAKEOFF, 0.5s entry observation and 4s LAND are included;
    # firmware acceptance and measured descent may still take longer in reality.
    overhead = 8.5
    circle_s = total-overhead-RETURN_HOLD_S-sum(p['duration_s'] for p in (approach,returning) if p)
    ramp = 2.5
    if circle_s <= 2*ramp:
        raise ValueError('requested flight time leaves no feasible circle after approach/return/landing')
    angle = 2*math.pi*int(request.get('repeats',1))
    omega = angle/(circle_s-ramp)

    def sample(t):
        reverse = t > circle_s-ramp
        if t < ramp or reverse:
            q = max(0., min(1., (circle_s-t if reverse else t)/ramp))
            integral = 2.5*q**4-3*q**5+q**6
            theta = omega*ramp*integral
            if reverse: theta = angle-theta
            rate = omega*(10*q**3-15*q**4+6*q**5)
            accel = omega/ramp*(30*q**2-60*q**3+30*q**4)*(-1 if reverse else 1)
        else:
            theta, rate, accel = omega*(t-ramp/2), omega, 0.
        radial = u*np.cos(theta)+v*np.sin(theta)
        tangent = -u*np.sin(theta)+v*np.cos(theta)
        return center+radial, tangent*rate, -radial*rate**2+tangent*accel

    count = 8*int(request.get('repeats',1))
    knots = sorted(set(np.linspace(0.,circle_s,count+1).tolist()+[ramp,circle_s-ramp]))
    pieces, labels = ([approach], ['approach']) if approach else ([], [])
    for start, end in zip(knots,knots[1:]):
        duration = end-start
        pa,va,aa = sample(start)
        pb,vb,ab = sample(end)
        t = duration
        matrix = np.array([[t**3,t**4,t**5],[3*t**2,4*t**3,5*t**4],[6*t,12*t**2,20*t**3]])
        tail = np.linalg.solve(matrix,np.stack((pb-pa-va*t-.5*aa*t*t,vb-va-aa*t,ab-aa)))
        co = np.vstack((pa,va,.5*aa,tail,np.zeros((2,3)))).T
        pieces.append({'duration_s':t,'coefficients':co.tolist()+[[yaw_rad]+[0.]*7]})
        labels.append('path')
    if returning:
        pieces.append(returning)
        labels.append('return')
    pieces.append({'duration_s':RETURN_HOLD_S,'coefficients':[[float(v)]+[0.]*7 for v in staging]+[[yaw_rad]+[0.]*7]})
    labels.append('return_hold')
    peaks = {d:max(float(np.linalg.norm(evaluate(p,np.linspace(0.,p['duration_s'],501),d),axis=1).max())
                    for p in pieces) for d in (1,2,3)}
    if peaks[1] > speed+1e-6 or peaks[2] > .5+1e-6 or peaks[3] > 2.+1e-6:
        raise ValueError(f"{total:g}s circle exceeds unchanged dynamics limits: speed={peaks[1]:.3f}, acceleration={peaks[2]:.3f}, jerk={peaks[3]:.3f}; increase flight time")
    return pieces, labels, return_speed, {
        'mode':'continuous_circle_time_fit', 'target_total_flight_s':total,
        'planned_takeoff_s':4., 'planned_entry_observation_s':.5, 'planned_land_s':4.,
        'circle_s':circle_s, 'angular_ramp_s':ramp, 'repeats':int(request.get('repeats',1)),
        'peak_speed_mps':peaks[1], 'peak_acceleration_mps2':peaks[2], 'peak_jerk_mps3':peaks[3],
    }


def compile_mission(document, *, launch_world, frame, yaw_rad=0.0, hard_radius_m=0.30,
                    workspace_center_world_m=(0.0, 0.0, 0.0), maximum_height_m=0.56):
    """Freeze estimator origin at launch; keep workspace fixed in world coordinates.

    Requires: saved world points, current launch, calibrated workspace center.
    Produces: absolute planner coordinates and a separate fixed boundary center.
    Must not require: BLE, estimator readiness or flight authorization.
    """
    if document.get("schema") != SCHEMA:
        raise ValueError("unsupported world mission schema")
    launch = xyz(launch_world)
    workspace_center = xyz(workspace_center_world_m)
    boundary_local = frame.position_local(workspace_center, launch)[:2]
    nodes, speed, smooth = plan_nodes(document["request"], document["points"])
    lift = 0.20
    staging = launch + frame.vector_world([0.0, 0.0, lift])
    world = [staging]
    holds = [0.0]
    for p, hold in nodes:
        world.append(p)
        holds.append(hold)
    world.append(staging)
    holds.append(0.0)
    positions = np.array([frame.position_local(p, launch) for p in world])
    distances = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    durations = np.maximum(1.0, 1.9 * distances / speed)
    # Return to the frozen launch XY at staging height before LAND. The final
    # leg has its own slower rate; no waypoint or origin changes in flight.
    return_speed = min(speed, RETURN_SPEED_MPS)
    durations[-1] = max(1.0, 1.9 * distances[-1] / return_speed)
    velocities = np.zeros_like(positions)
    if smooth:
        for i in range(2, len(positions) - 2):
            velocities[i] = (positions[i + 1] - positions[i - 1]) / (
                durations[i - 1] + durations[i]
            )
    pieces, labels = [], []
    for i, duration in enumerate(durations):
        if distances[i] > 1e-6:
            co = _polynomial(
                positions[i],
                positions[i + 1],
                velocities[i],
                velocities[i + 1],
                duration,
            )
            pieces.append(
                {
                    "duration_s": float(duration),
                    "coefficients": co.tolist() + [[yaw_rad] + [0.0] * 7],
                }
            )
            labels.append(
                "approach"
                if i == 0
                else "return" if i == len(durations) - 1 else "path"
            )
        hold = holds[i + 1]
        if hold:
            pieces.append(
                {
                    "duration_s": hold,
                    "coefficients": [[float(v)] + [0.0] * 7 for v in positions[i + 1]]
                    + [[yaw_rad] + [0.0] * 7],
                }
            )
            labels.append("hold")
    pieces.append({"duration_s": RETURN_HOLD_S,
                   "coefficients": [[float(v)] + [0.0] * 7 for v in positions[-1]]
                   + [[yaw_rad] + [0.0] * 7]})
    labels.append('return_hold')
    timing = None
    if (document['request'].get('mode') == 'two_point'
            and document['request'].get('shape') == 'circle'
            and document['request'].get('flight_time_s') is not None):
        pieces, labels, return_speed, timing = _timed_circle_pieces(document,launch,frame,yaw_rad,speed)
    if not pieces or len(pieces) > 30:
        raise ValueError(
            "current uploader permits at most 30 pieces; reduce visits or repetitions"
        )
    # Uniform retiming preserves the geometric curve and C2 continuity.
    peak = {
        d: max(
            float(
                np.linalg.norm(
                    evaluate(p, np.linspace(0, p["duration_s"], 201), d), axis=1
                ).max()
            )
            for p in pieces
        )
        for d in (1, 2, 3)
    }
    factor = max(
        1.0, peak[1] / speed, math.sqrt(peak[2] / 0.5), (peak[3] / 2.0) ** (1 / 3)
    )
    for p, label in zip(pieces, labels):
        if label in {"hold", "return_hold"}:
            continue
        p["duration_s"] *= factor
        p["coefficients"] = [
            [float(c / factor**i) for i, c in enumerate(axis)]
            for axis in p["coefficients"]
        ]
    if sum(p["duration_s"] for p in pieces) > 120:
        raise ValueError(
            "mission exceeds 120 s; reduce duration, repetitions or distance"
        )
    preview, times, stages, offset = [], [], [], 0.0
    for p, label in zip(pieces, labels):
        ts = np.linspace(
            0, p["duration_s"], max(2, math.ceil(p["duration_s"] * 25) + 1)
        )
        preview.extend(evaluate(p, ts).tolist())
        times.extend((ts + offset).tolist())
        stages.append(
            {"phase": label, "start_s": offset, "end_s": offset + p["duration_s"]}
        )
        offset += p["duration_s"]
    coords = np.asarray(preview)
    workspace_radii = np.linalg.norm(coords[:, :2] - boundary_local, axis=1)
    if (
        (hard_radius_m is not None and
         max(float(workspace_radii.max()), float(np.linalg.norm(boundary_local))) + 0.03 >= hard_radius_m)
        or coords[:, 2].min() < 0.07
        or coords[:, 2].max() > maximum_height_m
    ):
        raise ValueError(
            "approach/path/return exceeds fixed world workspace envelope or vertical limits"
        )
    raw = encode_poly4d(pieces)
    return {
        "schema": "drone-mocap.world-poly4d.v1",
        "relative_position": False,
        "trajectory_id": 1,
        "n_pieces": len(pieces),
        "pieces": pieces,
        "duration_s": offset,
        "planned_total_flight_s": offset+8.5,
        "timing": timing,
        "payload_hex": raw.hex(),
        "payload_sha256": hashlib.sha256(raw).hexdigest(),
        "launch_world_m": launch.tolist(),
        "return_speed_mps": return_speed,
        "return_hold_s": RETURN_HOLD_S,
        "world_nodes_m": [p.tolist() for p, _ in nodes],
        "preview_local_xyz_m": preview,
        "preview_times_s": times,
        "stages": stages,
        "preview_world_xyz_m": [
            (launch + frame.vector_world(p)).tolist() for p in coords
        ],
        "speed_limit_mps": speed,
        "motion_profile": "continuous_circle_c2_timefit_v1" if timing else "septic_rest_to_rest_v1",
        "dynamics_limits": {"speed_mps": speed, "acceleration_mps2": 0.5,
                            "jerk_mps3": 2.0},
        "yaw_rad": yaw_rad,
        "maximum_horizontal_m": float(np.linalg.norm(coords[:, :2], axis=1).max()),
        "maximum_height_m": float(coords[:, 2].max()),
        "workspace": {
            "center_world_m": workspace_center.tolist(),
            "center_local_xy_m": boundary_local.tolist(),
            "radius_m": None if hard_radius_m is None else float(hard_radius_m),
            "maximum_path_radius_m": float(workspace_radii.max()),
            "launch_radius_m": float(np.linalg.norm(boundary_local)),
            "margin_m": 0.03,
            "definition": "fixed calibration-derived center; not the aircraft launch or moving target",
        },
    }


def optical_check(trajectory, calibration, *, margin_px=15):
    """Geometric projection only; no claim of measured LED detection."""
    # The always-on web service stays camera-library-free until projection is requested.
    from .calibration import camera_parameters
    from .geometry import CameraCalibration, project_point
    from .world import WorldFrame

    if not WorldFrame.is_set(calibration):
        raise ValueError("set world origin first")
    world_to_rig = np.asarray(calibration["world"]["T_rig_from_world"])
    checks = {}
    samples = np.asarray(trajectory["preview_world_xyz_m"])
    rig_samples = samples @ world_to_rig[:3, :3].T + world_to_rig[:3, 3]
    visible = []
    for name, item in calibration.get("cameras", {}).items():
        if item.get("T_cam_from_rig") is None:
            continue
        k, d, t = camera_parameters(calibration, name)
        cam = CameraCalibration(name, k, d, t)
        size = item.get("image_size") or calibration.get("image_size")
        if size is None:
            size = item.get("resolution") or calibration.get("resolution")
        if size is None:
            size = [calibration.get("image_width"), calibration.get("image_height")]
        if not all(isinstance(v, (int, float)) and v > 0 for v in size):
            raise ValueError(f"camera image size missing: {name}")
        width, height = size
        margins = []
        for rig in rig_samples:
            marker_margins = []
            # 4 cm projected marker extent; do not confuse point coverage with deck coverage.
            for delta in (
                [0, 0, 0],
                [0.04, 0, 0],
                [-0.04, 0, 0],
                [0, 0.04, 0],
                [0, -0.04, 0],
            ):
                try:
                    x, y = project_point(cam, rig + world_to_rig[:3, :3] @ delta)
                    marker_margins.append(float(min(x, y, width - 1 - x, height - 1 - y)))
                except ValueError:
                    marker_margins.append(-1e9)
            margins.append(min(marker_margins))
        worst = int(np.argmin(margins))
        inside = np.asarray(margins) >= margin_px
        rays = rig_samples - np.linalg.inv(t)[None, :3, 3]
        visible.append((inside, rays))
        checks[name] = {
            "minimum_margin_px": margins[worst],
            "minimum_margin_index": worst,
            "inside": margins[worst] >= margin_px,
        }
    visible_count = np.count_nonzero([inside for inside, _ in visible], axis=0) if visible else np.zeros(len(samples), dtype=int)
    has_pair = np.zeros(len(samples), dtype=bool)
    for (inside_a, ray_a), (inside_b, ray_b) in combinations(visible, MIN_PATH_CAMERAS):
        noncollinear = (np.linalg.norm(np.cross(ray_a, ray_b), axis=1) >
                        1e-6 * np.linalg.norm(ray_a, axis=1) * np.linalg.norm(ray_b, axis=1))
        has_pair |= inside_a & inside_b & noncollinear
    blocked = ~has_pair
    edges = np.flatnonzero(np.diff(np.r_[False, blocked, False]))
    return {
        "geometric_coverage": len(checks) == 4 and not bool(blocked.any()),
        "measured_optical_coverage": False,
        "cameras": checks,
        "required_cameras": MIN_PATH_CAMERAS,
        "minimum_visible_cameras": int(visible_count.min()),
        "margin_px": margin_px,
        "outside_sample_ranges": [[int(a), int(b - 1)] for a, b in edges.reshape(-1, 2)],
    }


def optical_blocker(trajectory, coverage, document):
    """Explain which camera and route location failed the existing projection rule."""
    prefix = 'current approach/path/return leaves camera projection: '
    if len(coverage['cameras']) != 4:
        return prefix + '4대 카메라 투영에 필요한 보정 정보가 없습니다.'
    first, last = coverage['outside_sample_ranges'][0]
    samples = np.asarray(trajectory['preview_world_xyz_m'][first:last+1])
    label = next((p.get('name', p['id']) for p in document['points']
                  if np.any(np.linalg.norm(samples - p['world_xyz_m'], axis=1) <= .001)),
                 f"경로 시작 후 {trajectory['preview_times_s'][first]:.1f}초")
    return prefix + (f"{label} 부근에서 최소 {coverage['required_cameras']}대의 서로 다른 시야가 필요합니다. "
                     f"경로 중 최소 {coverage['minimum_visible_cameras']}대 투영.")


def mission_plan_preview(trajectory, coverage):
    """Display data from the compiled plan; excludes coefficients and upload payload."""
    fields = ('launch_world_m', 'preview_world_xyz_m', 'preview_times_s', 'stages',
              'duration_s', 'planned_total_flight_s', 'speed_limit_mps', 'n_pieces')
    return {'trajectory': {key: trajectory[key] for key in fields}, 'coverage': coverage}


def load_mission(path, root):
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if document.get("schema") != SCHEMA or document.get("identity") != identity(root):
        raise ValueError("mission code/calibration/frame changed; prepare again")
    plan_nodes(document["request"], document["points"])
    return document


def authorization_conditions(document, envelope):
    from .flight_envelope import observation_authorization_conditions

    result = observation_authorization_conditions(
        envelope, lift_m=0.20, takeoff_s=4.0, observe_s=0.5, land_s=4.0
    )
    # The old hover-observation disk is not the current optical workspace.
    # Calibration + source hashes bind the workspace algorithm and its inputs.
    result.pop('hard_radius_m', None)
    result.update(
        workspace_policy='current_calibration_camera_frusta_with_full_path_projection',
        world_mission_sha256=hashlib.sha256(
            json.dumps(document, sort_keys=True, allow_nan=False).encode()
        ).hexdigest(),
        world_mission_mode=document["request"]["mode"],
        execution="absolute_poly4d_approach_path_return_measured_land",
    )
    return result
