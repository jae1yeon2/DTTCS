# DTTCS — Drone Tracking and Trajectory Control System

**Low-cost motion capture and trajectory control for indoor drone research.**

DTTCS uses four monochrome cameras to measure where a target moves in a room. You can record the path of a single bright marker, use a pair of LEDs to locate their midpoint, or track a Crazyflie fitted with an Active Marker Deck. The browser shows the camera views, the reconstructed 3D position, and the path the aircraft was asked to fly.

We built the system to study indoor flight with an external position reference. The Jetson triangulates marker observations and sends measurements over Crazyradio. The Crazyflie estimates its state and runs its flight controller onboard. The cameras can also be used on their own to record hand-guided motion.

## Experimental results

We recorded the same moving target with DTTCS and an OptiTrack reference system. For each recording we aligned the clocks and fitted a rigid transform between the coordinate frames. The table gives the 3D position error on matched, valid samples. The last column shows how often DTTCS returned a valid pose during the comparison interval.

| Motion | Duration | 3D position RMSE | Valid pose samples |
| --- | ---: | ---: | ---: |
| Autonomous flight, two circular laps | 50.0 s | 19.1 mm | 2,125 / 2,127 |
| Autonomous flight, three circular laps | 50.0 s | 18.7 mm | 1,944 / 1,945 |
| Free motion, run 1 | 62.0 s | 24.0 mm | 1,167 / 1,236 |
| Free motion, run 2 | 70.1 s | 33.5 mm | 1,203 / 1,494 |

Across the two circular flights, 95% of matched samples were within 4.2 cm of the reference in each run. We also compared **distance flown** with the commanded route, including the approach and return. OptiTrack measured 7.23 m for a 6.71 m command and 9.62 m for an 8.92 m command, about 8 cm of extra travel per commanded metre. This measures total distance over the route. The table measures agreement between the two tracking systems at individual samples.

## Hardware and software

| | Lab configuration |
| --- | --- |
| Host | NVIDIA Jetson Orin Nano Super, JetPack 6.2.2, L4T 36.5.0, Ubuntu 22.04.5, kernel `5.15.185-tegra` |
| Cameras | Arducam B0267 CamArray with four OV9281 monochrome sensors. One V4L2 device delivers a 5120 × 800 grayscale frame containing four 1280 × 800 views. Default capture is 45 fps and video recording is 15 fps. |
| Camera software | Python 3.10.12, OpenCV 4.8.0 with `cv2.aruco`, NumPy 1.21.5, SciPy 1.8.0 |
| Aircraft | Crazyflie 2.1+, Active Marker Deck and Crazyradio USB. The reference setup used STM/nRF tag `2026.08` and CRTP protocol 12. |
| Radio software | `cflib` 0.1.33 and PyUSB 1.3.1 in a separate Python environment |

## Run on a Jetson

Install the CamArray driver for your Jetson kernel. Check that `v4l2-ctl -d /dev/video0 --list-formats-ext` lists the combined grayscale format and that system Python can import `cv2.aruco`. Run these commands from the repository root.

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements-camera.txt
.venv/bin/pip install --no-deps -e .

python3 -m venv .venv-crazyflie
.venv-crazyflie/bin/pip install -r requirements-crazyflie.txt
.venv-crazyflie/bin/pip install --no-deps -e .

DRONE_MOCAP_CONFIG=config/default.yaml .venv/bin/uvicorn \
  drone_mocap.control:app --host 0.0.0.0 --port 8080
```

Open `http://<jetson-ip>:8080` on your lab network. The browser has camera, aircraft and host controls. Use a trusted network. For automatic startup, adapt the [systemd service](systemd/drone-mocap.service.example) to your checkout and service account.

## From camera measurements to a flight

1. **Calibrate.** Check the four previews. In **Calibration**, record overlapping views of the checkerboard or AprilTag grid and apply the result. In **World Origin**, establish the room axes. For a new flight installation, use the stationary Active Marker origin with three identified LEDs.
2. **Track.** Select a bright point, a pair of LEDs, or the Active Marker in **Tracking**. Record positions to `recordings/`. Four-camera video recording saves images and timestamps under `camera_recordings/`.
3. **Define a mission.** In **World Missions**, choose a timed hover, ordered waypoints, a two-point line or circle, or a preset clover or 3D wave. Capture coordinates in the calibrated room and preview the approach, route and return. You can create a route from scratch. Saved routes are local to your installation and tied to its calibration.
4. **Prepare and fly.** Set your aircraft URI in [the radio configuration](config/crazyflie_transport.json) and grant USB access using the [Crazyradio rules](systemd/99-bitcraze.rules). Copy [the flight envelope template](examples/flight_envelope.template.json) to `config/flight_envelope.json`. Enter your measured clearances, tracking range and operating limits, with their source and date. With the aircraft stationary, run motor-free preparation. The operator starts the flight from the browser after preparation. Mission reports and command events are saved under `artifacts/flight/`.

## License and contact

DTTCS is available under the [MIT License](LICENSE). If you use it in your research, I’d love to hear what you used it for or exchange ideas about the results. You’re welcome to write to [heenseo2@naver.com](mailto:heenseo2@naver.com).
