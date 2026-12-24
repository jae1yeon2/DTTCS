# DTTCS — Drone Tracking and Trajectory Control System

**A browser GUI for low-cost indoor motion capture, trajectory generation, and closed-loop drone flight.**

<p align="center">
  <img src="docs/images/flight-cage.png" width="49%" alt="Crazyflie in the flight cage during the OptiTrack experiment">
  <img src="docs/images/camera-views.jpg" width="49%" alt="Overhead Jetson and camera mounts above the DTTCS live camera views">
</p>

*The flight cage and Crazyflie (left). The overhead Jetson, camera mounts, and live DTTCS interface (right).*

DTTCS lets you design a 3D route, fly it with a Crazyflie, and see how closely the aircraft follows it. For example, you can use a tracked LED to mark the two ends of a circle’s diameter, choose three laps, and preview the flight from takeoff through return and landing. During the flight, the GUI overlays the planned route and the path measured by four cameras in the same 3D view.

The Jetson generates a timed trajectory and uploads it over Crazyradio. During flight it triangulates the aircraft’s markers and sends position measurements back to the Crazyflie. The onboard estimator and flight controller use that feedback to follow the trajectory. The same camera setup can be used independently to record a single marker’s 3D path.

## Plan, fly, and review in the GUI

| Step | What you do in the browser |
| --- | --- |
| Set up the room | Check the four live views in **Cameras**. Collect overlapping checkerboard or AprilTag views in **Calibration**, apply the result, then set the room axes in **World Origin**. For a new flight installation, use the stationary Active Marker origin with three identified LEDs. |
| Generate a trajectory | In **World Missions**, capture points in room coordinates. Hold at one point, visit waypoints in a chosen order, or define a straight out-and-back or a circle from two endpoints. For a clover or a 3D wave, choose a preset and set its scale. The preview includes the approach and return to the launch point. Routes can be saved and reopened with the same calibration. |
| Fly the route | With the aircraft stationary, select Active Marker tracking and run **motor-free preparation**. DTTCS checks the live pose and radio link, uploads the trajectory, and reads it back. Press **Start** to request one flight. The mission sequence covers takeoff, trajectory execution, return, and landing. |
| Compare plan and flight | The dashed line shows the plan and the solid white line shows the measured flight path. After landing you can inspect the trace and review the mission report, telemetry, and command events in `artifacts/flight/`. |

For tracking alone, **Tracking** supports a single bright point, the midpoint of two LEDs, or the position and orientation of the Active Marker. Position recordings are saved under `recordings/`. Four-camera video and frame timestamps are saved under `camera_recordings/`.

## Circular flight results

We used DTTCS to command two circular flights and independently recorded the aircraft with OptiTrack. We aligned the timestamps and coordinate frames for each recording. **Position RMSE** measures how far apart the DTTCS and OptiTrack position estimates were across matched samples. **Distance flown** compares the length of the commanded route with the distance OptiTrack measured over the approach, laps, and return.

| Mission | DTTCS vs. OptiTrack position RMSE | Valid DTTCS samples in 50 s | Commanded distance | Distance flown |
| --- | ---: | ---: | ---: | ---: |
| Two circular laps | 19.1 mm | 2,125 / 2,127 | 6.71 m | 7.23 m (+7.8%) |
| Three circular laps | 18.7 mm | 1,944 / 1,945 | 8.92 m | 9.62 m (+7.9%) |

In each flight, 95% of matched position samples agreed within 4.2 cm. Over the full commanded route, the aircraft travelled about 8 cm farther per commanded metre.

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

Before flying, set the aircraft URI in [the radio configuration](config/crazyflie_transport.json) and grant USB access using the [Crazyradio rules](systemd/99-bitcraze.rules). Copy [the flight envelope template](examples/flight_envelope.template.json) to `config/flight_envelope.json` and enter the measured clearances, tracking range, and operating limits for your installation.

## Thesis and measurement requests

Email [heenseo2@naver.com](mailto:heenseo2@naver.com?subject=DTTCS%20thesis%20and%20measurements) for a copy of the thesis or detailed measurements from the OptiTrack experiments. Let me know whether you’re interested in position and orientation accuracy, trajectory tracking, or single-marker tests, and I’ll send you the relevant material.

## License

DTTCS is available under the [MIT License](LICENSE). If you use it in your research, I’d love to hear how you used it and discuss your results.
