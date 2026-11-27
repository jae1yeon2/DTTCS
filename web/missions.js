"use strict";
const $ = (id) => document.getElementById(id);
function clearedTrailTime() {
  try {
    const stamp = Number(localStorage.getItem('worldMissionTrailClearedAt'));
    return Number.isFinite(stamp) && stamp > 0 ? stamp : 0;
  } catch (_) { return 0; }
}
const view = {
  points: [],
  draftSelected: false,
  planned: [],
  plannedLegs: [],
  blockedLegs: [],
  actual: [],
  current: null,
  session: {},
  yaw: -0.7,
  pitch: 0.65,
  zoom: 1,
  center: [0, 0, 0.2],
  dirty: false,
  previews: false,
  trailAfter: clearedTrailTime(),
  trailClearedAt: clearedTrailTime(),
  trailRevision: 0,
  trailSource: null,
  cameraRunning: false,
  cameraViews: [],
  cameraViewKey: "",
  showCameraViews: true,
  autoOverview: true,
  overviewPoints: [],
  leaving: false,
  readEpoch: 0,
  trailSessionId: null,
  savedSetup: null,
  navigationRefreshPending: false,
};
const reads = new Set();
async function api(path, body, method) {
  const read = !body && (!method || method === "GET");
  const abort = new AbortController();
  if (read) reads.add(abort);
  const timer = setTimeout(() => abort.abort(), read ? 2500 : 60000);
  try {
    const r = await fetch(path, {
      method: method || (body ? "POST" : "GET"),
      headers: { "Content-Type": "application/json" },
      cache: read ? "no-store" : "default",
      body: body ? JSON.stringify(body) : undefined,
      signal: abort.signal,
    });
    const x = await r.json();
    if (!r.ok)
      throw new Error(
        typeof x.detail === "string" ? x.detail : JSON.stringify(x.detail || x),
      );
    return x;
  } catch (error) {
    if (error.name === "AbortError")
      throw new Error(
        read
          ? "상태 응답 지연 · 다시 확인 중"
          : "요청 응답이 늦습니다. 현재 상태를 확인하세요. 자동 재실행하지 않습니다.",
      );
    throw error;
  } finally {
    clearTimeout(timer);
    reads.delete(abort);
  }
}
function message(text, error = false) {
  $("message").textContent = text;
  $("message").classList.toggle("error", error);
  $("message").style.display = "block";
  clearTimeout(message.timer);
  message.timer = setTimeout(
    () => ($("message").style.display = "none"),
    12000,
  );
}
function run(fn) {
  return async (event) => {
    const button = event?.currentTarget;
    const label = button?.textContent;
    if (button?.dataset.busy) return;
    if (button) {
      button.dataset.busy = "1";
      button.disabled = true;
      button.textContent = "처리 중…";
    }
    try {
      await fn();
    } catch (e) {
      message(e.message, true);
    } finally {
      if (button) {
        delete button.dataset.busy;
        button.textContent = label;
        button.disabled = false;
      }
      renderControls();
    }
  };
}
function request() {
  const timed = $("mode").value === "two_point" && $("shape").value === "circle" && $("fitTime").checked;
  return {
    mode: $("mode").value,
    point_id: $("pointId").value,
    point_a: $("pointA").value,
    point_b: $("pointB").value,
    order: [...document.querySelectorAll("#waypointOrder select")].map(
      (s) => s.value,
    ),
    hold_s: +$("hold").value,
    speed_mps: timed ? 0.5 : +$("speed").value,
    flight_time_s: timed ? +$("flightTime").value : null,
    repeats: +$("repeats").value,
    shape: $("shape").value,
    preset: $("preset").value,
    scale_m: +$("scale").value,
    height_m: +$("presetHeight").value,
  };
}
const modes = {
  hover: {
    title: "지정 좌표 호버",
    points: 1,
    description: "한 좌표로 이동한 뒤 입력한 시간 동안 그 위치를 유지합니다.",
  },
  waypoints: {
    title: "좌표 순서 지정",
    points: 5,
    description:
      "저장한 좌표를 원하는 순서로 방문합니다. 순서별로 같은 좌표를 다시 선택할 수 있습니다.",
  },
  two_point: {
    title: "두 지점 왕복 / 원",
    points: 2,
    description:
      "두 좌표 사이를 왕복하거나, 두 좌표를 지름으로 하는 원을 반복합니다.",
  },
  preset: {
    title: "복합 경로 선택",
    points: 0,
    description:
      "네 잎 루프와 입체 웨이브 중 하나를 선택합니다. 카메라 보정을 기준으로 배치하며 좌표 지정은 필요 없습니다.",
  },
};
function populatePointSelect(select, defaultIndex = 0) {
  const old = select.value;
  select.replaceChildren(
    new Option("좌표 선택", ""),
    ...view.points.map((p) => new Option(`지점 ${p.id.slice(1)}`, p.id)),
  );
  select.value = view.points.some((p) => p.id === old)
    ? old
    : old
      ? ""
      : view.points[defaultIndex]?.id || "";
}
function syncWaypointOrder(refresh = false) {
  const count = Number($("waypointCount").value) || 5;
  const existing = [...document.querySelectorAll("#waypointOrder select")];
  if (existing.length === count && !refresh) return;
  $("waypointOrder").replaceChildren();
  for (let i = 0; i < count; i++) {
    const label = document.createElement("label");
    label.textContent = `${i + 1}번째`;
    const select = document.createElement("select");
    // Keep the node so a previously chosen coordinate is never silently reordered.
    const field = existing[i] || select;
    populatePointSelect(field, i);
    field.onchange = fields;
    label.append(field);
    $("waypointOrder").append(label);
  }
}
function selectionProblem() {
  const r = request();
  if (r.mode === "preset") return "";
  const ids =
    r.mode === "waypoints"
      ? r.order
      : r.mode === "two_point"
        ? [r.point_a, r.point_b]
        : [r.point_id];
  if (!ids.length || ids.some((id) => !view.points.some((p) => p.id === id)))
    return "이번 모드에서 사용할 좌표를 모두 선택하세요.";
  if (r.mode === "two_point" && r.point_a === r.point_b)
    return "서로 다른 두 좌표를 선택하세요.";
  return "";
}
function updateModeUi() {
  const mode = $("mode").value;
  const circle = mode === "two_point" && $("shape").value === "circle";
  $("circleTiming").hidden = !circle;
  $("speed").disabled = circle && $("fitTime").checked;
  $("speedLabel").textContent = circle && $("fitTime").checked ? "자동 맞춤 · 최대 0.50 m/s" : "속도 상한 (m/s)";
  const info = modes[mode];
  const count =
    mode === "waypoints" ? Number($("waypointCount").value) || 5 : info.points;
  document
    .querySelectorAll("[data-modes]")
    .forEach((e) => (e.hidden = !e.dataset.modes.split(" ").includes(mode)));
  syncWaypointOrder();
  $("modeRequirement").textContent =
    mode === "waypoints"
      ? `${count}개 방문 순서 · 저장 좌표 최대 20개`
      : mode === "preset"
        ? "좌표 지정 없이 경로 선택"
        : `필요한 좌표 ${count}개`;
  $("modeDescription").textContent = info.description;
  $("pointsTitle").textContent = `${info.title} · 좌표`;
  $("pointRequirement").textContent =
    mode === "waypoints"
      ? `${count}개 순서에 사용할 좌표를 지정하고 아래에서 방문 순서를 정하세요.`
      : `사용할 좌표 ${count}개를 지정하거나 저장된 좌표에서 선택하세요.`;
  $("pointCount").textContent = `${view.points.length}개 저장`;
  $("anchorLabel").textContent = "호버 좌표";
  $("tab-points").hidden = mode === "preset";
  $("tab-route").textContent = mode === "preset" ? "2 경로" : "3 경로";
  $("tab-run").textContent = mode === "preset" ? "3 실행" : "4 실행";
  document
    .querySelector(".steps")
    .classList.toggle("no-points", mode === "preset");
  $("modeNext").dataset.next = mode === "preset" ? "route" : "points";
  $("modeNext").textContent =
    mode === "preset" ? "경로 선택으로 →" : "좌표 지정으로 →";
  $("modeNextHint").textContent =
    mode === "preset"
      ? "다음 단계에서 모양·크기·높이를 정하면 경로를 바로 표시합니다."
      : "밝은 점이나 드론 LED로 좌표를 찍거나, 저장된 경로를 불러오세요.";
  $("holdLabel").textContent =
    mode === "hover" ? "호버 시간 (초)" : "지점 유지 시간 (초)";
  $("hold").closest("label").hidden =
    mode === "preset" ||
    (mode === "two_point" && $("shape").value === "circle");
  $("routeSummary").textContent =
    `${info.title} · ${mode === "waypoints" ? count + "개 방문 순서" : mode === "preset" ? "카메라 기준 자동 배치" : "좌표 " + count + "개"}`;
  $("selectionInfo").textContent =
    selectionProblem() || "좌표 선택 완료 · 다음 단계에서 경로를 확인하세요.";
}
function fields() {
  updateModeUi();
  view.dirty = true;
  view.planned = [];
  view.plannedLegs = [];
  view.blockedLegs = [];
  view.overviewPoints = [];
  $("planInfo").textContent = "설정 변경됨 · 경로를 다시 확인하세요.";
  renderControls();
  draw();
  clearTimeout(fields.previewTimer);
  if ($("mode").value === "preset" && document.body.dataset.step === "route")
    fields.previewTimer = setTimeout(
      () => previewRoute().catch((e) => message(e.message, true)),
      200,
    );
}
function renderLibrary(items) {
  const key = JSON.stringify(items);
  if (view.libraryKey === key) return;
  view.libraryKey = key;
  const selected = $("savedRoutes").value;
  $("savedRoutes").replaceChildren(
    new Option("저장된 경로 선택", ""),
    ...items.map((item) => new Option(item.name, item.id)),
  );
  if (items.some((item) => item.id === selected))
    $("savedRoutes").value = selected;
}
function applyDraft(data) {
  const r = data.draft_request;
  if (!r || !modes[r.mode]) return;
  $("mode").value = r.mode;
  $("fitTime").checked = r.flight_time_s !== null;
  $("flightTime").value = String(r.flight_time_s || 50);
  for (const [key, id] of Object.entries({
    hold_s: "hold",
    speed_mps: "speed",
    repeats: "repeats",
    shape: "shape",
    preset: "preset",
    scale_m: "scale",
    height_m: "presetHeight",
  })) {
    if (r[key] !== undefined) $(id).value = String(r[key]);
  }
  $("waypointCount").value = String(Math.max(2, r.order?.length || 5));
  syncWaypointOrder();
  for (const [key, id] of Object.entries({
    point_id: "pointId",
    point_a: "pointA",
    point_b: "pointB",
  })) {
    if (r[key]) $(id).value = r[key];
  }
  [...document.querySelectorAll("#waypointOrder select")].forEach((s, i) => {
    if (r.order?.[i]) s.value = r.order[i];
  });
  $("routeName").value = data.draft_name || "";
  $("loadedInfo").textContent = data.draft_name
    ? `${data.draft_name} · ${data.points.length}개 좌표 불러옴`
    : "";
  fields();
  fit();
}
$("savedRoutes").onchange = renderControls;
$("saveRoute").onclick = run(async () => {
  const saved = await api("/api/world-missions/library/save", {
    name: $("routeName").value,
    request: request(),
  });
  renderLibrary(saved.library);
  $("savedRoutes").value = saved.id;
  message("좌표·방문 순서·설정을 저장했습니다.");
});
$("loadRoute").onclick = run(async () => {
  const loaded = await api("/api/world-missions/library/load", {
    id: $("savedRoutes").value,
  });
  view.draftSelected = true;
  renderPoints(loaded);
  applyDraft(loaded);
  selectStep("route");
  if ($("mode").value !== "preset") await previewRoute();
  message("저장된 경로를 불러왔습니다.");
});
$("newRoute").onclick = () => {
  if (view.session.running) return;
  view.draftSelected = false;
  clearDisplayedTrail();
  renderPoints({ points: [], points_current: true });
  $("routeName").value = "";
  $("loadedInfo").textContent = "새 경로 · 좌표를 추가하세요.";
  $("savedRoutes").value = "";
  fields();
};
const pointColors = ["#9dd8ef", "#e8b879", "#b7a6ee", "#86cfab", "#ee9da7", "#c5cf86"];
function pointColor(p) {
  const number = Number(p.id.replace(/^P/, ""));
  return pointColors[Math.max(0, (Number.isFinite(number) ? number : 1) - 1) % pointColors.length];
}
function pointLabel(p) { return /^P\d+$/.test(p.id) ? p.id.slice(1) + "번" : p.id; }
function editingCoordinates() {
  return document.body.dataset.step !== "run" && !view.session.running;
}
function updateCurrentPoint(t, running) {
  clearTimeout(updateCurrentPoint.timer);
  const p = t.pose, age = t.pose_processing?.capture_age_s;
  // Capture age comes from Jetson's monotonic clock. Browser wall time is a
  // different clock: comparing it with timestamp_unix_s hid fresh positions.
  const valid = running && p?.valid && p.frame_name === "world" &&
    Number.isFinite(age) && age >= 0 && age <= 1 &&
    [p.x, p.y, p.z].every(Number.isFinite);
  view.current = valid ? [p.x, p.y, p.z] : null;
  if (valid && !(view.showCameraViews && view.cameraViews.length && !view.autoOverview)) {
    const key = `${view.calibration || ''}:${t.target || ''}`;
    const rect = $("scene").getBoundingClientRect();
    const [x,y,z] = view.current.map((v,i)=>v-view.center[i]);
    const a = Math.cos(view.yaw)*x-Math.sin(view.yaw)*y;
    const b = Math.sin(view.yaw)*x+Math.cos(view.yaw)*y;
    const scale = Math.min(rect.width,rect.height)*.6*view.zoom;
    const px = rect.width/2+a*scale;
    const py = rect.height/2+(Math.sin(view.pitch)*b-Math.cos(view.pitch)*z)*scale;
    if (updateCurrentPoint.fittedFor !== key || px<24 || py<24 ||
        px>rect.width-24 || py>rect.height-24) {
      updateCurrentPoint.fittedFor = key;
      fit(true);
    }
  }
  if (valid) updateCurrentPoint.timer = setTimeout(() => {
    view.current = null;
    draw();
  }, Math.max(0, (1 - age) * 1000));
  draw();
}
function renderPoints(data) {
  if (JSON.stringify(view.points) !== JSON.stringify(data.points))
    view.dirty = true;
  view.points = data.points;
  $("points").replaceChildren();
  if (!data.points.length) {
    const empty = document.createElement("li");
    empty.className = "empty-points";
    empty.textContent = "아직 지정한 좌표가 없습니다.";
    $("points").append(empty);
  }
  for (const p of data.points) {
    const li = document.createElement("li");
    const text = document.createElement("span");
    text.className = "point-label";
    text.style.color = pointColor(p);
    text.textContent = `${pointLabel(p)} · ${p.world_xyz_m.map((v) => v.toFixed(3)).join(", ")} m`;
    li.append(text);
    const replace = document.createElement("button");
    replace.textContent = "현재 위치로";
    replace.onclick = run(async () => {
      renderPoints(await api("/api/world-missions/capture", { id: p.id }));
      fields();
    });
    const del = document.createElement("button");
    del.textContent = "삭제";
    del.onclick = run(async () => {
      renderPoints(
        await api("/api/world-missions/points/" + p.id, null, "DELETE"),
      );
      fields();
    });
    li.append(replace, del);
    $("points").append(li);
  }
  for (const s of document.querySelectorAll(".pointSelect")) {
    populatePointSelect(s, s.id === "pointB" ? 1 : 0);
  }
  syncWaypointOrder(true);
  updateModeUi();
  renderSetupStatus(data);
  draw();
}
function renderSetupStatus(data) {
  const setup = data.setup_status;
  if (!setup || setup.available === false) {
    const previous = view.savedSetup;
    $("calibration").textContent = previous?.calibration_applied && previous?.world_origin_applied
      ? "마지막 확인: 보정·월드 원점 적용됨 · 현재 상태 다시 확인 중"
      : "보정·월드 원점 상태 확인 중";
    return;
  }
  view.savedSetup = setup;
  $("calibration").textContent = !setup
    ? (data.points_current ? "현재 월드 원점에 저장된 좌표" : "저장 좌표의 보정·원점을 확인하세요")
    : !setup.calibration_applied ? "카메라 보정을 먼저 적용하세요"
    : !setup.world_origin_applied ? "보정 적용됨 · 월드 원점을 설정하세요"
    : !data.points_current ? "보정·월드 원점 적용됨 · 이전 좌표는 현재 원점에서 다시 지정하세요"
    : "보정·월드 원점 적용됨 · 현재 원점 좌표 사용";
}
function fit(includeOrigin = false) {
  const p = [
    ...(includeOrigin ? [[0,0,0]] : []),
    ...view.planned,
    ...view.points.map((p) => p.world_xyz_m),
    ...(editingCoordinates() ? [] : view.actual),
    ...(view.current ? [view.current] : []),
  ];
  if (view.showCameraViews && view.cameraViews.length) {
    view.autoOverview = true;
    view.overviewPoints = p;
    draw();
    return;
  }
  if (!p.length) return;
  view.center = [0, 1, 2].map(
    (a) =>
      (Math.min(...p.map((x) => x[a])) + Math.max(...p.map((x) => x[a]))) / 2,
  );
  view.zoom =
    1 /
    Math.max(
      0.25,
      ...[0, 1, 2].map(
        (a) =>
          Math.max(...p.map((x) => x[a])) - Math.min(...p.map((x) => x[a])),
      ),
    );
  draw();
}
function draw() {
  if (draw.pending || view.leaving || document.hidden) return;
  draw.pending = requestAnimationFrame(() => {
    draw.pending = null;
    paint();
  });
}
let missionScene = null;
function paint() {
  const editing = editingCoordinates();
  const cameraViews = view.showCameraViews ? view.cameraViews : [];
  $("actualLegend").hidden = editing;
  const canvas = $("scene"),
    rect = canvas.getBoundingClientRect(),
    dpr = Math.min(2, devicePixelRatio || 1);
  if (!rect.width || !rect.height) return;
  const width = Math.round(rect.width * dpr),
    height = Math.round(rect.height * dpr);
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;
  let overview = null;
  if (cameraViews.length) {
    const key = `${rect.width}:${rect.height}:${view.yaw}:${view.pitch}:${view.cameraViewKey}`;
    if (key !== missionScene?.key || view.overviewPoints !== missionScene.points) {
      missionScene = {key, points: view.overviewPoints, fit: CameraScene.overview(
        cameraViews, rect.width, rect.height, view.yaw, -view.pitch,
        {scaleFactor: .6, extraPoints: view.overviewPoints})};
    }
    overview = missionScene.fit;
    if (view.autoOverview) {
      view.center = overview.center;
      view.zoom = overview.zoom;
    }
  }
  const c = canvas.getContext("2d");
  c.setTransform(dpr, 0, 0, dpr, 0, 0);
  c.clearRect(0, 0, rect.width, rect.height);
  $("emptyScene").hidden = !!(
    view.points.length ||
    view.planned.length ||
    (!editing && view.actual.length) || view.current || cameraViews.length
  );
  const w = rect.width,
    h = rect.height,
    scale = Math.min(w, h) * 0.6 * view.zoom;
  function project(p) {
    const [x, y, z] = p.map((v, i) => v - view.center[i]),
      a = Math.cos(view.yaw) * x - Math.sin(view.yaw) * y,
      b = Math.sin(view.yaw) * x + Math.cos(view.yaw) * y;
    return [
      w / 2 + a * scale,
      h / 2 + (Math.sin(view.pitch) * b - Math.cos(view.pitch) * z) * scale,
    ];
  }
  function line(points, color, width, dash = []) {
    if (!points.length) return;
    c.strokeStyle = color;
    c.lineWidth = width;
    c.setLineDash(dash);
    c.beginPath();
    points.forEach((p, i) => {
      const q = project(p);
      i ? c.lineTo(...q) : c.moveTo(...q);
    });
    c.stroke();
    c.setLineDash([]);
  }
  if (overview) CameraScene.drawFloor(c, project, overview.floor, cameraViews);
  else for (let i = -10; i <= 10; i++) {
    line(
      [
        [i * 0.1, -1, 0],
        [i * 0.1, 1, 0],
      ],
      "#27323b",
      1,
    );
    line(
      [
        [-1, i * 0.1, 0],
        [1, i * 0.1, 0],
      ],
      "#27323b",
      1,
    );
  }
  [
    [[0.2, 0, 0], "#d88282", "X"],
    [[0, 0.2, 0], "#81bc98", "Y"],
    [[0, 0, 0.2], "#91b5ec", "Z"],
  ].forEach(([p, color, label]) => {
    line([[0, 0, 0], p], color, 2);
    c.fillStyle = color;
    c.fillText(label, ...project(p));
  });
  if (cameraViews.length) CameraScene.draw(c, project, cameraViews);
  line(view.planned, "rgba(145,202,240,.35)", 3, [7, 5]);
  for (const leg of view.blockedLegs) line(leg, "rgba(231,161,83,.7)", 3, [7, 5]);
  // Screen-spaced arrows follow the curve, not dense samples or dwell points.
  // Offset from midpoint keeps opposite directions on a return leg distinct.
  for (const leg of view.plannedLegs) {
    for (const {x, y, dx, dy, size} of directionArrows(leg.map(project))) {
      c.fillStyle = "rgba(145,202,240,.45)";
      c.beginPath();
      c.moveTo(x + dx * size * 0.65, y + dy * size * 0.65);
      c.lineTo(x - dx * size * 0.6 - dy * size * 0.46, y - dy * size * 0.6 + dx * size * 0.46);
      c.lineTo(x - dx * size * 0.25, y - dy * size * 0.25);
      c.lineTo(x - dx * size * 0.6 + dy * size * 0.46, y - dy * size * 0.6 - dx * size * 0.46);
      c.fill();
    }
  }
  if (!editing) line(view.actual, "#fff", 2.5);
  for (const p of view.points) {
    const q = project(p.world_xyz_m);
    c.fillStyle = pointColor(p);
    c.beginPath();
    c.arc(...q, 5, 0, Math.PI * 2);
    c.fill();
    c.font = "600 12px 'Segoe UI', sans-serif";
    c.fillText(pointLabel(p), q[0] + 9, q[1] - 9);
  }
  if (view.current) {
    const q = project(view.current);
    $("livePointMarker").hidden = false;
    $("livePointMarker").style.left = `${q[0]}px`;
    $("livePointMarker").style.top = `${q[1]}px`;
    $("livePointMarker").setAttribute("aria-label", `현재 추적점 X ${view.current[0].toFixed(3)}, Y ${view.current[1].toFixed(3)}, Z ${view.current[2].toFixed(3)} m`);
    c.fillStyle = "#fff";
    c.beginPath(); c.arc(...q, 5, 0, Math.PI * 2); c.fill();
    c.strokeStyle = "rgba(130,225,255,.95)";
    c.lineWidth = 2;
    c.beginPath(); c.arc(...q, 10, 0, Math.PI * 2); c.stroke();
    c.font = "11px 'Segoe UI', sans-serif";
    c.fillText("현재", q[0] + 11, q[1] + 17);
  } else $("livePointMarker").hidden = true;
}
function directionArrows(projected) {
  const lengths = projected.slice(1).map((p, i) => Math.hypot(p[0] - projected[i][0], p[1] - projected[i][1]));
  const total = lengths.reduce((a, b) => a + b, 0);
  if (!Number.isFinite(total) || total < 24) return [];
  const count = Math.min(12, Math.max(1, Math.floor(total / 120))), arrows = [];
  for (let n = 0; n < count; n++) {
    let remaining = total * (n + .6) / count;
    for (let i = 0; i < lengths.length; i++) {
      const length = lengths[i];
      if (length < .001) continue;
      if (remaining > length) { remaining -= length; continue; }
      const a = projected[i], b = projected[i + 1];
      const dx = (b[0] - a[0]) / length, dy = (b[1] - a[1]) / length;
      arrows.push({x: a[0] + dx * remaining, y: a[1] + dy * remaining, dx, dy, size: Math.min(14, total * .22)});
      break;
    }
  }
  return arrows;
}
let drag = null;
$("scene").onpointerdown = (e) => {
  drag = [e.clientX, e.clientY];
  e.currentTarget.setPointerCapture(e.pointerId);
};
$("scene").onpointermove = (e) => {
  if (!drag) return;
  view.autoOverview = false;
  view.yaw += (e.clientX - drag[0]) * 0.007;
  view.pitch = Math.max(
    -1.5,
    Math.min(1.5, view.pitch + (e.clientY - drag[1]) * 0.007),
  );
  drag = [e.clientX, e.clientY];
  draw();
};
$("scene").onpointerup = () => (drag = null);
$("scene").onwheel = (e) => {
  e.preventDefault();
  view.autoOverview = false;
  view.zoom = Math.max(
    0.2,
    Math.min(20, view.zoom * Math.exp(-e.deltaY * 0.001)),
  );
  draw();
};
new ResizeObserver(draw).observe($("scene"));
$("fit").onclick = fit;
$("top").onclick = () => {
  view.pitch = Math.PI / 2;
  view.yaw = 0;
  draw();
};
function updateMissionCameraViews(cameras = []) {
  const key = JSON.stringify(cameras);
  if (key === view.cameraViewKey) return;
  view.cameraViewKey = key;
  view.cameraViews = cameras;
  $("missionCameraViews").hidden = !cameras.length;
  $("missionCameraViews").setAttribute("aria-pressed", String(view.showCameraViews && cameras.length > 0));
  if (view.showCameraViews && cameras.length) fit(true);
}
$("missionCameraViews").onclick = () => {
  view.showCameraViews = !view.showCameraViews;
  $("missionCameraViews").setAttribute("aria-pressed", String(view.showCameraViews));
  fit(true);
  draw();
};
$("previews").onclick = () => {
  view.previews = !view.previews;
  $("cameras").hidden = !view.previews;
  $("previews").textContent = view.previews ? "카메라 접기" : "카메라 보기";
  syncPreviews();
  draw();
};
$("track").onclick = run(async () => {
  await api("/api/world-missions/source", { target: $("source").value });
  clearDisplayedTrail();
  message("추적 적용. 점을 원하는 위치에 놓고 좌표를 지정하세요.");
});
$("capture").onclick = run(async () => {
  const data = await api("/api/world-missions/capture", { new_draft: !view.draftSelected });
  view.draftSelected = true;
  renderPoints(data);
  fields();
});
function setPlan(preview) {
  const t = preview.trajectory;
  const route = t?.preview_world_xyz_m || preview.world_nodes_m || [];
  view.planned = route.length && t?.launch_world_m ? [t.launch_world_m, ...route, t.launch_world_m] : route;
  view.blockedLegs = (preview.coverage?.outside_sample_ranges || []).map(([first, last]) =>
    route.slice(Math.max(0, first - 1), last + 2));
  if (t?.stages?.length && t.preview_times_s?.length === route.length) {
    const moves = [];
    let current = null;
    for (const s of t.stages) {
      if (s.phase.includes("hold")) { current = null; continue; }
      if (current && current.phase === s.phase && Math.abs(current.end_s - s.start_s) < 1e-6)
        current.end_s = s.end_s;
      else { current = {...s}; moves.push(current); }
    }
    view.plannedLegs = moves.map((s) => route.filter((_, i) =>
      t.preview_times_s[i] >= s.start_s - 1e-6 && t.preview_times_s[i] <= s.end_s + 1e-6));
  } else {
    const mode = preview.document?.request?.mode || $("mode").value;
    const shape = preview.document?.request?.shape || $("shape").value;
    const curve = mode === "preset" || mode === "curve" || (mode === "two_point" && shape === "circle");
    view.plannedLegs = curve ? [view.planned] : view.planned.slice(1).map((p, i) => [view.planned[i], p]);
  }
}
function showPlan(p) {
  setPlan(p);
  const t = p.trajectory, coverage = p.coverage;
  const timing = t ? `계획 ${(t.planned_total_flight_s ?? t.duration_s + 8.5).toFixed(1)}초 · 출발·복귀·착륙 포함` : "본 경로 표시";
  const note = p.launch_blocker?.includes("fresh calibrated world point")
    ? "기체의 새 위치를 받으면 접근·복귀를 계산합니다." : p.launch_blocker;
  $("planInfo").textContent = `${timing} · ${note || (coverage?.geometric_coverage
    ? `카메라 투영 최소 ${coverage.minimum_visible_cameras ?? 4}대` : "실제 출발점은 준비 때 확인합니다.")}`;
}
async function previewRoute() {
  const sent = request();
  const p = await api("/api/world-missions/preview", sent);
  if (JSON.stringify(request()) !== JSON.stringify(sent)) return;
  showPlan(p);
  fit();
}
$("preview").onclick = run(previewRoute);
$("prepare").onclick = run(async () => {
  const sent = request();
  const s = await api("/api/world-missions/prepare", sent);
  view.session = s;
  view.trailSessionId = s.session_id;
  view.dirty = JSON.stringify(request()) !== JSON.stringify(sent);
  message(
    s.blocked_reason || (s.ready ? "이미 준비됐습니다. 실험 시작을 누르세요." : "IR·카메라·기체를 준비합니다. 완료 후 직접 실험 시작을 누르세요."),
    !!s.blocked_reason,
  );
  await poll();
});
$("start").onclick = run(async () => {
  if (!view.session.ready || (view.session.running && !view.session.live_prepare) || view.dirty ||
      view.startingNonce === view.session.nonce) return;
  $("start").disabled = true;
  view.startingNonce = view.session.nonce;
  await api("/api/world-missions/start", {
    nonce: view.session.nonce,
    operator_confirmed: true,
  });
  await poll();
});
$("abort").onclick = run(async () => {
  message((await api("/api/world-missions/abort", {})).message);
});
$("record").onclick = run(async () => {
  message("기록: " + (await api("/api/recording/start", {})).file);
});
$("recordStop").onclick = run(async () => {
  await api("/api/recording/stop", {});
  message("CSV 저장 완료");
});
function clearDisplayedTrail() {
  view.actual = [];
  view.trailAfter = Date.now() / 1000;
  view.trailClearedAt = view.trailAfter;
  view.trailRevision++;
  try { localStorage.setItem('worldMissionTrailClearedAt', String(view.trailClearedAt)); }
  catch (_) { /* Display clear still works when browser storage is disabled. */ }
  draw();
}
$("clearTrail").onclick = clearDisplayedTrail;
$("showLastTrail").onclick = run(async () => {
  if (view.session.running || !view.session.result) return;
  selectStep('run');
  view.trailSessionId = view.session.session_id;
  view.trailClearedAt = 0;
  restoreFinishedTrail.loaded = null;
  await restoreFinishedTrail(view.session);
});

async function restoreFinishedTrail(s) {
  if (view.trailSessionId !== s.session_id || editingCoordinates() || s.running || !s.result || !s.session_id || restoreFinishedTrail.busy ||
      restoreFinishedTrail.loaded === s.session_id) return;
  restoreFinishedTrail.busy = true;
  const revision = view.trailRevision;
  const epoch = view.readEpoch;
  try {
    const trail = await api('/api/world-missions/trail');
    if (epoch !== view.readEpoch || editingCoordinates() || view.leaving || view.session.running || view.session.session_id !== s.session_id ||
        trail.session_id !== s.session_id || revision !== view.trailRevision) return;
    if (trail.reason) return;
    if (trail.calibration_sha256 !== view.calibration) return;
    const samples = trail.samples.filter(q => q.timestamp_unix_s > view.trailClearedAt &&
      Number.isFinite(q.timestamp_unix_s) && q.xyz_m?.length === 3 && q.xyz_m.every(Number.isFinite));
    // Archived coordinates are only a trail: never feed pose, Z freshness or Start readiness.
    if (samples.length) {
      view.actual = samples.map(q => q.xyz_m);
      view.trailAfter = Math.max(view.trailAfter, ...samples.map(q => q.timestamp_unix_s));
      view.trailSource = view.calibration + ':active_marker';
      fit();
    }
    restoreFinishedTrail.loaded = s.session_id;
  } catch (_) { /* Retain the current trail and retry the read on the next poll. */ }
  finally { if (epoch === view.readEpoch) restoreFinishedTrail.busy = false; }
}

function updateTrail(t) {
  if (editingCoordinates()) {
    // Consume timestamps without retaining the hand's path or backfilling it in Run.
    for (const q of t.trajectory || [])
      if (Number.isFinite(q.timestamp_unix_s)) view.trailAfter = Math.max(view.trailAfter, q.timestamp_unix_s);
    return;
  }
  // Camera shutdown temporarily removes target; it does not change the world or erase a run.
  if (t.target && view.calibration) {
    const sourceKey = view.calibration + ':' + t.target;
    if (view.trailSource && view.trailSource !== sourceKey) view.actual = [];
    view.trailSource = sourceKey;
  }
  const samples = (t.trajectory || []).filter(q => q.valid && q.frame_name === 'world' &&
    q.timestamp_unix_s > view.trailAfter && Number.isFinite(q.timestamp_unix_s) &&
    [q.x, q.y, q.z].every(Number.isFinite));
  if (samples.length) {
    view.actual.push(...samples.map(q => [q.x, q.y, q.z]));
    view.actual = view.actual.slice(-3000);
    view.trailAfter = Math.max(...samples.map(q => q.timestamp_unix_s));
  }
}
for (const el of document.querySelectorAll(
  "aside select,aside input",
))
  el.addEventListener("change", fields);
function renderControls() {
  const s = view.session;
  $("showLastTrail").disabled = !!s.running || !s.result;
  const disable = (id, condition) => {
    $(id).disabled = !!condition || !!$(id).dataset.busy;
  };
  disable("prepare", s.running || selectionProblem() || (s.ready && !view.dirty));
  if (!$("prepare").dataset.busy)
    $("prepare").textContent = s.ready && !view.dirty ? "준비 완료 · 연결 유지" :
      s.running ? "준비 / 실행 중…" : "무모터 준비";
  disable("preview", s.running || selectionProblem());
  for (const id of ["track", "capture", "source"]) disable(id, s.running);
  disable("capture", s.running || view.points.length >= 20);
  disable("saveRoute", s.running || selectionProblem());
  disable("loadRoute", s.running || !$("savedRoutes").value);
  disable("newRoute", s.running);
  for (const field of document.querySelectorAll(
    "aside select,aside input",
  ))
    field.disabled = !!s.running;
  for (const button of document.querySelectorAll("#points button"))
    button.disabled = !!s.running || !!button.dataset.busy;
  disable("abort", !s.running);
  disable(
    "start",
    !s.ready ||
      (s.running && !s.live_prepare) ||
      !!selectionProblem() ||
      view.dirty ||
      view.startingNonce === s.nonce,
  );
}
function preparationLabel(s) {
  if (s.blocked_reason) return s.blocked_reason;
  if (s.running && ['priming','preparing'].includes(s.phase)) {
    const stage = s.progress_message || '';
    const names = [
      ['connecting ', 'Radio 연결·장치 정보 확인'],
      ['compatibility contract', '펌웨어 확인'],
      ['Marker', 'IR LED 설정·확인'],
      ['high-level commander', '기체 제어 설정 확인'],
      ['continuous', '현재 출발점 카메라 관측 확인'],
      ['Kalman', '추정기 설정'], ['EKF', '추정기 수렴 확인'],
      ['stress gate', '30초 무모터 위치 전송 검사'],
      ['telemetry profile', '비행용 로그 수신 확인'],
      ['uploading and reading', '경로 업로드·기체 메모리 검증'],
      ['PREPARED:', '검사 통과 · 기록 정리'],
    ];
    const label = names.find(([key]) => stage.includes(key))?.[1] ||
      (s.phase === 'priming' ? 'IR·카메라·Radio 자동 준비' : '기체 준비');
    return `${label} · ${s.elapsed_s || 0}초 경과\n준비가 끝나면 실험 시작 버튼이 활성화됩니다. 자동 이륙하지 않습니다.`;
  }
  if (s.ready) {
    const n = s.ready_remaining_s || 0;
    return `준비 완료 · 시작 가능 ${Math.floor(n / 60)}분 ${n % 60}초\nIR·카메라·Radio 연결 유지 · 경로 업로드 완료\n실험 시작을 누르면 현재 상태를 확인하고 이륙합니다.`;
  }
  if (!s.running && s.phase === 'prepared')
    return s.restart_requires_prepare ? '서비스가 재시작됐습니다. 무모터 준비를 누르세요.' :
      '경로가 바뀌었거나 준비가 만료됐습니다. 무모터 준비를 누르세요.';
  return s.result ? s.result.outcome + (s.result.failure ? ' · ' + s.result.failure : '') : s.phase || '준비 전';
}
function selectStep(step) {
  if (step === "points" && $("mode").value === "preset") step = "route";
  document.body.dataset.step = step;
  document
    .querySelectorAll(".steps button")
    .forEach((b) =>
      b.setAttribute("aria-selected", String(b.dataset.step === step)),
    );
  if (step === "route" && $("mode").value === "preset")
    previewRoute().catch((e) => message(e.message, true));
  draw();
}
document
  .querySelectorAll(".steps button")
  .forEach((b) => (b.onclick = () => selectStep(b.dataset.step)));
document
  .querySelectorAll("[data-next]")
  .forEach((b) => (b.onclick = () => selectStep(b.dataset.next)));

function syncPreviews() {
  const enabled =
    view.previews && view.cameraRunning && !view.leaving && !document.hidden;
  for (const img of document.querySelectorAll("#cameras img")) {
    const card = img.closest("figure");
    if (!enabled) {
      img.removeAttribute("src");
      card.classList.remove("live");
      continue;
    }
    if (!img.getAttribute("src") && Date.now() >= (img.retryAfter || 0)) {
      img.onload = () => card.classList.add("live");
      img.onerror = () => {
        card.classList.remove("live");
        img.removeAttribute("src");
        img.retryAfter = Date.now() + 2000;
      };
      img.src =
        "/preview/" +
        img.dataset.camera +
        ".mjpg?view=tracking&t=" +
        Date.now();
    }
  }
}
async function poll() {
  if (poll.busy || view.leaving) return;
  clearTimeout(poll.timer);
  poll.busy = true;
  const epoch = view.readEpoch;
  try {
    const data = await api("/api/world-missions");
    if (view.leaving || epoch !== view.readEpoch) return;
    renderSetupStatus(data);
    renderLibrary(data.library || []);
    if (view.calibration && view.calibration !== data.calibration_sha256) {
      clearDisplayedTrail();
      updateCurrentPoint({}, false);
      view.trailSource = null;
    }
    view.calibration = data.calibration_sha256;
    // Merely opening the page must not select a previous operator's draft.
    // A running session remains visible so a reload does not hide its route.
    const activeSession = data.session.running || data.session.ready;
    const showDraft = view.draftSelected || activeSession;
    if (showDraft && (
      !poll.rendered ||
      JSON.stringify(view.points) !== JSON.stringify(data.points)
    ))
      renderPoints(data);
    if (!view.draftSelected && activeSession) {
      const prepared = data.session.preview?.document;
      if (prepared) renderPoints({...data, points:prepared.points});
      applyDraft({...data, draft_request:prepared?.request || data.draft_request});
      view.draftSelected = true;
      view.dirty = false;
      selectStep('run');
    }
    poll.rendered = true;
    view.session = data.session;
    const s = data.session;
    if (view.navigationRefreshPending) {
      resetReturnedWorkspace();
      view.navigationRefreshPending = false;
    }
    if (s.running) view.trailSessionId = s.session_id;
    void restoreFinishedTrail(s);
    $("connection").textContent = "제어 서버 연결됨";
    const previousOnly = !s.running && !s.ready && view.trailSessionId !== s.session_id;
    $("phase").textContent = previousOnly ? '선택한 경로를 확인하고 무모터 준비를 누르세요. 아래 결과는 이전 실행 기록입니다.'
      : s.ready && view.dirty ? '경로 설정이 바뀌었습니다. 무모터 준비를 다시 누르세요.' : preparationLabel(s);
    updateBattery(s);
    $("runIdentity").textContent = s.session_id || '아직 실행 기록 없음';
    $("runOutcome").textContent = s.result?.failure || s.result?.outcome || s.progress_message || '준비·시작·종료 과정은 자동 기록됩니다.';
    $("reportLink").hidden = !s.result;
    $("runtimeLink").hidden = !s.live_prepare;
    $("sessionBadge").textContent = s.ready ? '시작 준비됨' : s.running
      ? "진행 중"
      : s.result?.failure ? '시작 / 실행 중단' : s.result ? '종료' : '준비 전';
    if (!previousOnly && s.checks && !s.ready && !s.running && Object.values(s.checks).some(v => !v))
      $("phase").textContent +=
        " · " +
        Object.entries(s.checks)
          .filter(([, v]) => !v)
          .map(([k]) => k)
          .join(", ");
    if (!view.dirty && !previousOnly && s.preview) {
      const key = `${s.session_id}:${s.preview.from_preparation ? 'measured' : 'draft'}`;
      if (view.preparedPlanKey !== key) {
        view.preparedPlanKey = key;
        showPlan(s.preview);
        if (s.preview.trajectory) fit();
      }
    }
    renderControls();
    draw();
  } catch (e) {
    if (view.leaving || epoch !== view.readEpoch) return;
    $("connection").textContent = e.message;
    view.session.ready = false;
    renderControls();
  } finally {
    if (epoch === view.readEpoch) poll.busy = false;
    if (!view.leaving && epoch === view.readEpoch)
      poll.timer = setTimeout(poll, document.hidden ? 5000 : 1000);
  }
}
function updateBattery(s) {
  clearTimeout(updateBattery.timer);
  const r = s.live || {}, b = r.battery || s.last_battery || {};
  const transportAge = Number.isFinite(s.live_age_s) ? s.live_age_s : Infinity;
  const age = Number.isFinite(b.age_s) ? b.age_s + transportAge : Infinity;
  const measured = Number.isFinite(b.voltage_v);
  const fresh = !!s.running && b.fresh === true && age <= 3 && transportAge <= 2;
  $('batteryPanel').dataset.live = String(fresh);
  $('batteryVoltage').textContent = measured ? b.voltage_v.toFixed(3) + ' V' : '— V';
  $('batteryState').textContent = measured ?
    `${fresh ? '실시간' : '마지막 측정'} · ${b.firmware_state || '상태 미수신'} · ${Number.isFinite(age) ? age.toFixed(1) + '초 전' : '종료 기록'}` : '기체 준비 중 전압을 읽습니다';
  $('batteryNotice').textContent = fresh ?
    (b.flight_start_allowed ? '시작 전압 조건 충족' : '시작 불가 · ' + (b.reason || '기체 전원 상태 확인')) :
    '';
  $('batteryNotice').hidden = !$('batteryNotice').textContent;
  if (fresh) updateBattery.timer = setTimeout(() => updateBattery({...s, live_age_s:transportAge + 3}), Math.max(1, (3-age)*1000));
}
function liveAltitudeFallback() {
  const s = view.session, r = s.live || {}, p = r.pose;
  const age = (p?.age_s ?? Infinity) + (s.live_age_s ?? Infinity);
  if (!s.running || !p?.valid || age > 1 || !p.xyz_world_m?.every(Number.isFinite)) return false;
  updateAltitude({target:'active_marker', pose:{valid:true,frame_name:'world',z:p.xyz_world_m[2]},
    pose_processing:{capture_age_s:age}}, true);
  return true;
}
// Display only. Never feeds the estimator, gates or flight commands.
function updateAltitude(tracking, running, reason) {
  clearTimeout(updateAltitude.timer);
  const p = tracking.pose;
  const age = tracking.pose_processing?.capture_age_s;
  // Use Jetson's capture age. PC and Jetson wall clocks need not coincide.
  const stampAge = age;
  const valid = running && p?.valid === true && p.frame_name === "world" &&
    Number.isFinite(p.z) && Number.isFinite(age) && age >= 0 && age <= 1 &&
    Number.isFinite(stampAge) && stampAge >= -0.1 && stampAge <= 1;
  const source = { single_blob: "밝은 점", two_led: "LED 중점", active_marker: "드론 마커" };
  $("altitudeSource").textContent = source[tracking.target] || "추적 대상";
  $("altimeter").dataset.live = String(!!valid);
  $("altitudeValue").textContent = valid ? (p.z * 100).toFixed(1) : "—";
  $("altitudeState").textContent = valid ? "실시간 MoCap" : reason || (running ? "새 위치 대기" : "카메라 대기");
  $("altitudeMarker").hidden = !valid;
  $("altitudeFill").hidden = !valid;
  // Stable 0–100 cm scale, extending in 50 cm steps only when needed.
  const low = valid && p.z < 0 ? Math.floor(p.z * 2) / 2 : 0;
  const high = valid ? Math.max(1, Math.ceil(p.z * 2) / 2) : 1;
  const key = `${low}:${high}`;
  if (updateAltitude.scale !== key) {
    updateAltitude.scale = key;
    $("altitudeTicks").replaceChildren();
    for (let i = 0; i <= 4; i++) {
      const tick = document.createElement("span");
      tick.style.bottom = `${i * 25}%`;
      tick.textContent = ((low + (high - low) * i / 4) * 100).toFixed(0);
      $("altitudeTicks").append(tick);
    }
  }
  if (valid) {
    const percent = 100 * (p.z - low) / (high - low);
    $("altitudeMarker").style.bottom = `${percent}%`;
    $("altitudeFill").style.height = `${percent}%`;
    // Existing status polling is 2 Hz. Expire the display within one second
    // of the sample even if the next request hangs; this is not a flight gate.
    updateAltitude.timer = setTimeout(() => updateAltitude({}, running, "측정 지연"),
      Math.max(0, (1 - Math.max(age, stampAge)) * 1000));
  }
}
async function pollTracking() {
  if (pollTracking.busy || view.leaving) return;
  clearTimeout(pollTracking.timer);
  pollTracking.busy = true;
  const epoch = view.readEpoch;
  const requestedAt = performance.now();
  try {
    // The worker endpoint exists only while capture is running. Avoid serializing
    // full calibration, diagnostics and camera status to display a live point.
    const t = await api("/api/tracking/snapshot?include_trajectory=true"),
      p = t.pose;
    if (view.leaving || epoch !== view.readEpoch) return;
    if (Number.isFinite(t.pose_processing?.capture_age_s))
      t.pose_processing.capture_age_s += Math.max(0, performance.now() - requestedAt) / 1000;
    view.cameraRunning = true;
    updateMissionCameraViews(t.camera_views);
    updateCurrentPoint(t, view.cameraRunning);
    if (!(view.cameraRunning && p?.valid) && liveAltitudeFallback()) {
      // The CLI owns the same live camera; use its timestamped world pose.
    } else updateAltitude(t, view.cameraRunning);
    updateTrail(t);
    const age = t.pose_processing?.capture_age_s;
    if (
      p?.valid &&
      p.frame_name === "world" &&
      Number.isFinite(age) &&
      age <= 0.3 &&
      [p.x, p.y, p.z].every(Number.isFinite)
    ) {
      $("pose").textContent =
        "X " +
        p.x.toFixed(3) +
        " · Y " +
        p.y.toFixed(3) +
        " · Z " +
        p.z.toFixed(3) +
        " m";
      $("quality").textContent =
        p.visible_cameras +
        " 카메라 · " +
        t.target +
        " · " +
        (p.orientation_valid === false ? "위치만" : "자세 포함");
    } else {
      $("pose").textContent = view.cameraRunning
        ? "새 월드 위치 대기"
        : "카메라 대기";
      $("quality").textContent = !editingCoordinates() && view.actual.length
        ? "이전 측정 궤적 표시 중"
        : $("mode").value === "preset"
          ? "계획은 카메라 기준 · 실제 궤적은 MoCap 수신 시 표시"
          : "좌표를 지정하려면 추적 적용";
    }
    syncPreviews();
    draw();
  } catch (_) {
    if (view.leaving || epoch !== view.readEpoch) return;
    view.cameraRunning = false;
    updateCurrentPoint({}, false);
    if (!liveAltitudeFallback()) updateAltitude({}, false, "수신 대기");
    $("pose").textContent = "카메라 상태 응답 대기";
    $("quality").textContent = editingCoordinates() ? "저장 지점 유지 · 새 측정 대기" : "마지막 궤적 보존 · 새 측정 대기";
  } finally {
    if (epoch === view.readEpoch) pollTracking.busy = false;
    if (!view.leaving && epoch === view.readEpoch)
      pollTracking.timer = setTimeout(
        pollTracking,
        document.hidden ? 5000 : view.cameraRunning ? 500 : 1500,
      );
  }
}
function leavePage() {
  view.leaving = true;
  view.readEpoch++;
  clearTimeout(poll.timer);
  clearTimeout(pollTracking.timer);
  clearTimeout(updateAltitude.timer);
  clearTimeout(updateCurrentPoint.timer);
  for (const abort of reads) abort.abort();
  syncPreviews();
}
function resetReturnedWorkspace() {
  // A paused browser page is not a new camera observation. Keep the selected
  // coordinates/settings, but require a new preview after an idle return.
  view.current = null;
  if (view.session.running || view.session.ready) return;
  view.actual = [];
  view.planned = [];
  view.plannedLegs = [];
  view.blockedLegs = [];
  view.overviewPoints = [];
  view.preparedPlanKey = null;
  view.trailSource = null;
  view.trailSessionId = null;
  view.trailRevision++;
  view.dirty = true;
  restoreFinishedTrail.loaded = null;
  $("planInfo").textContent = "선택한 좌표·설정 유지 · 경로를 다시 확인하세요. 이전 궤적은 지난 실행 보기에서 확인할 수 있습니다.";
}
document.querySelectorAll('a[href="/"]').forEach((a) =>
  a.addEventListener("click", (event) => {
    if (
      event.button === 0 &&
      !event.ctrlKey &&
      !event.metaKey &&
      !event.shiftKey
    )
      leavePage();
  }),
);
window.addEventListener("pagehide", leavePage);
window.addEventListener("pageshow", (event) => {
  if (event.persisted) {
    view.leaving = false;
    view.readEpoch++;
    poll.busy = false;
    pollTracking.busy = false;
    restoreFinishedTrail.busy = false;
    view.navigationRefreshPending = true;
    resetReturnedWorkspace();
    poll();
    pollTracking();
    draw();
  }
});
document.addEventListener("visibilitychange", () => {
  syncPreviews();
  if (!document.hidden) {
    poll();
    pollTracking();
    draw();
  }
});
fields();
view.dirty = false;
updateAltitude({}, false);
draw();
poll();
pollTracking();
