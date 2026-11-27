const state = { mode: 'viewer', screen: 'viewer', previewPanels: {tracking:false,manual:true,autopilot:true,'closed-loop':false}, selectedCamera: null, modePending: false, status: null, flight: null, trackingTarget: 'checkerboard', yaw: -0.72, pitch: 0.52, zoom: 1, viewCenter: [0, 0, .25], dragging: false, lastX: 0, lastY: 0, pinch: null, shuttingDown: false, worldGalleryKey: '', systemRunning: false, systemGeneration: null, cameraProfileTouched: false, cameraProfiles: {}, cameraProfilesKey: '', cameraProfileEditingId: null, profileEditorTouched: false, targetEditorTouched: {calibration:false,world:false,tracking:false} };
const activePointers = new Map();
const $ = (id) => document.getElementById(id);
let previewMode = null;
const flightScreens = new Set(['manual','autopilot','closed-loop']);

function statusPollDelay() {
  if (document.hidden) return 5000;
  if (!state.systemRunning) return 2500;
  if (state.screen === 'tracking') return 500;
  if (state.mode === 'world') return 750;
  if (state.mode === 'calibration') return 1000;
  if (flightScreens.has(state.screen)) return 3000;
  return 2500;
}

function flightPollDelay() {
  if (document.hidden) return 5000;
  const active = !!state.flight?.simulation?.running || !!(state.flight?.link?.connected || state.flight?.radio?.connected);
  return active ? 1000 : 2000;
}

function scheduleStatusPoll(delay = statusPollDelay()) {
  clearTimeout(poll.timer);
  if (state.navigating) return;
  poll.timer = setTimeout(poll, delay);
}

function scheduleFlightPoll(delay = flightPollDelay()) {
  clearTimeout(pollFlight.timer);
  if (state.navigating) return;
  if (flightScreens.has(state.screen)) pollFlight.timer = setTimeout(pollFlight, delay);
}

function releasePreviews() {
  document.querySelectorAll('#cameraGrid img[data-camera]').forEach(img => {
    clearTimeout(img.previewRetryTimer);
    img.removeAttribute('src');
    img.closest('.camera-card')?.classList.add('preview-unavailable');
  });
  previewMode = null;
}

function renderSystem(system, mode = 'viewer') {
  const running = !!system.running;
  const changedSession = running && (!state.systemRunning || state.systemGeneration !== system.generation);
  state.systemRunning = running;
  state.systemGeneration = system.generation;
  state.shuttingDown = !!system.poweroff_requested;
  if (running) document.body.classList.remove('flight-standby');
  document.body.classList.toggle('system-idle', !running);
  $('systemPanel').classList.toggle('hidden', running || document.body.classList.contains('flight-standby'));
  $('stopSystem').classList.toggle('hidden', !system.worker_pid && system.state !== 'starting');
  $('stopSystem').disabled = system.state === 'stopping' || state.shuttingDown;
  $('powerOff').disabled = state.shuttingDown;
  $('confirmPowerOff').disabled = state.shuttingDown;
  $('startSystem').disabled = !['stopped','error'].includes(system.state) || !!system.worker_pid || state.shuttingDown;
  const messages = {
    stopped: ['모션캡처 대기 모드', '카메라와 영상 처리는 꺼져 있습니다. SSH와 제어 페이지는 계속 사용할 수 있습니다.'],
    starting: ['모션캡처 시작 중', '카메라를 연결하고 저장된 설정을 불러오는 중입니다. 준비되면 뷰어가 열립니다.'],
    stopping: ['저장 및 시스템 종료 중', '녹화 파일을 마무리하고 진행 중인 계산과 카메라를 정리하고 있습니다.'],
    error: ['모션캡처 상태 확인 필요', system.error || '오류가 발생했습니다. 카메라 연결을 확인하고 다시 시도해 주세요.'],
    shutting_down: ['젯슨 안전 종료 중', '작업을 정리했습니다. 곧 SSH와 웹 접속이 종료됩니다.'],
  };
  if (!running) {
    const [heading,message] = messages[system.state] || messages.stopped;
    $('systemHeading').textContent = heading;
    $('systemMessage').textContent = message;
    $('healthText').textContent = heading;
    $('healthDot').style.background = system.state === 'error' ? 'var(--red)' : 'var(--amber)';
    document.body.classList.remove('workbench-layout','calibration-layout','world-layout','tracking-layout-mode');
    releasePreviews();
    $('cameraCount').textContent = '0 / 4';
    ['cam0','cam1','cam2','cam3'].forEach(id => $(id+'Stat').textContent = 'OFFLINE');
    $('connectionStatus').textContent = '제어 서버 연결됨';
    $('pipelineStatus').textContent = system.state === 'stopped' ? '카메라 OFF · 수동 시작' : heading;
    $('streamStatus').textContent = 'SSH · 제어 웹 유지';
    if(!document.body.classList.contains('flight-standby')){
      document.body.classList.remove('workspace-focus');
      $('focusWorkspace').textContent = '화면 집중';
      $('focusWorkspace').setAttribute('aria-pressed','false');
    }
  } else if (changedSession) {
    state.worldGalleryKey = '';
    state.screen = mode;
    applyModeUi(mode);
  }
  const last = system.last_recordings || {};
  const files = [last.camera?.session_directory, last.trajectory?.file].filter(Boolean);
  $('lastSystemRecording').textContent = files.length ? '마지막 저장 위치: ' + files.join(' · ') : '';
}

async function api(path, options = {}) {
  const response = await fetch(path, { headers: { 'Content-Type': 'application/json' }, ...options });
  const body = response.headers.get('content-type')?.includes('json') ? await response.json() : null;
  if (!response.ok) throw new Error(body?.detail || `${response.status} ${response.statusText}`);
  return body;
}

function notify(message, error = false) {
  const box = $('notice'); box.textContent = message; box.classList.remove('hidden'); box.style.borderColor = error ? 'var(--red)' : 'var(--mint)';
  clearTimeout(notify.timer); notify.timer = setTimeout(() => box.classList.add('hidden'), 5000);
}

const builtInCameraProfileLabels = {
  tablet_checkerboard: '태블릿 체커보드 · 화면 억제',
  printed_fiducial: '인쇄 AprilTag · 밝은 장면',
  led_tracking: 'IR LED · 주변광 억제',
};

function cameraProfileDisplayLabel(profileId, profile = {}) {
  return builtInCameraProfileLabels[profileId] || profile.label || profileId;
}

function loadCameraProfileEditor(profileId = $('cameraProfile').value, force = false) {
  if (state.profileEditorTouched && !force) return;
  const profile = state.cameraProfiles[profileId];
  if (!profile) return;
  const controls = profile.controls || {};
  $('cameraProfileLabel').value = profile.label || profileId;
  $('cameraProfilePurpose').value = profile.purpose || '';
  $('cameraProfileFps').value = controls.frame_rate ?? 45;
  $('cameraProfileExposure').value = controls.exposure ?? 40;
  $('cameraProfileGain').value = controls.analogue_gain ?? 100;
  $('cameraProfileEditorState').textContent = profile.status === 'user_saved' ? '사용자 저장값' : (profile.status || '기본 제공값');
  state.cameraProfileEditingId = profileId;
  $('cameraProfileList').value = profileId;
  state.profileEditorTouched = false;
}

function syncCameraProfiles(profileStatus = {}) {
  const profiles = profileStatus.profiles || {};
  state.cameraProfiles = profiles;
  const key = JSON.stringify(profiles);
  if (key !== state.cameraProfilesKey) {
    const selected = $('cameraProfile').value;
    $('cameraProfile').replaceChildren(...Object.entries(profiles).map(([profileId, profile]) => {
      const option = document.createElement('option');
      option.value = profileId;
      option.textContent = cameraProfileDisplayLabel(profileId, profile);
      return option;
    }));
    $('cameraProfile').value = profiles[selected] ? selected : (profileStatus.active || Object.keys(profiles)[0] || '');
    $('cameraProfileList').replaceChildren(...Object.entries(profiles).map(([profileId, profile]) => {
      const option = document.createElement('option');
      const controls = profile.controls || {};
      option.value = profileId;
      option.textContent = `${cameraProfileDisplayLabel(profileId, profile)} · ${controls.frame_rate ?? '—'} FPS / 노출 ${controls.exposure ?? '—'} / 게인 ${controls.analogue_gain ?? '—'}`;
      return option;
    }));
    state.cameraProfilesKey = key;
  }
  if (profileStatus.active && !state.cameraProfileTouched && profiles[profileStatus.active]) $('cameraProfile').value = profileStatus.active;
  loadCameraProfileEditor($('cameraProfile').value);
}

function updatePreviewStreams(mode) {
  if (state.calculationBusy) { releasePreviews(); return; }
  if (state.navigating) return;
  if(state.systemRunning && previewMode !== mode){
    previewMode=mode;
    const stamp=Date.now();
    document.querySelectorAll('#cameraGrid img[data-camera]').forEach(img=>{
      clearTimeout(img.previewRetryTimer);
      img.closest('.camera-card')?.classList.add('preview-unavailable');
      img.onload=()=>img.closest('.camera-card')?.classList.remove('preview-unavailable');
      img.onerror=()=>{
        img.closest('.camera-card')?.classList.add('preview-unavailable');
        clearTimeout(img.previewRetryTimer);
        if(state.systemRunning && previewMode===mode){
          img.previewRetryTimer=setTimeout(()=>{
            if(state.systemRunning && previewMode===mode)
              if (!state.navigating) img.src=`/preview/${img.dataset.camera}.mjpg?view=${encodeURIComponent(mode)}&v=${Date.now()}`;
          },2000);
        }
      };
      img.src=`/preview/${img.dataset.camera}.mjpg?view=${encodeURIComponent(mode)}&v=${stamp}`;
    });
  }
}

function applyModeUi(mode, reloadStreams = true) {
  state.mode = mode;
  state.screen = state.selectedScreen || mode;
  const screen = state.screen;
  const workbench = ['calibration', 'world', 'tracking'].includes(screen);
  document.body.classList.toggle('workbench-layout', workbench);
  document.body.classList.toggle('calibration-layout', screen === 'calibration');
  document.body.classList.toggle('world-layout', screen === 'world');
  document.body.classList.toggle('tracking-layout-mode', screen === 'tracking');
  document.body.classList.remove('flight-layout-mode');
  applyScreenUi();
  if(reloadStreams)updatePreviewStreams(mode);
}

async function setMode(mode, forceProcessing = false) {
  state.selectedScreen = mode;
  applyModeUi(state.mode, false);
  // Inspecting an applied origin must not stop an active tracking pipeline.
  // Opening a tab also remains possible while camera startup is pending.
  if (mode === 'world' && state.status?.world_origin?.is_set && !forceProcessing) return;
  // Camera viewing is a screen change, not a request to stop pose production.
  if (mode === 'viewer' && state.mode === 'tracking' && !forceProcessing) return;
  if (!state.systemRunning) {
    document.body.classList.remove('flight-standby');
    $('systemPanel').classList.remove('hidden');
    notify(`${mode === 'viewer' ? '카메라' : mode === 'calibration' ? 'Calibration' : mode === 'world' ? 'World Origin' : 'Tracking'} 화면은 모션캡처 시작 후 열립니다. 먼저 모션캡처 시작을 눌러 주세요.`);
    return;
  }
  state.requestedMode = mode;
  if (state.modePending) return;
  state.modePending = true;
  try {
    while (state.requestedMode) {
      const requested = state.requestedMode;
      state.requestedMode = null;
      await api('/api/mode', { method: 'POST', body: JSON.stringify({ mode: requested }) });
      applyModeUi(requested);
      await poll();
    }
  } finally { state.modePending = false; }
}

function applyScreenUi() {
  const screen = state.screen;
  if(screen==='calibration' && state.systemRunning)refreshCalibrations().catch(e=>notify(e.message,true));
  const overview = isOverviewScreen(screen);
  const spatial = overview || screen === 'closed-loop';
  if (overview && document.body.dataset.screen !== screen) resetOverview();
  document.body.dataset.screen = screen;
  document.querySelectorAll('#tabs button').forEach(b => {
    const selected = (b.dataset.screen || b.dataset.mode) === screen;
    b.classList.toggle('active', selected);
    b.setAttribute('aria-current', selected ? 'page' : 'false');
  });
  document.querySelectorAll('.mode-panel').forEach(p => p.classList.toggle('hidden',
    p.dataset.panel !== screen && !(spatial && p.dataset.panel === 'tracking')));
  document.querySelectorAll('.mode-extra').forEach(p => p.classList.toggle('hidden', p.dataset.mode !== screen));
  document.querySelectorAll('[data-drone-panel]').forEach(p => p.classList.toggle('hidden', p.dataset.dronePanel !== screen));
  $('trackingInspector').classList.toggle('hidden', screen !== 'tracking');
  $('flightInspector').classList.toggle('hidden', screen !== 'closed-loop');
  $('beginTracking').classList.toggle('hidden', screen !== 'tracking');
  $('spatialHeading').textContent = screen === 'world' ? '월드 공간' : '3D 트래킹';
  $('trackingTargetNote').hidden = screen === 'world';
  $('fitTrajectory').hidden = screen === 'world';
  $('bodyFrameView').hidden = screen === 'world';
  document.querySelector('.target-source-strip>span').textContent='선택한 추적 타깃과 설정은 오른쪽 패널에서 관리합니다.';
  $('viewportLegend').innerHTML='<i class="legend-line"></i>궤적 이력 <i class="legend-dot"></i>현재 유효 위치';
  $('viewportRange').textContent=overview ? '바닥 격자 Z=0 · 카메라 보정 좌표 · 단위 m' : '표시 범위 X/Y ±0.5 m · Z −0.5~+1.0 m · 실제 좌표 단위 m';
  $('trajectoryCanvas').setAttribute('aria-label','월드 좌표 궤적. 드래그 회전, 휠 확대, 더블클릭 초기화');
  const showPreviews=state.previewPanels[screen] !== false;
  document.body.classList.toggle('previews-hidden',!showPreviews);
  $('togglePreviews').textContent=showPreviews?'영상 접기':'영상 보기';
  $('togglePreviews').setAttribute('aria-pressed',String(showPreviews));
  document.body.classList.remove('workspace-focus');
  $('focusWorkspace').textContent = '화면 집중';
  $('focusWorkspace').setAttribute('aria-pressed','false');
  if (!flightScreens.has(screen)) clearTimeout(pollFlight.timer);
  if(!state.cameraProfileTouched){
    const setup=state.status?.setup_targets||{};
    const target=screen==='calibration'?setup.calibration?.target:screen==='world'?setup.world?.target:screen==='tracking'?setup.tracking?.target:null;
    $('cameraProfile').value=screen==='viewer'?'printed_fiducial':['active_marker','single_blob','two_led'].includes(target)?'led_tracking':target==='aruco'?'printed_fiducial':'tablet_checkerboard';
  }
  requestAnimationFrame(() => drawTrajectory(state.status?.tracking?.trajectory || []));
}

function showDroneScreen(screen='manual') {
  state.selectedScreen = screen;
  state.screen = screen;
  if(!state.systemRunning)document.body.classList.add('flight-standby');
  $('systemPanel').classList.add('hidden');
  $('exitFlightStandby').classList.toggle('hidden',state.systemRunning);
  document.body.classList.add('workbench-layout','flight-layout-mode');
  document.body.classList.remove('calibration-layout','world-layout','tracking-layout-mode');
  applyScreenUi();
  if(screen==='closed-loop')$('spatialSourceLabel').textContent = 'DESIRED / MOCAP ACTUAL';
  if(flightScreens.has(screen))pollFlight();
}

function focusCamera(id) {
  state.selectedCamera = state.selectedCamera === id ? null : id;
  $('cameraGrid').classList.toggle('camera-focused', !!state.selectedCamera);
  document.querySelectorAll('#cameraGrid .camera-card').forEach(card => {
    const selected = card.querySelector('img').dataset.camera === state.selectedCamera;
    card.classList.toggle('camera-selected', selected);
    card.querySelector('button').setAttribute('aria-pressed', String(selected));
  });
  $('restoreCameras').classList.toggle('hidden', !state.selectedCamera);
}

// These labels summarize existing backend fields, never create tracker states.
function trackingPresentation(s) {
  const t=s.tracking||{}, p=t.pose||{}, pp=t.pose_processing||{};
  if (s.mode !== 'tracking') return {label:'TRACKING IDLE',tone:'neutral',reason:'Tracking 모드에서 대상 추적을 시작하세요.',current:false};
  if (!s.mocap_health?.tracking_ready) return {label:'NOT READY',tone:'warning',reason:(s.mocap_health?.warnings||[]).join(' · ')||'카메라·보정·월드 원점 준비를 확인하세요.',current:false};
  if (p.valid && pp.fresh === false) return {label:'STALE DATA',tone:'warning',reason:'새 위치가 도착하지 않았습니다. 이전 궤적만 표시합니다.',current:false};
  if (p.valid) return {label:(p.visible_cameras===2?'DEGRADED':'TRACKING'),tone:p.visible_cameras===2?'warning':'good',reason:`${p.visible_cameras ?? 0}대 카메라 융합${p.visible_cameras===2?' · 가려짐에 주의하세요.':''}`,current:true};
  const searching=Object.values(t.camera_poses||{}).some(c=>c.tracker_state==='TARGET_DETECT'||c.tracker_state==='RECOVERY');
  return {label:searching?'SEARCHING':'TARGET LOST',tone:searching?'warning':'bad',reason:searching?'대상 탐색 또는 복구 중 · 유효 위치 없음':'대상을 놓쳤습니다. 이전 궤적만 표시합니다.',current:false};
}

function setStatusText(id,text,tone='neutral') { const el=$(id); el.textContent=text; el.dataset.tone=tone; }

function renderWorkspaceSummary(s) {
  const cams=s.camera?.cameras||{}, t=s.tracking||{}, pp=t.pose_processing||{}, p=t.pose||{};
  const presentation=trackingPresentation(s), online=Object.values(cams).filter(c=>c.connected).length;
  const cal=!!s.calibration?.active, world=!!s.world_origin?.is_set;
  setStatusText('trackingState',presentation.label,presentation.tone);
  $('trackingState').style.color='';
  $('trackingReason').textContent=presentation.reason;
  state.trackingTarget=(t.target||'checkerboard').replace('_','-');
  if(s.active_marker?.profile&&!state.targetEditorTouched.tracking)$('activeMarkerIdentity').value=s.active_marker.profile;
  const activeMarker=state.trackingTarget==='active-marker', fiducial=state.trackingTarget==='aruco', point=['single-blob','two-led'].includes(state.trackingTarget);
  $('trackingInspectorTarget').textContent=point?'POINT POSITION':activeMarker?'ACTIVE MARKER':fiducial?'APRILTAG 36H11':'CHECKERBOARD';
  $('trackingTargetNote').textContent=activeMarker?'Active Marker Rev.2 · front LED 밝기 서명으로 방향 초기화 · 이후 projected geometry로 추적 · 광학 조건 실물 검증 전':fiducial?'실물 Profile 1 · AprilTag 36h11 · 2-bit black border · ID 0–35':'기존 Checkerboard pose tracking';
  $('spatialSourceLabel').textContent=activeMarker?'LIVE LED MOCAP':fiducial?'LIVE FIDUCIAL':'LIVE MOCAP';
  if(point)$('trackingTargetNote').textContent='월드 3D 위치 · 자세는 측정하지 않음 · World Missions에서 좌표 지정';
  setStatusText('calibrationReady',cal?'APPLIED':'NOT SET',cal?'good':'warning');
  setStatusText('originReady',world?'SET':'NOT SET',world?'good':'warning');
  $('cameraCount').textContent=`${online} / 4`;
  const pipelineNames={viewer:'VIEWER · 검출 OFF',calibration:'CALIBRATION · 샘플 수집',world:'WORLD · 원점 작업',tracking:'TRACKING'};
  $('connectionStatus').textContent='제어 서버 연결됨';
  $('pipelineStatus').textContent=pipelineNames[s.mode]||s.mode;
  const previewTarget=s.preview?.active_target_fps ?? (s.mode==='calibration'?s.preview?.calibration_target_fps:s.preview?.target_fps);
  $('streamStatus').textContent=`Preview 목표 ${number(previewTarget,0)} FPS`;
  $('viewportMode').textContent=`${t.trajectory?.length ?? 0} points`;
  $('viewportMessage').classList.toggle('hidden',presentation.current);
  $('viewportMessage').dataset.tone=presentation.tone;
  $('viewportMessage').dataset.action=String(s.mode!=='tracking');
  $('viewportHeadline').textContent=presentation.label;
  $('viewportHint').textContent=presentation.reason;
  $('beginTracking').classList.toggle('hidden',s.mode==='tracking'||state.screen==='closed-loop');
  ['x','y','z'].forEach(axis=>$(axis+'Value').textContent=presentation.current?number(p[axis]):'—');
  $('trackingQuickFacts').innerHTML=[['Pose 처리',`${number(t.processing_fps ?? t.tracking_fps,1)} FPS`],['유효 위치',`${number(t.valid_pose_fps,1)} FPS`]].map(([label,value])=>`<div><strong>${label}</strong><span>${value}</span></div>`).join('');
  ['cam0','cam1','cam2','cam3'].forEach(id=>{
    const c=cams[id], pose=t.camera_poses?.[id];
    const cell=$(id+'Stat');
    cell.textContent=c?.connected?`LIVE · ${number(c.fps,1)} FPS`:'OFFLINE';
    cell.dataset.tone=c?.connected?'good':'bad'; cell.title=c?`${c.width}×${c.height} · frame ${c.frame_id}`:'영상 입력 없음';
    const contribution=$('contrib-'+id);
    contribution.textContent=s.mode==='tracking'?(pose?.tracker_state||'WAITING'):'IDLE';
    contribution.dataset.tone=s.mode!=='tracking'?'neutral':!pp.fresh?'warning':pose?.valid?'good':'warning';
    contribution.title=pose?.valid?`reprojection ${number(pose.reprojection_error_px,2)} px`:pose?.reason||'—';
  });
  const rec=s.recording||{};
  $('recordingIndicator').textContent=rec.recording?'REC':'OFF';
  $('recordingIndicator').dataset.tone=rec.recording?'bad':'neutral';
  $('recordStart').disabled=!!rec.recording;
  $('recordStop').disabled=!rec.recording;
  $('recordingState').title=rec.file||'';
}

function number(value, digits = 3) { return Number.isFinite(value) ? value.toFixed(digits) : '—'; }
function escapeHtml(value) { return String(value ?? '').replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch])); }

function setInputUnlessEditing(id,value){const el=$(id);if(el&&document.activeElement!==el&&value!==undefined&&value!==null)el.value=value}
function showTargetFields(scope,target){
  if(scope==='calibration'){
    $('checkerboardFields').classList.toggle('hidden',target!=='checkerboard');
    $('arucoFields').classList.toggle('hidden',target!=='aruco');
    $('arucoProfileId').closest('label').classList.toggle('hidden',target!=='aruco');
  }else if(scope==='world'){
    $('worldCheckerboardFields').classList.toggle('hidden',target!=='checkerboard');
    $('worldArucoFields').classList.toggle('hidden',target!=='aruco');
    $('worldArucoProfileId').closest('label').classList.toggle('hidden',target!=='aruco');
  }else{
    $('trackingCheckerboardFields').classList.toggle('hidden',target!=='checkerboard');
    $('trackingArucoFields').classList.toggle('hidden',target!=='aruco');
    $('trackingActiveMarkerFields').classList.toggle('hidden',target!=='active_marker');
    $('trackingProfileLabel').classList.toggle('hidden',target!=='aruco');
  }
}
function populateArucoFields(prefix,spec){
  const ids=prefix==='world'?{profile:'worldArucoProfileId',cols:'worldArucoCols',rows:'worldArucoRows',size:'worldArucoSize',spacing:'worldArucoSpacing',unit:'worldArucoUnit',dictionary:'worldArucoDictionary',first:'worldArucoFirstId',border:'worldArucoBorderBits',layout:'worldArucoIdLayout',shift:'worldArucoCornerShift'}:prefix==='tracking'?{profile:'trackingArucoProfileId',cols:'trackingArucoCols',rows:'trackingArucoRows',size:'trackingArucoSize',spacing:'trackingArucoSpacing',unit:'trackingArucoUnit',dictionary:'trackingArucoDictionary',first:'trackingArucoFirstId',border:'trackingArucoBorderBits',layout:'trackingArucoIdLayout',shift:'trackingArucoCornerShift'}:{profile:'arucoProfileId',cols:'arucoCols',rows:'arucoRows',size:'arucoSize',spacing:'arucoSpacing',unit:'arucoUnit',dictionary:'arucoDictionary',first:'arucoFirstId',border:'arucoBorderBits',layout:'arucoIdLayout',shift:'arucoCornerShift'};
  setInputUnlessEditing(ids.profile,spec.profile_id);setInputUnlessEditing(ids.cols,spec.markers_x);setInputUnlessEditing(ids.rows,spec.markers_y);setInputUnlessEditing(ids.size,spec.marker_length);setInputUnlessEditing(ids.spacing,spec.marker_separation);setInputUnlessEditing(ids.unit,spec.spacing_unit);setInputUnlessEditing(ids.dictionary,spec.dictionary);setInputUnlessEditing(ids.first,spec.first_marker_id);setInputUnlessEditing(ids.border,spec.border_bits);setInputUnlessEditing(ids.layout,spec.id_layout);setInputUnlessEditing(ids.shift,spec.corner_order_shift);
}
function arucoPayload(scope){
  const id=name=>scope==='world'?`worldAruco${name}`:scope==='tracking'?`trackingAruco${name}`:`aruco${name}`;
  return {scope,target:'aruco',profile_id:$(id('ProfileId')).value.trim()||'profile_1',markers_x:+$(id('Cols')).value,markers_y:+$(id('Rows')).value,marker_length:+$(id('Size')).value,marker_separation:+$(id('Spacing')).value,spacing_unit:$(id('Unit')).value,dictionary:$(id('Dictionary')).value,first_marker_id:+$(id('FirstId')).value,border_bits:+$(id('BorderBits')).value,id_layout:$(id('IdLayout')).value,corner_order_shift:+$(id('CornerShift')).value};
}
function populateCheckerboardFields(scope,spec){
  const prefix=scope==='calibration'?'board':scope==='world'?'worldBoard':'trackingBoard';
  setInputUnlessEditing(`${prefix}Cols`,spec.columns_inner_corners);setInputUnlessEditing(`${prefix}Rows`,spec.rows_inner_corners);setInputUnlessEditing(`${prefix}Spacing`,spec.square_spacing);setInputUnlessEditing(`${prefix}Unit`,spec.spacing_unit);
}
function checkerboardPayload(scope){
  const prefix=scope==='calibration'?'board':scope==='world'?'worldBoard':'trackingBoard';
  return {scope,target:'checkerboard',profile_id:'profile_1',columns_inner_corners:+$(`${prefix}Cols`).value,rows_inner_corners:+$(`${prefix}Rows`).value,square_spacing:+$(`${prefix}Spacing`).value,spacing_unit:$(`${prefix}Unit`).value};
}

function renderStatus(s) {
  state.connectionLost = false;
  setStatusText('connectionStatus','제어 서버 연결됨');
  if (s.calibration) {
    setStatusText('calibrationReady',s.calibration.active?'APPLIED':'NOT SET',s.calibration.active?'good':'warning');
    setStatusText('originReady',s.world_origin?.is_set?'SET':'NOT SET',s.world_origin?.is_set?'good':'warning');
  }
  if (s.system) {
    renderSystem(s.system, s.mode);
    if (!s.system.running) { state.status = s; return; }
  }
  state.status = s; const camera = s.camera || {}; const cams = camera.cameras || {}; const mocapHealth = s.mocap_health || {};
  if (s.mode && s.mode !== state.mode) {
    applyModeUi(s.mode);
  }
  const connected = Object.keys(cams).length === 4 && Object.values(cams).every(c => c.connected) && !s.capture_error;
  $('healthDot').style.background = connected ? 'var(--good)' : 'var(--red)';
  $('healthText').textContent = connected ? '시스템 실행 중' : (s.capture_error || '카메라 입력 없음');
  const cs = s.calibration_session || {}; const detectedMap = cs.detected || {};
  ['cam0','cam1','cam2','cam3'].forEach(id => {
    const c = cams[id];
    $(id+'Stat').textContent = c ? `${c.width}×${c.height} · 입력 ${number(c.fps,1)} FPS · #${c.frame_id}` : 'OFFLINE';
  });
  const latestCycle = Math.max(0, ...Object.values(cams).map(c => c.capture_cycle_id || 0));
  const expectedShape = camera.input_shape_expected || [800,5120];
  $('captureSummary').textContent = `${camera.device || '/dev/video0'} · ${expectedShape[1]}×${expectedShape[0]} · cycle ${latestCycle} · read errors ${camera.capture_read_failures ?? 0}`;
  const exposure = camera.v4l2_controls?.actual?.exposure ?? camera.v4l2_controls?.requested?.exposure;
  if (Number.isFinite(exposure) && document.activeElement !== $('exposureSlider') && document.activeElement !== $('exposureValue')) {
    $('exposureSlider').value = Math.min(1000, exposure);
    $('exposureValue').value = exposure;
  }
  const gain = camera.v4l2_controls?.actual?.analogue_gain ?? camera.v4l2_controls?.requested?.analogue_gain;
  if (Number.isFinite(gain) && document.activeElement !== $('analogueGainValue')) $('analogueGainValue').value = gain;
  const frameRate = camera.v4l2_controls?.actual?.frame_rate ?? camera.v4l2_controls?.requested?.frame_rate;
  if (Number.isFinite(frameRate) && document.activeElement !== $('cameraFrameRateValue')) $('cameraFrameRateValue').value = String(frameRate);
  $('cameraControlState').textContent = `실제 적용값 · 노출 ${exposure ?? '—'} · 게인 ${gain ?? '—'} · ${frameRate ?? '—'} FPS${camera.v4l2_controls?.verified === false ? ' · 드라이버 재확인 실패' : ' · 다음 카메라 시작에도 유지'}`;
  $('viewerFacts').innerHTML = [
    ['Capture', `${camera.provider || 'V4L2 / OpenCV'} · ${number(Object.values(cams)[0]?.fps,1)} FPS`], ['Preview', `${s.preview?.width_px || 640}px · ${s.preview?.active_target_fps || s.preview?.target_fps || 15} FPS`],
    ['Split order', (camera.camera_order || ['cam0','cam1','cam2','cam3']).join(' → ')], ['Sync', `${camera.sync?.same_capture_cycle ? 'same cycle' : 'unverified'} · skew ${number(camera.sync?.max_software_timestamp_skew_ms,3)} ms`],
    ['Sync evidence', camera.sync?.basis || '동일 결합 프레임 cycle'], ['Dropped/read failures', `${camera.frame_drop_measurement || 'not measurable'} · ${camera.capture_read_failures ?? 0}`],
    ['Mocap readiness', `${mocapHealth.level || 'CHECKING'} · ${mocapHealth.tracking_ready ? 'tracking ready' : (mocapHealth.warnings || []).join(' · ') || 'not ready'}`]
  ].map(([a,b]) => `<div><strong>${a}</strong>${b}</div>`).join('');
  const cameraRecording = s.camera_recording || {};
  const profileStatus=s.camera_profiles||{};
  syncCameraProfiles(profileStatus);
  $('experimentRecordingState').textContent=cameraRecording.recording?'● REC':'REC OFF';
  $('experimentRecordingState').dataset.recording=String(!!cameraRecording.recording);
  $('cameraRecordingBadge').textContent = cameraRecording.recording ? '● 녹화 중' : '녹화 중지';
  $('cameraRecordingBadge').classList.toggle('recording', !!cameraRecording.recording);
  $('cameraRecordingStart').disabled = !!cameraRecording.recording;
  $('cameraRecordingStop').disabled = !cameraRecording.recording;
  $('cameraRecordingFps').disabled = !!cameraRecording.recording;
  $('cameraExperimentName').disabled = !!cameraRecording.recording;
  $('cameraExperimentDescription').disabled = !!cameraRecording.recording;
  $('cameraRecordingFacts').innerHTML = [
    ['상태', cameraRecording.recording ? `녹화 중 · ${number(cameraRecording.elapsed_s,1)} s` : '중지'],
    ['동기 프레임 세트', `${cameraRecording.written_synchronized_sets || 0} sets · 총 ${cameraRecording.written_frames_total || 0} frames`],
    ['저장 속도', `${number(cameraRecording.actual_fps,1)} / ${number(cameraRecording.target_fps,0)} FPS`],
    ['Writer queue', `${cameraRecording.queue_depth || 0} / ${cameraRecording.queue_capacity || 0} · drop ${cameraRecording.dropped_queue_sets || 0}`],
    ['저장 폴더', cameraRecording.session_directory || '녹화 시작 전'],
    ['파일', Object.entries(cameraRecording.files || {}).map(([id,path])=>`${id.toUpperCase()}: ${path}`).join(' · ') || '—'],
    ['타임스탬프', cameraRecording.timestamps_file || '—'],
    ['실험', cameraRecording.experiment?.name || '이름 미지정'],
    ['카메라 프로필', cameraRecording.experiment?.camera_profile || profileStatus.active || '시작값 미적용'],
    ['저장공간', cameraRecording.storage?.free_bytes==null?'—':`${number(cameraRecording.storage.free_bytes/1073741824,1)} GiB free · guard ${cameraRecording.storage.guard_ok?'OK':'BLOCKED'}`],
    ['오류', cameraRecording.error || '없음'],
  ].map(([a,b]) => `<div><strong>${a}</strong>${escapeHtml(b)}</div>`).join('');
  const cal = s.calibration || {}; const process = s.calibration_process || {}; const worldOrigin = s.world_origin || {}; const setup=s.setup_targets||{};
  const processLabels = {idle:'시작 대기',collecting:'샘플 수집 중',ready_to_solve:'계산 준비됨',solving_intrinsic:'Intrinsic 계산 중',solving_extrinsic:'Extrinsic 계산 중',candidate_ready:'후보 검토·적용 대기',completed:'활성 보정 적용 완료',failed:'실패'};
  $('calState').textContent = processLabels[process.state] || process.state || '시작 대기';
  $('calState').style.color = process.state === 'completed' ? 'var(--mint)' : process.state === 'failed' ? 'var(--red)' : 'var(--amber)';
  const originState = worldOrigin.is_set ? 'set' : worldOrigin.candidate_ready ? 'candidate' : 'unset';
  const originLabel = originState === 'set' ? '월드 원점: 설정됨' : originState === 'candidate' ? `월드 원점: 후보 ${worldOrigin.candidate_count || 0}/${worldOrigin.target_candidate_count || 3}` : '월드 원점: 미설정';
  $('originHeaderState').textContent = originLabel;
  $('originHeaderState').className = `origin-header ${originState}`;
  $('worldState').textContent = originState === 'set' ? '설정됨' : originState === 'candidate' ? '후보 준비됨' : '미설정';
  $('worldState').style.color = originState === 'set' ? 'var(--good)' : originState === 'candidate' ? 'var(--amber)' : 'var(--red)';
  const board = s.checkerboard || {}; const inner = `${board.columns_inner_corners ?? 8}×${board.rows_inner_corners ?? 3}`; const squares = board.expected_squares || [9,4];
  const calSetup=setup.calibration||{target:'checkerboard'},worldSetup=setup.world||{target:'checkerboard'},trackingSetup=setup.tracking||{target:'checkerboard'};
  for(const [scope,setupValue] of Object.entries({calibration:calSetup,world:worldSetup,tracking:trackingSetup})){
    if(!state.targetEditorTouched[scope]){
      setInputUnlessEditing(`${scope}Target`,setupValue.target);
      showTargetFields(scope,setupValue.target);
    }
  }
  const calAruco=calSetup.target==='aruco'?calSetup.signature:null;
  const worldAruco=worldSetup.target==='aruco'?worldSetup.signature:null;
  const trackingAruco=trackingSetup.target==='aruco'?trackingSetup.signature:null;
  if(!state.targetEditorTouched.calibration){if(calSetup.signature?.type==='checkerboard')populateCheckerboardFields('calibration',calSetup.signature);if(calAruco)populateArucoFields('',calAruco)}
  if(!state.targetEditorTouched.world){if(worldSetup.signature?.type==='checkerboard')populateCheckerboardFields('world',worldSetup.signature);if(worldAruco)populateArucoFields('world',worldAruco)}
  if(!state.targetEditorTouched.tracking){if(trackingSetup.signature?.type==='checkerboard')populateCheckerboardFields('tracking',trackingSetup.signature);if(trackingAruco)populateArucoFields('tracking',trackingAruco)}
  $('calibrationWorkflowTitle').textContent=calSetup.target==='aruco'?'ArUco GridBoard 캘리브레이션':'Checkerboard 캘리브레이션';
  if(!state.targetEditorTouched.calibration){$('boardSettingsSummary').textContent=calSetup.target==='aruco'?`ArUco · ${calSetup.profile_id} · ${calAruco?.markers_x||6}×${calAruco?.markers_y||6}`:`Checkerboard · ${inner} · ${board.square_spacing ?? 23} ${board.spacing_unit||'mm'}`;$('boardExpectation').textContent=calSetup.target==='aruco'?`검출 대상: ArUco ${calAruco?.markers_x||6}×${calAruco?.markers_y||6} tags · tag ${calAruco?.marker_length||3.52} ${calAruco?.spacing_unit||'cm'} · spacing ${calAruco?.marker_separation||1.056} ${calAruco?.spacing_unit||'cm'} · ${calAruco?.dictionary||'DICT_6X6_250'} · ID ${calAruco?.first_marker_id||0}부터`:`검출 대상: 내부 코너 ${inner} · 실제 흑백 사각형 ${squares[0]}×${squares[1]} · 간격 ${board.square_spacing ?? 23} ${board.spacing_unit || 'mm'} · 캘리브레이션 화면 ${s.preview?.calibration_target_fps || 5} FPS`}
  if(!state.targetEditorTouched.world)$('worldTargetHint').textContent=worldSetup.target==='aruco'?`Profile ${worldSetup.profile_id} · ${worldAruco?.markers_x||6}×${worldAruco?.markers_y||6} · ${worldAruco?.dictionary||'DICT_6X6_250'}`:worldTargetHint(worldSetup.target);
  if(!state.targetEditorTouched.tracking)$('trackingTargetHint').textContent=['single_blob','two_led'].includes(trackingSetup.target)?'밝은 점의 월드 위치를 삼각측량합니다. 자세는 측정하지 않습니다.':trackingSetup.target==='active_marker'?'Active Marker Rev.2 LED 기하와 선택한 밝기 서명을 사용합니다.':trackingSetup.target==='aruco'?`Profile ${trackingSetup.profile_id} · ${trackingAruco?.markers_x||6}×${trackingAruco?.markers_y||6} · ${trackingAruco?.dictionary||'DICT_APRILTAG_36h11'}`:`내부 코너 ${trackingSetup.signature?.columns_inner_corners||8}×${trackingSetup.signature?.rows_inner_corners||3} · 간격 ${trackingSetup.signature?.square_spacing||23} ${trackingSetup.signature?.spacing_unit||'mm'}`;
  const cameraOrder = camera.camera_order || ['cam0','cam1','cam2','cam3'];
  const detectedCameras = cameraOrder.filter(id => detectedMap[id]); const detectedCount = detectedCameras.length; const minimum = cs.min_samples || 12;
  $('boardDetectState').textContent = `${calSetup.target==='aruco'?'ArUco':'Checkerboard'} 검출 ${detectedCount}/4`; $('boardDetectState').style.color = detectedCount ? 'var(--mint)' : 'var(--amber)';
  const expectedCorners = calSetup.target==='aruco'?(calAruco?.markers_x||6)*(calAruco?.markers_y||6)*4:(board.columns_inner_corners || 8) * (board.rows_inner_corners || 3);
  const cameraProgress = cameraOrder.map(id => {
    const detail = cs.observation_details?.[id] || {}; const coverage = cs.coverage?.cameras?.[id] || {}; const found = !!detail.found; const corners = detail.corner_count || 0;
    const live = found ? `${corners} / ${expectedCorners} points` : `원인: ${escapeHtml(detail.reason || '검출 대기')}`;
    return `<div class="${found?'ready':'current'}"><strong>${id.toUpperCase()} · ${found?'보드 검출':'검출 대기'}</strong>${live}<br>Coverage ${number(coverage.score,0)} · ${coverage.occupied_grid_bins || 0}/9 bins</div>`;
  });
  $('calProgress').innerHTML = cameraProgress.join('');
  const auto = s.auto_capture || {}; const collection = s.calibration_collection || {}; const saved = cs.last_saved_sample || auto.last_saved_sample || {};
  const autoStateLabels = {waiting_for_4_of_4:'검출 대기',waiting_for_overlap:'2대 이상 검출 대기',checking:'코너 정밀화·저장 중',saved:'저장 성공',waiting_for_pose_change:'다른 자세 대기',precise_check_failed:'코너 정밀화 실패',complete:'카메라별 관측·연결 확보'};
  const autoState = autoStateLabels[auto.state] || auto.state || '대기';
  const sampleCount = cs.total_sample_sets || 0;
  const readiness=cs.readiness || {};
  const minimumCameraCount=readiness.minimum_camera_count ?? Math.min(...Object.values(cs.sample_counts||{all:0}));
  const solveReady=readiness.ready === true;
  const collectionTarget=cs.collection_target_per_camera || minimum;
  $('sampleCountLarge').textContent = `${sampleCount}세트`;
  $('sampleDecision').textContent = `카메라별 최소 ${minimumCameraCount}개 (권장 ${collectionTarget}개) · ${cs.session_id || '세션 준비 중'} · ${autoState}${auto.message ? ` · ${auto.message}` : ''}`;
  $('sampleProgressBar').style.width = `${Math.min(100, (minimumCameraCount / collectionTarget) * 100)}%`;
  const solving = !!process.compute?.busy || process.state === 'solving_intrinsic' || process.state === 'solving_extrinsic';
  renderCalibrationCompute({compute:process.compute,calibration_process:process});
  const collectionView = CalibrationProgress.present(cs, cameraOrder, solving);
  $('calibrationCombinationTotals').innerHTML = collectionView.totalsHtml;
  $('calibrationCombinationCounts').innerHTML = collectionView.combinationsHtml;
  $('calibrationCameraCounts').innerHTML = collectionView.camerasHtml;
  $('calibrationLinkCounts').innerHTML = collectionView.linksHtml;
  $('calibrationSolvePrompt').classList.toggle('ready', solveReady && !solving);
  $('calibrationSolveTitle').textContent = collectionView.title;
  $('calibrationSolveMessage').textContent = collectionView.message;
  const stepState = ['collecting','ready_to_solve'].includes(process.state) || solving ? (solveReady || solving ? 1 : 0) : process.state==='candidate_ready' ? 2 : cal.world_set ? 5 : cal.active ? 4 : solveReady ? 1 : 0;
  $('calStepper').innerHTML = ['1 수집','2 계산','3 검토','4 적용','5 원점'].map((label,index) => `<div class="cal-step ${index < stepState ? 'done' : index === stepState ? 'active' : ''}">${label}</div>`).join('');
  $('captureSample').disabled = solving;
  $('solveCalibration').disabled = solving || !solveReady;
  $('solveCalibration').textContent = solving ? '계산 진행 중…' : !solveReady ? '관측·연결 수집 중' : '캘리브레이션 계산 시작';
  const quality = cal.candidate_quality || process.quality || {};
  $('applyCalibration').disabled = solving || !cal.candidate_ready || quality.apply_allowed === false;
  $('applyCalibration').textContent = cal.candidate_ready ? `후보 적용 · ${quality.grade || '검토'}` : '후보 적용';
  const savedPath = saved.image_directory || cs.sample_session_directory || '경로 준비 중';
  const intrinsic = process.intrinsic || {}; const extrinsic = process.extrinsic || {};
  const intrinsicDone = intrinsic.completed_cameras?.length || 0; const extrinsicDone = extrinsic.completed_pairs?.length || 0;
  $('calProcessGrid').innerHTML = [
    ['Calibration', `${processLabels[process.state] || process.state || '시작 대기'} · ${process.message || ''}`],
    ['Sample 추가', `${autoState} · ${auto.message || ''}`],
    ['Intrinsic', `${intrinsic.state === 'completed' ? '완료' : intrinsic.state === 'in_progress' ? '진행 중' : '미완료'} · ${intrinsicDone}/4 cameras`],
    ['카메라 연결·전체 최적화', `${extrinsic.state === 'completed' ? '완료' : extrinsic.state === 'in_progress' ? '진행 중' : '미완료'} · ${extrinsicDone}개 연결`],
    ['카메라별 수집', Object.entries(cs.sample_counts||{}).map(([id,n])=>`${id.toUpperCase()} ${n}/${minimum}`).join(' · ')],
    ['동시 검출 조합', Object.entries(cs.combination_counts||{}).map(([ids,n])=>`${ids}: ${n}`).join(' · ')||'수집 대기'],
    ['연결 상태', readiness.graph_connected?'4대 연결됨':(readiness.components||[]).map(ids=>ids.join('↔')).join(' / ')+' · 그룹 사이를 함께 보이게 촬영'],
    ['결과 저장', `${cal.saved || process.result_saved ? '저장 완료' : '미저장'} · ${process.saved_file || cal.file || '—'}`],
    ['현재 적용 파일', cal.active_file || '적용 중인 calibration 없음'],
    ['Sample 이미지', savedPath],
    ['최근 세트 YAML', saved.metadata_file?.split(/[\\/]/).pop() || '—'],
    ['최근 실패 원인', process.last_error || '없음'],
    ['세션', `${cs.session_id || '—'} · 저장 세션 ${cs.available_session_count || 0}개`],
    ['Coverage', `${number(cs.coverage?.overall_score,1)} / 100 · ${cs.coverage?.all_cameras_ready ? '충분' : '보완 권장'}`],
    ['계산 후보', `${cal.candidate_ready ? quality.grade || 'READY' : '없음'} · ${cal.candidate_file || process.candidate_file || '—'}`],
    ['후보 적용 가능', quality.apply_allowed === false ? `차단 · ${(quality.failures || []).join('; ')}` : cal.candidate_ready ? '가능' : '후보 없음'],
    ['검출 / 2대 이상 후보 / 저장', `${collection.live_checks || 0} / ${collection.overlap_candidates ?? collection.all_four_candidates ?? 0} / ${collection.accepted_samples || 0}`],
    ['최근 검출 / 저장 시간', `${number(collection.last_live_detection_ms,1)} / ${number(collection.last_capture_ms,1)} ms`],
    ['중복 자세 / 정밀화 거부', `${collection.duplicate_rejections || 0} / ${collection.refine_rejections || 0}`],
    ['재시작 복원', `${collection.restored_samples || 0} samples${collection.restore_errors?.length ? ` · 오류 ${collection.restore_errors.length}` : ''}`],
  ].map(([a,b]) => `<div><strong>${a}</strong>${escapeHtml(b)}</div>`).join('');

  const cameraRms = cal.candidate_ready
    ? (intrinsic.rms_reprojection_error_px || {})
    : Object.keys(cal.cameras || {}).length
      ? Object.fromEntries(Object.entries(cal.cameras).map(([id,item])=>[id,item.rms_reprojection_error_px]))
      : (intrinsic.rms_reprojection_error_px || {});
  const pairRms = cal.candidate_ready
    ? (extrinsic.stereo_rms_px || {})
    : Object.keys(cal.pairwise_extrinsics || {}).length
      ? Object.fromEntries(Object.entries(cal.pairwise_extrinsics).map(([id,item])=>[id,item.stereo_rms_px]))
      : (extrinsic.stereo_rms_px || {});
  const cameraRows = Object.entries(cameraRms).map(([id,value]) => `<div class="metric-row"><span>${escapeHtml(id.toUpperCase())} reprojection error</span><span>${number(value,4)} px</span></div>`).join('');
  const pairRows = Object.entries(pairRms).map(([id,value]) => `<div class="metric-row"><span>${escapeHtml(id)}</span><span>${number(value,4)} px</span></div>`).join('');
  const baselineRows = Object.entries(quality.baseline_reference_checks || {}).map(([id,item]) => `<div class="metric-row"><span>${escapeHtml(id)} baseline</span><span>${number(item.estimated_m,4)} m / ref ${number(item.reference_m,4)} m · ${number(item.relative_error*100,1)}%</span></div>`).join('');
  const qualityText = quality.grade ? `<div class="metric-section"><strong>Candidate quality: ${escapeHtml(quality.grade)}</strong>${[...(quality.failures||[]),...(quality.warnings||[])].map(item=>`<div>${escapeHtml(item)}</div>`).join('') || '<span>품질 경고 없음</span>'}</div>` : '';
  $('calMetrics').innerHTML = `${qualityText}<div class="metric-section"><strong>Intrinsic: ${cal.intrinsic_complete || intrinsic.state==='completed' ? 'COMPLETED' : 'NOT COMPLETED'}</strong>${cameraRows || '<span>계산된 reprojection error 없음</span>'}</div><div class="metric-section"><strong>Extrinsic/stereo: ${cal.extrinsic_complete || extrinsic.state==='completed' ? 'COMPLETED' : 'NOT COMPLETED'}</strong>${pairRows || '<span>계산된 stereo RMS 없음</span>'}${baselineRows}</div>`;

  const events = (process.events || []).slice(-60).reverse();
  $('calEventLog').innerHTML = events.length ? events.map(event => `<div class="event-line ${escapeHtml(event.level || 'info')}"><span class="event-time">[${escapeHtml(event.time || '')}]</span><span class="event-level">${escapeHtml(event.level || 'info')}</span><span>${escapeHtml(event.message)}</span></div>`).join('') : '<div class="event-line"><span>—</span><span>INFO</span><span>Calibration 이벤트 대기 중</span></div>';
  const tracking = s.tracking || {}; const pose = tracking.pose || {}; const valid = !!pose.valid;
  const negotiatedCamera = s.camera?.negotiated || {};
  const poseProcessing = tracking.pose_processing || {}; const poseCameras = tracking.camera_poses || {};
  const fusion = poseProcessing.fusion || {}; const activeCameraIds = fusion.active_camera_ids || [];
  const poseVisible = pose.visible_cameras || 0; const poseFresh = !!poseProcessing.fresh;
  const worldSamples = poseProcessing.world_init_samples || 0; const worldRequired = poseProcessing.world_init_required || 12;
  const worldCandidates = worldOrigin.candidates || []; const worldCandidateTarget = worldOrigin.target_candidate_count || 3;
  const poseCameraSummary = cameraOrder.map(id => `${id.toUpperCase()} ${poseCameras[id]?.valid ? 'DETECTED' : (poseCameras[id]?.reason || 'WAITING')}`).join(' · ');
  const fusionMode = fusion.mode || (poseVisible >= 4 ? 'FULL_4_CAMERA' : poseVisible === 3 ? 'ROBUST_3_CAMERA' : poseVisible === 2 ? 'DEGRADED_2_CAMERA' : 'INSUFFICIENT');
  $('trackingState').textContent = !mocapHealth.tracking_ready ? 'SYSTEM NOT READY' : !valid ? 'TARGET LOST' : poseVisible === 2 ? '2-CAMERA TRACK' : poseVisible === 3 ? '3-CAMERA TRACK' : '4-CAMERA TRACK';
  $('trackingState').style.color = valid && mocapHealth.tracking_ready ? (poseVisible === 2 ? 'var(--amber)' : 'var(--mint)') : 'var(--red)';
  $('xValue').textContent = valid ? number(pose.x) : '—'; $('yValue').textContent = valid ? number(pose.y) : '—'; $('zValue').textContent = valid ? number(pose.z) : '—';
  const processingFps = tracking.processing_fps ?? tracking.tracking_fps;
  const validPoseFps = tracking.valid_pose_fps ?? 0;
  $('poseMeta').textContent = `${mocapHealth.tracking_ready ? '' : `${(mocapHealth.warnings || []).join(' · ')} · `}입력 ${number(Object.values(cams)[0]?.fps,1)} FPS · 처리 ${number(processingFps,1)} FPS · 유효 pose ${number(validPoseFps,1)} FPS · ${poseVisible}/4 ${activeCameraIds.map(id=>id.toUpperCase()).join('+') || 'cameras'} · ${fusionMode} · lag ${poseProcessing.frame_lag ?? '—'}`;
  const originHero = $('worldOriginHero');
  if (worldOrigin.is_set) {
    originHero.className = 'world-origin-hero set';
    $('worldOriginHeadline').textContent = '현재 월드 원점이 설정되어 있습니다';
    $('worldOriginDetail').textContent = `Tracking은 저장된 원점을 사용합니다 · ${worldOrigin.active_file || cal.active_file || '활성 calibration YAML'}`;
  } else if (worldOrigin.save_in_progress) {
    originHero.className = 'world-origin-hero candidate';
    $('worldOriginHeadline').textContent = `후보 ${worldCandidates.length + 1}/${worldCandidateTarget} · CAM0~CAM3 이미지 저장 중`;
    $('worldOriginDetail').textContent = 'PNG 압축과 디스크 기록은 전용 writer 스레드에서 수행 중입니다. 라이브 카메라와 웹 화면은 계속 동작합니다.';
  } else if (worldOrigin.collection_complete) {
    originHero.className = 'world-origin-hero candidate';
    $('worldOriginHeadline').textContent = `원점 후보 ${worldCandidates.length}개 저장 완료 — 아래 사진을 보고 선택하세요`;
    $('worldOriginDetail').textContent = '각 후보에 CAM0~CAM3 원본 4장과 원점값이 저장되었습니다. 보드를 치운 상태에서도 후보 카드에서 적용할 수 있습니다.';
  } else {
    originHero.className = 'world-origin-hero collecting';
    $('worldOriginHeadline').textContent = state.mode === 'world' ? `후보 ${worldCandidates.length}/${worldCandidateTarget} · 현재 후보 안정화 ${worldSamples}/${worldRequired}` : '월드 원점이 아직 설정되지 않았습니다';
    $('worldOriginDetail').textContent = state.mode === 'world' ? '보드가 4대 모두에서 보이도록 유지하세요. 후보마다 CAM0~CAM3 사진 4장을 자동 저장합니다.' : 'World origin 탭을 열어 후보 3세트를 수집하세요.';
  }
  $('worldCandidateFacts').innerHTML = [
    ['현재 적용 상태', worldOrigin.is_set ? `SET · ${worldOrigin.active_candidate_id || '저장된 원점'}` : 'NOT SET'],
    ['저장 후보', `${worldCandidates.length} / ${worldCandidateTarget}`],
    ['현재 안정화', worldOrigin.collection_complete || worldOrigin.is_set ? '수집 정지' : `${worldSamples} / ${worldRequired} · 4-camera 동시 검출 필요`],
    ['후보 세션', worldOrigin.session_id || '—'],
    ['후보 목록 파일', worldOrigin.candidate_manifest || '—'],
    ['처리 분리', `검출 ${worldOrigin.execution?.world_detection_thread || 'mocap-processing'} · 이미지 저장 ${worldOrigin.execution?.image_writer_thread || 'world-candidate-writer'} · capture queue ${worldOrigin.execution?.capture_queue_depth ?? 1}`],
    ['활성 원점 파일', worldOrigin.is_set ? (worldOrigin.active_file || cal.active_file || '—') : '없음'],
  ].map(([a,b]) => `<div><strong>${a}</strong>${escapeHtml(b)}</div>`).join('');
  const galleryKey = `${worldOrigin.session_id}|${worldOrigin.active_candidate_id || ''}|${worldCandidates.map(item=>`${item.candidate_id}:${item.state}`).join('|')}`;
  if (state.worldGalleryKey !== galleryKey) {
    state.worldGalleryKey = galleryKey;
    $('worldCandidateGallery').innerHTML = worldCandidates.length ? worldCandidates.map(candidate => {
      const candidatePose = candidate.pose_in_rig || {}; const candidateQuality = candidate.quality || {}; const applied = worldOrigin.active_candidate_id === candidate.candidate_id;
      const images = cameraOrder.map(cameraId => candidate.image_urls?.[cameraId] ? `<figure><img src="${escapeHtml(candidate.image_urls[cameraId])}" alt="${escapeHtml(candidate.candidate_id)} ${cameraId}"><figcaption>${cameraId.toUpperCase()}</figcaption></figure>` : `<figure class="missing"><span>NO IMAGE</span><figcaption>${cameraId.toUpperCase()}</figcaption></figure>`).join('');
      return `<article class="world-candidate-card ${applied?'applied':''}"><div class="world-candidate-head"><div><span>후보 ${candidate.candidate_number || ''}</span><strong>${escapeHtml(candidate.created_at || candidate.candidate_id)}</strong></div><b>${applied?'현재 원점':'저장됨'}</b></div><div class="world-candidate-images">${images}</div><div class="world-candidate-metrics"><span>inliers ${candidateQuality.inlier_count ?? '—'}/${candidateQuality.sample_count ?? '—'}</span><span>move p95 ${number(candidateQuality.translation_p95_mm,2)} mm</span><span>rotate p95 ${number(candidateQuality.rotation_p95_deg,2)}°</span><span>XYZ ${number(candidatePose.x_m,4)}, ${number(candidatePose.y_m,4)}, ${number(candidatePose.z_m,4)} m</span><span>RPY ${number(candidatePose.roll_deg,2)}, ${number(candidatePose.pitch_deg,2)}, ${number(candidatePose.yaw_deg,2)}°</span></div><button class="apply-world-candidate primary" data-candidate-id="${escapeHtml(candidate.candidate_id)}" ${worldOrigin.is_set?'disabled':''}>${applied?'현재 적용 중':'이 후보를 월드 원점으로 사용'}</button></article>`;
    }).join('') : '<p class="world-candidate-empty">저장된 후보가 없습니다. 4대 모두에서 보드를 보여주세요.</p>';
    document.querySelectorAll('.apply-world-candidate').forEach(button => button.onclick=()=>{
      const candidateId=button.dataset.candidateId;
      if(confirm(`후보 ${candidateId}를 월드 원점으로 적용할까요? 저장된 4개 사진과 품질값을 확인했는지 확인하세요.`))api(`/api/world/candidates/${encodeURIComponent(candidateId)}/apply`,{method:'POST'}).then(()=>notify(`선택한 후보를 월드 원점으로 적용했습니다: ${candidateId}`)).catch(e=>notify(e.message,true));
    });
  }
  $('newWorldCandidateSession').disabled = state.screen !== 'world' || worldOrigin.is_set || worldOrigin.save_in_progress;
  $('reorigin').disabled = state.screen !== 'world' || !worldOrigin.is_set;
  const rec = s.recording || {}; $('recordingState').textContent = rec.recording ? `기록 중 · ${rec.points}행 · ${rec.file}` : `기록 중지됨${rec.file ? ' · '+rec.file : ''}`;
  $('trackingPerformanceFacts').innerHTML = [
    ['입력 FPS', number(Object.values(cams)[0]?.fps,1)],
    ['입력 모드', `${negotiatedCamera.fourcc || '—'} · ${negotiatedCamera.width || '—'}×${negotiatedCamera.height || '—'} · 요청 ${number(negotiatedCamera.target_fps,0)} FPS`],
    ['Pose 처리 FPS', `${number(processingFps,1)} · ${poseProcessing.process_every_capture ? '새 입력마다 계산' : '상한 '+number(poseProcessing.target_fps,1)}`],
    ['유효 pose FPS', number(validPoseFps,1)],
    ['실제 계산 / 유효 좌표', `${poseProcessing.processed_sets ?? 0} / ${poseProcessing.valid_sets ?? 0} 세트`],
    ['처리하지 못한 입력', `${poseProcessing.skipped_capture_sets ?? 0} 세트 · 최신 입력 우선`],
    ['최근 처리', `${number(poseProcessing.last_duration_ms,1)} ms · lag ${poseProcessing.frame_lag ?? '—'}`],
    ['다중 카메라 융합', `${fusionMode} · ${activeCameraIds.map(id=>id.toUpperCase()).join(' + ') || '없음'}`],
    ['카메라간 pose 편차', `${number(fusion.translation_spread_mm,1)} mm · ${number(fusion.rotation_spread_deg,1)}°`],
    ['표시 궤적', `${tracking.trajectory?.length || 0} / 전체 ${tracking.trajectory_total_points ?? tracking.trajectory?.length ?? 0}`],
    ['월드 원점', worldOrigin.is_set ? `SET · ${worldOrigin.active_candidate_id || 'saved'}` : 'NOT SET'],
  ].map(([a,b]) => `<div><strong>${a}</strong>${escapeHtml(b)}</div>`).join('');
  $('trackingCameraFacts').innerHTML = cameraOrder.map(id => {
    const item = poseCameras[id] || {};
    const reasons = {acquiring_board:'원거리 최초 탐색 중 · 백그라운드',acquisition_expired:'오래된 검출 폐기 · 새 프레임 재탐색',acquisition_motion_retry:'현재 프레임에서 코너 재확인 중',low_contrast:'보드 대비 부족',overexposed:'화면 포화 · 노출/패드 밝기 확인'};
    const detail = item.valid ? `${item.tracker_state || 'TRACKING'} · ${number(item.reprojection_error_px,2)} px` : `${item.tracker_state || 'LOST'} · ${reasons[item.reason] || item.reason || 'waiting'}`;
    return `<div class="${item.valid?'ready':'current'}"><strong>${id.toUpperCase()} ${item.valid?'LOCKED':'LOST'}</strong>${escapeHtml(detail)}</div>`;
  }).join('');
  let modeFacts;
  if (state.mode === 'viewer') {
    modeFacts = [['현재 모드','VIEWER · 원본 영상'],['검출','OFF'],['입력 FPS',number(Object.values(cams)[0]?.fps,1)],['표시 FPS',number(s.preview?.target_fps || 15,1)]];
  } else if (state.mode === 'calibration') {
    modeFacts = [['현재 모드','CALIBRATION · 원본 영상'],['입력 FPS',number(Object.values(cams)[0]?.fps,1)],['표시 FPS',number(s.preview?.calibration_target_fps || 5,1)],['상태/로그','아래 Calibration 패널 참조']];
  } else if (state.mode === 'world') {
    modeFacts = [['현재 모드','WORLD ORIGIN'],['원점 상태',worldOrigin.is_set ? `설정됨 · ${worldOrigin.active_candidate_id || '저장 원점'}` : `미설정 · 후보 ${worldCandidates.length}/${worldCandidateTarget}`],['보드 포즈',worldOrigin.is_set ? '검출 정지' : worldOrigin.collection_complete ? '후보 3개 저장 완료 · 검출 정지' : valid && poseFresh ? `4대 검출 ${poseVisible===4?'충족':'부족'} · 현재 후보 ${worldSamples}/${worldRequired}` : valid ? '오래된 pose · 재검출 대기' : '미검출'],['보이는 카메라',`${poseVisible}/4 · ${poseCameraSummary}`],['Pose 처리',`${number(poseProcessing.last_duration_ms,1)} ms · cycle ${poseProcessing.last_cycle_id || '—'} · lag ${poseProcessing.frame_lag ?? '—'} · age ${number(poseProcessing.last_completed_age_s,2)} s`],['검출 파이프라인',poseProcessing.pipeline || 'DETECT → LK TRACK → ROI RECOVERY'],['입력 / 표시 FPS',`${number(Object.values(cams)[0]?.fps,1)} / ${number(s.preview?.target_fps || 15,1)}`]];
  } else {
    modeFacts = [['현재 모드','TRACKING'],['경로 추적',valid && poseFresh ? '성공' : 'TARGET LOST'],['보이는 카메라',`${poseVisible}/4 · ${poseCameraSummary}`],['Pose 처리',`${number(poseProcessing.last_duration_ms,1)} ms · ${number(processingFps,1)} FPS · lag ${poseProcessing.frame_lag ?? '—'}`],['유효 pose FPS',number(validPoseFps,1)],['입력 / 표시 FPS',`${number(Object.values(cams)[0]?.fps,1)} / ${number(s.preview?.target_fps || 15,1)}`],['CSV 경로',rec.file || '기록 중지']];
  }
  $('modeRuntimeFacts').innerHTML = modeFacts.map(([a,b]) => `<div><strong>${a}</strong>${b}</div>`).join('');
  renderWorkspaceSummary(s);
  if(['manual','autopilot','closed-loop'].includes(state.screen)&&state.flight)renderFlight(state.flight);else drawTrajectory(tracking.trajectory || []);
}

function renderCalibrationCompute(data) {
  const job=data.compute;
  const wasBusy=state.calculationBusy;
  state.calculationBusy=!!job?.busy;
  if(wasBusy && !state.calculationBusy && state.systemRunning) updatePreviewStreams(state.mode);
  $('calculationMonitor').hidden=!job?.job_id;
  if (!job?.job_id) return;
  const display=CalibrationProgress.computePresentation(job,data.calibration_process?.quality || {});
  $('calculationSpinner').hidden=!job.busy;
  $('calculationStage').textContent=display.stage;
  $('calculationElapsed').textContent=display.elapsed;
  $('calculationProgress').value=display.percent;
  $('calculationPercent').textContent=display.detail;
  $('calculationResources').textContent=display.resources;
  $('calculationChecks').innerHTML=display.checksHtml;
  const log=$('calculationLog'), stick=log.scrollHeight-log.scrollTop-log.clientHeight<16;
  log.innerHTML=display.logsHtml;
  if(stick) log.scrollTop=log.scrollHeight;
  $('calculationLogDownload').hidden=!!job.busy || !job.log_file;
  $('solveCalibration').disabled=!!job.busy || state.status?.calibration_session?.readiness?.ready !== true;
  if(job.busy) {
    releasePreviews(); $('solveCalibration').textContent='보정 계산 중…';
    $('streamStatus').textContent='보정 계산 중 · 카메라 입력 일시 중지';
    $('boardDetectState').textContent='계산 중';
  }
}

async function poll() {
  if (poll.inFlight) { poll.pending = true; return; }
  clearTimeout(poll.timer);
  poll.inFlight = true;
  try {
    if (state.calculationBusy) {
      let data;
      try { data=await api('/api/calibration/progress'); }
      catch (_) { renderStatus(await api('/api/status')); return; }
      renderCalibrationCompute(data);
      if (!data.compute?.busy) renderStatus(await api('/api/status'));
    } else renderStatus(await api('/api/status'));
  }
  catch (e) {
    state.connectionLost = true;
    $('healthDot').style.background='var(--red)';
    $('healthText').textContent=state.shuttingDown?'젯슨 안전 종료 중 · 접속 종료':'제어 서버 연결 확인 중';
    $('connectionStatus').textContent='서버 연결 끊김 · 표시값 갱신 중단';
    $('connectionStatus').dataset.tone='bad';
    setStatusText('trackingState','CONNECTION LOST','bad');
    $('trackingState').style.color='';
    $('trackingReason').textContent='표시된 궤적은 마지막으로 수신한 이력입니다.';
    ['xValue','yValue','zValue'].forEach(id=>$(id).textContent='—');
    $('viewportMessage').classList.remove('hidden');
    $('viewportMessage').dataset.tone='bad';
    $('beginTracking').classList.add('hidden');
    $('viewportHeadline').textContent='CONNECTION LOST';
    $('viewportHint').textContent='서버 응답 대기 · 이전 궤적만 표시';
    drawTrajectory(state.status?.tracking?.trajectory || []);
  } finally {
    poll.inFlight = false;
    if (poll.pending) {
      poll.pending = false;
      scheduleStatusPoll(0);
    } else scheduleStatusPoll();
  }
}

function project3d(p, w, h) {
  const cy=Math.cos(state.yaw),sy=Math.sin(state.yaw),cp=Math.cos(state.pitch),sp=Math.sin(state.pitch);
  const px=p[0]-state.viewCenter[0],py=p[1]-state.viewCenter[1],pz=p[2]-state.viewCenter[2];
  const x=cy*px-sy*py, y=sy*px+cy*py; const yy=cp*y-sp*pz, zz=sp*y+cp*pz;
  const scale=Math.min(w,h)*.36*state.zoom;
  return [w/2+x*scale, h/2-zz*scale, yy];
}
let cameraViewKey = "", overviewFloor = [], showCameraViews = true;
function isOverviewScreen(screen) {
  return screen === 'tracking' || screen === 'world';
}
function trackingCameraViews() {
  return isOverviewScreen(state.screen) ? state.status?.tracking?.camera_views || [] : [];
}
function resetOverview() {
  state.yaw = -.72;
  state.pitch = .60;
  state.autoOverview = true;
  showCameraViews = true;
  cameraViewKey = '';
}
function drawTrajectory(points) {
  const c=$('trajectoryCanvas'), dpr=window.devicePixelRatio||1, rect=c.getBoundingClientRect(); if (!rect.width || !rect.height) return;
  c.width=rect.width*dpr;c.height=rect.height*dpr;const ctx=c.getContext('2d');ctx.scale(dpr,dpr);const w=rect.width,h=rect.height;ctx.clearRect(0,0,w,h);
  const cameras = trackingCameraViews();
  const overview = isOverviewScreen(state.screen);
  const cameraButton = $('trackingCameraViews');
  cameraButton.hidden = cameras.length === 0;
  cameraButton.setAttribute('aria-pressed', String(showCameraViews && cameras.length > 0));
  if (overview) {
    const key = JSON.stringify([state.screen, w, h, state.yaw, state.pitch, cameras]);
    if (key !== cameraViewKey) {
      const view = CameraScene.overview(cameras, w, h, state.yaw, state.pitch);
      overviewFloor = view.floor;
      if (state.autoOverview !== false) {
        state.viewCenter = view.center;
        state.zoom = view.zoom;
      }
      cameraViewKey = key;
    }
  }
  if (state.screen === 'world') {
    $('spatialSourceLabel').textContent = 'WORLD Z=0';
    $('viewportMode').textContent = `보정 카메라 ${cameras.length}대`;
    document.querySelector('.target-source-strip>span').textContent = '보정 좌표에서 본 카메라와 바닥';
    $('viewportLegend').textContent = '바닥 격자 · 카메라 위치';
    $('beginTracking').classList.add('hidden');
    $('viewportMessage').classList.toggle('hidden', cameras.length > 0);
    $('viewportMessage').dataset.action = 'true';
    $('viewportMessage').dataset.tone = 'neutral';
    $('viewportHeadline').textContent = '카메라 위치 대기';
    $('viewportHint').textContent = '월드 원점이 적용되면 보정된 카메라 위치를 표시합니다.';
  }
  if($('zoomReadout'))$('zoomReadout').textContent=`${Math.round(state.zoom*100)}%`;
  const line=(a,b,color,width=1)=>{const A=project3d(a,w,h),B=project3d(b,w,h);ctx.strokeStyle=color;ctx.lineWidth=width;ctx.beginPath();ctx.moveTo(A[0],A[1]);ctx.lineTo(B[0],B[1]);ctx.stroke();return [A,B]};
  ctx.font='10px ui-monospace, monospace';
  // Keep 0.5 m of negative-Z space visible so trajectories moving closer
  // than the calibrated origin plane are not clipped below the workspace.
  const lo=-.5,hi=.5,z0=-.5,zOrigin=0,z1=1,edge='#35404a',originGrid='#404b55';
  if (overview) {
    CameraScene.drawFloor(ctx, p => project3d(p,w,h), overviewFloor, showCameraViews ? cameras : []);
  } else {
    for(let v=lo;v<=hi+.001;v+=.25){line([lo,v,zOrigin],[hi,v,zOrigin],originGrid);line([v,lo,zOrigin],[v,hi,zOrigin],originGrid)}
    const corners=[[lo,lo],[hi,lo],[hi,hi],[lo,hi]];
    corners.forEach(([x,y],i)=>{const [nx,ny]=corners[(i+1)%4];line([x,y,z0],[nx,ny,z0],edge);line([x,y,z1],[nx,ny,z1],edge);line([x,y,z0],[x,y,z1],edge)});
  }
  const axisLength=.16;
  const axes=[[[0,0,0],[axisLength,0,0],'#ff7474','X'],[[0,0,0],[0,axisLength,0],'#63dfa0','Y'],[[0,0,0],[0,0,axisLength],'#67a8ff','Z']];
  axes.forEach(([a,b,color,label])=>{const [,B]=line(a,b,color,2);ctx.fillStyle=color;ctx.beginPath();ctx.arc(B[0],B[1],2.4,0,Math.PI*2);ctx.fill();ctx.fillText(label,B[0]+4,B[1]-3)});
  if (showCameraViews && cameras.length) CameraScene.draw(ctx, p => project3d(p, w, h), cameras);
  if (state.screen === 'world') return;
  if(state.screen==='closed-loop'){
    const flight=state.flight||{}, simulation=flight.simulation||{};
    const desired=flight.trajectory?.plan?.positions_m||simulation.plan?.positions_m||[];
    const actual=simulation.actual_history_m||[];
    const drawPath=(items,color,width,dash=[])=>{if(items.length<2)return;ctx.save();ctx.strokeStyle=color;ctx.lineWidth=width;ctx.setLineDash(dash);ctx.beginPath();items.forEach((p,i)=>{const q=project3d(p,w,h);i?ctx.lineTo(q[0],q[1]):ctx.moveTo(q[0],q[1])});ctx.stroke();ctx.restore()};
    drawPath(desired,'#76818b',1,[5,5]);
    drawPath(actual,'#6ca2cf',2);
    const current=simulation.actual_position_m;
    if(Array.isArray(current)&&current.length===3){const q=project3d(current,w,h);ctx.fillStyle='#f6f6f7';ctx.beginPath();ctx.arc(q[0],q[1],4.5,0,Math.PI*2);ctx.fill();ctx.strokeStyle='#6ca2cf';ctx.lineWidth=2;ctx.stroke()}
    return;
  }
  const valid=points.filter(p=>p.valid&&Number.isFinite(p.x)&&Number.isFinite(p.y)&&Number.isFinite(p.z)); if(valid.length<1)return;
  const current = !state.connectionLost && (!state.status || trackingPresentation(state.status).current);
  ctx.strokeStyle=current?'#67bdcc':'#657682';ctx.lineWidth=1.5;ctx.beginPath();valid.forEach((p,i)=>{const q=project3d([p.x,p.y,p.z],w,h);i?ctx.lineTo(q[0],q[1]):ctx.moveTo(q[0],q[1]);});ctx.stroke();
  if (!current) return;
  const lastPose=valid.at(-1),last=project3d([lastPose.x,lastPose.y,lastPose.z],w,h);ctx.fillStyle='#fff';ctx.beginPath();ctx.arc(last[0],last[1],4,0,Math.PI*2);ctx.fill();
}

function updateMarkerOffButton(radio = state.flight?.radio || state.flight?.link || {}) {
  const ready = radio.state === 'ready' && radio.connected;
  const deck = radio.device_parameters?.['deck.bcActiveMarker'];
  $('markerLedsOff').disabled = !!state.markerOffPending || radio.owner === 'world_mission'
    || !(state.scannedCrazyflieUri || (ready && Number(deck)));
}

function renderFlight(flight) {
  state.flight=flight;
  const radio=flight.link||flight.radio||{}, simulation=flight.simulation||{}, validation=flight.trajectory?.validation, telemetry=radio.telemetry||{}, params=radio.device_parameters||{};
  const sync=flight.synchronized_session||{}, experiment=flight.experiment||{};
  $('flightSourceBadge').textContent=simulation.running?'SIMULATION RUNNING':'SIMULATION / OUTPUT LOCKED';
  $('flightState').textContent=(simulation.state||'preparation').toUpperCase();
  const missionOwner=radio.owner==='world_mission';
  $('radioState').textContent=`${radio.transport === 'ble' ? 'BLE' : 'CRAZYRADIO'} ${radio.connected ? String(radio.state||'connected').toUpperCase() : missionOwner ? '상태 수신 대기' : 'DISCONNECTED'}${missionOwner?' · 월드 미션 연결':''}`;
  $('radioState').dataset.tone=radio.connected?'good':'neutral';
  $('connectCrazyflie').disabled=missionOwner||!state.scannedCrazyflieUri||radio.connected;
  $('disconnectCrazyflie').disabled=missionOwner||!radio.connected;
  $('scanCrazyflie').disabled=missionOwner;
  $('flightStateReason').textContent=simulation.running?'가상 기체가 검증된 목표 궤적을 추종 중입니다. 실제 무선·모터 출력은 없습니다.':'실제 모터 출력은 하드웨어 검증이 끝날 때까지 중앙 안전 게이트에서 차단됩니다.';
  const position=simulation.actual_position_m||[];
  ['flightX','flightY','flightZ'].forEach((id,index)=>$(id).textContent=number(position[index]));
  const deck=radio.device_parameters?.['deck.bcActiveMarker'];
  $('configureTrackingLeds').disabled=radio.state!=='ready'||!Number(deck);
  updateMarkerOffButton(radio);
  $('restoreMarkerLeds').disabled=radio.state!=='ready'||!Number(deck);
  $('airframeLedsOff').disabled=radio.state!=='ready'||!Object.hasOwn(params,'led.bitmask');
  $('airframeLedsNormal').disabled=radio.state!=='ready'||!Object.hasOwn(params,'led.bitmask');
  const battery=radio.battery||{};
  const batteryText=battery.fresh&&battery.voltage_v!=null?`${number(battery.voltage_v,2)} V · ${battery.status||'LIVE'}`:battery.status||'NO DATA';
  const paramTransaction=radio.last_parameter_transaction;
  $('flightFacts').innerHTML=[['드론',radio.uri||'미연결'],['펌웨어 프로토콜',radio.protocol_version ?? '—'],['배터리',batteryText],['전원 상태',battery.firmware_state||'—'],['비행 시작',battery.flight_start_allowed?'READY':battery.reason||'BLOCKED'],['Active Marker Deck',deck==null?'—':Number(deck)?'DETECTED':'NOT DETECTED'],['Param 동기화',radio.param_sync_mode==='targeted'?`TARGETED · ${radio.runtime_parameter_count||0}`:radio.param_sync_mode==='on-demand'?'ON-DEMAND':`STANDARD · ${radio.param_value_count||0}`],['최근 Param 검증',paramTransaction?`${paramTransaction.success?'OK':'FAIL'} · ${number(paramTransaction.elapsed_s,2)} s`:'—'],['Param / Log TOC',`${radio.param_toc_count||0} / ${radio.log_toc_count||0}`],['CRTP 지연',radio.latency_p95_ms?`${number(radio.latency_p95_ms,2)} ms`:'—'],['Telemetry',!radio.connected?'DISCONNECTED':radio.telemetry_age_s==null?'NO DATA':`${number(radio.telemetry_age_s,2)} s old`]].map(([a,b])=>`<div><strong>${a}</strong><span>${escapeHtml(b)}</span></div>`).join('');
  $('closedLoopFacts').innerHTML=[['Source',simulation.running?'SIMULATION':'MOCAP WAIT'],['Elapsed',`${number(simulation.elapsed_s,2)} s`],['Position error',`${number(simulation.error_norm_m,4)} m`],['Radio link',radio.connected?'CONNECTED':'DISCONNECTED']].map(([a,b])=>`<div><strong>${a}</strong><span>${b}</span></div>`).join('');
  if(validation){
    $('trajectoryValidation').className=`validation-box ${validation.valid?'good':'bad'}`;
    $('trajectoryValidation').textContent=validation.valid?`VALID · vmax ${number(validation.max_speed_mps,3)} m/s · amax ${number(validation.max_acceleration_mps2,3)} m/s² · jerk ${number(validation.max_jerk_mps3,3)} m/s³`:`INVALID · ${(validation.reasons||[]).join(' · ')}`;
  }
  $('startFlightSimulation').disabled=!validation?.valid||!!simulation.running;
  $('stopFlightSimulation').disabled=!simulation.running;
  const gates=flight.safety||{};
  const gateRows=[['External pose',gates.external_pose],['Takeoff',gates.takeoff],['Trajectory',gates.trajectory]];
  $('flightSafetyFacts').innerHTML=gateRows.map(([label,gate])=>`<div><span>${label}</span><b data-tone="${gate?.allowed?'good':'warning'}">${gate?.allowed?'READY':'BLOCKED'}</b><small>${escapeHtml((gate?.reasons||[]).join(' · ')||'simulation only')}</small></div>`).join('');
  $('actualTakeoff').disabled=!gates.takeoff?.allowed||gates.actual_outputs_locked!==false;
  $('actualLand').disabled=!radio.connected||gates.actual_outputs_locked!==false;
  $('actualAbort').disabled=!radio.connected||gates.actual_outputs_locked!==false;
  $('actualEmergency').disabled=!radio.connected||gates.actual_outputs_locked!==false;
  $('flightRecordStart').disabled=!!sync.recording;
  $('flightRecordStop').disabled=!sync.recording;
  $('flightRecordEvent').disabled=!sync.recording;
  $('flightRecordingState').textContent=sync.recording
    ? `● REC · ${sync.session_id} · flight ${experiment.samples||0} samples`
    : sync.error ? `기록 오류 · ${sync.error}` : sync.last?.session_id ? `저장 완료 · ${sync.last.session_id}` : '기록 대기 · 영상 / 모캡 / 텔레메트리 / 명령 이벤트';
  if(state.screen==='closed-loop'){
    $('trackingTargetNote').textContent='Active Marker actual pose / desired path / recovery state';
    $('pipelineStatus').textContent='CLOSED LOOP · PREPARATION';
    $('streamStatus').textContent='Actual radio / motor output locked';
    $('viewportMode').textContent=`${flight.trajectory?.plan?.sample_count||0} desired samples`;
    $('viewportMessage').classList.toggle('hidden',!!flight.trajectory?.plan);
    $('viewportHeadline').textContent='TRAJECTORY PREVIEW';
    $('viewportHint').textContent='Preset을 검증하면 목표 경로가 표시됩니다.';
  }
  drawTrajectory(state.status?.tracking?.trajectory||[]);
}

async function pollFlight() {
  clearTimeout(pollFlight.timer);
  if(pollFlight.inFlight){pollFlight.pending=true;return}
  pollFlight.inFlight=true;
  try{renderFlight(await api('/api/flight/status'))}
  catch(error){
    $('flightState').textContent='WORKER UNAVAILABLE';
    $('flightStateReason').textContent=error.message;
  }finally{
    pollFlight.inFlight=false;
    if(pollFlight.pending){pollFlight.pending=false;scheduleFlightPoll(0)}else scheduleFlightPoll();
  }
}

async function previewFlightTrajectory(){
  const preset=$('trajectoryPreset').value,duration=+$('trajectoryDuration').value,radius=+$('trajectoryRadius').value,height=+$('trajectoryHeight').value;
  const parameters={duration_s:duration,radius_m:radius,radius_x_m:radius,radius_y_m:Math.max(.05,radius*.7),center_m:[0,0,height]};
  if(preset==='line'){parameters.start_m=[-radius,0,height];parameters.end_m=[radius,0,height]}
  const result=await api('/api/flight/trajectory/preview',{method:'POST',body:JSON.stringify({preset,parameters,sample_hz:50})});
  state.flight=state.flight||{};state.flight.trajectory={plan:result.plan,validation:result.validation};
  renderFlight(state.flight);await pollFlight();
}

$('previewTrajectory').onclick=()=>previewFlightTrajectory().catch(e=>notify(e.message,true));
$('startFlightSimulation').onclick=()=>api('/api/flight/simulation/start',{method:'POST'}).then(renderFlight).catch(e=>notify(e.message,true));
$('stopFlightSimulation').onclick=()=>api('/api/flight/simulation/stop',{method:'POST'}).then(renderFlight).catch(e=>notify(e.message,true));
document.querySelectorAll('.preset-strip button').forEach(button=>button.onclick=()=>{
  $('trajectoryPreset').value=button.dataset.preset;
  document.querySelectorAll('.preset-strip button').forEach(item=>item.classList.toggle('active',item===button));
});
$('trajectoryPreset').onchange=()=>document.querySelectorAll('.preset-strip button').forEach(item=>item.classList.toggle('active',item.dataset.preset===$('trajectoryPreset').value));
$('scanCrazyflie').onclick=async()=>{
  state.scannedCrazyflieUri=null;
  updateMarkerOffButton();
  try {
    const result=await api('/api/flight/scan',{method:'POST',body:JSON.stringify({transport:'radio',timeout_s:8})});
    const uri=result.interfaces?.find(([candidate])=>candidate.startsWith('radio://'))?.[0];
    state.scannedCrazyflieUri=uri||null;
    $('connectCrazyflie').disabled=!uri;
    updateMarkerOffButton();
    $('bleDevices').innerHTML=uri?`<button class="device-row selected" type="button"><b>Crazyradio</b><span>${escapeHtml(uri)}</span></button>`:'<span>Crazyradio에서 기체를 찾지 못했습니다.</span>';
    notify(uri?`Crazyflie 확인: ${uri}`:(result.reason||'Crazyradio에서 기체를 찾지 못했습니다.'));
  } catch(e) { notify(e.message,true); }
};
$('connectCrazyflie').onclick=()=>api('/api/flight/connect',{method:'POST',body:JSON.stringify({uri:state.scannedCrazyflieUri})}).then(()=>pollFlight()).catch(e=>notify(e.message,true));
$('disconnectCrazyflie').onclick=()=>api('/api/flight/disconnect',{method:'POST',body:'{}'}).then(result=>{renderFlight(result);notify('Crazyflie 연결을 해제했습니다.')}).catch(e=>notify(e.message,true));
$('configureTrackingLeds').onclick=async()=>{
  try{
    const profile=$('markerLightProfile').value, single=profile.endsWith('_only');
    $('configureTrackingLeds').disabled=true;
    const result=await api('/api/flight/active-marker/profile',{method:'POST',body:JSON.stringify({profile})});
    if(state.systemRunning){
      await api('/api/tracking/target',{method:'POST',body:JSON.stringify({target:single?'single_blob':'active_marker'})});
      if(!single)await api('/api/tracking/active-marker/profile',{method:'POST',body:JSON.stringify({profile})});
    }
    if(!single)$('activeMarkerIdentity').value=profile;
    renderFlight(result);notify(single?'IR LED 1개 점등을 확인했습니다. 밝은 점 위치 추적으로 전환했습니다.':'3점 IR LED 점등과 자세 추적으로 맞췄습니다.');
  }catch(e){notify(e.message,true)}
};
$('restoreMarkerLeds').onclick=()=>api('/api/flight/active-marker/profile',{method:'POST',body:JSON.stringify({profile:'qualisys_default'})}).then(result=>{renderFlight(result);notify('Active Marker를 Qualisys 기본 모드로 복원했습니다.')}).catch(e=>notify(e.message,true));
$('markerLedsOff').onclick=async()=>{
  if (state.markerOffPending) return;
  state.markerOffPending=true;
  updateMarkerOffButton();
  try {
    const readRadio=async()=>{
      const data=await api('/api/flight/status');
      const radio=data.radio||data.link||{};
      if (radio.owner==='world_mission') throw new Error('월드 미션에서 기체 연결을 사용 중입니다.');
      return radio;
    };
    let radio=await readRadio();
    const inProgress=['connecting','link','connected','ready'].includes(radio.state);
    const uri=inProgress ? radio.uri : state.scannedCrazyflieUri;
    if (!uri) throw new Error('먼저 Crazyradio로 드론을 검색하세요.');
    if (!inProgress) {
      radio=await api('/api/flight/connect',{method:'POST',body:JSON.stringify({uri})});
    }
    const deadline=performance.now()+15000;
    while (radio.state!=='ready' || !radio.connected) {
      if (['error','disconnected'].includes(radio.state)) throw new Error(radio.error||'드론 연결이 끊겼습니다.');
      if (performance.now()>=deadline) throw new Error('드론 연결 준비 시간이 초과됐습니다.');
      await new Promise(resolve=>setTimeout(resolve,250));
      radio=await readRadio();
    }
    if (radio.uri!==uri) throw new Error('드론 연결 대상이 바뀌었습니다. 다시 검색하세요.');
    const result=await api('/api/flight/active-marker/profile',{method:'POST',body:JSON.stringify({profile:'deck_off',expected_uri:uri})});
    if (result.active_marker_profile!=='deck_off') throw new Error('IR LED 소등 값을 확인하지 못했습니다.');
    notify('IR LED 소등을 확인했습니다.');
  } catch(e) { notify(e.message,true); }
  finally {
    state.markerOffPending=false;
    updateMarkerOffButton();
    pollFlight();
  }
};
$('airframeLedsOff').onclick=()=>api('/api/flight/airframe-led/profile',{method:'POST',body:JSON.stringify({profile:'diagnostic_off'})}).then(result=>{renderFlight(result);notify('드론 상태 LED만 진단용으로 껐습니다.')}).catch(e=>notify(e.message,true));
$('airframeLedsNormal').onclick=()=>api('/api/flight/airframe-led/profile',{method:'POST',body:JSON.stringify({profile:'normal'})}).then(result=>{renderFlight(result);notify('드론 상태 LED 제어를 기본 시퀀서로 돌렸습니다.')}).catch(e=>notify(e.message,true));
$('activeMarkerIdentity').onchange=()=>api('/api/tracking/active-marker/profile',{method:'POST',body:JSON.stringify({profile:$('activeMarkerIdentity').value})}).then(()=>poll()).catch(e=>notify(e.message,true));
$('flightRecordStart').onclick=()=>api('/api/flight/session/start',{method:'POST',body:JSON.stringify({name:'first-flight',description:'68 s takeoff-hover-micro-square-recovery-land protocol',camera_fps:15,telemetry_hz:10})}).then(result=>{notify(`동시 기록 시작: ${result.session_id}`);pollFlight()}).catch(e=>notify(e.message,true));
$('flightRecordEvent').onclick=()=>api('/api/flight/session/event',{method:'POST',body:JSON.stringify({name:'operator_checkpoint',details:{screen:state.screen}})}).then(()=>notify('현재 시점을 이벤트로 기록했습니다.')).catch(e=>notify(e.message,true));
$('flightRecordStop').onclick=()=>api('/api/flight/session/stop',{method:'POST'}).then(result=>{notify(`동시 기록 저장 완료: ${result.last?.session_id||''}`);pollFlight()}).catch(e=>notify(e.message,true));

document.querySelectorAll('#tabs button').forEach(b=>b.addEventListener('click',()=>{
  if(b.dataset.screen){showDroneScreen(b.dataset.screen);return}
  setMode(b.dataset.mode).catch(e=>notify(e.message,true));
}));
$('openFlightStandby').onclick=()=>showDroneScreen('manual');
$('exitFlightStandby').onclick=()=>{document.body.classList.remove('flight-standby');$('systemPanel').classList.remove('hidden');clearTimeout(pollFlight.timer)};
$('beginTracking').onclick=()=>setMode('tracking').catch(e=>notify(e.message,true));
$('focusWorkspace').onclick=()=>{
  const focused=document.body.classList.toggle('workspace-focus');
  $('focusWorkspace').textContent=focused?'패널 복원':'화면 집중';
  $('focusWorkspace').setAttribute('aria-pressed',String(focused));
  requestAnimationFrame(()=>drawTrajectory(state.status?.tracking?.trajectory||[]));
};
$('restoreCameras').onclick=()=>focusCamera(state.selectedCamera);
$('togglePreviews').onclick=()=>{
  const hidden=document.body.classList.toggle('previews-hidden');
  state.previewPanels[state.screen]=!hidden;
  $('togglePreviews').textContent=hidden?'영상 보기':'영상 접기';
  $('togglePreviews').setAttribute('aria-pressed',String(!hidden));
  requestAnimationFrame(()=>drawTrajectory(state.status?.tracking?.trajectory||[]));
};
['cam0','cam1','cam2','cam3'].forEach(id=>{
  const image=document.querySelector(`#cameraGrid img[data-camera="${id}"]`);
  const label=image.closest('.camera-card').querySelector('b');
  const button=document.createElement('button');button.type='button';button.textContent=id.toUpperCase();
  button.className='camera-focus-button';button.title=`${id.toUpperCase()} 확대 / 복원`;button.setAttribute('aria-pressed','false');
  button.onclick=()=>focusCamera(id);label.replaceWith(button);
  const contribution=document.createElement('div');contribution.className='rail-fact';
  contribution.innerHTML=`<span>${id.toUpperCase()}</span><b id="contrib-${id}">—</b>`;$('cameraContributions').append(contribution);
});
$('retryCamera').onclick=()=>api('/api/camera/retry',{method:'POST'}).then(()=>notify('카메라를 다시 열었습니다.')).catch(e=>notify(e.message,true));
$('exposureSlider').oninput=()=>{ $('exposureValue').value=$('exposureSlider').value; };
$('exposureValue').oninput=()=>{ const value=Math.max(1,Math.min(1000,+$('exposureValue').value||1)); $('exposureSlider').value=value; };
async function applySavedCameraProfile(profileId) {
  if(!profileId){notify('적용할 프로필을 선택하세요.',true);return}
  const result=await api('/api/camera/profile',{method:'POST',body:JSON.stringify({profile_id:profileId})});
  state.cameraProfileTouched=false;
  state.profileEditorTouched=false;
  $('cameraProfile').value=profileId;
  loadCameraProfileEditor(profileId,true);
  notify(`카메라 시작값 적용 · ${result.profile?.label||result.profile_id} · 최종값은 실험 후 확정`);
  scheduleStatusPoll(0);
}
$('cameraProfile').onchange=()=>{const id=$('cameraProfile').value;state.cameraProfileTouched=true;state.profileEditorTouched=false;loadCameraProfileEditor(id,true)};
$('applyCameraProfile').onclick=()=>applySavedCameraProfile($('cameraProfile').value).catch(e=>notify(e.message,true));
$('applyExposure').onclick=()=>api('/api/camera/controls',{method:'POST',body:JSON.stringify({exposure:+$('exposureValue').value,analogue_gain:+$('analogueGainValue').value,frame_rate:+$('cameraFrameRateValue').value})}).then(x=>notify(`실제 적용 · 노출 ${x.actual?.exposure ?? x.requested.exposure} · 게인 ${x.actual?.analogue_gain ?? x.requested.analogue_gain} · ${x.actual?.frame_rate ?? x.requested.frame_rate} FPS`)).catch(e=>notify(e.message,true));
$('cameraProfileList').onchange=()=>{
  const id=$('cameraProfileList').value;
  if(!id)return;
  state.cameraProfileTouched=true;
  state.profileEditorTouched=false;
  $('cameraProfile').value=id;
  loadCameraProfileEditor(id,true);
};
$('resetCameraProfile').onclick=()=>{
  const id=state.cameraProfileEditingId;
  if(id&&state.cameraProfiles[id]){
    state.profileEditorTouched=false;
    loadCameraProfileEditor(id,true);
    notify('저장 전 변경을 현재 프로필의 기본값으로 되돌렸습니다.');
    return;
  }
  $('cameraProfileLabel').value='';
  $('cameraProfilePurpose').value='';
  $('cameraProfileFps').value=$('cameraFrameRateValue').value||45;
  $('cameraProfileExposure').value=$('exposureValue').value||40;
  $('cameraProfileGain').value=$('analogueGainValue').value||100;
  state.profileEditorTouched=false;
  $('cameraProfileEditorState').textContent='새 프로필 기본값';
};
$('applySelectedCameraProfile').onclick=()=>applySavedCameraProfile($('cameraProfileList').value||state.cameraProfileEditingId).catch(e=>notify(e.message,true));
$('newCameraProfile').onclick=()=>{
  state.profileEditorTouched=true;
  state.cameraProfileEditingId=null;
  $('cameraProfileList').selectedIndex=-1;
  $('cameraProfileLabel').value='';
  $('cameraProfilePurpose').value='';
  $('cameraProfileFps').value=$('cameraFrameRateValue').value||45;
  $('cameraProfileExposure').value=$('exposureValue').value||40;
  $('cameraProfileGain').value=$('analogueGainValue').value||100;
  $('cameraProfileEditorState').textContent='새 프로필 작성 중';
  $('cameraProfileLabel').focus();
};
['cameraProfileLabel','cameraProfilePurpose','cameraProfileFps','cameraProfileExposure','cameraProfileGain'].forEach(id=>$(id).oninput=()=>{state.profileEditorTouched=true;$('cameraProfileEditorState').textContent='저장되지 않은 변경'});
$('saveCameraProfile').onclick=()=>{
  const label=$('cameraProfileLabel').value.trim();
  if(!label){notify('프로필 이름을 입력하세요.',true);return}
  const payload={profile_id:state.cameraProfileEditingId,label,purpose:$('cameraProfilePurpose').value.trim(),frame_rate:+$('cameraProfileFps').value,exposure:+$('cameraProfileExposure').value,analogue_gain:+$('cameraProfileGain').value,apply:true};
  api('/api/camera/profile/save',{method:'POST',body:JSON.stringify(payload)}).then(async x=>{
    state.cameraProfileTouched=false;state.profileEditorTouched=false;
    await poll();
    $('cameraProfile').value=x.profile_id;loadCameraProfileEditor(x.profile_id,true);
    notify(`프로필 저장·적용 · ${x.profile?.label||x.profile_id} · 노출 ${x.actual?.exposure ?? payload.exposure} · 게인 ${x.actual?.analogue_gain ?? payload.analogue_gain} · ${x.actual?.frame_rate ?? payload.frame_rate} FPS`);
  }).catch(e=>notify(e.message,true));
};
$('cameraRecordingStart').onclick=()=>api('/api/camera-recording/start',{method:'POST',body:JSON.stringify({fps:+$('cameraRecordingFps').value,experiment_name:$('cameraExperimentName').value,description:$('cameraExperimentDescription').value,camera_profile:$('cameraProfile').value})}).then(x=>notify(`실험 녹화 시작: ${x.session_directory}`)).catch(e=>notify(e.message,true));
$('cameraRecordingStop').onclick=()=>api('/api/camera-recording/stop',{method:'POST'}).then(x=>notify(`4대 녹화 저장 완료: ${x.session_directory || ''}`)).catch(e=>notify(e.message,true));
$('calibrationTarget').onchange=()=>{const target=$('calibrationTarget').value;state.targetEditorTouched.calibration=true;showTargetFields('calibration',target);$('boardSettingsSummary').textContent=target==='aruco'?'AprilTag / ArUco · 적용 전':'체커보드 · 적용 전';$('boardExpectation').textContent=target==='aruco'?'AprilTag / ArUco 보드의 태그 배열·실측 크기·사전을 설정한 뒤 적용하세요.':'체커보드 내부 코너 수·간격을 설정한 뒤 적용하세요.'};
function worldTargetHint(target){
  if(target==='active_marker')return '드론을 바닥에 수평으로 고정하고 Drone에서 LED 3개(앞 LED 꺼짐)를 켜세요. LED 중심이 원점, 기체 앞/왼쪽/위가 X/Y/Z축입니다. 최초 식별은 3대, 이후 2대 이상으로 안정 샘플을 모읍니다.';
  if(target==='single_blob')return 'LED 하나를 원하는 원점에 고정하세요. 2대 이상으로 위치를 모으고 기존 월드 축을 유지합니다. 새 보정에 축이 없으면 먼저 3개 LED 또는 보드로 축을 설정하세요.';
  return target==='aruco'?'AprilTag / ArUco 보드의 중심과 축으로 원점을 측정합니다.':'체커보드 중심과 축으로 월드 원점을 측정합니다.';
}
$('worldTarget').onchange=()=>{const target=$('worldTarget').value;state.targetEditorTouched.world=true;showTargetFields('world',target);$('worldTargetHint').textContent=worldTargetHint(target)+' · 타깃 적용 전'};
$('trackingTarget').onchange=()=>{const target=$('trackingTarget').value;state.targetEditorTouched.tracking=true;showTargetFields('tracking',target);$('trackingTargetHint').textContent=target==='active_marker'?'Active Marker LED 방향 식별 설정 · 아직 적용 전':target==='aruco'?'AprilTag / ArUco 보드 설정 · 아직 적용 전':'체커보드 설정 · 아직 적용 전'};
$('activeMarkerIdentity').onchange=()=>{state.targetEditorTouched.tracking=true};
document.querySelectorAll('.calibration-settings input,.calibration-settings select').forEach(el=>el.addEventListener('input',()=>{state.targetEditorTouched.calibration=true}));
document.querySelectorAll('[data-panel="world"] .target-profile-form input,[data-panel="world"] .target-profile-form select,#worldCheckerboardFields input,#worldCheckerboardFields select,#worldArucoFields input,#worldArucoFields select').forEach(el=>el.addEventListener('input',()=>{state.targetEditorTouched.world=true}));
document.querySelectorAll('#trackingInspector .target-settings input,#trackingInspector .target-settings select').forEach(el=>el.addEventListener('input',()=>{state.targetEditorTouched.tracking=true}));
$('applyBoard').onclick=()=>{
  const target=$('calibrationTarget').value;
  const request=api('/api/setup/target',{method:'POST',body:JSON.stringify(target==='aruco'?arucoPayload('calibration'):checkerboardPayload('calibration'))});
  request.then(()=>{state.targetEditorTouched.calibration=false;notify(`${target==='aruco'?'AprilTag / ArUco':'체커보드'} 캘리브레이션 타깃 적용 · 새 대상이면 별도 sample session 사용`);return poll()}).catch(e=>notify(e.message,true));
};
$('applyWorldTarget').onclick=()=>{
  const target=$('worldTarget').value;
  const payload=['active_marker','single_blob'].includes(target)?{scope:'world',target}:target==='aruco'?arucoPayload('world'):checkerboardPayload('world');
  api('/api/setup/target',{method:'POST',body:JSON.stringify(payload)}).then(()=>{state.targetEditorTouched.world=false;state.worldGalleryKey='';notify(`월드 원점 타깃: ${{active_marker:'LED 3개',single_blob:'LED 1개',aruco:'AprilTag / ArUco',checkerboard:'체커보드'}[target]}`);return poll()}).catch(e=>notify(e.message,true));
};
$('applyTrackingTarget').onclick=()=>{
  const target=$('trackingTarget').value;
  const request=['active_marker','single_blob','two_led'].includes(target)?api('/api/tracking/target',{method:'POST',body:JSON.stringify({target})}):api('/api/setup/target',{method:'POST',body:JSON.stringify(target==='aruco'?arucoPayload('tracking'):checkerboardPayload('tracking'))});
  request.then(async()=>{if(target==='active_marker')await api('/api/tracking/active-marker/profile',{method:'POST',body:JSON.stringify({profile:$('activeMarkerIdentity').value})});state.targetEditorTouched.tracking=false;notify(`추적 타깃: ${{active_marker:'Active Marker',aruco:'AprilTag / ArUco',single_blob:'밝은 점 1개',two_led:'LED 2개 중점'}[target]||'체커보드'}`);return poll()}).catch(e=>notify(e.message,true));
};
$('newCalibrationSession').onclick=()=>{if(confirm('현재 메모리 수집을 끝내고 새 calibration 세션을 시작할까요? 기존 세션 파일은 삭제되지 않습니다.'))api('/api/calibration/session/new',{method:'POST'}).then(x=>notify(`새 세션 시작: ${x.session_id}`)).catch(e=>notify(e.message,true));};
$('captureSample').onclick=()=>api('/api/calibration/capture',{method:'POST'}).then(x=>{const ready=Object.entries(x.pair_sample_counts||{}).filter(([,count])=>count>=(state.status?.calibration_session?.min_samples||12)).map(([pair])=>pair.toUpperCase());notify(`샘플 ${x.sample_id} 및 원본 4장 저장 완료 · 준비 쌍 ${ready.length}/6 · ${x.image_directory||''}`)}).catch(e=>notify(e.message,true));
$('solveCalibration').onclick=async()=>{
  if(state.calculationBusy) return;
  $('solveCalibration').disabled=true;
  try {
    const result=await api('/api/calibration/solve',{method:'POST'});
    renderCalibrationCompute({compute:result.compute});
    notify('카메라 작업을 잠시 멈추고 보정 계산을 시작했습니다. 진행 단계와 로그를 확인하세요.');
    scheduleStatusPoll(0);
  } catch(e) { state.calculationBusy=false;notify(e.message,true);scheduleStatusPoll(0); }
};
$('applyCalibration').onclick=()=>api('/api/calibration/apply',{method:'POST'}).then(()=>notify('검토한 후보를 현재 활성 calibration으로 적용했습니다. 다음 단계에서 월드 원점을 설정하세요.')).catch(e=>notify(e.message,true));
$('saveCalibration').onclick=()=>api('/api/calibration/save',{method:'POST'}).then(()=>{notify('YAML을 저장했습니다.');return refreshCalibrations()}).catch(e=>notify(e.message,true));
$('loadCalibration').onclick=()=>api('/api/calibration/load',{method:'POST'}).then(()=>notify('YAML을 불러왔습니다.')).catch(e=>notify(e.message,true));

function savedCalibrationDetails(){
  const item=(state.savedCalibrations||[]).find(c=>c.id===$('savedCalibration').value);
  $('loadSavedCalibration').disabled=!item?.load_allowed;
  $('savedCalibrationInfo').textContent=item?[item.active?'현재 적용 중':item.filename,
    item.calibration_date||item.modified_at, `${item.camera_count||0} 카메라`,
    `품질 ${item.grade||'—'}`, item.world_set?'월드 원점 포함':'월드 원점 미설정',item.error].filter(Boolean).join(' · '):'저장된 캘리브레이션이 없습니다.';
}
async function refreshCalibrations(){
  if(refreshCalibrations.busy)return;
  refreshCalibrations.busy=true;
  try{
    const data=await api('/api/calibration/library'), previous=$('savedCalibration').value;
    state.savedCalibrations=data.entries||[];
    $('savedCalibration').innerHTML=state.savedCalibrations.map(c=>`<option value="${escapeHtml(c.id)}">${escapeHtml((c.active?'현재 · ':'')+c.filename+(c.load_allowed?'':' · 적용 불가'))}</option>`).join('');
    $('savedCalibration').value=state.savedCalibrations.some(c=>c.id===previous)?previous:'active';
    savedCalibrationDetails();
  }finally{refreshCalibrations.busy=false}
}
$('savedCalibration').onchange=savedCalibrationDetails;
$('refreshCalibrations').onclick=()=>refreshCalibrations().catch(e=>notify(e.message,true));
$('loadSavedCalibration').onclick=async()=>{
  if(!confirm('선택한 보정과 그 파일의 월드 원점을 적용할까요? 현재 경로의 보정 일치 여부도 다시 검사됩니다.'))return;
  $('loadSavedCalibration').disabled=true;
  try{await api('/api/calibration/library/load',{method:'POST',body:JSON.stringify({id:$('savedCalibration').value})});
    notify('선택한 캘리브레이션을 적용했습니다.');await refreshCalibrations();await poll();
  }catch(e){notify(e.message,true);savedCalibrationDetails()}
};
$('worldGalleryPrevious').onclick=()=>$('worldCandidateGallery').scrollBy({left:-280,behavior:'smooth'});
$('worldGalleryNext').onclick=()=>$('worldCandidateGallery').scrollBy({left:280,behavior:'smooth'});
$('newWorldCandidateSession').onclick=()=>{if(confirm('현재 후보 목록을 닫고 새 후보 3개를 수집할까요? 기존 후보 이미지 폴더는 복구용으로 남겨둡니다.'))api('/api/world/candidate/reject',{method:'POST'}).then(async()=>{state.worldGalleryKey='';await setMode('world',true);notify('새 원점 후보 세션을 시작했습니다. 보드를 고정하세요.');}).catch(e=>notify(e.message,true));};
$('reorigin').onclick=()=>{if(confirm('현재 적용 중인 월드 원점을 해제하고 새 후보를 측정할까요? Tracking은 새 후보를 적용할 때까지 준비되지 않습니다.'))api('/api/world/reorigin',{method:'POST'}).then(async()=>{await setMode('world',true);notify('기존 월드 원점을 해제했습니다. 새 후보를 수집합니다.');}).catch(e=>notify(e.message,true));};
$('recordStart').onclick=()=>api('/api/recording/start',{method:'POST'}).then(x=>notify('CSV 기록 시작: '+x.file)).catch(e=>notify(e.message,true));
$('recordStop').onclick=()=>api('/api/recording/stop',{method:'POST'}).then(x=>notify('CSV 기록 중지: '+(x.file||''))).catch(e=>notify(e.message,true));
$('downloadCsv').onclick=()=>location.href='/api/recording/latest'; $('clearTrajectory').onclick=()=>api('/api/trajectory/clear',{method:'POST'}).then(()=>notify('화면 궤적을 지웠습니다.')).catch(e=>notify(e.message,true));

$('startSystem').onclick=async()=>{
  $('startSystem').disabled=true;
  try { renderSystem(await api('/api/system/start',{method:'POST'})); }
  catch(e) { notify(e.message,true); }
  await poll();
};
$('stopSystem').onclick=()=>$('stopSystemDialog').showModal();
$('confirmStopSystem').onclick=async()=>{
  const button=$('confirmStopSystem'); button.disabled=true;
  try {
    renderSystem(await api('/api/system/stop',{method:'POST'}));
    $('stopSystemDialog').close();
  } catch(e) { notify(e.message,true); }
  finally { button.disabled=false; }
  await poll();
};
$('powerOff').onclick=()=>$('powerDialog').showModal();
$('confirmPowerOff').onclick=async()=>{
  const button=$('confirmPowerOff'); button.disabled=true;
  try {
    const result=await api('/api/system/poweroff',{method:'POST',body:JSON.stringify({confirmation:'POWER_OFF'})});
    if(result.system)renderSystem(result.system);
    state.shuttingDown=true; $('powerDialog').close(); $('powerOff').disabled=true;
    $('healthDot').style.background='var(--amber)'; $('healthText').textContent='Jetson 안전 종료 중';
    notify('저장 작업을 정리한 뒤 젯슨을 종료합니다. 종료 완료 전에는 전원선을 뽑지 마세요.');
  } catch(e) { button.disabled=false; notify(e.message,true); }
};

function clampZoom(value){return Math.max(isOverviewScreen(state.screen)?Math.min(.35,state.zoom):.35,Math.min(4,value))}
function redrawScene(){drawTrajectory(state.status?.tracking?.trajectory || [])}
function resetView(){
  if (isOverviewScreen(state.screen)) {
    resetOverview();
  } else {
    state.yaw=-.72;state.pitch=.52;
    state.zoom=1;state.viewCenter=[0,0,.25];
  }
  redrawScene();
}
function zoomScene(factor){state.autoOverview=false;state.zoom=clampZoom(state.zoom*factor);redrawScene()}
function fitTrajectoryView(){
  const points=(state.status?.tracking?.trajectory||[]).filter(p=>p.valid&&Number.isFinite(p.x)&&Number.isFinite(p.y)&&Number.isFinite(p.z));
  if(!points.length){notify('맞출 유효 궤적이 없습니다.',true);return}
  const xs=points.map(p=>p.x),ys=points.map(p=>p.y),zs=points.map(p=>p.z);
  const min=[Math.min(...xs),Math.min(...ys),Math.min(...zs)],max=[Math.max(...xs),Math.max(...ys),Math.max(...zs)];
  state.autoOverview=false;
  state.viewCenter=min.map((value,index)=>(value+max[index])/2);
  const span=Math.max(max[0]-min[0],max[1]-min[1],max[2]-min[2],.12);
  state.zoom=clampZoom(.82/span);drawTrajectory(points);
}
$('resetView').onclick=resetView;
$('zoomOut').onclick=()=>zoomScene(1/1.25);
$('zoomIn').onclick=()=>zoomScene(1.25);
$('fitTrajectory').onclick=fitTrajectoryView;
$('trackingCameraViews').onclick=()=>{
  showCameraViews = !showCameraViews;
  if (showCameraViews) { state.autoOverview=true; cameraViewKey=''; }
  redrawScene();
};
$('bodyFrameView').onclick=()=>{state.yaw=0;state.pitch=.5;redrawScene()};
$('topView').onclick=()=>{state.yaw=0;state.pitch=1.55;redrawScene()};
const canvas=$('trajectoryCanvas');
if (typeof ResizeObserver !== 'undefined') {
  const sceneResize = new ResizeObserver(() => {
    if (isOverviewScreen(state.screen)) requestAnimationFrame(redrawScene);
  });
  sceneResize.observe(canvas);
}
canvas.onpointerdown=e=>{activePointers.set(e.pointerId,{x:e.clientX,y:e.clientY});state.dragging=true;state.lastX=e.clientX;state.lastY=e.clientY;canvas.setPointerCapture(e.pointerId);if(activePointers.size===2){const p=[...activePointers.values()];state.pinch=Math.hypot(p[0].x-p[1].x,p[0].y-p[1].y)}};
canvas.onpointerup=canvas.onpointercancel=e=>{activePointers.delete(e.pointerId);state.dragging=activePointers.size>0;state.pinch=null};
canvas.onpointermove=e=>{if(!activePointers.has(e.pointerId))return;state.autoOverview=false;activePointers.set(e.pointerId,{x:e.clientX,y:e.clientY});if(activePointers.size===2){const p=[...activePointers.values()],distance=Math.hypot(p[0].x-p[1].x,p[0].y-p[1].y);if(state.pinch)state.zoom=clampZoom(state.zoom*distance/state.pinch);state.pinch=distance}else if(state.dragging){state.yaw+=(e.clientX-state.lastX)*.008;state.pitch=Math.max(-1.56,Math.min(1.56,state.pitch+(e.clientY-state.lastY)*.008));state.lastX=e.clientX;state.lastY=e.clientY}redrawScene()};
canvas.onwheel=e=>{e.preventDefault();zoomScene(Math.exp(-e.deltaY*.002))};canvas.ondblclick=resetView;

function leaveWorkspacePage(){
  state.navigating=true;
  clearTimeout(poll.timer);clearTimeout(pollFlight.timer);
  releasePreviews();
}
$('worldMissionsLink').addEventListener('click',event=>{
  if(event.button===0&&!event.ctrlKey&&!event.metaKey&&!event.shiftKey&&!event.altKey)leaveWorkspacePage();
});
window.addEventListener('pagehide',leaveWorkspacePage);
window.addEventListener('pageshow',event=>{
  if(event.persisted){state.navigating=false;previewMode=null;scheduleStatusPoll(0);}
});
document.addEventListener('visibilitychange',()=>{
  scheduleStatusPoll(document.hidden?statusPollDelay():0);
  if(flightScreens.has(state.screen))scheduleFlightPoll(document.hidden?flightPollDelay():0);
});
poll(); window.addEventListener('resize',()=>{if(state.systemRunning)drawTrajectory(state.status?.tracking?.trajectory||[])});
