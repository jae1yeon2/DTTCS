/* Presentation of saved observations only. Never starts capture or solving. */
(function (root) {
  "use strict";
  const count = value => Number.isFinite(+value) ? Math.max(0, Math.floor(+value)) : 0;
  const escape = value => String(value).replace(/[&<>"']/g, c => ({
    "&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"
  })[c]);
  function groups(ids, size, start = 0, prefix = []) {
    if (prefix.length === size) return [prefix];
    return ids.slice(start).flatMap((id, i) => groups(ids, size, start + i + 1, [...prefix, id]));
  }
  function present(session = {}, cameraOrder = ["cam0", "cam1", "cam2", "cam3"], solving = false) {
    const minimum = count(session.readiness?.minimum_per_camera || session.min_samples || 12);
    const exact = session.combination_counts || {};
    const sections = [2, 3, 4].filter(size => size <= cameraOrder.length).map(size => {
      const entries = groups(cameraOrder, size).map(ids => {
        const key = ids.join("+");
        return {ids, value: count(session.combination_counts_by_size?.[size]?.[key] ?? exact[key])};
      });
      return {size, entries, total: entries.reduce((sum, item) => sum + item.value, 0)};
    });
    const totalsHtml = sections.map(group => `<div><span>${group.size}대 동시</span><strong>${group.total}<small> 세트</small></strong></div>`).join("");
    const combinationsHtml = sections.map(group => `<section><h4>${group.size}대 조합</h4><div class="cal-combination-grid">${group.entries.map(item =>
      `<div class="${item.value ? "has-samples" : ""}"><span>${escape(item.ids.map(id => id.replace(/^cam/, "")).join(" + "))}</span><b>${item.value}</b></div>`
    ).join("")}</div></section>`).join("");
    const camerasHtml = cameraOrder.map(id => {
      const n = count(session.sample_counts?.[id]);
      return `<div class="${n >= minimum ? "ready" : ""}"><span>${escape(id.toUpperCase())}</span><b>${n} / ${minimum}</b></div>`;
    }).join("");
    const linksHtml = groups(cameraOrder, 2).map(ids => {
      const n = count(session.pair_sample_counts?.[ids.join("-")]);
      return `<div class="${n >= minimum ? "ready" : ""}"><span>${escape(ids.map(id => id.replace(/^cam/, "")).join(" ↔ "))}</span><b>${n} / ${minimum}</b></div>`;
    }).join("");
    // The server owns readiness. A large total alone never enables calculation.
    const ready = session.readiness?.ready === true;
    const missing = cameraOrder.flatMap(id => {
      const n = count(session.sample_counts?.[id]);
      return n < minimum ? [`${id.toUpperCase()} ${minimum - n}개`] : [];
    });
    const bridges = (session.readiness?.suggested_links || []).map(link =>
      `${link.cameras.map(id => id.toUpperCase()).join("↔")} ${count(link.remaining)}세트`);
    let title, message;
    if (solving) {
      title = "캘리브레이션을 계산하고 있습니다";
      message = "내부 보정 → 카메라 연결 → 전체 최적화 순서로 계산합니다. 완료 후 후보 품질을 확인하세요.";
    } else if (ready) {
      title = "자료가 모였습니다. 캘리브레이션 계산을 시작할까요?";
      message = `카메라별 관측과 연결 조건을 충족했습니다. 자세를 바꿔 추가 촬영하거나 지금 계산을 시작할 수 있습니다.`;
    } else {
      title = "계산에 필요한 관측을 모으고 있습니다";
      const reasons = [];
      if (missing.length) reasons.push(`추가 관측: ${missing.join(" · ")}`);
      if (bridges.length) reasons.push(`함께 보이게 추가 촬영: ${bridges.join(" · ")}`);
      else if (session.readiness?.graph_connected === false)
        reasons.push(`분리된 카메라 그룹: ${(session.readiness.components || []).map(ids => ids.map(id => id.toUpperCase()).join("↔")).join(" / ")}`);
      if (!session.readiness) reasons.push("카메라 세션의 준비 상태를 기다리는 중입니다");
      message = reasons.join(". ");
    }
    return {ready, solving, title, message, minimum, totalsHtml, combinationsHtml, camerasHtml, linksHtml};
  }
  function computePresentation(job = {}, quality = {}) {
    const labels = {queued:'계산 준비',resources_paused:'카메라 작업 일시 중지',
      intrinsic_started:'카메라 내부 보정',intrinsic_completed:'카메라 내부 보정 완료',
      intrinsic_all_completed:'내부 보정 완료',board_poses_preparing:'보드 자세 계산',board_poses_prepared:'보드 자세 준비 완료',
      extrinsic_started:'카메라 연결 계산',extrinsic_processed:'카메라 연결 검사 완료',extrinsic_completed:'카메라 연결 완료',
      joint_refinement_started:'전체 최적화',joint_refinement_progress:'전체 최적화',joint_refinement_completed:'전체 최적화 완료',
      extrinsic_all_completed:'전체 카메라 계산 완료',quality_started:'품질 기준 검사',quality_completed:'품질 검사 완료',
      candidate_saved:'후보 저장 완료',restoring_resources:'카메라 입력 재개',completed:'계산 완료 · 후보 검토',failed:'계산 종료 · 오류 확인'};
    const stage = labels[job.stage] || job.stage || '계산 대기';
    const percent = Math.min(job.busy ? 99 : 100, count(job.percent));
    const seconds = count(job.elapsed_s);
    const elapsed = seconds < 60 ? `${seconds}초` : `${Math.floor(seconds/60)}분 ${seconds%60}초`;
    const checksHtml = (quality.checks || []).map(check => `<li data-state="${escape(check.state)}"><b>${({pass:'통과',warn:'권고',fail:'미통과',unknown:'미확인'})[check.state] || '미확인'}</b> ${escape(check.label)}</li>`).join('');
    const logsHtml = (job.events || []).slice(-60).map(event => `<div><time>${escape(event.time || '')}</time><span>${escape(event.message || labels[event.stage] || event.stage)}${event.camera_id?' · '+escape(event.camera_id.toUpperCase()):''}${event.pair_id?' · '+escape(event.pair_id):''}${Number.isFinite(event.rms_reprojection_error_px)?' · '+event.rms_reprojection_error_px.toFixed(3)+'px':''}</span></div>`).join('');
    return {stage,percent,elapsed,checksHtml,logsHtml,
      detail:`완료 단계 ${count(job.completed_steps)}/${count(job.total_steps)} · ${percent}%`,
      resources:job.resources?.resume_error ? '카메라 재개 실패 · 카메라 재연결을 확인하세요' : job.busy ? '카메라 입력·검출·미리보기 일시 중지 · 보정 계산 중' : '계산 종료 · 카메라 입력 상태는 상단에서 확인하세요'};
  }
  const api = {present, computePresentation};
  root.CalibrationProgress = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(globalThis);
