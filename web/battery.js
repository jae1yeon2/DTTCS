// Display only. A GET reads existing telemetry; it cannot connect or command.
(() => {
  const badge = document.getElementById('headerBattery');
  if (!badge) return;
  let timer, expiry, busy = false, leaving = false;
  function render(b) {
    clearTimeout(expiry);
    badge.hidden = !b.connected;
    const measured = Number.isFinite(b.voltage_v) && b.voltage_v > 0;
    const fresh = b.fresh === true && measured && Number.isFinite(b.age_s);
    badge.dataset.fresh = String(fresh);
    document.getElementById('headerBatteryValue').textContent = measured ? b.voltage_v.toFixed(2) + ' V' : '— V';
    const labels = {BATTERY:'', CHARGING:'충전 중', CHARGED:'충전 완료', LOW_POWER:'저전압', SHUTDOWN:'종료 중'};
    document.getElementById('headerBatteryState').textContent = fresh ? (labels[b.firmware_state] ?? '') : measured ? '갱신 대기' : '수신 대기';
    badge.title = fresh ? `기체 배터리 · ${b.age_s.toFixed(1)}초 전 수신` : '새 배터리 수신을 기다립니다';
    if (fresh) expiry = setTimeout(() => render({...b, fresh:false}), Math.max(1, ((b.max_age_s || 3) - b.age_s) * 1000));
  }
  async function poll() {
    clearTimeout(timer);
    if (busy || leaving) return;
    busy = true;
    const started = performance.now();
    try {
      const response = await fetch('/api/drone/battery', {cache:'no-store', signal:AbortSignal.timeout(2500)});
      if (!response.ok) throw new Error('battery unavailable');
      const b = await response.json();
      b.age_s = Number.isFinite(b.age_s) ? b.age_s + (performance.now()-started)/1000 : null;
      b.fresh = b.fresh === true && b.age_s != null && b.age_s <= b.max_age_s;
      render(b);
    } catch (_) { render({connected:false}); }
    finally {
      busy = false;
      if (!leaving) timer = setTimeout(poll, document.hidden ? 5000 : 1000);
    }
  }
  window.addEventListener('pagehide', () => { leaving=true; clearTimeout(timer); clearTimeout(expiry); });
  window.addEventListener('pageshow', () => { leaving=false; poll(); });
  document.addEventListener('visibilitychange', () => { if (!document.hidden) poll(); });
  poll();
})();
