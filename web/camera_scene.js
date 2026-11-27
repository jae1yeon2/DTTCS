/* Draw camera position markers using the calibrated viewing direction. */
const CameraScene = (() => {
  const colors = ["#7bc9e7", "#edba83", "#91d4aa", "#c1a6ed"];

  function bounds(views) {
    const points = [[0, 0, 0], ...views.map(view => view.center_m)];
    const limits = [0, 1, 2].map(axis => points.map(point => point[axis]));
    const minimum = limits.map(values => Math.min(...values));
    const maximum = limits.map(values => Math.max(...values));
    return {
      center: minimum.map((value, axis) => (value + maximum[axis]) / 2),
      span: Math.max(0.25, ...maximum.map((value, axis) => value - minimum[axis])),
    };
  }

  function overview(views, width, height, yaw, pitch, {scaleFactor = .36, extraPoints = []} = {}) {
    const cameras = views.map(view => view.center_m);
    const paddingM = .20;
    const minX = Math.min(-.5, ...cameras.map(p => p[0])) - paddingM;
    const maxX = Math.max(.5, ...cameras.map(p => p[0])) + paddingM;
    const minY = Math.min(-.5, ...cameras.map(p => p[1])) - paddingM;
    const maxY = Math.max(.5, ...cameras.map(p => p[1])) + paddingM;
    const floor = [[minX,minY,0], [maxX,minY,0], [maxX,maxY,0], [minX,maxY,0]];
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const sp = Math.sin(pitch), cp = Math.cos(pitch);
    const right = [cy, -sy, 0], up = [sp * sy, sp * cy, cp];
    const dot = (a,b) => a.reduce((sum, value, i) => sum + value * b[i], 0);
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const point of [...floor, ...cameras, [0,0,.2], ...extraPoints]) {
      const x = dot(point, right), y = dot(point, up);
      x0 = Math.min(x0,x); x1 = Math.max(x1,x);
      y0 = Math.min(y0,y); y1 = Math.max(y1,y);
    }
    const midX = (x0 + x1) / 2, midY = (y0 + y1) / 2;
    const center = right.map((value, i) => midX * value + midY * up[i]);
    // Framing uses screen-space bounds and keeps room for fixed-size glyphs and labels.
    const marginX = Math.min(52, width * .16), marginY = Math.min(34, height * .20);
    const scale = Math.min((width - 2 * marginX) / Math.max(x1 - x0, .1),
                           (height - 2 * marginY) / Math.max(y1 - y0, .1));
    return {floor, center, zoom: scale / (Math.min(width, height) * scaleFactor)};
  }

  function drawFloor(ctx, project, floor, views) {
    const [[minX,minY],,[maxX,maxY]] = floor;
    const step = Math.max(.25, Math.ceil(Math.max(maxX-minX, maxY-minY)/5) * .25);
    const path = points => {
      ctx.beginPath();
      points.map(project).forEach(([x,y], i) => i ? ctx.lineTo(x,y) : ctx.moveTo(x,y));
    };
    ctx.save();
    ctx.lineWidth = 1;
    path([...floor, floor[0]]);
    ctx.fillStyle = '#202a32';
    ctx.fill();
    ctx.strokeStyle = '#627484';
    ctx.stroke();
    ctx.strokeStyle = '#404b55';
    for (let y = Math.ceil(minY/step)*step; y < maxY; y += step) {
      path([[minX,y,0],[maxX,y,0]]); ctx.stroke();
    }
    for (let x = Math.ceil(minX/step)*step; x < maxX; x += step) {
      path([[x,minY,0],[x,maxY,0]]); ctx.stroke();
    }
    ctx.setLineDash([3,5]);
    ctx.strokeStyle = '#536675';
    for (const {center_m:[x,y,z]} of views) { path([[x,y,0],[x,y,z]]); ctx.stroke(); }
    ctx.restore();
  }

  function draw(ctx, project, views) {
    ctx.save();
    ctx.font = "600 11px 'Segoe UI', sans-serif";
    const path = points => {
      ctx.beginPath();
      points.forEach(([x, y], i) => i ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
    };
    views.forEach((view, i) => {
      const color = colors[i % colors.length];
      const center = project(view.center_m);
      const [x, y] = center;
      const offsets = view.image_plane_m.map(corner => {
        const [px, py] = project(corner);
        return [px - x, py - y];
      });
      // Keep the glyph small at every zoom while retaining the projected orientation.
      const extent = Math.max(1, ...offsets.map(([dx, dy]) => Math.hypot(dx, dy)));
      const scale = 21 / extent;
      const rim = offsets.map(([dx, dy]) => [x + dx * scale, y + dy * scale]);
      ctx.fillStyle = color;
      ctx.strokeStyle = color;
      ctx.lineWidth = 1;
      ctx.globalAlpha = 0.72;
      path([...rim, rim[0]]);
      ctx.stroke();
      rim.forEach(corner => { path([center, corner]); ctx.stroke(); });
      ctx.globalAlpha = 1;
      ctx.fillRect(x - 2.5, y - 2.5, 5, 5);
      ctx.fillText(view.id.toUpperCase(), x + 7, y - 7);
    });
    ctx.restore();
  }

  return {bounds, overview, drawFloor, draw};
})();
