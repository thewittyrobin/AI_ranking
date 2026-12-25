(function (root) {
  'use strict';

  const ISO_PITCH = Math.atan(1 / Math.SQRT2);
  const ANIM_MS = 350;
  const OVERLAP_PX = 10;
  const COLLAPSE_DEG = 8;
  const FADE_START_COS = 0.87;
  const FADE_END_COS = Math.cos((COLLAPSE_DEG * Math.PI) / 180);

  const AXIS_STYLE = {
    x: { label: 'X', color: '#f87171', glow: 'rgba(248,113,113,0.38)', grid: 'rgba(248,113,113,0.16)', fill: 'rgba(248,113,113,0.035)' },
    y: { label: 'Y', color: '#34d399', glow: 'rgba(52,211,153,0.38)',  grid: 'rgba(52,211,153,0.16)',  fill: 'rgba(52,211,153,0.035)' },
    z: { label: 'Z', color: '#60a5fa', glow: 'rgba(96,165,250,0.38)',  grid: 'rgba(96,165,250,0.16)',  fill: 'rgba(96,165,250,0.035)' }
  };

  const FACES = {
    iso:   { yaw: -Math.PI / 4, pitch: ISO_PITCH,     label: 'ISO' },
    xy:    { yaw: 0.0,          pitch: 0.0,           label: 'XY',  axis: 'z', sign: 1 },
    '-xy': { yaw: Math.PI,      pitch: 0.0,           label: '-XY', axis: 'z', sign: -1 },
    zy:    { yaw: -Math.PI / 2, pitch: 0.0,           label: 'ZY',  axis: 'x', sign: 1 },
    '-zy': { yaw: Math.PI / 2,  pitch: 0.0,           label: '-ZY', axis: 'x', sign: -1 },
    xz:    { yaw: 0.0,          pitch: Math.PI / 2,   label: 'XZ',  axis: 'y', sign: 1 },
    '-xz': { yaw: 0.0,          pitch: -Math.PI / 2,  label: '-XZ', axis: 'y', sign: -1 }
  };

  const CUBE_FACES_META = [
    { key: 'xy',  label: 'XY',  sub: 'FRONT', normal: [0, 0, 1],  verts: [[0,0,1],[1,0,1],[1,1,1],[0,1,1]], tint: 'rgba(96,165,250,0.22)',  stroke: '#60a5fa' },
    { key: '-xy', label: '-XY', sub: 'BACK',  normal: [0, 0, -1], verts: [[1,0,0],[0,0,0],[0,1,0],[1,1,0]], tint: 'rgba(96,165,250,0.13)',  stroke: '#3b82f6' },
    { key: 'zy',  label: 'ZY',  sub: 'RIGHT', normal: [1, 0, 0],  verts: [[1,0,1],[1,0,0],[1,1,0],[1,1,1]], tint: 'rgba(248,113,113,0.22)', stroke: '#f87171' },
    { key: '-zy', label: '-ZY', sub: 'LEFT',  normal: [-1, 0, 0], verts: [[0,0,0],[0,0,1],[0,1,1],[0,1,0]], tint: 'rgba(248,113,113,0.13)', stroke: '#ef4444' },
    { key: 'xz',  label: 'XZ',  sub: 'TOP',   normal: [0, 1, 0],  verts: [[0,1,1],[1,1,1],[1,1,0],[0,1,0]], tint: 'rgba(52,211,153,0.22)',  stroke: '#34d399' },
    { key: '-xz', label: '-XZ', sub: 'BOT',   normal: [0, -1, 0], verts: [[0,0,0],[1,0,0],[1,0,1],[0,0,1]], tint: 'rgba(52,211,153,0.13)',  stroke: '#10b981' }
  ];

  const ISO_CORNERS = [
    { key: 'iso-px-py-pz', pt: [1,1,1], yaw: -Math.PI / 4,     pitch: ISO_PITCH,  label: 'ISO (+X,+Y,+Z)' },
    { key: 'iso-nx-py-pz', pt: [0,1,1], yaw: Math.PI / 4,      pitch: ISO_PITCH,  label: 'ISO (-X,+Y,+Z)' },
    { key: 'iso-px-py-nz', pt: [1,1,0], yaw: -3 * Math.PI / 4, pitch: ISO_PITCH,  label: 'ISO (+X,+Y,-Z)' },
    { key: 'iso-nx-py-nz', pt: [0,1,0], yaw: 3 * Math.PI / 4,  pitch: ISO_PITCH,  label: 'ISO (-X,+Y,-Z)' },
    { key: 'iso-px-ny-pz', pt: [1,0,1], yaw: -Math.PI / 4,     pitch: -ISO_PITCH, label: 'ISO (+X,-Y,+Z)' },
    { key: 'iso-nx-ny-pz', pt: [0,0,1], yaw: Math.PI / 4,      pitch: -ISO_PITCH, label: 'ISO (-X,-Y,+Z)' },
    { key: 'iso-px-ny-nz', pt: [1,0,0], yaw: -3 * Math.PI / 4, pitch: -ISO_PITCH, label: 'ISO (+X,-Y,-Z)' },
    { key: 'iso-nx-ny-nz', pt: [0,0,0], yaw: 3 * Math.PI / 4,  pitch: -ISO_PITCH, label: 'ISO (-X,-Y,-Z)' }
  ];

  const state = {
    yaw: 0.0,
    pitch: 0.0,
    zoom3d: 1.0,
    gridMode: 'floor',
    animId: null,
    hoveredId: null,
    hoveredGizmo: null,
    projectedPts: [],
    gizmoTargets: [],
    lastCtx: null,
    boundCanvas: null,
    touchDrag: null,
    touchPinch: null,
    badgeEl: null,
    stackEl: null,
    orientEl: null
  };

  function normAngle(a) {
    let r = a;
    while (r > Math.PI) r -= Math.PI * 2;
    while (r < -Math.PI) r += Math.PI * 2;
    return r;
  }

  function viewNormal(yaw, pitch) {
    const sy = Math.sin(yaw), cy = Math.cos(yaw);
    const sp = Math.sin(pitch), cp = Math.cos(pitch);
    return { x: -sy * cp, y: sp, z: cy * cp };
  }

  function axisVisibility(absDot) {
    if (absDot <= FADE_START_COS) return 1;
    if (absDot >= FADE_END_COS) return 0;
    const t = (absDot - FADE_START_COS) / (FADE_END_COS - FADE_START_COS);
    return 1 - t * t * (3 - 2 * t);
  }

  function getCollapsedInfo(vn) {
    const ax = Math.abs(vn.x), ay = Math.abs(vn.y), az = Math.abs(vn.z);
    if (az >= FADE_END_COS) return { axis: 'z', sign: vn.z >= 0 ? 1 : -1, face: vn.z >= 0 ? 'xy' : '-xy', label: vn.z >= 0 ? 'XY (+Z)' : 'XY (-Z)', align: az };
    if (ax >= FADE_END_COS) return { axis: 'x', sign: vn.x >= 0 ? 1 : -1, face: vn.x >= 0 ? 'zy' : '-zy', label: vn.x >= 0 ? 'ZY (+X)' : 'ZY (-X)', align: ax };
    if (ay >= FADE_END_COS) return { axis: 'y', sign: vn.y >= 0 ? 1 : -1, face: vn.y >= 0 ? 'xz' : '-xz', label: vn.y >= 0 ? 'XZ (+Y)' : 'XZ (-Y)', align: ay };
    return null;
  }

  function normVal(v, min, max, isLog) {
    if (v == null || Number.isNaN(v) || (isLog && v <= 0)) return null;
    const denom = isLog ? Math.max(1e-9, Math.log10(max) - Math.log10(min)) : Math.max(1e-9, max - min);
    const t = isLog ? (Math.log10(v) - Math.log10(min)) / denom : (v - min) / denom;
    return Math.max(0, Math.min(1, t));
  }

  function projectRaw(nx, ny, nz, yaw, pitch, cx, cy, scale) {
    const x = (nx - 0.5) * 2;
    const y = (ny - 0.5) * 2;
    const z = (nz - 0.5) * 2;
    const cyaw = Math.cos(yaw), syaw = Math.sin(yaw);
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const x1 = x * cyaw + z * syaw;
    const z1 = -x * syaw + z * cyaw;
    const y2 = y * cp - z1 * sp;
    const z2 = y * sp + z1 * cp;
    return { sx: cx + x1 * scale, sy: cy - y2 * scale, depth: z2 };
  }

  function makeTicks3D(key, min, max, isLog) {
    if (key === 'releaseDate') {
      const span = Math.max(1, max - min);
      const stepMonths = span > 86400000 * 500 ? 6 : 3;
      const out = [];
      const d = new Date(min);
      d.setDate(1);
      d.setHours(12, 0, 0, 0);
      while (d.getTime() <= max) {
        const ts = d.getTime();
        if (ts >= min) out.push({ v: ts, l: d.toISOString().slice(0, 7) });
        d.setMonth(d.getMonth() + stepMonths);
      }
      return out.slice(0, 6);
    }
    if (!isLog) {
      const steps = 4;
      const out = [];
      for (let i = 0; i <= steps; i++) {
        const v = min + ((max - min) * i) / steps;
        const lbl = Math.abs(v) >= 100 ? String(Math.round(v)) : (Number.isInteger(v) ? String(v) : v.toFixed(1));
        out.push({ v, l: lbl });
      }
      return out;
    }
    const candidates = [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 250, 500, 1000, 2500, 5000];
    let picked = candidates.filter(v => v >= min * 0.99 && v <= max * 1.01);
    if (picked.length > 6) {
      const stride = Math.ceil(picked.length / 5);
      picked = picked.filter((_, i) => i % stride === 0 || i === picked.length - 1);
    }
    return picked.map(v => ({
      v,
      l: key === 'apiBlendedPerM' ? ('$' + v) : (v >= 1000 ? (v / 1000) + 'K' : String(v))
    }));
  }

  function computePareto3D(pts, xMeta, yMeta, zMeta) {
    const xHi = xMeta.better !== 'low';
    const yHi = yMeta.better !== 'low';
    const zHi = zMeta.better !== 'low';
    const pareto = new Set();
    for (let i = 0; i < pts.length; i++) {
      const a = pts[i];
      let dominated = false;
      for (let j = 0; j < pts.length; j++) {
        if (i === j) continue;
        const b = pts[j];
        const bx = xHi ? b.xv >= a.xv : b.xv <= a.xv;
        const by = yHi ? b.yv >= a.yv : b.yv <= a.yv;
        const bz = zHi ? b.zv >= a.zv : b.zv <= a.zv;
        const strict = (xHi ? b.xv > a.xv : b.xv < a.xv) || (yHi ? b.yv > a.yv : b.yv < a.yv) || (zHi ? b.zv > a.zv : b.zv < a.zv);
        if (bx && by && bz && strict) { dominated = true; break; }
      }
      if (!dominated) pareto.add(a.m.id);
    }
    return pareto;
  }

  function drawQuad(g, p0, p1, p2, p3, fillStyle, strokeStyle) {
    g.beginPath();
    g.moveTo(p0.sx, p0.sy);
    g.lineTo(p1.sx, p1.sy);
    g.lineTo(p2.sx, p2.sy);
    g.lineTo(p3.sx, p3.sy);
    g.closePath();
    if (fillStyle) { g.fillStyle = fillStyle; g.fill(); }
    if (strokeStyle) { g.strokeStyle = strokeStyle; g.stroke(); }
  }

  function drawLine(g, a, b, color, width, dash) {
    g.save();
    g.strokeStyle = color;
    g.lineWidth = width;
    if (dash) g.setLineDash(dash);
    g.beginPath();
    g.moveTo(a.sx, a.sy);
    g.lineTo(b.sx, b.sy);
    g.stroke();
    g.restore();
  }

  function getOverlapsForPoint(pt) {
    if (!pt) return [];
    const hits = [];
    for (let i = state.projectedPts.length - 1; i >= 0; i--) {
      const o = state.projectedPts[i];
      if (o.dimmed) continue;
      if (Math.hypot(o.sx - pt.sx, o.sy - pt.sy) <= OVERLAP_PX) hits.push(o);
    }
    return hits;
  }

  function getOverlaps(modelId) {
    if (!modelId) return [];
    const pt = state.projectedPts.find(p => p.m.id === modelId);
    return pt ? getOverlapsForPoint(pt).map(o => o.m) : [];
  }

  function ensureOverlays(wrap) {
    if (typeof document === 'undefined' || !wrap) return;
    if (!state.badgeEl || state.badgeEl.parentElement?.parentElement !== wrap) {
      let topLeft = wrap.querySelector('.cube-tl-stack');
      if (!topLeft) {
        topLeft = document.createElement('div');
        topLeft.className = 'cube-tl-stack';
        wrap.appendChild(topLeft);
      }
      state.badgeEl = topLeft.querySelector('.cube-depth-badge') || document.createElement('div');
      state.badgeEl.className = 'cube-depth-badge';
      state.stackEl = topLeft.querySelector('.cube-overlap-stack') || document.createElement('div');
      state.stackEl.className = 'cube-overlap-stack';
      if (!state.badgeEl.parentElement) topLeft.appendChild(state.badgeEl);
      if (!state.stackEl.parentElement) topLeft.appendChild(state.stackEl);
    }
    if (!state.orientEl || state.orientEl.parentElement !== wrap) {
      state.orientEl = wrap.querySelector('.cube-orient-readout');
      if (!state.orientEl) {
        state.orientEl = document.createElement('div');
        state.orientEl.className = 'cube-orient-readout';
        wrap.appendChild(state.orientEl);
      }
    }
  }

  function updateOverlays(ctx, collapsed, activeOverlapPt, metaMap) {
    ensureOverlays(ctx.wrap);
    if (!state.badgeEl || !state.stackEl || !state.orientEl) return;
    const esc = ctx.esc || ((s) => String(s ?? ''));

    if (collapsed) {
      const axisKey = collapsed.axis === 'x' ? ctx.UI.xAxis : collapsed.axis === 'y' ? ctx.UI.yAxis : ctx.UI.zAxis;
      const axisName = (metaMap[axisKey]?.label || axisKey).split('(')[0].trim();
      const ast = AXIS_STYLE[collapsed.axis];
      state.badgeEl.style.display = 'flex';
      state.badgeEl.innerHTML =
        `<span class="cube-axis-dot" style="background:${ast.color}"></span>` +
        `<span><b>2D · ${esc(collapsed.label)}</b> · Depth → <b style="color:${ast.color}">${ast.label}</b>: ${esc(axisName)}</span>` +
        `<span class="cube-ramp" title="Node size &amp; brightness encode the collapsed axis"></span>` +
        `<button class="sm" data-unfold-iso="1" style="padding:1px 6px;font-size:9.5px;margin-left:2px;">ISO</button>`;
      const btn = state.badgeEl.querySelector('[data-unfold-iso]');
      if (btn) btn.onclick = (e) => { e.stopPropagation(); snapFace('iso'); };
    } else {
      state.badgeEl.style.display = 'none';
      state.badgeEl.innerHTML = '';
    }

    const cluster = activeOverlapPt ? getOverlapsForPoint(activeOverlapPt) : [];
    if (cluster.length > 1) {
      const dAxis = collapsed ? collapsed.axis : null;
      state.stackEl.style.display = 'flex';
      state.stackEl.innerHTML =
        `<div class="cube-overlap-head">Stacked Nodes (${cluster.length})</div>` +
        cluster.slice(0, 8).map(o => {
          const isSel = o.m.id === ctx.UI.selectedModelId;
          const col = ctx.getColor(o.m);
          let valTxt = '';
          if (dAxis === 'x') valTxt = ctx.formatAxisVal(ctx.UI.xAxis, o.xv);
          else if (dAxis === 'y') valTxt = ctx.formatAxisVal(ctx.UI.yAxis, o.yv);
          else if (dAxis === 'z') valTxt = ctx.formatAxisVal(ctx.UI.zAxis, o.zv);
          else valTxt = o.m.sim.decodeTps ? `${o.m.sim.decodeTps} t/s` : 'API';
          return `<button class="cube-overlap-item ${isSel ? 'active' : ''}" data-pick-id="${esc(o.m.id)}">` +
            `<span class="cube-axis-dot" style="background:${col}"></span>` +
            `<span class="cube-overlap-name">${esc(o.m.name)}</span>` +
            `<span class="cube-overlap-val">${esc(valTxt)}</span>` +
            `</button>`;
        }).join('') +
        (cluster.length > 8 ? `<div class="cube-overlap-more">+${cluster.length - 8} more</div>` : '');
      state.stackEl.querySelectorAll('[data-pick-id]').forEach(b => {
        b.onclick = (e) => {
          e.stopPropagation();
          ctx.onSelectModel(b.dataset.pickId);
        };
      });
    } else {
      state.stackEl.style.display = 'none';
      state.stackEl.innerHTML = '';
    }

    const yawDeg = Math.round((normAngle(state.yaw) * 180) / Math.PI);
    const pitchDeg = Math.round((state.pitch * 180) / Math.PI);
    const viewTag = collapsed ? `${collapsed.label} (2D)` : '3D ORBIT';
    state.orientEl.textContent = `${viewTag} · Yaw ${yawDeg}° · Pitch ${pitchDeg}° · Zoom ${state.zoom3d.toFixed(2)}×`;

    const gizmo = typeof document !== 'undefined' ? document.getElementById('cube-gizmo') : null;
    if (gizmo) {
      const faceKey = collapsed ? collapsed.face.replace('-', '') : 'iso';
      gizmo.querySelectorAll('[data-face]').forEach(b => {
        b.classList.toggle('primary', b.dataset.face === faceKey);
      });
      gizmo.querySelectorAll('[data-axis]').forEach(b => {
        b.classList.toggle('active', Boolean(collapsed && collapsed.axis === b.dataset.axis));
      });
      gizmo.querySelectorAll('[data-grid]').forEach(b => {
        b.classList.toggle('active', b.dataset.grid === state.gridMode);
      });
    }
  }

  function bindCanvasEvents(canvas) {
    if (!canvas || state.boundCanvas === canvas) return;
    state.boundCanvas = canvas;

    function localXY(clientX, clientY) {
      const rect = canvas.getBoundingClientRect();
      return { lx: clientX - rect.left, ly: clientY - rect.top };
    }

    canvas.addEventListener('mousedown', (e) => {
      const { lx, ly } = localXY(e.clientX, e.clientY);
      const gh = hitTestGizmo(lx, ly);
      if (gh) {
        e.stopPropagation();
        e.preventDefault();
        executeGizmoHit(gh);
      }
    }, true);

    canvas.addEventListener('mousemove', (e) => {
      const { lx, ly } = localXY(e.clientX, e.clientY);
      const gh = hitTestGizmo(lx, ly);
      const prevKey = state.hoveredGizmo ? state.hoveredGizmo.key : null;
      const nextKey = gh ? gh.key : null;
      if (gh) {
        e.stopPropagation();
        if (state.lastCtx && state.lastCtx.wrap) state.lastCtx.wrap.style.cursor = 'pointer';
        if (state.lastCtx && state.lastCtx.tip) state.lastCtx.tip.classList.remove('show');
        if (prevKey !== nextKey) {
          state.hoveredGizmo = gh;
          if (state.lastCtx) render3D(state.lastCtx);
        }
        return;
      }
      if (prevKey !== null) {
        state.hoveredGizmo = null;
        if (state.lastCtx) render3D(state.lastCtx);
      }
    }, true);

    canvas.addEventListener('mouseleave', () => {
      if (state.hoveredGizmo) {
        state.hoveredGizmo = null;
        if (state.lastCtx) render3D(state.lastCtx);
      }
    });

    canvas.addEventListener('dblclick', (e) => {
      const { lx, ly } = localXY(e.clientX, e.clientY);
      if (hitTestGizmo(lx, ly)) {
        e.stopPropagation();
        e.preventDefault();
      }
    }, true);

    canvas.addEventListener('touchstart', (e) => {
      if (e.touches.length === 2) {
        e.preventDefault();
        state.touchDrag = null;
        const t0 = e.touches[0], t1 = e.touches[1];
        state.touchPinch = { dist: Math.max(1, Math.hypot(t1.clientX - t0.clientX, t1.clientY - t0.clientY)) };
        return;
      }
      if (e.touches.length !== 1) { state.touchDrag = null; state.touchPinch = null; return; }
      const t = e.touches[0];
      const { lx, ly } = localXY(t.clientX, t.clientY);
      const gh = hitTestGizmo(lx, ly);
      if (gh) {
        e.preventDefault();
        e.stopPropagation();
        state.hoveredGizmo = gh;
        executeGizmoHit(gh);
        return;
      }
      state.touchDrag = { startX: t.clientX, startY: t.clientY, lastX: t.clientX, lastY: t.clientY, moved: false };
    }, { capture: true, passive: false });

    canvas.addEventListener('touchmove', (e) => {
      if (e.touches.length === 2 && state.touchPinch) {
        e.preventDefault();
        e.stopPropagation();
        const t0 = e.touches[0], t1 = e.touches[1];
        const dist = Math.max(1, Math.hypot(t1.clientX - t0.clientX, t1.clientY - t0.clientY));
        const factor = dist / state.touchPinch.dist;
        if (Math.abs(factor - 1) > 0.015) {
          zoomBy(factor);
          state.touchPinch.dist = dist;
        }
        return;
      }
      if (!state.touchDrag || e.touches.length !== 1) return;
      const t = e.touches[0];
      const dx = t.clientX - state.touchDrag.lastX;
      const dy = t.clientY - state.touchDrag.lastY;
      if (Math.hypot(t.clientX - state.touchDrag.startX, t.clientY - state.touchDrag.startY) > 6) {
        state.touchDrag.moved = true;
      }
      state.touchDrag.lastX = t.clientX;
      state.touchDrag.lastY = t.clientY;
      if (state.touchDrag.moved) {
        e.preventDefault();
        e.stopPropagation();
        orbitBy(dx, dy);
      }
    }, { capture: true, passive: false });

    canvas.addEventListener('touchend', (e) => {
      if (e.touches.length < 2) state.touchPinch = null;
      if (!state.touchDrag || e.touches.length > 0) return;
      const td = state.touchDrag;
      state.touchDrag = null;
      if (!td.moved && state.lastCtx) {
        const { lx, ly } = localXY(td.startX, td.startY);
        const hit = hitTest(lx, ly);
        state.lastCtx.onSelectModel(hit ? hit.m.id : null);
      }
    }, { capture: true, passive: false });
  }

  function executeGizmoHit(gh) {
    if (!gh) return;
    if (gh.kind === 'face') {
      snapFace(gh.faceKey);
    } else if (gh.kind === 'corner') {
      animateTo(gh.yaw, gh.pitch);
    } else if (gh.kind === 'axis') {
      snapAxis(gh.axis);
    }
  }

  function drawZeroPlaneGrid(g, P, plane, ticksX, ticksY, ticksZ, minX, maxX, minY, maxY, minZ, maxZ, xIsLog, yIsLog, zIsLog, alpha, tinted) {
    if (alpha <= 0.02) return;
    g.save();
    g.globalAlpha = alpha;
    g.lineWidth = 0.85;
    if (plane === 'y') {
      drawQuad(g, P(0,0,0), P(1,0,0), P(1,0,1), P(0,0,1), tinted ? AXIS_STYLE.y.fill : 'rgba(15,23,42,0.42)', null);
      g.strokeStyle = tinted ? AXIS_STYLE.y.grid : 'rgba(51,65,85,0.52)';
      const xs = ticksX.length ? ticksX.map(t => normVal(t.v, minX, maxX, xIsLog)).filter(v => v != null) : [0.25, 0.5, 0.75, 1];
      const zs = ticksZ.length ? ticksZ.map(t => normVal(t.v, minZ, maxZ, zIsLog)).filter(v => v != null) : [0.25, 0.5, 0.75, 1];
      for (const f of xs) { const a = P(f,0,0), b = P(f,0,1); g.beginPath(); g.moveTo(a.sx,a.sy); g.lineTo(b.sx,b.sy); g.stroke(); }
      for (const f of zs) { const a = P(0,0,f), b = P(1,0,f); g.beginPath(); g.moveTo(a.sx,a.sy); g.lineTo(b.sx,b.sy); g.stroke(); }
    } else if (plane === 'z') {
      drawQuad(g, P(0,0,0), P(1,0,0), P(1,1,0), P(0,1,0), tinted ? AXIS_STYLE.z.fill : 'rgba(15,23,42,0.28)', null);
      g.strokeStyle = tinted ? AXIS_STYLE.z.grid : 'rgba(51,65,85,0.42)';
      const xs = ticksX.length ? ticksX.map(t => normVal(t.v, minX, maxX, xIsLog)).filter(v => v != null) : [0.25, 0.5, 0.75, 1];
      const ys = ticksY.length ? ticksY.map(t => normVal(t.v, minY, maxY, yIsLog)).filter(v => v != null) : [0.25, 0.5, 0.75, 1];
      for (const f of xs) { const a = P(f,0,0), b = P(f,1,0); g.beginPath(); g.moveTo(a.sx,a.sy); g.lineTo(b.sx,b.sy); g.stroke(); }
      for (const f of ys) { const a = P(0,f,0), b = P(1,f,0); g.beginPath(); g.moveTo(a.sx,a.sy); g.lineTo(b.sx,b.sy); g.stroke(); }
    } else if (plane === 'x') {
      drawQuad(g, P(0,0,0), P(0,0,1), P(0,1,1), P(0,1,0), tinted ? AXIS_STYLE.x.fill : 'rgba(15,23,42,0.28)', null);
      g.strokeStyle = tinted ? AXIS_STYLE.x.grid : 'rgba(51,65,85,0.42)';
      const zs = ticksZ.length ? ticksZ.map(t => normVal(t.v, minZ, maxZ, zIsLog)).filter(v => v != null) : [0.25, 0.5, 0.75, 1];
      const ys = ticksY.length ? ticksY.map(t => normVal(t.v, minY, maxY, yIsLog)).filter(v => v != null) : [0.25, 0.5, 0.75, 1];
      for (const f of zs) { const a = P(0,0,f), b = P(0,1,f); g.beginPath(); g.moveTo(a.sx,a.sy); g.lineTo(b.sx,b.sy); g.stroke(); }
      for (const f of ys) { const a = P(0,f,0), b = P(0,f,1); g.beginPath(); g.moveTo(a.sx,a.sy); g.lineTo(b.sx,b.sy); g.stroke(); }
    }
    g.restore();
  }

  function drawZeroAxis(g, P, axisKey, ticks, min, max, isLog, title, alpha) {
    if (alpha <= 0.02) return;
    const ast = AXIS_STYLE[axisKey];
    const p0 = P(0, 0, 0);
    const p1 = axisKey === 'x' ? P(1, 0, 0) : axisKey === 'y' ? P(0, 1, 0) : P(0, 0, 1);
    const center = P(0.5, 0.5, 0.5);

    g.save();
    g.globalAlpha = alpha;

    g.strokeStyle = ast.glow;
    g.lineWidth = 6.2;
    g.lineCap = 'round';
    g.beginPath();
    g.moveTo(p0.sx, p0.sy);
    g.lineTo(p1.sx, p1.sy);
    g.stroke();

    g.strokeStyle = ast.color;
    g.lineWidth = 2.8;
    g.beginPath();
    g.moveTo(p0.sx, p0.sy);
    g.lineTo(p1.sx, p1.sy);
    g.stroke();

    const ang = Math.atan2(p1.sy - p0.sy, p1.sx - p0.sx);
    const ah = 8;
    g.fillStyle = ast.color;
    g.beginPath();
    g.moveTo(p1.sx + Math.cos(ang) * 4, p1.sy + Math.sin(ang) * 4);
    g.lineTo(p1.sx - Math.cos(ang - 0.45) * ah, p1.sy - Math.sin(ang - 0.45) * ah);
    g.lineTo(p1.sx - Math.cos(ang + 0.45) * ah, p1.sy - Math.sin(ang + 0.45) * ah);
    g.closePath();
    g.fill();

    let vx = p1.sx - p0.sx, vy = p1.sy - p0.sy;
    const vlen = Math.hypot(vx, vy) || 1;
    let nx = -vy / vlen, ny = vx / vlen;
    const mx = (p0.sx + p1.sx) * 0.5, my = (p0.sy + p1.sy) * 0.5;
    if (nx * (center.sx - mx) + ny * (center.sy - my) > 0) { nx = -nx; ny = -ny; }

    g.font = '600 9.5px monospace';
    g.textBaseline = 'middle';
    let lastLx = -999, lastLy = -999;
    for (const tk of ticks) {
      const f = normVal(tk.v, min, max, isLog);
      if (f == null || f < 0.04) continue;
      const pt = axisKey === 'x' ? P(f, 0, 0) : axisKey === 'y' ? P(0, f, 0) : P(0, 0, f);
      g.strokeStyle = ast.color;
      g.lineWidth = 1.6;
      g.beginPath();
      g.moveTo(pt.sx, pt.sy);
      g.lineTo(pt.sx + nx * 6, pt.sy + ny * 6);
      g.stroke();

      const lx = pt.sx + nx * 13;
      const ly = pt.sy + ny * 13;
      if (Math.hypot(lx - lastLx, ly - lastLy) < 20) continue;
      lastLx = lx; lastLy = ly;

      g.textAlign = Math.abs(nx) < 0.35 ? 'center' : (nx > 0 ? 'left' : 'right');
      g.lineWidth = 3;
      g.strokeStyle = '#070b12';
      g.strokeText(tk.l, lx, ly);
      g.fillStyle = '#cbd5e1';
      g.fillText(tk.l, lx, ly);
    }

    const pExt = axisKey === 'x' ? P(1.09, 0, 0) : axisKey === 'y' ? P(0, 1.1, 0) : P(0, 0, 1.09);
    const tx = pExt.sx + nx * 8;
    const ty = pExt.sy + ny * 8;
    g.font = '700 10.5px monospace';
    g.textAlign = Math.abs(pExt.sx - p0.sx) < 18 ? 'center' : (pExt.sx > p0.sx ? 'left' : 'right');
    g.lineWidth = 3.5;
    g.strokeStyle = '#070b12';
    const shortTitle = `${ast.label}: ${title}`;
    g.strokeText(shortTitle, tx, ty);
    g.fillStyle = ast.color;
    g.fillText(shortTitle, tx, ty);

    g.restore();
  }

  function drawViewCube(g, W, H, vn) {
    const compact = W < 460 || H < 360;
    const s = compact ? 20 : 26;
    const gx = compact ? 58 : 74;
    const gy = H - (compact ? 58 : 74);
    const bgR = s * 1.98;
    const GP = (nx, ny, nz) => projectRaw(nx, ny, nz, state.yaw, state.pitch, gx, gy, s);

    state.gizmoTargets = [];

    g.save();
    g.fillStyle = 'rgba(7,11,18,0.84)';
    g.strokeStyle = 'rgba(51,65,85,0.75)';
    g.lineWidth = 1.2;
    g.beginPath();
    g.arc(gx, gy, bgR, 0, Math.PI * 2);
    g.fill();
    g.stroke();

    const faceItems = CUBE_FACES_META.map(fm => {
      const dot = fm.normal[0] * vn.x + fm.normal[1] * vn.y + fm.normal[2] * vn.z;
      const pv = fm.verts.map(v => GP(v[0], v[1], v[2]));
      const cx = pv.reduce((a, p) => a + p.sx, 0) / 4;
      const cy = pv.reduce((a, p) => a + p.sy, 0) / 4;
      const depth = pv.reduce((a, p) => a + p.depth, 0) / 4;
      return { fm, dot, pv, cx, cy, depth };
    }).sort((a, b) => a.depth - b.depth);

    const collapsed = getCollapsedInfo(vn);
    for (const fi of faceItems) {
      if (fi.dot < -0.05) continue;
      const isHov = state.hoveredGizmo && state.hoveredGizmo.key === ('face-' + fi.fm.key);
      const isAct = collapsed && collapsed.face === fi.fm.key;
      g.beginPath();
      g.moveTo(fi.pv[0].sx, fi.pv[0].sy);
      g.lineTo(fi.pv[1].sx, fi.pv[1].sy);
      g.lineTo(fi.pv[2].sx, fi.pv[2].sy);
      g.lineTo(fi.pv[3].sx, fi.pv[3].sy);
      g.closePath();
      g.fillStyle = isHov ? fi.fm.stroke : (isAct ? fi.fm.tint.replace('0.22', '0.38').replace('0.13', '0.28') : fi.fm.tint);
      g.globalAlpha = isHov ? 0.58 : 0.96;
      g.fill();
      g.globalAlpha = 1;
      g.strokeStyle = isHov || isAct ? '#ffffff' : fi.fm.stroke;
      g.lineWidth = isHov || isAct ? 1.8 : 1.1;
      g.stroke();

      if (fi.dot > 0.22) {
        g.fillStyle = isHov || isAct ? '#ffffff' : '#e2e8f0';
        g.font = `700 ${compact ? 8 : 9.5}px monospace`;
        g.textAlign = 'center';
        g.textBaseline = 'middle';
        g.fillText(fi.fm.label, fi.cx, fi.cy);
      }
      if (fi.dot > 0.08) {
        state.gizmoTargets.push({
          key: 'face-' + fi.fm.key,
          kind: 'face',
          faceKey: fi.fm.key,
          poly: fi.pv,
          tip: `Face ${fi.fm.label} (${fi.fm.sub} 2D)`,
          priority: 1
        });
      }
    }

    for (const ic of ISO_CORNERS) {
      const p = GP(ic.pt[0], ic.pt[1], ic.pt[2]);
      const isHov = state.hoveredGizmo && state.hoveredGizmo.key === ic.key;
      const inBack = p.depth < -0.55;
      if (inBack && !isHov) continue;
      g.fillStyle = isHov ? '#ffffff' : '#38bdf8';
      g.strokeStyle = '#070b12';
      g.lineWidth = 1.2;
      g.beginPath();
      g.arc(p.sx, p.sy, isHov ? 5.2 : 3.4, 0, Math.PI * 2);
      g.fill();
      g.stroke();
      state.gizmoTargets.push({
        key: ic.key,
        kind: 'corner',
        yaw: ic.yaw,
        pitch: ic.pitch,
        sx: p.sx,
        sy: p.sy,
        r: compact ? 8 : 9,
        tip: ic.label,
        priority: 3
      });
    }

    const originP = GP(0.5, 0.5, 0.5);
    const axisSpecs = [
      { key: 'x', end: [1.72, 0.5, 0.5], dot: vn.x },
      { key: 'y', end: [0.5, 1.72, 0.5], dot: vn.y },
      { key: 'z', end: [0.5, 0.5, 1.72], dot: vn.z }
    ];
    for (const as of axisSpecs) {
      const ast = AXIS_STYLE[as.key];
      const ep = GP(as.end[0], as.end[1], as.end[2]);
      const isHov = state.hoveredGizmo && state.hoveredGizmo.key === ('axis-' + as.key);
      const isAct = collapsed && collapsed.axis === as.key;
      const dist2d = Math.hypot(ep.sx - originP.sx, ep.sy - originP.sy);
      const drawX = dist2d < 10 ? gx : ep.sx;
      const drawY = dist2d < 10 ? gy : ep.sy;

      if (dist2d >= 10) {
        g.strokeStyle = ast.color;
        g.globalAlpha = isHov || isAct ? 1 : (as.dot < -0.2 ? 0.5 : 0.85);
        g.lineWidth = isHov || isAct ? 2.6 : 1.7;
        g.beginPath();
        g.moveTo(originP.sx, originP.sy);
        g.lineTo(drawX, drawY);
        g.stroke();
      }

      let bx = drawX, by = drawY;
      if (dist2d < 10) {
        const slot = as.key === 'x' ? [1.28, -0.35] : as.key === 'y' ? [0, -1.35] : [1.0, 0.88];
        bx = gx + slot[0] * s;
        by = gy + slot[1] * s;
      }

      g.globalAlpha = 1;
      g.fillStyle = isHov || isAct ? ast.color : '#0b1220';
      g.strokeStyle = isHov || isAct ? '#ffffff' : ast.color;
      g.lineWidth = isHov || isAct ? 1.8 : 1.4;
      const badgeR = compact ? 7.5 : 9;
      g.beginPath();
      g.arc(bx, by, badgeR, 0, Math.PI * 2);
      g.fill();
      g.stroke();

      g.fillStyle = isHov || isAct ? '#070b12' : ast.color;
      g.font = `800 ${compact ? 8.5 : 9.5}px monospace`;
      g.textAlign = 'center';
      g.textBaseline = 'middle';
      g.fillText(ast.label, bx, by + 0.5);

      state.gizmoTargets.push({
        key: 'axis-' + as.key,
        kind: 'axis',
        axis: as.key,
        sx: bx,
        sy: by,
        r: badgeR + 3,
        tip: `Axis ${ast.label} → ${as.key === 'x' ? 'ZY' : as.key === 'y' ? 'XZ' : 'XY'} 2D`,
        priority: 4
      });
    }

    if (state.hoveredGizmo && state.hoveredGizmo.tip) {
      const txt = state.hoveredGizmo.tip;
      g.font = '600 9.5px monospace';
      const tw = g.measureText(txt).width + 12;
      const tx = Math.max(8, gx - tw * 0.5);
      const ty = Math.max(8, gy - bgR - 22);
      g.fillStyle = 'rgba(7,11,18,0.95)';
      g.strokeStyle = '#38bdf8';
      g.lineWidth = 1;
      g.beginPath();
      if (g.roundRect) { g.roundRect(tx, ty, tw, 18, 5); } else { g.rect(tx, ty, tw, 18); }
      g.fill();
      g.stroke();
      g.fillStyle = '#e2e8f0';
      g.textAlign = 'center';
      g.textBaseline = 'middle';
      g.fillText(txt, tx + tw * 0.5, ty + 9.5);
    }

    g.restore();
  }

  function pointInPoly(px, py, poly) {
    let inside = false;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const xi = poly[i].sx, yi = poly[i].sy;
      const xj = poly[j].sx, yj = poly[j].sy;
      const intersect = ((yi > py) !== (yj > py)) && (px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-9) + xi);
      if (intersect) inside = !inside;
    }
    return inside;
  }

  function hitTestGizmo(localX, localY) {
    const ordered = state.gizmoTargets.slice().sort((a, b) => b.priority - a.priority);
    for (const t of ordered) {
      if (t.kind === 'axis' || t.kind === 'corner') {
        if (Math.hypot(localX - t.sx, localY - t.sy) <= t.r) return t;
      } else if (t.kind === 'face' && t.poly && pointInPoly(localX, localY, t.poly)) {
        return t;
      }
    }
    return null;
  }

  function render3D(ctx) {
    state.lastCtx = ctx;
    const { wrap, canvas, UI, DB, simCache, filtered, hw, AXIS_META, getAxisVal, getDomain, getColor, matchesQuery } = ctx;
    if (!wrap || !canvas) return { plotted: 0, paretoCount: 0, hidden: 0 };

    bindCanvasEvents(canvas);

    const W = Math.max(280, wrap.clientWidth);
    const H = Math.max(240, wrap.clientHeight);
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
      canvas.width = Math.round(W * dpr);
      canvas.height = Math.round(H * dpr);
    }

    const g = canvas.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, W, H);

    const vn = viewNormal(state.yaw, state.pitch);
    const collapsed = getCollapsedInfo(vn);
    const visX = axisVisibility(Math.abs(vn.x));
    const visY = axisVisibility(Math.abs(vn.y));
    const visZ = axisVisibility(Math.abs(vn.z));

    const cx = W * 0.5;
    const cy = H * 0.51;
    const flatBoost = collapsed ? 1.15 : 1.0;
    const scale = Math.min(W, H) * 0.30 * flatBoost * state.zoom3d;
    const P = (nx, ny, nz) => projectRaw(nx, ny, nz, state.yaw, state.pitch, cx, cy, scale);

    const xMeta = AXIS_META[UI.xAxis] || AXIS_META.decodeTps;
    const yMeta = AXIS_META[UI.yAxis] || AXIS_META.intelIndex;
    const zMeta = AXIS_META[UI.zAxis] || AXIS_META.footprintGiB;
    const [xMin, xMax] = getDomain(UI.xAxis, simCache);
    const [yMin, yMax] = getDomain(UI.yAxis, simCache);
    const [zMin, zMax] = getDomain(UI.zAxis, simCache);

    const ticksX = makeTicks3D(UI.xAxis, xMin, xMax, xMeta.isLog);
    const ticksY = makeTicks3D(UI.yAxis, yMin, yMax, yMeta.isLog);
    const ticksZ = makeTicks3D(UI.zAxis, zMin, zMax, zMeta.isLog);

    if (state.gridMode !== 'off') {
      const aY = Math.min(1, Math.abs(vn.y) * 3.0);
      const aZ = Math.min(1, Math.abs(vn.z) * 3.0);
      const aX = Math.min(1, Math.abs(vn.x) * 3.0);

      if (state.gridMode === 'floor') {
        if (collapsed && collapsed.axis === 'z') {
          drawZeroPlaneGrid(g, P, 'z', ticksX, ticksY, ticksZ, xMin, xMax, yMin, yMax, zMin, zMax, xMeta.isLog, yMeta.isLog, zMeta.isLog, 0.85, false);
        } else if (collapsed && collapsed.axis === 'x') {
          drawZeroPlaneGrid(g, P, 'x', ticksX, ticksY, ticksZ, xMin, xMax, yMin, yMax, zMin, zMax, xMeta.isLog, yMeta.isLog, zMeta.isLog, 0.85, false);
        } else {
          drawZeroPlaneGrid(g, P, 'y', ticksX, ticksY, ticksZ, xMin, xMax, yMin, yMax, zMin, zMax, xMeta.isLog, yMeta.isLog, zMeta.isLog, aY, false);
        }
      } else if (state.gridMode === 'auto') {
        if (vn.y > 0.06) drawZeroPlaneGrid(g, P, 'y', ticksX, ticksY, ticksZ, xMin, xMax, yMin, yMax, zMin, zMax, xMeta.isLog, yMeta.isLog, zMeta.isLog, Math.min(1, vn.y * 2.2), true);
        if (vn.z > 0.06) drawZeroPlaneGrid(g, P, 'z', ticksX, ticksY, ticksZ, xMin, xMax, yMin, yMax, zMin, zMax, xMeta.isLog, yMeta.isLog, zMeta.isLog, Math.min(1, vn.z * 2.2), true);
        if (vn.x > 0.06) drawZeroPlaneGrid(g, P, 'x', ticksX, ticksY, ticksZ, xMin, xMax, yMin, yMax, zMin, zMax, xMeta.isLog, yMeta.isLog, zMeta.isLog, Math.min(1, vn.x * 2.2), true);
      } else if (state.gridMode === 'all') {
        if (aY > 0.08) drawZeroPlaneGrid(g, P, 'y', ticksX, ticksY, ticksZ, xMin, xMax, yMin, yMax, zMin, zMax, xMeta.isLog, yMeta.isLog, zMeta.isLog, aY * 0.85, true);
        if (aZ > 0.08) drawZeroPlaneGrid(g, P, 'z', ticksX, ticksY, ticksZ, xMin, xMax, yMin, yMax, zMin, zMax, xMeta.isLog, yMeta.isLog, zMeta.isLog, aZ * 0.85, true);
        if (aX > 0.08) drawZeroPlaneGrid(g, P, 'x', ticksX, ticksY, ticksZ, xMin, xMax, yMin, yMax, zMin, zMax, xMeta.isLog, yMeta.isLog, zMeta.isLog, aX * 0.85, true);
      }
    }

    const corners = [
      P(0,0,0), P(1,0,0), P(1,1,0), P(0,1,0),
      P(0,0,1), P(1,0,1), P(1,1,1), P(0,1,1)
    ];
    const outerEdges = [[1,2],[2,3],[4,5],[5,6],[6,7],[7,4],[1,5],[2,6],[3,7]];
    g.save();
    g.strokeStyle = collapsed ? 'rgba(100,116,139,0.38)' : 'rgba(100,116,139,0.28)';
    g.lineWidth = 1.0;
    g.setLineDash([4, 4]);
    for (const [i, j] of outerEdges) {
      g.beginPath();
      g.moveTo(corners[i].sx, corners[i].sy);
      g.lineTo(corners[j].sx, corners[j].sy);
      g.stroke();
    }
    g.restore();

    const tp = DB.testingParams;
    const vramGiB = +(((hw.gpus || []).reduce((s, gpu) => s + Math.max(512, (gpu.usableVramMiB || gpu.vramMiB) - Math.max(gpu.reserveMiB || 0, tp.cudaGraphReserveMiB)), 0)) / 1024).toFixed(1);
    const zeroSwapGiB = +(vramGiB + Math.max(2, hw.ramGiB - tp.osRamReserveGiB)).toFixed(1);
    let footprintAxis = null;
    let nvVramSlice = null;
    let nvRamSlice = null;

    if (UI.thresholds) {
      const renderSlice = (axisKey, val, label, fillCol, lineCol) => {
        const meta = axisKey === 'x' ? xMeta : axisKey === 'y' ? yMeta : zMeta;
        const mn = axisKey === 'x' ? xMin : axisKey === 'y' ? yMin : zMin;
        const mx = axisKey === 'x' ? xMax : axisKey === 'y' ? yMax : zMax;
        const n = normVal(val, mn, mx, meta.isLog);
        if (n == null || n <= 0.02 || n >= 0.98) return null;
        const isFaceOn = (axisKey === 'x' && Math.abs(vn.x) > 0.94) || (axisKey === 'y' && Math.abs(vn.y) > 0.94) || (axisKey === 'z' && Math.abs(vn.z) > 0.94);
        if (!isFaceOn) {
          g.save();
          g.lineWidth = 1.25;
          if (axisKey === 'z') {
            drawQuad(g, P(0,0,n), P(1,0,n), P(1,1,n), P(0,1,n), fillCol, lineCol);
            const lp = P(1, 1, n);
            g.fillStyle = lineCol; g.font = '700 9.5px monospace'; g.fillText(label, lp.sx + 5, lp.sy);
          } else if (axisKey === 'x') {
            drawQuad(g, P(n,0,0), P(n,1,0), P(n,1,1), P(n,0,1), fillCol, lineCol);
            const lp = P(n, 1, 0);
            g.fillStyle = lineCol; g.font = '700 9.5px monospace'; g.fillText(label, lp.sx + 4, lp.sy - 5);
          } else if (axisKey === 'y') {
            drawQuad(g, P(0,n,0), P(1,n,0), P(1,n,1), P(0,n,1), fillCol, lineCol);
            const lp = P(1, n, 0);
            g.fillStyle = lineCol; g.font = '700 9.5px monospace'; g.fillText(label, lp.sx + 5, lp.sy);
          }
          g.restore();
        }
        return n;
      };

      for (const ak of ['x', 'y', 'z']) {
        const key = ak === 'x' ? UI.xAxis : ak === 'y' ? UI.yAxis : UI.zAxis;
        if (key === 'footprintGiB') {
          footprintAxis = ak;
          if (vramGiB > 0) nvVramSlice = renderSlice(ak, vramGiB, `VRAM ${vramGiB}G`, 'rgba(16,185,129,0.08)', 'rgba(16,185,129,0.6)');
          nvRamSlice = renderSlice(ak, zeroSwapGiB, `RAM+VRAM ${zeroSwapGiB}G`, 'rgba(34,211,238,0.05)', 'rgba(34,211,238,0.48)');
        }
        if (key === 'decodeTps') {
          renderSlice(ak, tp.interactiveMinTps, `${tp.interactiveMinTps} t/s Int.`, 'rgba(16,185,129,0.045)', 'rgba(16,185,129,0.48)');
          renderSlice(ak, tp.batchMinTps, `${tp.batchMinTps} t/s Batch`, 'rgba(245,158,11,0.035)', 'rgba(245,158,11,0.42)');
        }
      }
    }

    drawZeroAxis(g, P, 'x', ticksX, xMin, xMax, xMeta.isLog, xMeta.label.split('(')[0].trim(), visX);
    drawZeroAxis(g, P, 'y', ticksY, yMin, yMax, yMeta.isLog, yMeta.label.split('(')[0].trim(), visY);
    drawZeroAxis(g, P, 'z', ticksZ, zMin, zMax, zMeta.isLog, zMeta.label.split('(')[0].trim(), visZ);

    const org = P(0, 0, 0);
    g.save();
    const grd = g.createRadialGradient(org.sx, org.sy, 1, org.sx, org.sy, 11);
    grd.addColorStop(0, 'rgba(248,250,252,0.95)');
    grd.addColorStop(0.5, 'rgba(56,189,248,0.45)');
    grd.addColorStop(1, 'rgba(56,189,248,0)');
    g.fillStyle = grd;
    g.beginPath(); g.arc(org.sx, org.sy, 11, 0, Math.PI * 2); g.fill();
    g.fillStyle = '#f8fafc';
    g.beginPath(); g.arc(org.sx, org.sy, 3.6, 0, Math.PI * 2); g.fill();
    g.font = '800 10px monospace';
    g.lineWidth = 3; g.strokeStyle = '#070b12';
    g.strokeText('0', org.sx - 10, org.sy + 11);
    g.fillStyle = '#f8fafc';
    g.fillText('0', org.sx - 10, org.sy + 11);
    g.restore();

    const hasSearch = UI.searchQuery.trim().length > 0;
    let plotted = 0, hidden = 0;
    const pts = [];
    for (const m of filtered) {
      const xv = getAxisVal(m, UI.xAxis);
      const yv = getAxisVal(m, UI.yAxis);
      const zv = getAxisVal(m, UI.zAxis);
      const nx = normVal(xv, xMin, xMax, xMeta.isLog);
      const ny = normVal(yv, yMin, yMax, yMeta.isLog);
      const nz = normVal(zv, zMin, zMax, zMeta.isLog);
      if (nx == null || ny == null || nz == null) { hidden++; continue; }
      plotted++;
      const proj = P(nx, ny, nz);
      const floor = P(nx, 0, nz);
      let r = 5.2;
      if (UI.sizeBy === 'intelIndex') r = m.intelligence.intelIndex != null ? Math.max(3.8, Math.min(9.5, 3.8 + ((m.intelligence.intelIndex - 40) / 60) * 5.2)) : 3.6;
      else if (UI.sizeBy === 'elo') r = m.intelligence.elo != null ? Math.max(3.8, Math.min(9.5, 3.8 + ((m.intelligence.elo - 1100) / 420) * 5.2)) : 3.3;
      else if (UI.sizeBy === 'activeParamsB') r = m.activeParamsB ? Math.max(3.8, Math.min(9.5, 3.5 + Math.log10(m.activeParamsB + 1) * 2.8)) : 4.5;
      else if (UI.sizeBy === 'totalParamsB') r = m.totalParamsB ? Math.max(3.8, Math.min(9.5, 3.3 + Math.log10(m.totalParamsB + 1) * 2.0)) : 4.5;
      else if (UI.sizeBy === 'contextK') r = Math.max(3.8, Math.min(9.0, 3.2 + Math.log10(Math.max(10, m.contextK || 128)) * 1.9));

      const isSel = m.id === UI.selectedModelId;
      const isMatch = hasSearch && matchesQuery(m, UI.searchQuery);
      const dimmed = hasSearch && UI.searchMode === 'highlight' && !isMatch && !isSel;
      pts.push({ m, xv, yv, zv, nx, ny, nz, sx: proj.sx, sy: proj.sy, depth: proj.depth, fx: floor.sx, fy: floor.sy, r, isSel, isMatch, dimmed });
    }

    const paretoSet = UI.showPareto ? computePareto3D(pts, xMeta, yMeta, zMeta) : new Set();

    pts.sort((a, b) => a.depth - b.depth);
    state.projectedPts = pts;

    const focusPt = pts.find(p => p.m.id === state.hoveredId) || pts.find(p => p.m.id === UI.selectedModelId);
    if (focusPt) {
      const tx = P(focusPt.nx, 0, 0);
      const ty = P(0, focusPt.ny, 0);
      const tz = P(0, 0, focusPt.nz);
      const traces = [
        { target: tx, color: AXIS_STYLE.x.color, vis: visX },
        { target: ty, color: AXIS_STYLE.y.color, vis: visY },
        { target: tz, color: AXIS_STYLE.z.color, vis: visZ }
      ];
      for (const tr of traces) {
        if (tr.vis <= 0.05) continue;
        g.save();
        g.globalAlpha = tr.vis * 0.8;
        drawLine(g, focusPt, tr.target, tr.color, 1.35, [4, 4]);
        g.fillStyle = tr.color;
        g.beginPath(); g.arc(tr.target.sx, tr.target.sy, 3.2, 0, Math.PI * 2); g.fill();
        g.restore();
      }
      if (!collapsed) {
        const wXY = P(focusPt.nx, focusPt.ny, 0);
        const wXZ = P(focusPt.nx, 0, focusPt.nz);
        const wYZ = P(0, focusPt.ny, focusPt.nz);
        g.save();
        g.globalAlpha = 0.45;
        for (const w of [wXY, wXZ, wYZ]) {
          drawLine(g, focusPt, w, '#38bdf8', 1.0, [3, 4]);
          g.fillStyle = '#38bdf8';
          g.beginPath(); g.arc(w.sx, w.sy, 2.2, 0, Math.PI * 2); g.fill();
        }
        g.restore();
      }
    }

    const placedLabels = [];
    for (const p of pts) {
      const m = p.m;
      const isHov = m.id === state.hoveredId;
      const isPareto = paretoSet.has(m.id);
      const col = getColor(m);

      let depthScale = 1.0;
      let depthAlpha = 1.0;
      let depthNorm = 0.5;
      if (collapsed) {
        const nCol = collapsed.axis === 'x' ? p.nx : collapsed.axis === 'y' ? p.ny : p.nz;
        depthNorm = collapsed.sign >= 0 ? nCol : 1 - nCol;
        depthScale = 0.78 + 0.46 * depthNorm;
        depthAlpha = 0.44 + 0.56 * depthNorm;
      }

      const alpha = p.dimmed ? 0.14 : (p.isSel || isHov || p.isMatch ? 1.0 : depthAlpha);

      if (!collapsed && !p.dimmed && visY > 0.1 && (isPareto || p.isSel || isHov || m.sim.isEmpirical || p.isMatch)) {
        drawLine(g, p, { sx: p.fx, sy: p.fy }, (p.isSel || isHov) ? 'rgba(56,189,248,0.75)' : 'rgba(148,163,184,0.28)', (p.isSel || isHov) ? 1.4 : 0.85, null);
        g.fillStyle = 'rgba(148,163,184,0.35)';
        g.beginPath(); g.arc(p.fx, p.fy, 2.0, 0, Math.PI * 2); g.fill();
      }

      const baseR = m.sim.confidence === 'MEASURED' ? p.r + 1.5 : (p.isSel || isHov || p.isMatch ? p.r + 1.8 : p.r);
      const rr = baseR * depthScale;

      g.save();
      g.globalAlpha = alpha;

      if (collapsed && footprintAxis === collapsed.axis && UI.thresholds && nvVramSlice != null) {
        const nF = collapsed.axis === 'x' ? p.nx : collapsed.axis === 'y' ? p.ny : p.nz;
        if (nF <= nvVramSlice) {
          g.strokeStyle = 'rgba(16,185,129,0.75)'; g.lineWidth = 1.3;
          g.beginPath(); g.arc(p.sx, p.sy, rr + 2.8, 0, Math.PI * 2); g.stroke();
        } else if (nvRamSlice != null && nF <= nvRamSlice) {
          g.setLineDash([2, 2]);
          g.strokeStyle = 'rgba(34,211,238,0.6)'; g.lineWidth = 1.1;
          g.beginPath(); g.arc(p.sx, p.sy, rr + 2.8, 0, Math.PI * 2); g.stroke();
          g.setLineDash([]);
        }
      }

      if (m.sim.confidence === 'MEASURED') {
        g.strokeStyle = '#10b981'; g.lineWidth = 1.6;
        g.beginPath(); g.arc(p.sx, p.sy, rr + 3.6, 0, Math.PI * 2); g.stroke();
      } else if (isPareto && UI.showPareto) {
        g.strokeStyle = 'rgba(34,211,238,0.65)'; g.lineWidth = 1.2;
        g.beginPath(); g.arc(p.sx, p.sy, rr + 3.0, 0, Math.PI * 2); g.stroke();
      } else if (collapsed && depthNorm > 0.72) {
        g.strokeStyle = AXIS_STYLE[collapsed.axis].color;
        g.lineWidth = 1.0;
        g.globalAlpha = alpha * 0.65;
        g.beginPath(); g.arc(p.sx, p.sy, rr + 2.4, 0, Math.PI * 2); g.stroke();
        g.globalAlpha = alpha;
      }

      g.fillStyle = col;
      g.strokeStyle = (p.isSel || isHov || p.isMatch) ? '#ffffff' : '#070b12';
      g.lineWidth = (p.isSel || isHov || p.isMatch) ? 2 : 1.2;
      g.beginPath();
      if (m.weightFormat === 'ternary-1.58' || m.weightFormat === 'binary-1bit') {
        g.moveTo(p.sx, p.sy - rr - 1.5);
        g.lineTo(p.sx + rr + 1.5, p.sy + rr + 1);
        g.lineTo(p.sx - rr - 1.5, p.sy + rr + 1);
        g.closePath();
      } else if (m.weights === 'closed') {
        g.moveTo(p.sx, p.sy - rr - 1);
        g.lineTo(p.sx + rr + 1, p.sy);
        g.lineTo(p.sx, p.sy + rr + 1);
        g.lineTo(p.sx - rr - 1, p.sy);
        g.closePath();
      } else {
        g.arc(p.sx, p.sy, rr, 0, Math.PI * 2);
      }
      g.fill();
      g.stroke();

      if ((isHov || p.isSel) && !p.dimmed) {
        const oc = getOverlapsForPoint(p).length;
        if (oc > 1) {
          g.globalAlpha = 1;
          g.fillStyle = '#0ea5e9';
          g.strokeStyle = '#070b12';
          g.lineWidth = 1.2;
          g.beginPath(); g.arc(p.sx + rr + 3, p.sy - rr - 3, 6.5, 0, Math.PI * 2); g.fill(); g.stroke();
          g.fillStyle = '#ffffff';
          g.font = '800 8px monospace';
          g.textAlign = 'center'; g.textBaseline = 'middle';
          g.fillText('+' + (oc - 1), p.sx + rr + 3, p.sy - rr - 2.6);
        }
      }

      const wantLabel = !p.dimmed && (UI.labelMode === 'all' || (UI.labelMode === 'key' && (p.isSel || isHov || p.isMatch || m.sim.isEmpirical || isPareto)));
      if (wantLabel) {
        const lx = p.sx + rr + 6, ly = p.sy + 3;
        const bw = m.name.length * 5.8 + 6;
        const hit = placedLabels.some(b => lx < b[2] && lx + bw > b[0] && ly - 9 < b[3] && ly + 3 > b[1]);
        if (!hit || p.isSel || isHov) {
          placedLabels.push([lx, ly - 9, lx + bw, ly + 3]);
          g.textAlign = 'left'; g.textBaseline = 'alphabetic';
          g.font = `${(p.isSel || isHov || isPareto) ? '700' : '400'} 9.8px monospace`;
          g.lineWidth = 3; g.strokeStyle = '#070b12';
          g.strokeText(m.name, lx, ly);
          g.fillStyle = isHov || p.isMatch ? '#38bdf8' : (m.sim.confidence === 'MEASURED' ? '#34d399' : '#e2e8f0');
          g.fillText(m.name, lx, ly);
        }
      }
      g.restore();
    }

    drawViewCube(g, W, H, vn);

    const overlapFocus = pts.find(p => p.m.id === state.hoveredId) || pts.find(p => p.m.id === UI.selectedModelId);
    updateOverlays(ctx, collapsed, overlapFocus, AXIS_META);

    return { plotted, paretoCount: paretoSet.size, hidden };
  }

  function animateTo(yaw, pitch) {
    const startYaw = state.yaw;
    const startPitch = state.pitch;
    const dYaw = normAngle(yaw - startYaw);
    const clampedTargetPitch = Math.max(-Math.PI / 2 + 0.0005, Math.min(Math.PI / 2 - 0.0005, pitch));
    const dPitch = clampedTargetPitch - startPitch;
    if (Math.hypot(dYaw, dPitch) < 0.002) {
      state.yaw = startYaw + dYaw;
      state.pitch = clampedTargetPitch;
      if (state.lastCtx) render3D(state.lastCtx);
      return;
    }
    if (state.animId) cancelAnimationFrame(state.animId);
    const t0 = performance.now();
    function step(now) {
      const u = Math.min(1, (now - t0) / ANIM_MS);
      const ease = 1 - Math.pow(1 - u, 3);
      state.yaw = startYaw + dYaw * ease;
      state.pitch = startPitch + dPitch * ease;
      if (state.lastCtx) render3D(state.lastCtx);
      if (u < 1) {
        state.animId = requestAnimationFrame(step);
      } else {
        state.yaw = normAngle(startYaw + dYaw);
        state.pitch = clampedTargetPitch;
        state.animId = null;
        if (state.lastCtx) render3D(state.lastCtx);
      }
    }
    state.animId = requestAnimationFrame(step);
  }

  function snapFace(faceKey) {
    const f = FACES[faceKey] || FACES.iso;
    animateTo(f.yaw, f.pitch);
  }

  function snapAxis(axis) {
    const vn = viewNormal(state.yaw, state.pitch);
    const collapsed = getCollapsedInfo(vn);
    if (axis === 'x') {
      const flip = collapsed && collapsed.axis === 'x' && collapsed.sign > 0;
      snapFace(flip ? '-zy' : 'zy');
    } else if (axis === 'y') {
      const flip = collapsed && collapsed.axis === 'y' && collapsed.sign > 0;
      snapFace(flip ? '-xz' : 'xz');
    } else if (axis === 'z') {
      const flip = collapsed && collapsed.axis === 'z' && collapsed.sign > 0;
      snapFace(flip ? '-xy' : 'xy');
    } else {
      snapFace('iso');
    }
  }

  function setGridMode(mode) {
    if (!['floor', 'auto', 'all', 'off'].includes(mode)) return;
    state.gridMode = mode;
    if (state.lastCtx) render3D(state.lastCtx);
  }

  function getGridMode() {
    return state.gridMode;
  }

  function orbitBy(dx, dy) {
    if (state.animId) { cancelAnimationFrame(state.animId); state.animId = null; }
    state.yaw = normAngle(state.yaw + dx * 0.0085);
    state.pitch = Math.max(-Math.PI / 2 + 0.0005, Math.min(Math.PI / 2 - 0.0005, state.pitch + dy * 0.0085));
    if (state.lastCtx) render3D(state.lastCtx);
  }

  function zoomBy(factor) {
    state.zoom3d = Math.max(0.55, Math.min(3.5, +(state.zoom3d * factor).toFixed(3)));
    if (state.lastCtx) render3D(state.lastCtx);
  }

  function resetView() {
    state.zoom3d = 1.0;
    snapFace('xy');
  }

  function hitTest(localX, localY) {
    if (hitTestGizmo(localX, localY)) return null;
    for (let i = state.projectedPts.length - 1; i >= 0; i--) {
      const p = state.projectedPts[i];
      if (Math.hypot(localX - p.sx, localY - p.sy) <= p.r + 5) return p;
    }
    return null;
  }

  function setHoveredId(id) {
    if (state.hoveredId === id) return;
    state.hoveredId = id;
    if (state.lastCtx) render3D(state.lastCtx);
  }

  function getViewState() {
    const vn = viewNormal(state.yaw, state.pitch);
    return { yaw: state.yaw, pitch: state.pitch, zoom3d: state.zoom3d, gridMode: state.gridMode, collapsed: getCollapsedInfo(vn) };
  }

  root.LLMCube3D = {
    render3D, snapFace, snapAxis, setGridMode, getGridMode,
    orbitBy, zoomBy, resetView, hitTest, hitTestGizmo,
    setHoveredId, getOverlaps, getViewState
  };
})(typeof window !== 'undefined' ? window : globalThis);
