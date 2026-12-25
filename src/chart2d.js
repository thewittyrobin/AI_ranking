(function (root) {
  'use strict';

  function computePareto2D(pts, xMeta, yMeta) {
    if (pts.length < 2) return [];
    const yHigher = yMeta.better !== 'low';
    if (xMeta.better === 'chrono') {
      const sorted = pts.slice().sort((a, b) => a.xv - b.xv || (yHigher ? b.yv - a.yv : a.yv - b.yv));
      const front = [];
      let bestY = yHigher ? -Infinity : Infinity;
      for (const p of sorted) {
        if ((yHigher && p.yv > bestY) || (!yHigher && p.yv < bestY)) { front.push(p); bestY = p.yv; }
      }
      return front;
    }
    const xHigher = xMeta.better !== 'low';
    const sorted = pts.slice().sort((a, b) => {
      const dx = xHigher ? (b.xv - a.xv) : (a.xv - b.xv);
      if (Math.abs(dx) > 1e-9) return dx;
      return yHigher ? (b.yv - a.yv) : (a.yv - b.yv);
    });
    const front = [];
    let bestY = yHigher ? -Infinity : Infinity;
    for (const p of sorted) {
      if ((yHigher && p.yv > bestY + 1e-6) || (!yHigher && p.yv < bestY - 1e-6)) { front.push(p); bestY = p.yv; }
    }
    return front.sort((a, b) => a.px - b.px);
  }

  let lastGeom = { pad: { top: 20, right: 24, bottom: 38, left: 54 }, plotW: 600, plotH: 400 };

  function render2D(ctx) {
    const { wrap, svg, tip, UI, DB, simCache, filtered, hw, AXIS_META, TIER_META, CONF_META,
            getAxisVal, formatAxisVal, getDomain, getColor, matchesQuery, esc, onSelectModel } = ctx;
    if (!wrap || !svg) return { plotted: 0, paretoCount: 0, hidden: 0, geom: lastGeom };

    const W = Math.max(260, wrap.clientWidth);
    const H = Math.max(220, wrap.clientHeight);
    svg.setAttribute('width', W);
    svg.setAttribute('height', H);
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);

    const pad = { top: 20, right: 24, bottom: 38, left: 54 };
    const plotW = Math.max(80, W - pad.left - pad.right);
    const plotH = Math.max(80, H - pad.top - pad.bottom);
    lastGeom = { pad, plotW, plotH };

    const xMeta = AXIS_META[UI.xAxis] || AXIS_META.decodeTps;
    const yMeta = AXIS_META[UI.yAxis] || AXIS_META.intelIndex;
    const [xMin, xMax] = getDomain(UI.xAxis, simCache);
    const [yMin, yMax] = getDomain(UI.yAxis, simCache);

    const mapX = (v) => {
      if (v == null || (xMeta.isLog && v <= 0)) return null;
      const denom = xMeta.isLog ? Math.max(1e-9, Math.log10(xMax) - Math.log10(xMin)) : Math.max(1e-9, xMax - xMin);
      const n = xMeta.isLog ? (Math.log10(v) - Math.log10(xMin)) / denom : (v - xMin) / denom;
      return pad.left + n * plotW * UI.zoom + UI.panX;
    };
    const mapY = (v) => {
      if (v == null || (yMeta.isLog && v <= 0)) return null;
      const denom = yMeta.isLog ? Math.max(1e-9, Math.log10(yMax) - Math.log10(yMin)) : Math.max(1e-9, yMax - yMin);
      const n = yMeta.isLog ? (Math.log10(v) - Math.log10(yMin)) / denom : (v - yMin) / denom;
      return pad.top + (1 - n) * plotH * UI.zoom + UI.panY;
    };

    let html = `<defs>
      <clipPath id="pclip"><rect x="${pad.left}" y="${pad.top}" width="${plotW}" height="${plotH}"/></clipPath>
      <filter id="paretoGlow" x="-20%" y="-20%" width="140%" height="140%">
        <feGaussianBlur stdDeviation="2.5" result="blur"/>
        <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
      </filter>
    </defs>`;

    const makeTicks = (key, min, max, isLog) => {
      if (key === 'releaseDate') {
        const res = [];
        const d = new Date(min); d.setDate(1);
        while (d.getTime() <= max) { res.push({ v: d.getTime(), l: d.toISOString().slice(0, 7) }); d.setMonth(d.getMonth() + 3); }
        return res;
      }
      if (!isLog) {
        const step = (max - min) / 5;
        return Array.from({ length: 6 }, (_, i) => { const v = Math.round(min + i * step); return { v, l: String(v) }; });
      }
      const candidates = [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 250, 500, 1000, 2500, 5000];
      return candidates.filter(v => v >= min && v <= max).map(v => ({
        v, l: key === 'apiBlendedPerM' ? ('$' + v) : (v >= 1000 ? (v / 1000) + 'K' : String(v))
      }));
    };

    for (const t of makeTicks(UI.xAxis, xMin, xMax, xMeta.isLog)) {
      const x = mapX(t.v);
      if (x != null && x >= pad.left && x <= W - pad.right) {
        html += `<line x1="${x}" y1="${pad.top}" x2="${x}" y2="${pad.top + plotH}" stroke="#162033" stroke-dasharray="3 3"/>`;
        html += `<text x="${x}" y="${pad.top + plotH + 15}" text-anchor="middle" fill="#8b9cb5" font-size="10" font-family="monospace">${t.l}</text>`;
      }
    }
    for (const t of makeTicks(UI.yAxis, yMin, yMax, yMeta.isLog)) {
      const y = mapY(t.v);
      if (y != null && y >= pad.top && y <= pad.top + plotH) {
        html += `<line x1="${pad.left}" y1="${y}" x2="${pad.left + plotW}" y2="${y}" stroke="#162033" stroke-dasharray="3 3"/>`;
        html += `<text x="${pad.left - 8}" y="${y + 3}" text-anchor="end" fill="#8b9cb5" font-size="10" font-family="monospace">${t.l}</text>`;
      }
    }
    html += `<rect x="${pad.left}" y="${pad.top}" width="${plotW}" height="${plotH}" fill="none" stroke="#1e293b"/>`;
    html += `<text x="${pad.left + plotW / 2}" y="${H - 7}" text-anchor="middle" fill="#64748b" font-size="10.5" font-family="monospace">${esc(xMeta.label)}</text>`;
    html += `<text x="14" y="${pad.top + plotH / 2}" text-anchor="middle" fill="#64748b" font-size="10.5" font-family="monospace" transform="rotate(-90 14 ${pad.top + plotH / 2})">${esc(yMeta.label)}</text>`;

    html += `<g clip-path="url(#pclip)">`;

    if (UI.thresholds) {
      const tp = DB.testingParams;
      const vramTotalGiB = +(((hw.gpus || []).reduce((s, g) => s + Math.max(512, (g.usableVramMiB || g.vramMiB) - Math.max(g.reserveMiB || 0, tp.cudaGraphReserveMiB)), 0)) / 1024).toFixed(1);
      const zeroSwapGiB = +(vramTotalGiB + Math.max(2, hw.ramGiB - tp.osRamReserveGiB)).toFixed(1);

      if (UI.xAxis === 'footprintGiB') {
        const xv = vramTotalGiB > 0 ? mapX(vramTotalGiB) : null, xr = mapX(zeroSwapGiB);
        if (xv != null) html += `<line x1="${xv}" y1="${pad.top}" x2="${xv}" y2="${pad.top + plotH}" stroke="#10b981" stroke-dasharray="5 4" opacity="0.65"/><text x="${xv + 5}" y="${pad.top + 13}" fill="#10b981" font-size="9.5" font-family="monospace">VRAM ${vramTotalGiB}G</text>`;
        if (xr != null) html += `<line x1="${xr}" y1="${pad.top}" x2="${xr}" y2="${pad.top + plotH}" stroke="#22d3ee" stroke-dasharray="5 4" opacity="0.65"/><text x="${xr + 5}" y="${pad.top + 26}" fill="#22d3ee" font-size="9.5" font-family="monospace">RAM+VRAM ${zeroSwapGiB}G</text>`;
      }
      if (UI.xAxis === 'decodeTps') {
        const xi = mapX(tp.interactiveMinTps), xb = mapX(tp.batchMinTps);
        if (xi != null) html += `<line x1="${xi}" y1="${pad.top}" x2="${xi}" y2="${pad.top + plotH}" stroke="#10b981" stroke-dasharray="5 4" opacity="0.65"/><text x="${xi + 5}" y="${pad.top + 13}" fill="#10b981" font-size="9.5" font-family="monospace">${tp.interactiveMinTps} t/s Interactive</text>`;
        if (xb != null) html += `<line x1="${xb}" y1="${pad.top}" x2="${xb}" y2="${pad.top + plotH}" stroke="#f59e0b" stroke-dasharray="5 4" opacity="0.65"/><text x="${xb + 5}" y="${pad.top + 26}" fill="#f59e0b" font-size="9.5" font-family="monospace">${tp.batchMinTps} t/s Batch</text>`;
      }
      if (UI.yAxis === 'decodeTps') {
        const yi = mapY(tp.interactiveMinTps), yb = mapY(tp.batchMinTps);
        if (yi != null) html += `<line x1="${pad.left}" y1="${yi}" x2="${pad.left + plotW}" y2="${yi}" stroke="#10b981" stroke-dasharray="5 4" opacity="0.65"/><text x="${pad.left + 8}" y="${yi - 5}" fill="#10b981" font-size="9.5" font-family="monospace">${tp.interactiveMinTps} t/s Interactive</text>`;
        if (yb != null) html += `<line x1="${pad.left}" y1="${yb}" x2="${pad.left + plotW}" y2="${yb}" stroke="#f59e0b" stroke-dasharray="5 4" opacity="0.65"/><text x="${pad.left + 8}" y="${yb - 5}" fill="#f59e0b" font-size="9.5" font-family="monospace">${tp.batchMinTps} t/s Batch</text>`;
      }
    }

    if (UI.showCeiling && xMeta.localOnly && yMeta.isIntel) {
      const closedTop = simCache.filter(m => m.weights === 'closed').map(m => ({ m, yv: getAxisVal(m, UI.yAxis) })).filter(o => o.yv != null).sort((a, b) => b.yv - a.yv);
      const picked = [];
      let lastYpx = -999;
      for (const c of closedTop) {
        const ypx = mapY(c.yv);
        if (ypx == null || ypx < pad.top + 6 || ypx > pad.top + plotH - 6) continue;
        if (Math.abs(ypx - lastYpx) < 16) continue;
        picked.push({ ...c, ypx });
        lastYpx = ypx;
        if (picked.length >= 3) break;
      }
      for (const c of picked) {
        html += `<line x1="${pad.left}" y1="${c.ypx}" x2="${pad.left + plotW}" y2="${c.ypx}" stroke="#a78bfa" stroke-width="1" stroke-dasharray="4 5" opacity="0.5"/>`;
        html += `<text x="${pad.left + plotW - 6}" y="${c.ypx - 4}" text-anchor="end" fill="#c4b5fd" font-size="9.5" font-family="monospace" opacity="0.85">${esc(`${c.m.name} (${c.yv}) · API`)}</text>`;
      }
    }

    let plotted = 0, hidden = 0;
    const pts = [];
    for (const m of filtered) {
      const xv = getAxisVal(m, UI.xAxis);
      const yv = getAxisVal(m, UI.yAxis);
      const cx = mapX(xv), cy = mapY(yv);
      if (cx == null || cy == null || Number.isNaN(cx) || Number.isNaN(cy)) { hidden++; continue; }
      plotted++;
      let r = 5;
      if (UI.sizeBy === 'intelIndex') r = m.intelligence.intelIndex != null ? Math.max(3.5, Math.min(9.5, 3.5 + ((m.intelligence.intelIndex - 40) / 60) * 5.5)) : 3.4;
      else if (UI.sizeBy === 'elo') r = m.intelligence.elo != null ? Math.max(3.5, Math.min(9.5, 3.5 + ((m.intelligence.elo - 1100) / 420) * 5.5)) : 3.2;
      else if (UI.sizeBy === 'activeParamsB') r = m.activeParamsB ? Math.max(3.5, Math.min(9.5, 3.2 + Math.log10(m.activeParamsB + 1) * 3.0)) : 4.5;
      else if (UI.sizeBy === 'totalParamsB') r = m.totalParamsB ? Math.max(3.5, Math.min(9.5, 3.0 + Math.log10(m.totalParamsB + 1) * 2.0)) : 4.5;
      else if (UI.sizeBy === 'contextK') r = Math.max(3.5, Math.min(9, 3 + Math.log10(Math.max(10, m.contextK || 128)) * 1.9));
      pts.push({ m, xv, yv, cx, cy, px: cx, py: cy, r });
    }

    if (UI.repel && pts.length > 1) {
      for (let iter = 0; iter < 3; iter++) {
        for (let i = 0; i < pts.length; i++) {
          for (let j = i + 1; j < pts.length; j++) {
            const a = pts[i], b = pts[j];
            const dx = b.px - a.px, dy = b.py - a.py;
            const dist = Math.hypot(dx, dy);
            const minD = a.r + b.r + 2.5;
            if (dist < minD) {
              const angle = dist > 0.01 ? Math.atan2(dy, dx) : ((i * 2.39996) % (Math.PI * 2));
              const push = (minD - dist) * 0.52;
              const ox = Math.cos(angle) * push, oy = Math.sin(angle) * push;
              a.px = Math.max(a.cx - 9, Math.min(a.cx + 9, a.px - ox));
              a.py = Math.max(a.cy - 9, Math.min(a.cy + 9, a.py - oy));
              b.px = Math.max(b.cx - 9, Math.min(b.cx + 9, b.px + ox));
              b.py = Math.max(b.cy - 9, Math.min(b.cy + 9, b.py + oy));
            }
          }
        }
      }
    }

    const paretoPts = UI.showPareto ? computePareto2D(pts, xMeta, yMeta) : [];
    const paretoSet = new Set(paretoPts.map(p => p.m.id));
    if (paretoPts.length >= 2) {
      const poly = paretoPts.map(p => `${p.px.toFixed(1)},${p.py.toFixed(1)}`).join(' ');
      html += `<polyline points="${poly}" fill="none" stroke="#22d3ee" stroke-width="2" stroke-dasharray="6 4" opacity="0.82" filter="url(#paretoGlow)"/>`;
    }

    html += `<g id="chart-crosshair" pointer-events="none"></g>`;

    const hasGlobalSearch = UI.searchQuery.trim().length > 0;
    for (const p of pts) {
      const { m, px, py, r } = p;
      const col = getColor(m);
      const isSel = m.id === UI.selectedModelId;
      const isPulsed = m.id === UI.pulseModelId;
      const isMatch = hasGlobalSearch && matchesQuery(m, UI.searchQuery);
      const isDimmed = hasGlobalSearch && UI.searchMode === 'highlight' && !isMatch && !isSel;
      const isPareto = paretoSet.has(m.id);
      const isTernary = m.weightFormat === 'ternary-1.58' || m.weightFormat === 'binary-1bit';
      const rr = m.sim.confidence === 'MEASURED' ? r + 1.8 : (isSel || isMatch ? r + 1.5 : r);

      html += `<g class="pt" data-id="${esc(m.id)}" data-px="${px.toFixed(1)}" data-py="${py.toFixed(1)}" transform="translate(${px.toFixed(1)},${py.toFixed(1)})" style="cursor:pointer;" opacity="${isDimmed ? 0.14 : 1}">`;
      if (isPulsed) html += `<circle class="pulse-ring" r="${rr + 4}" fill="none" stroke="#38bdf8" stroke-width="2.5"/>`;
      if (isMatch && UI.searchMode === 'highlight') html += `<circle r="${rr + 5}" fill="none" stroke="#38bdf8" stroke-width="2" opacity="0.9"/>`;
      if (m.sim.confidence === 'MEASURED') html += `<circle r="${rr + 4}" fill="none" stroke="#10b981" stroke-width="1.6" opacity="0.8"/>`;
      else if (m.sim.confidence === 'INTERPOLATED') html += `<circle r="${rr + 3.5}" fill="none" stroke="#22d3ee" stroke-width="1.3" stroke-dasharray="2 2" opacity="0.75"/>`;
      else if (isPareto && UI.showPareto) html += `<circle r="${rr + 3}" fill="none" stroke="#22d3ee" stroke-width="1" opacity="0.45"/>`;

      if (isTernary) {
        // Triangle glyph for native 1.58-bit ternary models
        html += `<polygon points="0,${-rr - 1.5} ${rr + 1.5},${rr + 1} ${-rr - 1.5},${rr + 1}" fill="${col}" fill-opacity="0.95" stroke="${isSel || isMatch ? '#ffffff' : '#070b12'}" stroke-width="${isSel || isMatch ? 2 : 1.2}"/>`;
      } else if (m.weights === 'open' || m.weights === 'pending') {
        html += `<circle r="${rr}" fill="${col}" fill-opacity="${isSel || isMatch || isPareto ? 0.98 : 0.84}" stroke="${isSel || isMatch ? '#ffffff' : '#070b12'}" stroke-width="${isSel || isMatch ? 2 : 1.2}"/>`;
      } else {
        html += `<polygon points="0,${-rr - 1} ${rr + 1},0 0,${rr + 1} ${-rr - 1},0" fill="${col}" fill-opacity="${isSel || isMatch ? 0.98 : 0.82}" stroke="${isSel || isMatch ? '#ffffff' : '#070b12'}" stroke-width="${isSel || isMatch ? 2 : 1.2}"/>`;
      }
      html += `</g>`;
    }

    if (UI.labelMode !== 'none') {
      const placedBoxes = pts.map(p => [p.px - p.r - 1, p.py - p.r - 1, p.px + p.r + 1, p.py + p.r + 1]);
      const overlaps = (box) => {
        if (box[0] < pad.left + 2 || box[2] > pad.left + plotW - 2 || box[1] < pad.top + 2 || box[3] > pad.top + plotH - 2) return true;
        for (const b of placedBoxes) {
          if (box[0] < b[2] && box[2] > b[0] && box[1] < b[3] && box[3] > b[1]) return true;
        }
        return false;
      };

      const candidates = pts.filter(p => {
        const m = p.m;
        const isSel = m.id === UI.selectedModelId;
        const isMatch = hasGlobalSearch && matchesQuery(m, UI.searchQuery);
        const isDimmed = hasGlobalSearch && UI.searchMode === 'highlight' && !isMatch && !isSel;
        if (isDimmed) return false;
        if (UI.labelMode === 'all') return true;
        return isSel || isMatch || m.sim.isEmpirical || paretoSet.has(m.id) || (m.weightFormat === 'ternary-1.58' || m.weightFormat === 'binary-1bit') || (UI.zoom >= 1.8 && (m.intelligence.intelIndex ?? -1) >= 86);
      }).sort((a, b) => {
        const prio = (p) => (p.m.id === UI.selectedModelId ? 1000 : 0) +
          (hasGlobalSearch && matchesQuery(p.m, UI.searchQuery) ? 500 : 0) +
          (p.m.sim.isEmpirical ? 300 : 0) +
          (paretoSet.has(p.m.id) ? 200 : 0) + (p.m.intelligence.intelIndex ?? 0);
        return prio(b) - prio(a);
      });

      const charW = 5.9, lblH = 12;
      for (const p of candidates) {
        const text = p.m.name;
        const w = text.length * charW + 4;
        const off = p.r + 6;
        const tries = [
          { x: p.px + off,     y: p.py + 3,      anchor: 'start',  bx: p.px + off,         by: p.py - 7 },
          { x: p.px - off,     y: p.py + 3,      anchor: 'end',    bx: p.px - off - w,     by: p.py - 7 },
          { x: p.px,           y: p.py - off - 1, anchor: 'middle', bx: p.px - w / 2,      by: p.py - off - lblH },
          { x: p.px,           y: p.py + off + 9, anchor: 'middle', bx: p.px - w / 2,      by: p.py + off },
          { x: p.px + off,     y: p.py - off,    anchor: 'start',  bx: p.px + off,         by: p.py - off - lblH + 2 },
          { x: p.px - off,     y: p.py - off,    anchor: 'end',    bx: p.px - off - w,     by: p.py - off - lblH + 2 },
          { x: p.px + off,     y: p.py + off + 7, anchor: 'start',  bx: p.px + off,        by: p.py + off - 2 },
          { x: p.px - off,     y: p.py + off + 7, anchor: 'end',    bx: p.px - off - w,    by: p.py + off - 2 }
        ];
        const forceShow = p.m.id === UI.selectedModelId || p.m.sim.confidence === 'MEASURED';
        for (const t of tries) {
          const box = [t.bx, t.by, t.bx + w, t.by + lblH];
          if (!overlaps(box) || (forceShow && t === tries[tries.length - 1])) {
            placedBoxes.push(box);
            const isMatch = hasGlobalSearch && matchesQuery(p.m, UI.searchQuery);
            const fill = isMatch ? '#38bdf8' : (p.m.sim.confidence === 'MEASURED' ? '#34d399' : paretoSet.has(p.m.id) ? '#e2e8f0' : '#cbd5e1');
            html += `<text x="${t.x.toFixed(1)}" y="${t.y.toFixed(1)}" text-anchor="${t.anchor}" fill="${fill}" font-size="9.8" font-family="monospace" font-weight="${isMatch || p.m.id === UI.selectedModelId || paretoSet.has(p.m.id) ? '700' : '400'}" pointer-events="none" paint-order="stroke" stroke="#070b12" stroke-width="3">${esc(text)}</text>`;
            break;
          }
        }
      }
    }

    html += `</g>`;
    svg.innerHTML = html;

    const cross = svg.querySelector('#chart-crosshair');
    svg.querySelectorAll('.pt').forEach(el => {
      el.onmouseenter = (e) => {
        const m = simCache.find(x => x.id === el.dataset.id);
        if (!m) return;
        const px = Number(el.dataset.px), py = Number(el.dataset.py);
        if (cross) {
          cross.innerHTML = `
            <line x1="${px}" y1="${pad.top}" x2="${px}" y2="${pad.top + plotH}" stroke="#38bdf8" stroke-width="1" stroke-dasharray="2 3" opacity="0.45"/>
            <line x1="${pad.left}" y1="${py}" x2="${pad.left + plotW}" y2="${py}" stroke="#38bdf8" stroke-width="1" stroke-dasharray="2 3" opacity="0.45"/>`;
        }
        const rect = wrap.getBoundingClientRect();
        const lx = e.clientX - rect.left, ly = e.clientY - rect.top;
        tip.style.left = (lx > W * 0.6 ? Math.max(8, lx - 302) : lx + 14) + 'px';
        tip.style.top = Math.max(8, Math.min(H - 185, ly - 20)) + 'px';
        tip.innerHTML = ctx.buildTooltipHTML(m);
        tip.classList.add('show');
      };
      el.onmouseleave = () => { tip.classList.remove('show'); if (cross) cross.innerHTML = ''; };
      el.onclick = (e) => { e.stopPropagation(); onSelectModel(el.dataset.id); };
    });

    return { plotted, paretoCount: paretoPts.length, hidden, geom: lastGeom };
  }

  root.LLMChart2D = { render2D, getLastGeom: () => lastGeom };
})(typeof window !== 'undefined' ? window : globalThis);
