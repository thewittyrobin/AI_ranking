(() => {
  'use strict';

  const STORAGE_KEY = 'llm_landscape_db_v2';
  const CTX_STOPS = [32768, 65536, 131072, 262144, 524288, 1048576];
  const TIER_META = {
    T1_VRAM:        { label: 'T1: Full VRAM',   short: 'T1 VRAM',   color: '#10b981' },
    T2_HYBRID_FAST: { label: 'T2: Hybrid Fast', short: 'T2 Hybrid', color: '#22d3ee' },
    T3_MMAP_VIABLE: { label: 'T3: mmap Viable', short: 'T3 mmap',   color: '#f59e0b' },
    T4_DISK_CRAWL:  { label: 'T4: Disk Crawl',  short: 'T4 Crawl',  color: '#f43f5e' },
    T5_CLOSED:      { label: 'T5: API-Only',    short: 'T5 API',    color: '#a78bfa' }
  };
  const CONF_META = {
    MEASURED:     { label: 'Measured',     color: '#10b981' },
    INTERPOLATED: { label: 'Interpolated', color: '#22d3ee' },
    PHYSICS:      { label: 'Physics Est.', color: '#3b82f6' }
  };
  const ORG_PALETTE = ['#22d3ee','#10b981','#f59e0b','#3b82f6','#a78bfa','#f43f5e','#ec4899','#14b8a6','#f97316','#84cc16','#eab308','#38bdf8'];
  const GPU_COLORS = ['#10b981', '#22d3ee', '#38bdf8', '#818cf8'];

  const AXIS_META = {
    decodeTps:      { label: 'Local Decode Speed (t/s, log)', isLog: true,  better: 'high',   localOnly: true },
    prefillTps:     { label: 'Local Prefill Speed (t/s, log)', isLog: true, better: 'high',   localOnly: true },
    footprintGiB:   { label: 'Total Footprint GiB (log)',     isLog: true,  better: 'low',    localOnly: true },
    kvGiB:          { label: 'KV Cache GiB (log)',            isLog: true,  better: 'low',    localOnly: true },
    releaseDate:    { label: 'Release Date',                  isLog: false, better: 'chrono', localOnly: false },
    intelIndex:     { label: 'Intelligence Index (0-100)',    isLog: false, better: 'high',   localOnly: false, isIntel: true },
    elo:            { label: 'Arena Elo',                     isLog: false, better: 'high',   localOnly: false, isIntel: true },
    reasoning:      { label: 'Reasoning Score (0-100)',       isLog: false, better: 'high',   localOnly: false, isIntel: true },
    coding:         { label: 'Coding Score (0-100)',          isLog: false, better: 'high',   localOnly: false, isIntel: true },
    agentic:        { label: 'Agentic Score (0-100)',         isLog: false, better: 'high',   localOnly: false, isIntel: true },
    math:           { label: 'Math Score (0-100)',            isLog: false, better: 'high',   localOnly: false, isIntel: true },
    intelPerGiB:    { label: 'Intelligence / GiB (log)',      isLog: true,  better: 'high',   localOnly: true },
    totalParamsB:   { label: 'Total Params (B, log)',         isLog: true,  better: 'low',    localOnly: true },
    activeParamsB:  { label: 'Active Params (B, log)',        isLog: true,  better: 'low',    localOnly: true },
    contextK:       { label: 'Context Window (K, log)',       isLog: true,  better: 'high',   localOnly: false },
    apiBlendedPerM: { label: 'API Blended $/1M Tok (log)',    isLog: true,  better: 'low',    localOnly: false }
  };

  // ---------- 1. MIGRATION & PERSISTENCE ----------
  function ensureUniformModel(m) {
    const numOrNull = (v) => (typeof v === 'number' && Number.isFinite(v)) ? v : null;
    const hasIntelObj = m.intelligence && typeof m.intelligence === 'object';
    const ex = hasIntelObj ? m.intelligence : {};
    const verified = m.verifiedIntelligence === true || ex.verified === true;
    const archStr = String(m.arch || 'Dense');
    const isMoE = archStr.includes('MoE');
    const intelIndex = hasIntelObj ? numOrNull(ex.intelIndex) : numOrNull(m.capabilityScore);
    const elo = hasIntelObj ? numOrNull(ex.elo) : null;
    const coding = hasIntelObj ? numOrNull(ex.coding) : numOrNull(m.codingScore);
    const reasoning = hasIntelObj ? numOrNull(ex.reasoning) : null;
    const agentic = hasIntelObj ? numOrNull(ex.agentic) : null;
    const math = hasIntelObj ? numOrNull(ex.math) : null;
    const measuredCount = [reasoning, coding, agentic, math, elo].filter(v => v != null).length;
    const evidenceTier = ex.evidenceTier || (verified ? 'single-benchmark-live' : (measuredCount === 0 && intelIndex == null ? 'unmeasured' : 'baseline-estimate'));

    m.intelligence = {
      ...ex,
      intelIndex,
      elo,
      reasoning,
      coding,
      agentic,
      math,
      verified,
      source: ex.source || (verified ? 'Verified' : (intelIndex == null ? 'Unmeasured' : 'Estimate')),
      evidenceTier,
      dataCoverage: ex.dataCoverage || `${measuredCount}/5`
    };
    m.capabilityScore = intelIndex;
    m.codingScore = coding;
    m.verifiedIntelligence = verified;
    if (!m.weightFormat) m.weightFormat = 'fp16-bf16';
    if (!m.archFamily) m.archFamily = m.weightFormat === 'binary-1bit' ? 'Binary-Dense' : (m.weightFormat === 'ternary-1.58' ? 'Ternary-Dense' : (isMoE ? 'MoE' : 'Dense'));
    if (!m.kvArch) m.kvArch = m.attention?.kvArch || (m.linearOrSparseAttn ? 'linear-sparse' : 'gqa');
    if (!m.attention) m.attention = { kvArch: m.kvArch, kvGiBPer128kQ8: m.kvGiBPer128kQ8 ?? null, nLayers: m.nLayers ?? null, nKvHeads: m.nKvHeads ?? null, headDim: m.headDim ?? null, swaLayers: m.swaLayers ?? 0, swaWindow: m.swaWindow ?? 0, kvVerified: false };
    if (!m.speculative) m.speculative = { hasMtp: Boolean(m.hasMtp), mtpMaxCtx: m.hasMtp ? 131072 : 0, drafterName: m.hasMtp ? 'Native MTP' : null, estAcceptanceRate: m.hasMtp ? 0.65 : 0, speedupFactor: m.hasMtp ? 1.55 : 1.0 };
    if (!m.operational) m.operational = { recommendedQuants: m.weights === 'closed' ? [] : ['UD-IQ4_XS', 'Q4_K_M'], recommendedKvType: m.weights === 'closed' ? 'Hosted Cloud' : 'q8_0', minZeroSwapGiB: null, deepRecallNotes: '', knownGotchas: '', supportedEngines: m.weights === 'closed' ? ['cloud-api'] : ['llama-server'] };
    return m;
  }

  function migrateDB(db, seed) {
    if (!db.meta) db.meta = {};
    db.meta.schemaVersion = '2.0.0';
    if (db.activeLoraEnabled === undefined) db.activeLoraEnabled = false;
    if (seed) {
      db.testingParams = { ...seed.testingParams, ...(db.testingParams || {}) };
      if (!Array.isArray(db.gpuCatalog) || !db.gpuCatalog.length) db.gpuCatalog = seed.gpuCatalog;
    }
    if (Array.isArray(db.models)) db.models = db.models.map(ensureUniformModel);
    if (seed) {
      const seedVer = seed.meta?.seedVersion || 4;
      const dbVer = db.meta.seedVersion || 1;
      const seedRev = seed.meta?.syncRevision || seed.meta?.lastUpdated || '';
      const dbRev = db.meta.syncRevision || db.meta.lastUpdated || '';
      if (dbVer < seedVer || (seedRev && seedRev > dbRev)) {
        const seedIds = new Set(seed.models.map(x => x.id));
        db.models = db.models.filter(m => m && (m._userEdited || seedIds.has(m.id)));
        for (const sm of seed.models) {
          const idx = db.models.findIndex(x => x.id === sm.id);
          const fresh = ensureUniformModel(JSON.parse(JSON.stringify(sm)));
          if (idx < 0) db.models.push(fresh);
          else if (!db.models[idx]._userEdited) db.models[idx] = fresh;
        }
        for (const sh of seed.hardwareProfiles) {
          if (!db.hardwareProfiles.some(x => x.id === sh.id)) db.hardwareProfiles.push(JSON.parse(JSON.stringify(sh)));
        }
        for (const se of seed.engineProfiles) {
          if (!db.engineProfiles.some(x => x.id === se.id)) db.engineProfiles.push(JSON.parse(JSON.stringify(se)));
        }
        for (const sq of seed.quantProfiles) {
          if (!db.quantProfiles.some(x => x.id === sq.id)) db.quantProfiles.push(JSON.parse(JSON.stringify(sq)));
        }
        db.meta.seedVersion = seedVer;
        db.meta.lastUpdated = seed.meta?.lastUpdated || db.meta.lastUpdated;
        if (seed.meta?.syncRevision) db.meta.syncRevision = seed.meta.syncRevision;
      }
    }
    return db;
  }

  function loadSeedDB() {
    return migrateDB(JSON.parse(document.getElementById('seed-database').textContent), null);
  }

  function loadDB() {
    const seed = loadSeedDB();
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved) {
        const parsed = JSON.parse(saved);
        if (parsed && Array.isArray(parsed.models) && Array.isArray(parsed.hardwareProfiles)) {
          const migrated = migrateDB(parsed, seed);
          localStorage.setItem(STORAGE_KEY, JSON.stringify(migrated));
          return migrated;
        }
      }
    } catch (e) { console.warn('localStorage load failed, using seed:', e); }
    return seed;
  }

  let DB = loadDB();

  function saveDB() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(DB));
    } catch (_) {}
  }

  // UI Transient State
  const UI = {
    tab: 'chart',
    viewMode: '3d',
    railOpen: window.innerWidth >= 1180,
    preset: 'intel-speed',
    xAxis: 'decodeTps',
    yAxis: 'intelIndex',
    zAxis: 'footprintGiB',
    sizeBy: 'uniform',
    colorBy: 'tier',
    showPareto: true,
    showCeiling: true,
    thresholds: true,
    repel: true,
    labelMode: 'key',
    zoom: 1,
    panX: 0,
    panY: 0,
    selectedModelId: null,
    pulseModelId: null,
    searchQuery: '',
    searchMode: 'highlight',
    ddIndex: 0,
    pinnedIds: ['muse-glimmer-1-5', 'qwen4-35b-a3b', 'bitnet-b1.58-2b-4t'],
    filters: { weights: 'all', format: 'all', arch: 'all', tier: 'all', conf: 'all', year: 'all', orgs: [] },
    tableSort: { key: 'intelIndex', dir: 'desc' }
  };

  // ---------- 2. UTILITIES ----------
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const fmtCtx = (tok) => window.LLMPhysics.fmtCtx(tok);

  function showToast(msg) {
    const t = $('toast');
    t.textContent = msg;
    t.classList.add('show');
    clearTimeout(t._timer);
    t._timer = setTimeout(() => t.classList.remove('show'), 2600);
  }

  function copyText(text) {
    const ta = document.createElement('textarea');
    ta.value = text; ta.style.position = 'fixed'; ta.style.opacity = '0';
    document.body.appendChild(ta); ta.select();
    try { document.execCommand('copy'); showToast('Copied to clipboard'); }
    catch { navigator.clipboard?.writeText(text).then(() => showToast('Copied to clipboard')); }
    document.body.removeChild(ta);
  }

  function downloadFile(filename, content, mime = 'application/json') {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url; a.download = filename;
    document.body.appendChild(a); a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  }

  function openModal(title, bodyHtml, footHtml, wide = false) {
    $('modal-box').classList.toggle('wide', wide);
    $('modal-title').textContent = title;
    $('modal-body').innerHTML = bodyHtml;
    $('modal-foot').innerHTML = footHtml;
    $('modal-backdrop').classList.add('open');
  }
  function closeModal() { $('modal-backdrop').classList.remove('open'); }
  $('modal-close').onclick = closeModal;
  $('modal-backdrop').onclick = (e) => { if (e.target === $('modal-backdrop')) closeModal(); };

  function getActiveHW() { return DB.hardwareProfiles.find(h => h.id === DB.activeHardwareId) || DB.hardwareProfiles[0]; }
  function getActiveEngine() { return DB.engineProfiles.find(e => e.id === DB.activeEngineId) || DB.engineProfiles[0]; }
  function getActiveQuant() { return DB.quantProfiles.find(q => q.id === DB.activeQuantId) || DB.quantProfiles[0]; }

  // ---------- 3. URL #HASH DEEP-LINK STATE ----------
  function applyHashState() {
    const raw = (window.location.hash || '').replace(/^#/, '');
    if (!raw) return;
    const params = new URLSearchParams(raw);
    if (params.get('rig') && DB.hardwareProfiles.some(h => h.id === params.get('rig'))) DB.activeHardwareId = params.get('rig');
    if (params.get('eng') && DB.engineProfiles.some(e => e.id === params.get('eng'))) DB.activeEngineId = params.get('eng');
    if (params.get('quant') && DB.quantProfiles.some(q => q.id === params.get('quant'))) DB.activeQuantId = params.get('quant');
    if (params.get('ctx') && Number(params.get('ctx')) >= 4096) DB.activeCtxTokens = Number(params.get('ctx'));
    if (params.get('mode') === '3d' || params.get('mode') === '2d') UI.viewMode = params.get('mode');
    if (params.get('x') && AXIS_META[params.get('x')]) UI.xAxis = params.get('x');
    if (params.get('y') && AXIS_META[params.get('y')]) UI.yAxis = params.get('y');
    if (params.get('z') && AXIS_META[params.get('z')]) UI.zAxis = params.get('z');
    if (params.get('model') && DB.models.some(m => m.id === params.get('model'))) UI.selectedModelId = params.get('model');
    if (params.get('pin')) UI.pinnedIds = params.get('pin').split(',').filter(id => DB.models.some(m => m.id === id)).slice(0, 3);
  }

  function buildShareUrl() {
    const p = new URLSearchParams();
    p.set('rig', DB.activeHardwareId);
    p.set('eng', DB.activeEngineId);
    p.set('quant', DB.activeQuantId);
    p.set('ctx', String(DB.activeCtxTokens));
    p.set('mode', UI.viewMode);
    p.set('x', UI.xAxis);
    p.set('y', UI.yAxis);
    if (UI.viewMode === '3d') p.set('z', UI.zAxis);
    if (UI.selectedModelId) p.set('model', UI.selectedModelId);
    if (UI.pinnedIds.length) p.set('pin', UI.pinnedIds.join(','));
    const base = window.location.href.split('#')[0];
    return `${base}#${p.toString()}`;
  }

  // ---------- 4. SIMULATION CACHE & FILTERING ----------
  let SIM_CACHE = [];
  function recomputeAll() {
    SIM_CACHE = DB.models.map(m => ({ ...m, sim: window.LLMPhysics.simulateModel(DB, m) }));
  }

  function matchesQuery(m, rawQ) {
    const q = (rawQ || '').trim().toLowerCase();
    if (!q) return true;
    const hay = [m.name, m.id, m.org, m.arch, m.archFamily, m.weightFormat, m.kvArch, m.license, m.notes, ...(Array.isArray(m.tags) ? m.tags : [])].join(' ').toLowerCase();
    return hay.includes(q);
  }

  function getFilteredModels() {
    const f = UI.filters;
    return SIM_CACHE.filter(m => {
      const archStr = String(m.archFamily || m.arch || '');
      if (UI.searchMode === 'filter' && UI.searchQuery.trim() && !matchesQuery(m, UI.searchQuery)) return false;
      if (f.weights !== 'all' && m.weights !== f.weights) return false;
      if (f.format === 'binary-1bit' && m.weightFormat !== 'binary-1bit') return false;
      if (f.format === 'ternary-1.58' && m.weightFormat !== 'ternary-1.58') return false;
      if (f.format === 'low-bit' && m.weightFormat !== 'binary-1bit' && m.weightFormat !== 'ternary-1.58') return false;
      if (f.format === 'standard' && ((m.weightFormat === 'ternary-1.58' || m.weightFormat === 'binary-1bit') || m.weightFormat === 'binary-1bit')) return false;
      if (f.year === '2026+' && String(m.releaseDate || '') < '2026-01-01') return false;
      if (f.year === 'pre-2026' && (!m.releaseDate || String(m.releaseDate) >= '2026-01-01')) return false;
      if (f.arch === 'MoE' && !archStr.includes('MoE')) return false;
      if (f.arch === 'Dense' && !archStr.includes('Dense')) return false;
      if (f.arch === 'Ternary' && m.weightFormat !== 'ternary-1.58' && m.weightFormat !== 'binary-1bit') return false;
      if (f.tier !== 'all' && m.sim.tier !== f.tier) return false;
      if (f.conf === 'calibrated' && !m.sim.isEmpirical) return false;
      if (f.conf === 'MEASURED' && m.sim.confidence !== 'MEASURED') return false;
      if (f.orgs.length > 0 && !f.orgs.includes(m.org)) return false;
      return true;
    });
  }

  function getAxisVal(m, key) {
    if (key === 'releaseDate') return new Date(m.releaseDate + 'T12:00:00Z').getTime();
    if (key === 'footprintGiB') return m.sim.footprintGiB;
    if (key === 'kvGiB') return m.sim.kvGiB;
    if (key === 'decodeTps') return m.sim.decodeTps;
    if (key === 'prefillTps') return m.sim.prefillTps;
    if (key === 'intelPerGiB') return (m.intelligence.intelIndex != null && m.sim.footprintGiB && m.sim.footprintGiB > 0) ? +(m.intelligence.intelIndex / m.sim.footprintGiB).toFixed(2) : null;
    if (key === 'apiBlendedPerM') return (m.apiInputPerM != null && m.apiOutputPerM != null) ? +((m.apiInputPerM * 0.75) + (m.apiOutputPerM * 0.25)).toFixed(3) : null;
    if (m.intelligence && key in m.intelligence) return m.intelligence[key];
    return m[key];
  }

  function formatAxisVal(key, v) {
    if (v == null) return 'N/A';
    if (key === 'releaseDate') return new Date(v).toISOString().slice(0, 10);
    if (key === 'decodeTps' || key === 'prefillTps') return v + ' t/s';
    if (key === 'footprintGiB' || key === 'kvGiB') return v + ' GiB';
    if (key === 'apiBlendedPerM') return '$' + v + '/M';
    if (key === 'contextK') return v >= 1000 ? (v / 1000) + 'M' : v + 'K';
    if (key === 'totalParamsB' || key === 'activeParamsB') return v + 'B';
    return String(v);
  }

  function getDomain(key, models) {
    if (key === 'releaseDate') {
      const ts = models.map(m => new Date(m.releaseDate + 'T12:00:00Z').getTime()).filter(Boolean);
      const min = Math.min(...ts, new Date('2025-04-01').getTime());
      const max = Math.max(...ts, new Date('2026-12-28').getTime());
      return [min - 86400000 * 14, max + 86400000 * 14];
    }
    if (['intelIndex','reasoning','coding','agentic','math'].includes(key)) return [38, 100];
    if (key === 'elo') return [1120, 1540];
    const vals = models.map(m => getAxisVal(m, key)).filter(v => v != null && v > 0);
    if (!vals.length) return [1, 100];
    const minVal = Math.min(...vals) * 0.72;
    const maxVal = Math.max(...vals) * 1.42;
    return minVal === maxVal ? [minVal * 0.5, maxVal * 2] : [minVal, maxVal];
  }

  function getColor(m) {
    if (UI.colorBy === 'tier') return TIER_META[m.sim.tier]?.color || '#94a3b8';
    if (UI.colorBy === 'confidence') return CONF_META[m.sim.confidence]?.color || '#3b82f6';
    if (UI.colorBy === 'format') return m.weightFormat === 'binary-1bit' ? '#fb7185' : ((m.weightFormat === 'ternary-1.58' || m.weightFormat === 'binary-1bit') ? '#f59e0b' : (m.weights === 'closed' ? '#a78bfa' : '#22d3ee'));
    if (UI.colorBy === 'intel') {
      const s = m.intelligence.intelIndex;
      if (s == null) return '#64748b';
      return s >= 92 ? '#22d3ee' : s >= 85 ? '#10b981' : s >= 75 ? '#f59e0b' : '#f43f5e';
    }
    if (UI.colorBy === 'arch') return m.weightFormat === 'binary-1bit' ? '#fb7185' : ((m.weightFormat === 'ternary-1.58' || m.weightFormat === 'binary-1bit') ? '#f59e0b' : (String(m.archFamily || m.arch).includes('MoE') ? '#22d3ee' : '#10b981'));
    if (UI.colorBy === 'weights') return m.weights === 'open' ? '#10b981' : (m.weights === 'pending' ? '#f59e0b' : '#a78bfa');
    const orgs = Array.from(new Set(DB.models.map(x => x.org))).sort();
    return ORG_PALETTE[orgs.indexOf(m.org) % ORG_PALETTE.length];
  }

  function buildTooltipHTML(m) {
    const intel = m.intelligence;
    const dMark = m.verifiedIntelligence ? '' : '~';
    const xMeta = AXIS_META[UI.xAxis] || AXIS_META.decodeTps;
    const yMeta = AXIS_META[UI.yAxis] || AXIS_META.intelIndex;
    const zMeta = AXIS_META[UI.zAxis] || AXIS_META.footprintGiB;
    return `
      <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:2px;">
        <span style="font-weight:700;font-size:12px;">${esc(m.name)}</span>
        <span class="badge ${m.sim.confidence}">${CONF_META[m.sim.confidence].label}</span>
      </div>
      <div class="dim mono" style="font-size:10px;margin-bottom:5px;">
        ${esc(m.org)} · ${esc(m.archFamily)} · KV:${esc(m.kvArch)}
        ${m.weightFormat === 'binary-1bit' ? ' · <b style="color:#fda4af;">1b</b>' : ((m.weightFormat === 'ternary-1.58' || m.weightFormat === 'binary-1bit') ? ' · <b style="color:#fde68a;">1.58b</b>' : '')}
      </div>
      <div class="mono" style="font-size:10px;display:grid;grid-template-columns:1fr 1fr;gap:2px 8px;border-top:1px solid var(--border);padding-top:4px;margin-bottom:4px;">
        <span>Intel: <b style="color:#22d3ee">${intel.intelIndex}</b></span>
        <span>Elo: <b style="color:#c4b5fd">${dMark}${intel.elo}</b></span>
        <span>Reason: <b style="color:#67e8f9">${dMark}${intel.reasoning}</b></span>
        <span>Coding: <b style="color:#6ee7b7">${dMark}${intel.coding}</b></span>
      </div>
      <div class="mono" style="font-size:10px;border-top:1px solid var(--border);padding-top:4px;">
        <div>X (${esc(xMeta.label.split('(')[0].trim())}): <b>${esc(formatAxisVal(UI.xAxis, getAxisVal(m, UI.xAxis)))}</b></div>
        <div>Y (${esc(yMeta.label.split('(')[0].trim())}): <b>${esc(formatAxisVal(UI.yAxis, getAxisVal(m, UI.yAxis)))}</b></div>
        ${UI.viewMode === '3d' ? `<div>Z (${esc(zMeta.label.split('(')[0].trim())}): <b>${esc(formatAxisVal(UI.zAxis, getAxisVal(m, UI.zAxis)))}</b></div>` : ''}
        ${UI.viewMode === '3d' && window.LLMCube3D?.getOverlaps ? (() => { const ov = window.LLMCube3D.getOverlaps(m.id); return ov.length > 1 ? `<div style="margin-top:2px;color:#38bdf8;font-size:9.5px;">${ov.length} stacked models here — see top-left picker</div>` : ''; })() : ''}
        <div style="margin-top:3px;color:${TIER_META[m.sim.tier].color};font-weight:700;">
          ${m.sim.decodeTps ? `${m.sim.decodeTps} t/s · ${m.sim.footprintGiB}G (${m.sim.kvGiB}G KV) · ${TIER_META[m.sim.tier].short}` : 'API-Only'}
        </div>
      </div>`;
  }

  // ---------- 5. CONTROLS RENDER ----------
  function renderControls() {
    $('hdr-pill').textContent = `v${DB.meta.schemaVersion} · ${DB.models.length} Models · ${DB.meta.lastUpdated}`;

    // Grouped Hardware Presets
    const groups = new Map();
    for (const h of DB.hardwareProfiles) {
      const cat = h.category || 'Custom';
      if (!groups.has(cat)) groups.set(cat, []);
      groups.get(cat).push(h);
    }
    $('ctrl-hw').innerHTML = Array.from(groups.entries()).map(([cat, list]) =>
      `<optgroup label="${esc(cat)}">${list.map(h =>
        `<option value="${esc(h.id)}" ${h.id === DB.activeHardwareId ? 'selected' : ''}>${esc(h.name)}</option>`
      ).join('')}</optgroup>`
    ).join('');

    $('ctrl-engine').innerHTML = DB.engineProfiles.map(e =>
      `<option value="${esc(e.id)}" ${e.id === DB.activeEngineId ? 'selected' : ''}>${esc(e.name)}</option>`
    ).join('');

    const qStd = DB.quantProfiles.filter(q => q.format !== 'ternary-1.58' && q.format !== 'binary-1bit');
    const qTer = DB.quantProfiles.filter(q => q.format === 'ternary-1.58' || q.format === 'binary-1bit');
    $('ctrl-quant').innerHTML =
      `<optgroup label="Standard GGUF / FP">${qStd.map(q => `<option value="${esc(q.id)}" ${q.id === DB.activeQuantId ? 'selected' : ''}>${esc(q.name)} (${q.bpw}b)</option>`).join('')}</optgroup>` +
      `<optgroup label="Ternary 1.58-bit Native">${qTer.map(q => `<option value="${esc(q.id)}" ${q.id === DB.activeQuantId ? 'selected' : ''}>${esc(q.name)} (${q.bpw}b)</option>`).join('')}</optgroup>`;

    document.querySelectorAll('#ctrl-ctx button').forEach(b => b.classList.toggle('active', Number(b.dataset.ctx) === DB.activeCtxTokens));
    document.querySelectorAll('#ctrl-view-mode button').forEach(b => b.classList.toggle('active', b.dataset.vmode === UI.viewMode));

    $('viewport-wrap').classList.toggle('mode-3d', UI.viewMode === '3d');
    $('z-axis-wrap').style.opacity = UI.viewMode === '3d' ? '1' : '0.55';

    const mtpBtn = $('ctrl-mtp');
    mtpBtn.textContent = `MTP: ${DB.activeMtpEnabled ? 'ON' : 'OFF'}`;
    mtpBtn.classList.toggle('success', DB.activeMtpEnabled);

    const loraBtn = $('ctrl-lora');
    loraBtn.textContent = `LoRA: ${DB.activeLoraEnabled ? 'ON' : 'OFF'}`;
    loraBtn.classList.toggle('active', DB.activeLoraEnabled);

    const hw = getActiveHW();
    const gpus = hw.gpus || [];
    const usableVramGiB = (gpus.reduce((s, g) => s + Math.max(512, (g.usableVramMiB || g.vramMiB) - Math.max(g.reserveMiB || 0, DB.testingParams.cudaGraphReserveMiB)), 0) / 1024).toFixed(1);
    $('rig-summary-pill').innerHTML = gpus.length
      ? `<b>${usableVramGiB}G</b> ${hw.unifiedMemory ? 'Unified' : 'VRAM'} (${gpus.length} GPU) · <b>${hw.ramGiB}G</b> RAM · <b>${hw.nvmeReadGBs}</b> GB/s`
      : `<b>CPU-Only</b> (${hw.cpuCores || 8}c) · <b>${hw.ramGiB}G</b> RAM @ ${hw.ramBandwidthGBs} GB/s`;

    $('compare-count').textContent = UI.pinnedIds.length;
    const fc = (UI.filters.weights !== 'all' ? 1 : 0) + (UI.filters.format !== 'all' ? 1 : 0) + (UI.filters.arch !== 'all' ? 1 : 0) + (UI.filters.tier !== 'all' ? 1 : 0) + (UI.filters.conf !== 'all' ? 1 : 0) + (UI.filters.year && UI.filters.year !== 'all' ? 1 : 0) + (UI.filters.orgs.length ? 1 : 0);
    const railBtn = $('btn-toggle-rail');
    railBtn.textContent = fc ? `Controls (${fc})` : 'Controls';
    railBtn.classList.toggle('active', UI.railOpen);
    $('control-rail').classList.toggle('collapsed', !UI.railOpen);
    syncBackdrop();

    $('axis-x').value = UI.xAxis;
    $('axis-y').value = UI.yAxis;
    $('axis-z').value = UI.zAxis;

    renderOrgChips();
  }

  function renderOrgChips() {
    const orgs = Array.from(new Set(DB.models.map(m => m.org))).sort();
    $('org-chips').innerHTML = orgs.map(org => {
      const active = UI.filters.orgs.includes(org);
      return `<button class="chip ${active ? 'active' : ''}" data-org="${esc(org)}">${esc(org)}</button>`;
    }).join('');
    $('org-chips').querySelectorAll('[data-org]').forEach(btn => {
      btn.onclick = () => {
        const o = btn.dataset.org;
        UI.filters.orgs = UI.filters.orgs.includes(o) ? UI.filters.orgs.filter(x => x !== o) : [...UI.filters.orgs, o];
        renderControls(); renderActiveChart();
      };
    });
  }

  // ---------- 6. DUAL 2D / 3D CHART DISPATCH ----------
  function renderLegend() {
    if (UI.colorBy === 'tier') {
      $('chart-legend').innerHTML = Object.entries(TIER_META).map(([, v]) =>
        `<span><span class="legend-dot" style="background:${v.color}"></span>${v.short}</span>`
      ).join('') + `<span class="muted">· ● Open ▲ 1.58b ◆ API ◎ Measured</span>`;
    } else if (UI.colorBy === 'confidence') {
      $('chart-legend').innerHTML = Object.entries(CONF_META).map(([, v]) =>
        `<span><span class="legend-dot" style="background:${v.color}"></span>${v.label}</span>`
      ).join('') + `<span class="muted">· ● Open ▲ 1.58b ◆ API</span>`;
    } else if (UI.colorBy === 'format') {
      $('chart-legend').innerHTML = `
        <span><span class="legend-dot" style="background:#22d3ee"></span>FP16 / GGUF Open</span>
        <span><span class="legend-dot" style="background:#f59e0b"></span>Ternary 1.58-bit</span>
        <span><span class="legend-dot" style="background:#a78bfa"></span>Closed API</span>`;
    } else if (UI.colorBy === 'intel') {
      $('chart-legend').innerHTML = `
        <span><span class="legend-dot" style="background:#22d3ee"></span>92+ Frontier</span>
        <span><span class="legend-dot" style="background:#10b981"></span>85-91 Strong</span>
        <span><span class="legend-dot" style="background:#f59e0b"></span>75-84 Mid</span>
        <span><span class="legend-dot" style="background:#f43f5e"></span>&lt;75 Compact</span>`;
    } else {
      $('chart-legend').innerHTML = `<span class="dim mono">Color: ${UI.colorBy.toUpperCase()} · ● Open ▲ 1.58b ◆ API</span>`;
    }
  }

  function renderActiveChart() {
    renderLegend();
    const sharedCtx = {
      wrap: $('viewport-wrap'), svg: $('chart-svg'), canvas: $('cube-canvas'), tip: $('chart-tooltip'),
      UI, DB, simCache: SIM_CACHE, filtered: getFilteredModels(), hw: getActiveHW(),
      AXIS_META, TIER_META, CONF_META,
      getAxisVal, formatAxisVal, getDomain, getColor, matchesQuery, esc, buildTooltipHTML,
      onSelectModel: (id) => { UI.selectedModelId = id; renderActiveChart(); renderInspector(); }
    };
    const res = UI.viewMode === '3d'
      ? window.LLMCube3D.render3D(sharedCtx)
      : window.LLMChart2D.render2D(sharedCtx);
    $('chart-stats').textContent = `${res.plotted} plotted` + (res.paretoCount ? ` · ${res.paretoCount} Pareto` : '') + (res.hidden ? ` · ${res.hidden} hidden` : '');
  }

  // ---------- 7. UNIFORM INSPECTOR (CONTEXT CURVE + TCO + OPERATIONAL PARITY) ----------
  function renderContextCurveSVG(model) {
    const pts = CTX_STOPS.map(c => ({ ctx: c, sim: window.LLMPhysics.simulateModel(DB, model, { ctxTokens: c }) }));
    const W = 310, H = 76, padL = 30, padR = 12, padT = 10, padB = 18;
    const pw = W - padL - padR, ph = H - padT - padB;
    const speeds = pts.map(p => p.sim.decodeTps || 0.1);
    const maxS = Math.max(20, ...speeds) * 1.15;
    const coords = pts.map((p, i) => ({ ...p, x: padL + (i / (pts.length - 1)) * pw, y: padT + (1 - Math.min(1, (p.sim.decodeTps || 0) / maxS)) * ph }));
    const interY = padT + (1 - Math.min(1, DB.testingParams.interactiveMinTps / maxS)) * ph;

    return `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}" style="display:block;background:#070b12;border:1px solid #1e293b;border-radius:6px;">
      <line x1="${padL}" y1="${interY.toFixed(1)}" x2="${W - padR}" y2="${interY.toFixed(1)}" stroke="#10b981" stroke-dasharray="3 3" opacity="0.5"/>
      <text x="${padL - 4}" y="${padT + 6}" text-anchor="end" fill="#64748b" font-size="8.5" font-family="monospace">${Math.round(maxS)}</text>
      <text x="${padL - 4}" y="${padT + ph}" text-anchor="end" fill="#64748b" font-size="8.5" font-family="monospace">0</text>
      <polyline points="${coords.map(c => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(' ')}" fill="none" stroke="#22d3ee" stroke-width="1.8"/>
      ${coords.map(c => {
        const active = c.ctx === DB.activeCtxTokens;
        const col = TIER_META[c.sim.tier].color;
        return `<g class="ctx-dot" data-jump-ctx="${c.ctx}" style="cursor:pointer;">
          ${c.sim.confidence === 'MEASURED' ? `<circle cx="${c.x.toFixed(1)}" cy="${c.y.toFixed(1)}" r="6" fill="none" stroke="#10b981" stroke-width="1.2"/>` : ''}
          <circle cx="${c.x.toFixed(1)}" cy="${c.y.toFixed(1)}" r="${active ? 4.5 : 3.2}" fill="${col}" stroke="${active ? '#ffffff' : '#070b12'}" stroke-width="${active ? 1.6 : 1}"/>
          <text x="${c.x.toFixed(1)}" y="${H - 4}" text-anchor="middle" fill="${active ? '#ffffff' : '#8b9cb5'}" font-size="8.5" font-family="monospace" font-weight="${active ? '700' : '400'}">${fmtCtx(c.ctx)}</text>
          <title>${fmtCtx(c.ctx)}: ${c.sim.decodeTps} t/s (${c.sim.confidence}, ${c.sim.footprintGiB} GiB)</title>
        </g>`;
      }).join('')}
    </svg>`;
  }

  function findOptimalQuant(model) {
    const isBin = model.weightFormat === 'binary-1bit';
    const isTer = model.weightFormat === 'ternary-1.58';
    const pool = DB.quantProfiles.filter(q => isBin ? q.format === 'binary-1bit' : (isTer ? q.format === 'ternary-1.58' : (q.format !== 'ternary-1.58' && q.format !== 'binary-1bit'))).sort((a, b) => b.quality - a.quality);
    let bestVram = null, bestFast = null;
    for (const q of pool) {
      const s = window.LLMPhysics.simulateModel(DB, model, { quant: q });
      if (!bestVram && s.tier === 'T1_VRAM') bestVram = { q, s };
      if (!bestFast && s.decodeTps >= DB.testingParams.interactiveMinTps) bestFast = { q, s };
    }
    return bestVram || bestFast;
  }

  function renderInspector() {
    const panel = $('inspector');
    const m = SIM_CACHE.find(x => x.id === UI.selectedModelId);
    if (!m) { panel.classList.remove('open'); syncBackdrop(); return; }
    panel.classList.add('open');
    if (window.innerWidth <= 1180 && UI.railOpen) { UI.railOpen = false; $('control-rail').classList.add('collapsed'); $('btn-toggle-rail').classList.remove('active'); }
    syncBackdrop();

    const s = m.sim;
    const isPinned = UI.pinnedIds.includes(m.id);
    const hw = getActiveHW();
    const dPrefix = m.verifiedIntelligence ? '' : '~';
    const attn = m.attention || {};
    const op = m.operational || {};

    let memHtml = '';
    if (s.runnable) {
      const gpuParts = (s.gpuAllocs || []).filter(a => a.usedGiB > 0.05);
      const tot = Math.max(0.1, gpuParts.reduce((sum, a) => sum + a.usedGiB, 0) + s.ramGiB + s.nvmeGiB);
      const opt = findOptimalQuant(m);
      const tco = window.LLMPhysics.computeTcoComparison(DB, m, s);

      memHtml = `
        <div class="card">
          <div class="card-title">
            <span>${esc(hw.name)}</span>
            <span class="badge ${s.confidence}">${CONF_META[s.confidence].label}</span>
          </div>
          <p style="font-size:11px;margin-bottom:8px;color:#cbd5e1;">${esc(s.explanation)}</p>
          <div class="kpi-grid" style="margin-bottom:8px;">
            <div class="kpi"><div class="k">Decode</div><div class="v" style="color:var(--emerald)">${s.decodeTps} t/s</div></div>
            <div class="kpi"><div class="k">Prefill</div><div class="v" style="color:var(--cyan)">${s.prefillTps} t/s</div></div>
            <div class="kpi"><div class="k">Footprint</div><div class="v" style="color:var(--amber)">${s.footprintGiB} GiB</div></div>
            <div class="kpi"><div class="k">Weights</div><div class="v">${s.weightsGiB} GiB</div></div>
            <div class="kpi"><div class="k">KV (${esc(m.kvArch)})</div><div class="v">${s.kvGiB} GiB</div></div>
            <div class="kpi"><div class="k">Topology</div><div class="v" style="font-size:10px;">${esc(s.topology)}</div></div>
          </div>

          <div style="font-size:9.5px;color:var(--text-muted);margin-bottom:3px;" class="mono">CONTEXT SCALING (CLICK NODE)</div>
          ${renderContextCurveSVG(m)}

          ${opt && opt.q.id !== DB.activeQuantId ? `
            <div class="advisor-box" style="margin-top:8px;">
              <div><b style="color:#6ee7b7;">Quant Advisor:</b> <span class="mono">${esc(opt.q.name)}</span> (${opt.s.decodeTps} t/s · ${TIER_META[opt.s.tier].short})</div>
              <button class="sm success" id="btn-apply-opt-quant" data-qid="${esc(opt.q.id)}">Apply</button>
            </div>
          ` : ''}

          <div style="font-size:9.5px;color:var(--text-muted);margin-top:8px;margin-bottom:3px;" class="mono">MEMORY PLACEMENT</div>
          <div class="mem-bar">
            ${gpuParts.map((a, idx) => `<div style="width:${(a.usedGiB/tot)*100}%;background:${GPU_COLORS[idx % GPU_COLORS.length]}" title="${esc(a.gpu.id)}: ${a.usedGiB} GiB"></div>`).join('')}
            ${s.ramGiB > 0 ? `<div style="width:${(s.ramGiB/tot)*100}%;background:#f59e0b" title="RAM: ${s.ramGiB} GiB"></div>` : ''}
            ${s.nvmeGiB > 0 ? `<div style="width:${(s.nvmeGiB/tot)*100}%;background:#f43f5e" title="NVMe: ${s.nvmeGiB} GiB"></div>` : ''}
          </div>
          <div class="mem-legend">
            ${gpuParts.map((a, idx) => `<span><span class="legend-dot" style="background:${GPU_COLORS[idx % GPU_COLORS.length]}"></span>${esc(a.gpu.id)}: ${a.usedGiB}G</span>`).join('')}
            <span><span class="legend-dot" style="background:#f59e0b"></span>RAM: ${s.ramGiB}G</span>
            <span><span class="legend-dot" style="background:#f43f5e"></span>NVMe: ${s.nvmeGiB}G</span>
          </div>

          ${s.warnings.map(w => `<div class="warn-box" style="margin-top:7px;">${esc(w)}</div>`).join('')}
          ${s.command ? `
            <div style="display:flex;justify-content:space-between;align-items:center;margin-top:8px;margin-bottom:3px;">
              <span class="mono muted" style="font-size:9.5px;">PORTABLE LAUNCH COMMAND</span>
              <button class="primary sm" id="btn-copy-cmd">Copy</button>
            </div>
            <div class="cmd-box">${esc(s.command)}</div>
          ` : ''}
        </div>

        <div class="card">
          <div class="card-title">
            <span>Local vs. Cloud Break-Even TCO</span>
            <span class="mono dim">${tco.dailyTokensM}M tok/day</span>
          </div>
          <div style="display:flex;align-items:center;gap:8px;margin-bottom:7px;">
            <span class="mono muted" style="font-size:10px;">Usage:</span>
            <input type="range" id="tco-daily-slider" min="0.1" max="5" step="0.1" value="${tco.dailyTokensM}" style="flex:1;">
            <span class="mono" style="font-size:10px;">$${DB.testingParams.electricityUsdPerKwh}/kWh</span>
          </div>
          <div class="kpi-grid">
            <div class="kpi"><div class="k">Cloud / Mo</div><div class="v" style="color:var(--violet)">$${tco.monthlyApiUsd}</div></div>
            <div class="kpi"><div class="k">Power / Mo</div><div class="v" style="color:var(--emerald)">$${tco.monthlyElecUsd}</div></div>
            <div class="kpi"><div class="k">Break-Even</div><div class="v" style="color:var(--cyan)">${tco.breakEvenMonths ? tco.breakEvenMonths + ' mo' : 'N/A'}</div></div>
          </div>
          <div class="muted mono" style="font-size:9.5px;margin-top:5px;">vs. ${esc(tco.refName)} ($${tco.blendedPerM}/1M blended) · Rig est. $${tco.rigCostUsd}</div>
        </div>
      `;
    } else {
      memHtml = `<div class="card">
        <div class="card-title"><span>Cloud API Profile</span><span class="badge T5_CLOSED">API-ONLY</span></div>
        <div class="kpi-grid">
          <div class="kpi"><div class="k">Input $/1M</div><div class="v">${m.apiInputPerM != null ? '$' + m.apiInputPerM : 'N/A'}</div></div>
          <div class="kpi"><div class="k">Output $/1M</div><div class="v">${m.apiOutputPerM != null ? '$' + m.apiOutputPerM : 'N/A'}</div></div>
          <div class="kpi"><div class="k">Context</div><div class="v">${m.contextK >= 1000 ? (m.contextK/1000)+'M' : m.contextK+'K'}</div></div>
        </div>
      </div>`;
    }

    panel.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:start;gap:8px;">
        <div>
          <div style="font-size:14.5px;font-weight:700;line-height:1.25;">${esc(m.name)}</div>
          <div class="mono muted" style="font-size:10.5px;">${esc(m.org)} · ${m.releaseDate} · ${esc(m.license)}</div>
        </div>
        <button id="btn-close-insp" class="sm" title="Close (Esc)">×</button>
      </div>
      <div style="display:flex;gap:5px;flex-wrap:wrap;">
        <span class="badge ${s.tier}">${TIER_META[s.tier].label}</span>
        <span class="badge subtle">${esc(m.archFamily || m.arch)}</span>
        ${m.weightFormat === 'binary-1bit' ? `<span class="badge TERNARY" style="border-color:#fb7185;color:#fecdd3;background:rgba(251,113,133,0.16);">Binary 1-bit</span>` : ((m.weightFormat === 'ternary-1.58' || m.weightFormat === 'binary-1bit') ? `<span class="badge TERNARY">Ternary 1.58-bit</span>` : '')}
        <span class="badge subtle">KV: ${esc(m.kvArch)}</span>
        ${m.hasMtp ? `<span class="badge MEASURED">MTP/Draft</span>` : ''}
      </div>
      <div class="kpi-grid">
        <div class="kpi"><div class="k">Intel Index</div><div class="v" style="color:var(--cyan)">${m.intelligence.intelIndex ?? '—'}</div></div>
        <div class="kpi"><div class="k">Arena Elo</div><div class="v" style="color:var(--violet)">${m.intelligence.elo != null ? dPrefix + m.intelligence.elo : '—'}</div></div>
        <div class="kpi"><div class="k">Total / Act</div><div class="v">${m.totalParamsB ? `${m.totalParamsB}B/${m.activeParamsB}B` : 'Closed'}</div></div>
      </div>

      <div class="card">
        <div class="card-title">
          <span>Intelligence Profile</span>
          <span class="badge ${m.verifiedIntelligence ? 'MEASURED' : 'subtle'}">${esc(m.intelligence.evidenceTier || 'estimate')} · ${esc(m.intelligence.dataCoverage || '—')}${m.intelligence.reasoningTier ? ' · ' + esc(m.intelligence.reasoningTier) : ''}</span>
        </div>
        <div class="muted mono" style="font-size:9.5px;margin-bottom:6px;">${esc(m.intelligence.source || (m.verifiedIntelligence ? 'VERIFIED' : 'Unverified'))}</div>
        <div class="intel-bars">
          ${[['Reasoning', m.intelligence.reasoning, '#22d3ee'],['Coding', m.intelligence.coding, '#10b981'],['Agentic', m.intelligence.agentic, '#f59e0b'],['Math', m.intelligence.math, '#a78bfa']].map(([lbl, val, col]) => `
            <div class="intel-bar-row">
              <span class="dim">${lbl}</span>
              <div class="intel-bar-track"><div class="intel-bar-fill" style="width:${val != null ? val : 0}%;background:${val != null ? col : '#334155'};"></div></div>
              <span style="text-align:right;font-weight:700;color:${val != null ? col : '#64748b'}">${val != null ? dPrefix + val : 'N/A'}</span>
            </div>
          `).join('')}
        </div>
        ${m.intelligence.externalMetrics ? `<div class="muted mono" style="font-size:9.2px;margin-top:6px;line-height:1.35;">Raw external (separate scale): ${esc(Object.entries(m.intelligence.externalMetrics).filter(([k]) => !k.toLowerCase().includes('note')).map(([k, v]) => k + '=' + v).join(' · '))}</div>` : ''}
      </div>

      <div class="card">
        <div class="card-title">
          <span>Uniform Architecture &amp; Operations</span>
          <span class="badge subtle">${attn.kvVerified ? 'KV VERIFIED' : 'KV ESTIMATED'}</span>
        </div>
        <div class="op-list mono">
          <div class="op-row"><span class="muted">Geometry</span><span>${attn.nLayers ? `${attn.nLayers}L · ${attn.nKvHeads} KVh · d${attn.headDim}` : 'Undisclosed'}</span></div>
          <div class="op-row"><span class="muted">KV @ 128K q8</span><span>${attn.kvGiBPer128kQ8 != null ? attn.kvGiBPer128kQ8 + ' GiB' : 'Cloud'}</span></div>
          <div class="op-row"><span class="muted">Rec. Quants</span><span>${(op.recommendedQuants || []).slice(0, 3).join(', ') || 'API'}</span></div>
          <div class="op-row"><span class="muted">Zero-Swap Floor</span><span>${op.minZeroSwapGiB ? op.minZeroSwapGiB + ' GiB' : 'Cloud'}</span></div>
          ${m.nExpertsTotal ? `<div class="op-row"><span class="muted">MoE Experts</span><span>${m.nExpertsActive} / ${m.nExpertsTotal} per token</span></div>` : ''}
        </div>
        ${op.deepRecallNotes ? `<div style="margin-top:6px;font-size:10.5px;color:#cbd5e1;"><b>Recall:</b> ${esc(op.deepRecallNotes)}</div>` : ''}
        ${op.knownGotchas ? `<div style="margin-top:4px;font-size:10.5px;color:#fcd34d;"><b>Notes:</b> ${esc(op.knownGotchas)}</div>` : ''}
      </div>

      ${memHtml}

      <div style="display:flex;gap:6px;flex-wrap:wrap;">
        <button id="btn-pin-model" class="sm ${isPinned ? 'active' : ''}">${isPinned ? 'Pinned' : 'Pin Compare'}</button>
        <button id="btn-edit-model" class="sm">Edit Model</button>
        ${s.runnable ? `<button class="sm success" id="btn-add-cal-quick">+ Calibrate / Submit</button>` : ''}
      </div>
    `;

    $('btn-close-insp').onclick = () => { UI.selectedModelId = null; renderInspector(); renderActiveChart(); };
    if ($('btn-copy-cmd')) $('btn-copy-cmd').onclick = () => copyText(s.command);
    if ($('btn-apply-opt-quant')) $('btn-apply-opt-quant').onclick = (e) => {
      DB.activeQuantId = e.target.dataset.qid; saveDB(); fullRefresh(); showToast('Applied quant ' + DB.activeQuantId);
    };
    if ($('tco-daily-slider')) $('tco-daily-slider').oninput = (e) => {
      DB.testingParams.dailyTokensM = Number(e.target.value); saveDB(); renderInspector();
    };
    panel.querySelectorAll('.ctx-dot').forEach(el => {
      el.onclick = () => { DB.activeCtxTokens = Number(el.dataset.jumpCtx); saveDB(); fullRefresh(); };
    });
    $('btn-pin-model').onclick = () => {
      if (UI.pinnedIds.includes(m.id)) UI.pinnedIds = UI.pinnedIds.filter(x => x !== m.id);
      else UI.pinnedIds = [...UI.pinnedIds.slice(-2), m.id];
      renderControls(); renderInspector();
    };
    $('btn-edit-model').onclick = () => openModelEditor(m);
    if ($('btn-add-cal-quick')) $('btn-add-cal-quick').onclick = () => openCalibrationEditor({
      id: `cal-${m.id}-${DB.activeCtxTokens}-${DB.activeEngineId}`,
      hardwareId: DB.activeHardwareId, modelId: m.id, engineId: DB.activeEngineId,
      quantId: DB.activeQuantId, ctxTokens: DB.activeCtxTokens,
      ppTps: s.prefillTps, tgTps: s.decodeTps, vmSwapMiB: 0, freeRamGiB: 20,
      kvType: DB.activeCtxTokens >= 524288 ? 'q4_0' : 'q8_0', topology: s.topology,
      ncmoe: s.ncmoe, moeCacheMiB: s.moeCacheMiB, kvHostMiB: s.kvHostMiB, mtp: DB.activeMtpEnabled,
      note: 'User measured benchmark'
    });
  }

  // ---------- 8. OS-AWARE HARDWARE AUTO-DETECT & PROBE MODAL ----------
  async function openHardwareDetectModal() {
    const det = await window.LLMHardwareDetect.detectBrowserHardware(DB);
    let selectedOs = det.os === 'android' ? 'linux' : det.os;

    const renderBody = () => {
      const cmd = window.LLMHardwareDetect.getOsProbeCommand(selectedOs);
      return `
        <div class="card">
          <div class="card-title">
            <span>Layer 1: Instant Browser Detection (${esc(det.detectMethod)})</span>
            <span class="badge MEASURED">OS: ${esc(det.os.toUpperCase())}</span>
          </div>
          <div class="op-list mono" style="margin-bottom:8px;">
            <div class="op-row"><span class="muted">Raw Adapter</span><span style="max-width:440px;overflow:hidden;text-overflow:ellipsis;">${esc(det.rawGpuStr || 'None exposed (CPU fallback)')}</span></div>
            <div class="op-row"><span class="muted">Matched Profile</span><span style="color:var(--emerald);font-weight:700;">${esc(det.rig.name)}</span></div>
            <div class="op-row"><span class="muted">Estimated Specs</span><span>${det.rig.gpus.length ? `${Math.round(det.rig.gpus[0].vramMiB/1024)}G VRAM (${det.rig.gpus[0].bandwidthGBs} GB/s)` : 'CPU-Only'} · ~${det.rig.ramGiB}G RAM · ${det.rig.cpuCores}c</span></div>
          </div>
          <div class="warn-box" style="margin-bottom:8px;">${esc(det.note)}</div>
          <button class="success sm" id="btn-apply-browser-rig">Apply Browser-Detected Rig Now</button>
        </div>

        <div class="card">
          <div class="card-title">
            <span>Layer 2: Exact Multi-GPU / PCIe / RAM Probe</span>
            <div style="display:flex;gap:4px;">
              <button class="sm ${selectedOs==='linux'?'active':''}" data-probe-os="linux">Linux</button>
              <button class="sm ${selectedOs==='windows'?'active':''}" data-probe-os="windows">Windows</button>
              <button class="sm ${selectedOs==='macos'?'active':''}" data-probe-os="macos">macOS</button>
            </div>
          </div>
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
            <span class="mono muted" style="font-size:10px;">RUN THIS ONE-LINE COMMAND IN YOUR TERMINAL</span>
            <button class="sm primary" id="btn-copy-probe">Copy Command</button>
          </div>
          <div class="cmd-box" id="probe-cmd-box">${esc(cmd)}</div>
          <div class="field" style="margin-top:8px;">
            <label>PASTE JSON OUTPUT HERE</label>
            <textarea id="probe-json-paste" rows="4" class="mono" style="font-size:11px;" placeholder='{"os":"Linux","cpu":"...","ramGiB":32,"gpus":[...]}'></textarea>
          </div>
          <div style="margin-top:7px;"><button class="primary sm" id="btn-import-probe">Import Exact Rig</button></div>
        </div>
      `;
    };

    const mount = () => {
      openModal('Auto-Detect Local Hardware (OS-Aware)', renderBody(), `<button onclick="document.getElementById('modal-backdrop').classList.remove('open')">Close</button>`);
      $('modal-body').querySelectorAll('[data-probe-os]').forEach(b => {
        b.onclick = () => { selectedOs = b.dataset.probeOs; mount(); };
      });
      $('btn-apply-browser-rig').onclick = () => {
        const idx = DB.hardwareProfiles.findIndex(h => h.id === det.rig.id);
        if (idx >= 0) DB.hardwareProfiles[idx] = det.rig; else DB.hardwareProfiles.unshift(det.rig);
        DB.activeHardwareId = det.rig.id;
        saveDB(); closeModal(); fullRefresh(); showToast('Applied browser-detected hardware');
      };
      $('btn-copy-probe').onclick = () => copyText(window.LLMHardwareDetect.getOsProbeCommand(selectedOs));
      $('btn-import-probe').onclick = () => {
        try {
          const rig = window.LLMHardwareDetect.parseHardwareProbeJSON($('probe-json-paste').value, DB);
          DB.hardwareProfiles.unshift(rig);
          DB.activeHardwareId = rig.id;
          saveDB(); closeModal(); fullRefresh(); showToast('Imported exact probed hardware!');
        } catch (e) { showToast('Probe JSON error: ' + e.message); }
      };
    };
    mount();
  }

  // ---------- 9. SIDE-BY-SIDE COMPARE MODAL ----------
  function openCompareModal() {
    const pinned = UI.pinnedIds.map(id => SIM_CACHE.find(m => m.id === id)).filter(Boolean);
    if (!pinned.length) {
      openModal('Side-by-Side Comparison', `<div class="dim">Click any model and press <b>Pin Compare</b> to compare up to 3 models.</div>`, `<button onclick="document.getElementById('modal-backdrop').classList.remove('open')">Close</button>`);
      return;
    }
    const curveColors = ['#22d3ee', '#10b981', '#f59e0b'];
    const W = 680, H = 148, padL = 42, padR = 16, padT = 14, padB = 24;
    const pw = W - padL - padR, ph = H - padT - padB;
    const series = pinned.map((m, idx) => ({
      m, col: curveColors[idx % 3],
      pts: CTX_STOPS.map(c => ({ ctx: c, sim: window.LLMPhysics.simulateModel(DB, m, { ctxTokens: c }) }))
    }));
    const maxS = Math.max(20, ...series.flatMap(s => s.pts.map(p => p.sim.decodeTps || 0))) * 1.12;

    const svgCurve = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}" style="background:#070b12;border:1px solid #1e293b;border-radius:7px;">
      ${[0,0.25,0.5,0.75,1].map(f => {
        const y = padT + (1 - f) * ph;
        return `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#162033" stroke-dasharray="3 3"/><text x="${padL - 6}" y="${y + 3}" text-anchor="end" fill="#8b9cb5" font-size="9.5" font-family="monospace">${Math.round(f * maxS)}</text>`;
      }).join('')}
      ${CTX_STOPS.map((c, i) => `<text x="${padL + (i / (CTX_STOPS.length - 1)) * pw}" y="${H - 6}" text-anchor="middle" fill="#8b9cb5" font-size="9.5" font-family="monospace">${fmtCtx(c)}</text>`).join('')}
      ${series.map(s => {
        if (!s.m.sim.runnable) return '';
        const coords = s.pts.map((p, i) => ({ x: padL + (i / (CTX_STOPS.length - 1)) * pw, y: padT + (1 - Math.min(1, (p.sim.decodeTps || 0) / maxS)) * ph, p }));
        return `<polyline points="${coords.map(c => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(' ')}" fill="none" stroke="${s.col}" stroke-width="2.2"/>` +
          coords.map(c => `<circle cx="${c.x.toFixed(1)}" cy="${c.y.toFixed(1)}" r="3.5" fill="${s.col}"><title>${esc(s.m.name)} @ ${fmtCtx(c.p.ctx)}: ${c.p.sim.decodeTps} t/s</title></circle>`).join('');
      }).join('')}
    </svg>`;

    const tcos = pinned.map(m => m.sim.runnable ? window.LLMPhysics.computeTcoComparison(DB, m, m.sim) : null);
    const bodyHtml = `
      <div style="display:flex;gap:12px;flex-wrap:wrap;font-size:11px;" class="mono">
        ${series.map(s => `<span><span class="legend-dot" style="background:${s.col}"></span>${esc(s.m.name)}</span>`).join('')}
        <span class="muted" style="margin-left:auto;">Decode t/s vs Context on ${esc(getActiveHW().name)}</span>
      </div>
      ${svgCurve}
      <div style="overflow-x:auto;">
        <table>
          <thead><tr><th>Metric</th>${pinned.map(m => `<th>${esc(m.name)} <button class="sm danger" data-unpin-m="${esc(m.id)}" style="margin-left:4px;">×</button></th>`).join('')}</tr></thead>
          <tbody class="mono">
            <tr><td class="dim">Format / Arch / KV</td>${pinned.map(m => `<td>${m.weightFormat==='binary-1bit'?'1b':(m.weightFormat==='ternary-1.58'?'1.58b':'FP16')} · ${esc(m.archFamily)} · ${esc(m.kvArch)}</td>`).join('')}</tr>
            <tr><td class="dim">Total / Active</td>${pinned.map(m => `<td>${m.totalParamsB ? `${m.totalParamsB}B / ${m.activeParamsB}B` : 'Closed'}</td>`).join('')}</tr>
            <tr><td class="dim">Intel / Elo / Code</td>${pinned.map(m => `<td style="color:var(--cyan);">${m.intelligence.intelIndex ?? '—'} / ${m.intelligence.elo ?? '—'} / ${m.intelligence.coding ?? '—'}</td>`).join('')}</tr>
            <tr><td class="dim">Decode / Prefill</td>${pinned.map(m => `<td style="color:var(--emerald);font-weight:700;">${m.sim.decodeTps ? `${m.sim.decodeTps} / ${m.sim.prefillTps} t/s` : 'API-Only'}</td>`).join('')}</tr>
            <tr><td class="dim">Footprint (W + KV)</td>${pinned.map(m => `<td style="color:var(--amber);">${m.sim.footprintGiB ? `${m.sim.footprintGiB}G (${m.sim.weightsGiB}G + ${m.sim.kvGiB}G)` : '—'}</td>`).join('')}</tr>
            <tr><td class="dim">Est. TCO Break-Even</td>${tcos.map(t => `<td>${t && t.breakEvenMonths ? `${t.breakEvenMonths} mo ($${t.monthlyElecUsd}/mo elec)` : '—'}</td>`).join('')}</tr>
            <tr><td class="dim">Launch Command</td>${pinned.map(m => `<td>${m.sim.command ? `<button class="sm primary" data-copy-cid="${esc(m.id)}">Copy</button>` : '—'}</td>`).join('')}</tr>
          </tbody>
        </table>
      </div>`;
    openModal(`Side-by-Side Comparison (${pinned.length}/3)`, bodyHtml, `<button onclick="document.getElementById('modal-backdrop').classList.remove('open')">Close</button>`, true);
    $('modal-body').querySelectorAll('[data-unpin-m]').forEach(b => {
      b.onclick = () => { UI.pinnedIds = UI.pinnedIds.filter(id => id !== b.dataset.unpinM); renderControls(); renderInspector(); openCompareModal(); };
    });
    $('modal-body').querySelectorAll('[data-copy-cid]').forEach(b => {
      b.onclick = () => { const t = SIM_CACHE.find(x => x.id === b.dataset.copyCid); if (t?.sim.command) copyText(t.sim.command); };
    });
  }

  // ---------- 10. REGISTRY TABLE, EDITORS & WORKBENCH ----------
  function renderTable() {
    const gq = UI.searchQuery.trim().toLowerCase();
    let rows = SIM_CACHE.filter(m => (!gq || matchesQuery(m, gq)) && (UI.filters.weights === 'all' || m.weights === UI.filters.weights));
    const { key, dir } = UI.tableSort;
    rows.sort((a, b) => {
      const pick = (m) => {
        if (key === 'footprintGiB') return m.sim.footprintGiB ?? 99999;
        if (key === 'kvGiB') return m.sim.kvGiB ?? 99999;
        if (key === 'decodeTps') return m.sim.decodeTps ?? -1;
        if (key === 'tier') return m.sim.tier;
        if (key === 'confidence') return m.sim.confidence;
        if (key === 'apiBlendedPerM') return (m.apiInputPerM != null && m.apiOutputPerM != null) ? ((m.apiInputPerM * 0.75) + (m.apiOutputPerM * 0.25)) : 99999;
        if (m.intelligence && key in m.intelligence) return m.intelligence[key] ?? -1;
        return m[key] ?? -1;
      };
      const va = pick(a), vb = pick(b);
      return va < vb ? (dir === 'asc' ? -1 : 1) : va > vb ? (dir === 'asc' ? 1 : -1) : 0;
    });
    $('tbl-count').textContent = `${rows.length} / ${SIM_CACHE.length} models`;
    $('tbl-body').innerHTML = rows.map(m => `
      <tr data-row-id="${esc(m.id)}" class="${m.id === UI.selectedModelId ? 'row-focused' : ''}">
        <td style="font-weight:600;cursor:pointer;" data-inspect="${esc(m.id)}">${m.sim.confidence === 'MEASURED' ? '<span style="color:var(--emerald)">★ </span>' : ''}${esc(m.name)}</td>
        <td>${esc(m.org)}</td>
        <td class="mono dim">${m.releaseDate}</td>
        <td class="mono">${esc(m.archFamily)} ${m.weightFormat==='binary-1bit' ? '<span class="badge TERNARY" style="border-color:#fb7185;color:#fecdd3;background:rgba(251,113,133,0.16);">1b</span>' : (m.weightFormat==='ternary-1.58' ? '<span class="badge TERNARY">1.58b</span>' : `<span class="muted">(${esc(m.kvArch)})</span>`)}</td>
        <td class="mono">${m.totalParamsB ? `${m.totalParamsB}B / ${m.activeParamsB}B` : 'Closed'}</td>
        <td class="mono" style="color:var(--cyan);font-weight:700;">${m.intelligence.intelIndex ?? '—'}</td>
        <td class="mono" style="color:var(--emerald);">${m.intelligence.coding != null ? (m.verifiedIntelligence ? '' : '~') + m.intelligence.coding : '—'}</td>
        <td class="mono dim">${m.sim.kvGiB ? m.sim.kvGiB + 'G' : '—'}</td>
        <td class="mono" style="color:var(--amber);">${m.sim.footprintGiB ? m.sim.footprintGiB + 'G' : (m.apiInputPerM != null ? '$' + m.apiInputPerM + ' in' : '—')}</td>
        <td class="mono" style="color:var(--emerald);font-weight:700;">${m.sim.decodeTps ? m.sim.decodeTps + ' t/s' : (m.apiOutputPerM != null ? '$' + m.apiOutputPerM + ' out' : '—')}</td>
        <td><span class="badge ${m.sim.confidence}">${CONF_META[m.sim.confidence].label}</span></td>
        <td><span class="badge ${m.sim.tier}">${TIER_META[m.sim.tier].short}</span></td>
        <td><button class="sm" data-edit="${esc(m.id)}">Edit</button> <button class="sm danger" data-del="${esc(m.id)}">Del</button></td>
      </tr>
    `).join('');
    $('tbl-body').querySelectorAll('[data-inspect]').forEach(el => {
      el.onclick = () => { UI.selectedModelId = el.dataset.inspect; switchTab('chart'); renderInspector(); renderActiveChart(); };
    });
    $('tbl-body').querySelectorAll('[data-edit]').forEach(el => { el.onclick = () => openModelEditor(DB.models.find(x => x.id === el.dataset.edit)); });
    $('tbl-body').querySelectorAll('[data-del]').forEach(el => {
      el.onclick = () => { DB.models = DB.models.filter(x => x.id !== el.dataset.del); saveDB(); fullRefresh(); showToast('Model deleted'); };
    });
  }

  function openHFImportModal() {
    openModal('Import Hugging Face config.json', `
      <div class="field"><label>PASTE RAW HUGGING FACE CONFIG.JSON</label>
        <textarea id="hf-json-inp" rows="11" class="mono" style="font-size:11px;" placeholder='{ "architectures": ["Qwen3MoeForCausalLM"], "num_hidden_layers": 48, ... }'></textarea>
      </div>
    `, `<button onclick="document.getElementById('modal-backdrop').classList.remove('open')">Cancel</button><button class="primary" id="btn-run-hf-parse">Parse &amp; Open Editor</button>`);
    $('btn-run-hf-parse').onclick = () => {
      try {
        const model = window.LLMHFParser.parseHFConfigToModel(JSON.parse($('hf-json-inp').value));
        closeModal(); openModelEditor(model, true); showToast('Parsed HF config.json geometry');
      } catch (e) { showToast('Invalid JSON: ' + e.message); }
    };
  }

  function openModelEditor(model, forceNew = false) {
    const isNew = forceNew || !model;
    const m = ensureUniformModel(model || {
      id: 'model-' + Date.now(), name: '', org: '', releaseDate: new Date().toISOString().slice(0, 10),
      weights: 'open', license: 'Apache 2.0', arch: 'MoE', archFamily: 'MoE', weightFormat: 'fp16-bf16',
      totalParamsB: 70, activeParamsB: 10, contextK: 256, kvArch: 'gqa', linearOrSparseAttn: false, hasMtp: true, capabilityScore: 85, notes: ''
    });
    openModal(isNew ? 'Add / Import Model' : 'Edit Model: ' + m.name, `
      <div class="form-grid">
        <div class="field"><label>ID (slug)</label><input id="ed-id" type="text" value="${esc(m.id)}" ${isNew ? '' : 'readonly'}></div>
        <div class="field"><label>Name</label><input id="ed-name" type="text" value="${esc(m.name)}"></div>
        <div class="field"><label>Org</label><input id="ed-org" type="text" value="${esc(m.org)}"></div>
        <div class="field"><label>Release Date</label><input id="ed-date" type="date" value="${esc(m.releaseDate)}"></div>
        <div class="field"><label>Weights</label><select id="ed-weights">${['open','closed','pending'].map(w => `<option value="${w}" ${m.weights===w?'selected':''}>${w}</option>`).join('')}</select></div>
        <div class="field"><label>Weight Format</label><select id="ed-wfmt"><option value="fp16-bf16" ${m.weightFormat!=='ternary-1.58'&&m.weightFormat!=='binary-1bit'?'selected':''}>FP16 / BF16</option><option value="ternary-1.58" ${m.weightFormat==='ternary-1.58'?'selected':''}>Ternary 1.58-bit</option><option value="binary-1bit" ${m.weightFormat==='binary-1bit'?'selected':''}>Binary 1-bit</option></select></div>
        <div class="field"><label>Arch Family</label><select id="ed-archfam">${['Dense','MoE','Hybrid-MoE','Hybrid-Dense','Hybrid-Mamba','Ternary-Dense','Ternary-MoE'].map(a => `<option value="${a}" ${m.archFamily===a?'selected':''}>${a}</option>`).join('')}</select></div>
        <div class="field"><label>KV Arch</label><select id="ed-kvarch">${['gqa','swa-gqa','mla','csa2','hybrid-linear','hybrid-mamba','linear-sparse'].map(k => `<option value="${k}" ${m.kvArch===k?'selected':''}>${k}</option>`).join('')}</select></div>
        <div class="field"><label>Total Params (B)</label><input id="ed-tot" type="number" step="0.1" value="${m.totalParamsB ?? ''}"></div>
        <div class="field"><label>Active Params (B)</label><input id="ed-act" type="number" step="0.1" value="${m.activeParamsB ?? ''}"></div>
        <div class="field"><label>KV GiB @ 128K q8</label><input id="ed-kv128" type="number" step="0.01" value="${m.attention?.kvGiBPer128kQ8 ?? m.kvGiBPer128kQ8 ?? ''}"></div>
        <div class="field"><label>Context (K)</label><input id="ed-ctx" type="number" value="${m.contextK}"></div>
        <div class="field"><label>Intel Index</label><input id="ed-intel" type="number" placeholder="N/A" value="${m.intelligence.intelIndex ?? ''}"></div>
        <div class="field"><label>Arena Elo</label><input id="ed-elo" type="number" placeholder="N/A" value="${m.intelligence.elo ?? ''}"></div>
        <div class="field"><label>Reasoning</label><input id="ed-reason" type="number" placeholder="N/A" value="${m.intelligence.reasoning ?? ''}"></div>
        <div class="field"><label>Coding</label><input id="ed-code" type="number" placeholder="N/A" value="${m.intelligence.coding ?? ''}"></div>
        <div class="field"><label>Agentic</label><input id="ed-agent" type="number" placeholder="N/A" value="${m.intelligence.agentic ?? ''}"></div>
        <div class="field"><label>Math</label><input id="ed-math" type="number" placeholder="N/A" value="${m.intelligence.math ?? ''}"></div>
        <div class="field"><label>Native MTP</label><select id="ed-mtp"><option value="true" ${m.hasMtp?'selected':''}>Yes</option><option value="false" ${!m.hasMtp?'selected':''}>No</option></select></div>
        <div class="field"><label>HF Repo</label><input id="ed-hf" type="text" value="${esc(m.hfRepo || '')}"></div>
      </div>
      <div class="field"><label>Notes</label><textarea id="ed-notes" rows="3">${esc(m.notes)}</textarea></div>
    `, `<button onclick="document.getElementById('modal-backdrop').classList.remove('open')">Cancel</button><button class="primary" id="btn-save-model">Save Model</button>`);

    $('btn-save-model').onclick = () => {
      const parseOptNum = (id) => { const raw = $(id).value.trim(); if (raw === '') return null; const n = Number(raw); return Number.isFinite(n) ? n : null; };
      const intelObj = {
        ...(m.intelligence || {}),
        intelIndex: parseOptNum('ed-intel'), elo: parseOptNum('ed-elo'),
        reasoning: parseOptNum('ed-reason'), coding: parseOptNum('ed-code'),
        agentic: parseOptNum('ed-agent'), math: parseOptNum('ed-math'),
        verified: true, source: 'User Edited', evidenceTier: 'user-edited'
      };
      intelObj.dataCoverage = `${[intelObj.reasoning, intelObj.coding, intelObj.agentic, intelObj.math, intelObj.elo].filter(v => v != null).length}/5`;
      const kvArch = $('ed-kvarch').value;
      const kv128 = $('ed-kv128').value === '' ? null : Number($('ed-kv128').value);
      const updated = ensureUniformModel({
        ...m,
        id: $('ed-id').value.trim() || m.id, name: $('ed-name').value.trim() || 'Unnamed',
        org: $('ed-org').value.trim() || 'Unknown', releaseDate: $('ed-date').value || '2026-12-24',
        weights: $('ed-weights').value, weightFormat: $('ed-wfmt').value,
        archFamily: $('ed-archfam').value, arch: $('ed-archfam').value, kvArch, kvGiBPer128kQ8: kv128,
        attention: { ...(m.attention || {}), kvArch, kvGiBPer128kQ8: kv128, kvVerified: kv128 != null },
        totalParamsB: $('ed-tot').value === '' ? null : Number($('ed-tot').value),
        activeParamsB: $('ed-act').value === '' ? null : Number($('ed-act').value),
        activeParamsDecodeB: $('ed-act').value === '' ? null : Number($('ed-act').value),
        contextK: Number($('ed-ctx').value) || 128,
        capabilityScore: intelObj.intelIndex, codingScore: intelObj.coding,
        intelligence: intelObj, verifiedIntelligence: true, _userEdited: true,
        linearOrSparseAttn: kvArch !== 'gqa', hasMtp: $('ed-mtp').value === 'true',
        hfRepo: $('ed-hf').value.trim() || null, notes: $('ed-notes').value.trim()
      });
      const idx = DB.models.findIndex(x => x.id === updated.id);
      if (idx >= 0) DB.models[idx] = updated; else DB.models.push(updated);
      saveDB(); closeModal(); fullRefresh(); showToast('Model saved');
    };
  }

  function renderWorkbench() {
    const hw = getActiveHW();
    $('wb-hw-editor').innerHTML = `
      <div class="form-grid" style="margin-bottom:9px;">
        <div class="field"><label>Rig Name</label><input id="hw-name" type="text" value="${esc(hw.name)}"></div>
        <div class="field"><label>RAM (GiB)</label><input id="hw-ram" type="number" value="${hw.ramGiB}"></div>
        <div class="field"><label>RAM BW (GB/s)</label><input id="hw-rambw" type="number" value="${hw.ramBandwidthGBs}"></div>
        <div class="field"><label>CPU Cores</label><input id="hw-cores" type="number" value="${hw.cpuCores || 8}"></div>
        <div class="field"><label>NVMe (GB/s)</label><input id="hw-nvme" type="number" step="0.1" value="${hw.nvmeReadGBs}"></div>
        <div class="field"><label>Est. Cost ($)</label><input id="hw-cost" type="number" value="${hw.estCostUsd || 1500}"></div>
        <div class="field"><label>Power (Watts)</label><input id="hw-watts" type="number" value="${hw.estPowerWatts || 300}"></div>
        <div class="field"><label>Unified Mem</label><select id="hw-uni"><option value="false" ${!hw.unifiedMemory?'selected':''}>Discrete</option><option value="true" ${hw.unifiedMemory?'selected':''}>Unified</option></select></div>
      </div>
      <div class="mono muted" style="font-size:10px;margin-bottom:5px;">GPUs (${(hw.gpus || []).length})</div>
      ${(hw.gpus || []).map((g, i) => `
        <div class="card" style="background:var(--bg);padding:8px;margin-bottom:6px;">
          <div class="form-grid">
            <div class="field"><label>ID</label><input data-gi="${i}" data-gk="id" type="text" value="${esc(g.id)}"></div>
            <div class="field"><label>Name</label><input data-gi="${i}" data-gk="name" type="text" value="${esc(g.name)}"></div>
            <div class="field"><label>Vendor</label><select data-gi="${i}" data-gk="vendor">${['nvidia','amd','apple','intel'].map(v => `<option value="${v}" ${g.vendor===v?'selected':''}>${v}</option>`).join('')}</select></div>
            <div class="field"><label>Usable MiB</label><input data-gi="${i}" data-gk="usableVramMiB" type="number" value="${g.usableVramMiB}"></div>
            <div class="field"><label>VRAM BW (GB/s)</label><input data-gi="${i}" data-gk="bandwidthGBs" type="number" value="${g.bandwidthGBs}"></div>
            <div class="field"><label>PCIe GB/s</label><input data-gi="${i}" data-gk="pcieBandwidthGBs" type="number" step="0.1" value="${g.pcieBandwidthGBs ?? 12.0}"></div>
          </div>
          <div style="margin-top:5px;text-align:right;"><button class="sm danger" data-del-gpu="${i}">Remove GPU</button></div>
        </div>
      `).join('')}
      <div style="display:flex;gap:6px;margin-top:8px;">
        <button class="sm primary" id="btn-save-hw">Save Active Rig</button>
        <button class="sm" id="btn-add-gpu">+ Add GPU</button>
      </div>`;

    $('btn-save-hw').onclick = () => {
      hw.name = $('hw-name').value; hw.ramGiB = Number($('hw-ram').value); hw.ramBandwidthGBs = Number($('hw-rambw').value);
      hw.cpuCores = Number($('hw-cores').value) || 8; hw.nvmeReadGBs = Number($('hw-nvme').value);
      hw.estCostUsd = Number($('hw-cost').value) || 1500; hw.estPowerWatts = Number($('hw-watts').value) || 300;
      hw.unifiedMemory = $('hw-uni').value === 'true';
      $('wb-hw-editor').querySelectorAll('[data-gi]').forEach(inp => {
        const g = hw.gpus[Number(inp.dataset.gi)];
        g[inp.dataset.gk] = inp.type === 'number' ? Number(inp.value) : inp.value;
      });
      saveDB(); fullRefresh(); showToast('Hardware profile saved');
    };
    $('btn-add-gpu').onclick = () => {
      if (!Array.isArray(hw.gpus)) hw.gpus = [];
      hw.gpus.push({ id: 'CUDA' + hw.gpus.length, name: 'Added GPU', vendor: 'nvidia', vramMiB: 16384, arch: 'sm_120', pcie: 'PCIe 4.0 x16', pcieBandwidthGBs: 24.0, bandwidthGBs: 500, usableVramMiB: 15000, reserveMiB: 256, hasDisplay: false, role: 'secondary' });
      saveDB(); fullRefresh();
    };
    $('wb-hw-editor').querySelectorAll('[data-del-gpu]').forEach(b => { b.onclick = () => { hw.gpus.splice(Number(b.dataset.delGpu), 1); saveDB(); fullRefresh(); }; });

    $('wb-params-grid').innerHTML = Object.entries(DB.testingParams).map(([k, v]) => `
      <div class="field"><label>${esc(k)}</label><input type="number" step="any" data-param="${esc(k)}" value="${v}"></div>
    `).join('');
    $('wb-params-grid').querySelectorAll('[data-param]').forEach(inp => {
      inp.onchange = () => { DB.testingParams[inp.dataset.param] = Number(inp.value); saveDB(); fullRefresh(); };
    });

    $('wb-quants-list').innerHTML = DB.quantProfiles.map(q => `
      <div style="display:flex;justify-content:space-between;align-items:center;padding:5px 0;border-bottom:1px solid var(--border);font-size:11.5px;" class="mono">
        <span><b>${esc(q.name)}</b> — ${q.bpw} bpw ${q.format==='binary-1bit' ? '<span class="badge TERNARY" style="border-color:#fb7185;color:#fecdd3;background:rgba(251,113,133,0.16);">1b</span>' : (q.format==='ternary-1.58' ? '<span class="badge TERNARY">1.58b</span>' : '')}</span>
        <div style="display:flex;gap:4px;"><button class="sm" data-edit-q="${esc(q.id)}">Edit</button><button class="sm danger" data-del-q="${esc(q.id)}">Del</button></div>
      </div>
    `).join('');
    $('wb-quants-list').querySelectorAll('[data-edit-q]').forEach(b => { b.onclick = () => openQuantEditor(DB.quantProfiles.find(x => x.id === b.dataset.editQ)); });
    $('wb-quants-list').querySelectorAll('[data-del-q]').forEach(b => {
      b.onclick = () => { if (DB.quantProfiles.length <= 1) return; DB.quantProfiles = DB.quantProfiles.filter(x => x.id !== b.dataset.delQ); saveDB(); fullRefresh(); };
    });

    $('wb-engines-list').innerHTML = DB.engineProfiles.map(e => `
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;padding:6px 0;border-bottom:1px solid var(--border);font-size:11.5px;">
        <div>
          <div style="font-weight:700;">${esc(e.name)} <span class="badge subtle">${esc(e.cmdStyle || 'llama')}</span></div>
          <div class="mono muted" style="font-size:10px;">Vendors:${(e.vendors||[]).join(',')} · Ternary:${e.supportsTernary?'Y':'N'} · mmap:${e.supportsMmapZeroSwap?'Y':'N'}</div>
        </div>
        <div style="display:flex;gap:4px;"><button class="sm" data-edit-eng="${esc(e.id)}">Edit</button><button class="sm danger" data-del-eng="${esc(e.id)}">Del</button></div>
      </div>
    `).join('');
    $('wb-engines-list').querySelectorAll('[data-edit-eng]').forEach(b => { b.onclick = () => openEngineEditor(DB.engineProfiles.find(x => x.id === b.dataset.editEng)); });
    $('wb-engines-list').querySelectorAll('[data-del-eng]').forEach(b => {
      b.onclick = () => { if (DB.engineProfiles.length <= 1) return; DB.engineProfiles = DB.engineProfiles.filter(x => x.id !== b.dataset.delEng); saveDB(); fullRefresh(); };
    });

    $('wb-cal-list').innerHTML = DB.calibrationAnchors.map(c => `
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;padding:6px 0;border-bottom:1px solid var(--border);font-size:11.5px;">
        <div>
          <span class="mono" style="color:var(--emerald);font-weight:700;">${esc(c.modelId)}</span>
          <span class="mono dim"> on ${esc(c.hardwareId)} @ ${fmtCtx(c.ctxTokens)} · ${esc(c.engineId)} · ${esc(c.quantId)} → </span>
          <span class="mono" style="color:var(--cyan);">${c.ppTps} pp / ${c.tgTps} tg</span>
        </div>
        <div style="display:flex;gap:4px;"><button class="sm" data-edit-cal="${esc(c.id)}">Edit</button><button class="sm danger" data-del-cal="${esc(c.id)}">Del</button></div>
      </div>
    `).join('');
    $('wb-cal-list').querySelectorAll('[data-edit-cal]').forEach(b => { b.onclick = () => openCalibrationEditor(DB.calibrationAnchors.find(x => x.id === b.dataset.editCal)); });
    $('wb-cal-list').querySelectorAll('[data-del-cal]').forEach(b => {
      b.onclick = () => { DB.calibrationAnchors = DB.calibrationAnchors.filter(x => x.id !== b.dataset.delCal); saveDB(); fullRefresh(); showToast('Anchor deleted'); };
    });
  }

  function openQuantEditor(q) {
    const isNew = !q;
    const item = q || { id: 'Q_CUSTOM_' + Date.now().toString().slice(-4), name: 'UD-Q4_K_XL', bpw: 4.5, quality: 0.98, format: 'standard' };
    openModal(isNew ? 'Add Quantization Profile' : 'Edit Quant: ' + item.name, `
      <div class="form-grid">
        <div class="field"><label>ID</label><input id="q-id" type="text" value="${esc(item.id)}" ${isNew ? '' : 'readonly'}></div>
        <div class="field"><label>Name</label><input id="q-name" type="text" value="${esc(item.name)}"></div>
        <div class="field"><label>Format</label><select id="q-fmt"><option value="standard" ${item.format!=='ternary-1.58'&&item.format!=='binary-1bit'?'selected':''}>Standard</option><option value="ternary-1.58" ${item.format==='ternary-1.58'?'selected':''}>Ternary 1.58b</option><option value="binary-1bit" ${item.format==='binary-1bit'?'selected':''}>Binary 1-bit</option></select></div>
        <div class="field"><label>Bits/Weight</label><input id="q-bpw" type="number" step="0.05" value="${item.bpw}"></div>
        <div class="field"><label>Quality (0-1)</label><input id="q-qual" type="number" step="0.005" value="${item.quality}"></div>
      </div>
    `, `<button onclick="document.getElementById('modal-backdrop').classList.remove('open')">Cancel</button><button class="primary" id="btn-save-q">Save Quant</button>`);
    $('btn-save-q').onclick = () => {
      const rec = { id: $('q-id').value.trim() || item.id, name: $('q-name').value.trim() || 'Quant', format: $('q-fmt').value, bpw: Number($('q-bpw').value) || 4.0, quality: Number($('q-qual').value) || 0.95 };
      const idx = DB.quantProfiles.findIndex(x => x.id === rec.id);
      if (idx >= 0) DB.quantProfiles[idx] = rec; else DB.quantProfiles.push(rec);
      saveDB(); closeModal(); fullRefresh(); showToast('Quant saved');
    };
  }

  function openEngineEditor(e) {
    const isNew = !e;
    const item = e || { id: 'eng-' + Date.now().toString().slice(-4), name: 'Custom Engine', binary: 'llama-server', cmdStyle: 'llama', vendors: ['nvidia','amd','cpu'], supportsMmapZeroSwap: true, supportsTernary: true, moeCacheMaxMiB: 0, kvHostMaxMiB: 0, mtpMaxCtx: 131072, prefillBoost: 1.0, decodeBoost: 1.0 };
    openModal(isNew ? 'Add Engine Profile' : 'Edit Engine: ' + item.name, `
      <div class="form-grid">
        <div class="field"><label>ID</label><input id="e-id" type="text" value="${esc(item.id)}" ${isNew ? '' : 'readonly'}></div>
        <div class="field"><label>Name</label><input id="e-name" type="text" value="${esc(item.name)}"></div>
        <div class="field"><label>CLI Style</label><select id="e-style">${['llama','ik_llama','bel','bitnet','ollama','mlx','vllm','sglang','exl3'].map(s => `<option value="${s}" ${item.cmdStyle===s?'selected':''}>${s}</option>`).join('')}</select></div>
        <div class="field"><label>mmap Offload</label><select id="e-mmap"><option value="true" ${item.supportsMmapZeroSwap?'selected':''}>Yes</option><option value="false" ${!item.supportsMmapZeroSwap?'selected':''}>VRAM Only</option></select></div>
        <div class="field"><label>Ternary 1.58b</label><select id="e-ter"><option value="true" ${item.supportsTernary?'selected':''}>Yes</option><option value="false" ${!item.supportsTernary?'selected':''}>No</option></select></div>
        <div class="field"><label>Prefill Boost</label><input id="e-pp" type="number" step="0.05" value="${item.prefillBoost}"></div>
        <div class="field"><label>Decode Boost</label><input id="e-tg" type="number" step="0.05" value="${item.decodeBoost}"></div>
        <div class="field"><label>Binary</label><input id="e-bin" type="text" value="${esc(item.binary)}"></div>
      </div>
    `, `<button onclick="document.getElementById('modal-backdrop').classList.remove('open')">Cancel</button><button class="primary" id="btn-save-eng">Save Engine</button>`);
    $('btn-save-eng').onclick = () => {
      const rec = { ...item, id: $('e-id').value.trim() || item.id, name: $('e-name').value.trim() || 'Engine', cmdStyle: $('e-style').value, binary: $('e-bin').value.trim() || 'llama-server', supportsMmapZeroSwap: $('e-mmap').value === 'true', supportsTernary: $('e-ter').value === 'true', prefillBoost: Number($('e-pp').value) || 1.0, decodeBoost: Number($('e-tg').value) || 1.0 };
      const idx = DB.engineProfiles.findIndex(x => x.id === rec.id);
      if (idx >= 0) DB.engineProfiles[idx] = rec; else DB.engineProfiles.push(rec);
      saveDB(); closeModal(); fullRefresh(); showToast('Engine saved');
    };
  }

  function openCalibrationEditor(cal) {
    openModal('Empirical Calibration Anchor', `
      <div class="form-grid">
        <div class="field"><label>Model ID</label><input id="cal-mid" type="text" value="${esc(cal.modelId)}"></div>
        <div class="field"><label>Hardware ID</label><input id="cal-hw" type="text" value="${esc(cal.hardwareId)}"></div>
        <div class="field"><label>Engine ID</label><input id="cal-eng" type="text" value="${esc(cal.engineId)}"></div>
        <div class="field"><label>Quant ID</label><input id="cal-q" type="text" value="${esc(cal.quantId)}"></div>
        <div class="field"><label>Context Tokens</label><input id="cal-ctx" type="number" value="${cal.ctxTokens}"></div>
        <div class="field"><label>Prefill (t/s)</label><input id="cal-pp" type="number" step="0.1" value="${cal.ppTps}"></div>
        <div class="field"><label>Decode (t/s)</label><input id="cal-tg" type="number" step="0.1" value="${cal.tgTps}"></div>
        <div class="field"><label>Topology</label><input id="cal-topo" type="text" value="${esc(cal.topology)}"></div>
        <div class="field"><label>ncmoe</label><input id="cal-ncmoe" type="number" value="${cal.ncmoe || 0}"></div>
        <div class="field"><label>MTP Used</label><select id="cal-mtp"><option value="true" ${cal.mtp?'selected':''}>Yes</option><option value="false" ${!cal.mtp?'selected':''}>No</option></select></div>
      </div>
      <div class="field"><label>Note</label><input id="cal-note" type="text" value="${esc(cal.note)}"></div>
    `, `<button class="primary" id="btn-copy-gh-cal">Copy GitHub PR JSON</button><button onclick="document.getElementById('modal-backdrop').classList.remove('open')">Cancel</button><button class="success" id="btn-save-cal">Save Anchor</button>`);

    const collect = () => ({
      ...cal, modelId: $('cal-mid').value.trim(), hardwareId: $('cal-hw').value.trim(),
      engineId: $('cal-eng').value.trim(), quantId: $('cal-q').value.trim(),
      ctxTokens: Number($('cal-ctx').value), ppTps: Number($('cal-pp').value), tgTps: Number($('cal-tg').value),
      topology: $('cal-topo').value.trim(), ncmoe: Number($('cal-ncmoe').value) || 0,
      mtp: $('cal-mtp').value === 'true', note: $('cal-note').value.trim()
    });
    $('btn-copy-gh-cal').onclick = () => copyText(JSON.stringify({ schemaVersion: '2.0.0', mode: 'patch', calibrationAnchors: [collect()] }, null, 2));
    $('btn-save-cal').onclick = () => {
      const rec = collect();
      const idx = DB.calibrationAnchors.findIndex(x => x.id === rec.id);
      if (idx >= 0) DB.calibrationAnchors[idx] = rec; else DB.calibrationAnchors.push(rec);
      saveDB(); closeModal(); fullRefresh(); showToast('Calibration anchor saved');
    };
  }

  // ---------- 11. PATCH HUB, LIVE REMOTE FEED & CLEAN SELF-BAKE ----------
  function renderPatchHub() {
    const terCount = DB.models.filter(m => (m.weightFormat === 'ternary-1.58' || m.weightFormat === 'binary-1bit') || m.weightFormat === 'binary-1bit').length;
    $('patch-db-summary').innerHTML = `
      Schema Version: ${esc(DB.meta.schemaVersion)} (Seed v${DB.meta.seedVersion || 4})<br>
      Last Updated: ${esc(DB.meta.lastUpdated)}<br>
      Models: ${DB.models.length} (${DB.models.filter(m => m.weights === 'open').length} open · ${terCount} ternary 1.58b · ${DB.models.filter(m => m.weights === 'closed').length} closed)<br>
      Hardware Rigs: ${DB.hardwareProfiles.length} · Engines: ${DB.engineProfiles.length} · Quants: ${DB.quantProfiles.length}<br>
      Empirical Calibration Anchors: ${DB.calibrationAnchors.length}
    `;
  }

  async function syncRemoteFeed(silent = false) {
    if (window.location.protocol === 'file:') {
      if (!silent) showToast('Offline file:// mode active — drop a JSON patch or host via HTTP to auto-fetch');
      return;
    }
    try {
      const res = await fetch('./data/db.json', { cache: 'no-store' });
      if (!res.ok) throw new Error('HTTP ' + res.status);
      const remote = await res.json();
      if (remote && Array.isArray(remote.models) && remote.models.length >= 20) {
        const remoteRev = remote.meta?.syncRevision || remote.meta?.lastUpdated || '';
        const localRev = DB.meta?.syncRevision || DB.meta?.lastUpdated || '';
        const remoteSeed = remote.meta?.seedVersion || 1;
        const localSeed = DB.meta?.seedVersion || 1;
        if (!silent || remoteSeed > localSeed || remoteRev > localRev) {
          const customModels = (DB.models || []).filter(m => m && m._userEdited);
          const merged = {
            ...remote,
            activeHardwareId: DB.activeHardwareId,
            activeEngineId: DB.activeEngineId,
            activeQuantId: DB.activeQuantId,
            activeCtxTokens: DB.activeCtxTokens,
            activeMtpEnabled: DB.activeMtpEnabled,
            activeLoraEnabled: DB.activeLoraEnabled
          };
          for (const um of customModels) {
            const idx = merged.models.findIndex(x => x.id === um.id);
            if (idx >= 0) merged.models[idx] = um;
            else merged.models.push(um);
          }
          DB = migrateDB(merged, remote);
          saveDB(); fullRefresh();
          showToast(`Synced live feed (${DB.models.length} models · ${remote.meta?.lastUpdated || remoteRev})`);
        }
      }
    } catch (e) {
      if (!silent) showToast('Remote feed unavailable: ' + e.message);
    }
  }

  function handleDroppedJSON(rawText) {
    let parsed;
    try { parsed = JSON.parse(rawText); }
    catch (e) { openModal('Invalid JSON', `<div class="warn-box">JSON Parse Error: ${esc(e.message)}</div>`, `<button onclick="document.getElementById('modal-backdrop').classList.remove('open')">Close</button>`); return; }

    if ((parsed.num_hidden_layers || parsed.n_layer) && (parsed.hidden_size || parsed.n_embd) && !parsed.models && !parsed.mode) {
      openModelEditor(window.LLMHFParser.parseHFConfigToModel(parsed), true);
      showToast('Detected HF config.json');
      return;
    }

    const mode = parsed.mode === 'replace' ? 'replace' : 'patch';
    const lines = [];
    if (mode === 'replace') {
      lines.push(`<div class="diff-warn">MODE: REPLACE — Entire database will be replaced.</div>`);
      lines.push(`<div class="diff-add">+ Models: ${(parsed.models || []).length}</div>`);
    } else {
      lines.push(`<div class="diff-upd">MODE: PATCH (ID-keyed upsert + Schema 2.0.0 migration)</div>`);
      for (const k of ['models', 'hardwareProfiles', 'quantProfiles', 'engineProfiles', 'calibrationAnchors']) {
        if (!Array.isArray(parsed[k])) continue;
        for (const item of parsed[k]) {
          if (!item.id) continue;
          const exists = DB[k].some(x => x.id === item.id);
          if (item._delete) lines.push(`<div class="diff-del">- DELETE ${k}: ${esc(item.id)}</div>`);
          else if (exists) lines.push(`<div class="diff-upd">~ UPDATE ${k}: ${esc(item.id)}</div>`);
          else lines.push(`<div class="diff-add">+ ADD ${k}: ${esc(item.id)}</div>`);
        }
      }
    }
    openModal('Patch Validation & Diff Preview', `<div class="diff-list">${lines.join('') || '<div class="dim">No changes detected.</div>'}</div>`, `<button onclick="document.getElementById('modal-backdrop').classList.remove('open')">Cancel</button><button class="success" id="btn-confirm-patch">Apply Patch</button>`);
    $('btn-confirm-patch').onclick = () => {
      if (mode === 'replace') { DB = migrateDB(parsed, null); delete DB.mode; }
      else {
        if (parsed.meta) DB.meta = { ...DB.meta, ...parsed.meta };
        if (parsed.testingParams) DB.testingParams = { ...DB.testingParams, ...parsed.testingParams };
        for (const k of ['models', 'hardwareProfiles', 'quantProfiles', 'engineProfiles', 'calibrationAnchors']) {
          if (!Array.isArray(parsed[k])) continue;
          for (const item of parsed[k]) {
            if (!item.id) continue;
            const idx = DB[k].findIndex(x => x.id === item.id);
            if (item._delete) { if (idx >= 0) DB[k].splice(idx, 1); }
            else if (idx >= 0) DB[k][idx] = k === 'models' ? ensureUniformModel({ ...DB[k][idx], ...item }) : { ...DB[k][idx], ...item };
            else DB[k].push(k === 'models' ? ensureUniformModel(item) : item);
          }
        }
      }
      saveDB(); closeModal(); fullRefresh(); showToast('Patch applied');
    };
  }

  function bakeStandaloneHTML() {
    const clone = document.documentElement.cloneNode(true);
    const seedEl = clone.querySelector('#seed-database');
    if (seedEl) seedEl.textContent = '\n' + JSON.stringify(DB, null, 2) + '\n';
    for (const id of ['chart-svg','chart-legend','chart-stats','inspector','tbl-body','org-chips','search-dropdown','wb-hw-editor','wb-params-grid','wb-quants-list','wb-engines-list','wb-cal-list','patch-db-summary','modal-body','modal-foot','ctrl-hw','ctrl-engine','ctrl-quant','rig-summary-pill']) {
      const el = clone.querySelector('#' + id); if (el) el.innerHTML = '';
    }
    clone.querySelector('#inspector')?.classList.remove('open');
    clone.querySelector('#modal-backdrop')?.classList.remove('open');
    clone.querySelector('#toast')?.classList.remove('show');
    clone.querySelector('#global-drop-overlay')?.classList.remove('show');
    clone.querySelector('#chart-tooltip')?.classList.remove('show');
    clone.querySelector('#drawer-backdrop')?.classList.remove('show');
    clone.querySelector('.cube-tl-stack')?.remove();
    clone.querySelector('.cube-orient-readout')?.remove();
    downloadFile(`llm_landscape_standalone_${new Date().toISOString().slice(0, 10)}.html`, '<!DOCTYPE html>\n' + clone.outerHTML, 'text/html');
    showToast('Clean standalone HTML baked');
  }

  // ---------- 12. EVENT WIRING ----------
  function switchTab(tab) {
    UI.tab = tab;
    document.querySelectorAll('#nav-tabs .nav-tab').forEach(b => b.classList.toggle('active', b.dataset.tab === tab));
    document.querySelectorAll('.tab-pane').forEach(p => p.classList.toggle('active', p.id === 'pane-' + tab));
    if (tab === 'chart') renderActiveChart();
    if (tab === 'table') renderTable();
    if (tab === 'workbench') renderWorkbench();
    if (tab === 'patch') renderPatchHub();
  }

  function fullRefresh() {
    recomputeAll();
    renderControls();
    updateSearchUI();
    if (UI.tab === 'chart') renderActiveChart();
    if (UI.tab === 'table') renderTable();
    if (UI.tab === 'workbench') renderWorkbench();
    if (UI.tab === 'patch') renderPatchHub();
    renderInspector();
  }

  // Unified Model & Function Command Search
  let currentMatches = [];
  let currentPaletteItems = [];

  function getCommandPaletteCatalog() {
    const cmds = [
      { id: 'cmd-detect', title: 'Auto-Detect Hardware / OS Probe', sub: 'WebGPU/WebGL2 + Linux/Win/macOS probe', tag: 'Function', kw: 'detect hardware gpu rig probe os auto', run: () => openHardwareDetectModal() },
      { id: 'cmd-compare', title: 'Open Side-by-Side Compare Modal', sub: 'Compare up to 3 models + context curves', tag: 'Function', kw: 'compare side by side diff models', run: () => openCompareModal() },
      { id: 'cmd-hf', title: 'Import Hugging Face config.json', sub: 'Extract exact KV geometry & params', tag: 'Function', kw: 'import hugging face hf config json kv', run: () => openHFImportModal() },
      { id: 'cmd-bake', title: 'Bake Clean Standalone Offline HTML', sub: 'Export zero-dependency single HTML file', tag: 'Function', kw: 'bake export standalone offline download html', run: () => bakeStandaloneHTML() },
      { id: 'cmd-share', title: 'Copy Shareable URL (#hash state)', sub: 'Share active rig, axes, view & model', tag: 'Function', kw: 'share link url hash copy', run: () => $('btn-share-link').click() },
      { id: 'cmd-add-model', title: 'Add New Model to Registry', sub: 'Open Schema 2.0.0 model editor', tag: 'Function', kw: 'add create new model editor', run: () => openModelEditor(null, true) },
      { id: 'cmd-sync', title: 'Fetch Latest ./data/db.json Feed', sub: 'Sync live upstream catalog now', tag: 'Function', kw: 'sync fetch update live feed db', run: () => syncRemoteFeed(false) },
      { id: 'cmd-view-iso', title: '3D Cube: Isometric Orbit View', sub: 'Snap ViewCube to 3D ISO angle', tag: 'View', kw: '3d cube iso isometric orbit view', run: () => { switchTab('chart'); UI.viewMode = '3d'; renderControls(); renderActiveChart(); window.LLMCube3D.snapFace('iso'); } },
      { id: 'cmd-view-xy', title: 'ViewCube: Collapse to XY (2D Front)', sub: 'Z-axis encoded as faux-3D depth', tag: 'View', kw: '2d xy front face z axis snap', run: () => { switchTab('chart'); UI.viewMode = '3d'; renderControls(); renderActiveChart(); window.LLMCube3D.snapFace('xy'); } },
      { id: 'cmd-view-zy', title: 'ViewCube: Collapse to ZY (2D Side)', sub: 'X-axis encoded as faux-3D depth', tag: 'View', kw: '2d zy side face x axis snap', run: () => { switchTab('chart'); UI.viewMode = '3d'; renderControls(); renderActiveChart(); window.LLMCube3D.snapFace('zy'); } },
      { id: 'cmd-view-xz', title: 'ViewCube: Collapse to XZ (2D Top)', sub: 'Y-axis encoded as faux-3D depth', tag: 'View', kw: '2d xz top face y axis snap', run: () => { switchTab('chart'); UI.viewMode = '3d'; renderControls(); renderActiveChart(); window.LLMCube3D.snapFace('xz'); } },
      { id: 'cmd-view-2dsvg', title: 'Switch to Legacy 2D SVG Mode', sub: 'Flat 2D scatter with Pareto & ceilings', tag: 'View', kw: '2d svg legacy flat chart', run: () => { switchTab('chart'); UI.viewMode = '2d'; renderControls(); renderActiveChart(); } },
      { id: 'cmd-rail', title: 'Toggle Controls & Filters Sidebar ([)', sub: 'Show/hide presets, axes & filters', tag: 'UI', kw: 'controls sidebar rail filters toggle', run: () => $('btn-toggle-rail').click() },
      { id: 'cmd-swap', title: 'Swap X and Y Axes', sub: 'Flip horizontal and vertical plot axes', tag: 'UI', kw: 'swap flip axes x y', run: () => $('btn-swap-axes').click() },
      { id: 'cmd-reset-view', title: 'Reset Zoom & Camera View', sub: 'Restore default framing', tag: 'UI', kw: 'reset zoom camera view center', run: () => $('btn-zoom-reset').click() },
      { id: 'cmd-reset-flt', title: 'Reset All Filters', sub: 'Clear org, tier, format & arch filters', tag: 'Filter', kw: 'reset clear filters all', run: () => $('btn-reset-filters').click() },
      { id: 'cmd-flt-bin', title: 'Filter: Binary 1-Bit Models (1-Bit Bonsai)', sub: 'Show only native 1-bit binary weights', tag: 'Filter', kw: 'filter binary 1-bit 1bit bonsai q1_0', run: () => { switchTab('chart'); UI.filters.format = 'binary-1bit'; $('flt-format').value = 'binary-1bit'; renderControls(); renderActiveChart(); } },
      { id: 'cmd-flt-ter', title: 'Filter: Ternary 1.58b Models (Maple / Bonsai / BitNet)', sub: 'Show only native ternary weights', tag: 'Filter', kw: 'filter ternary 1.58 maple bonsai bitnet trilm', run: () => { switchTab('chart'); UI.filters.format = 'ternary-1.58'; $('flt-format').value = 'ternary-1.58'; renderControls(); renderActiveChart(); } },
      { id: 'cmd-flt-low', title: 'Filter: All Low-Bit Models (1-Bit + Ternary)', sub: 'Compare binary and ternary together', tag: 'Filter', kw: 'filter low-bit binary ternary 1-bit 1.58', run: () => { switchTab('chart'); UI.filters.format = 'low-bit'; $('flt-format').value = 'low-bit'; renderControls(); renderActiveChart(); } },
      { id: 'cmd-view-api', title: 'View: API / Cloud Models (Price vs Intel vs Ctx)', sub: 'Filter closed API models onto cloud-safe axes', tag: 'View', kw: 'api cloud closed price cost openrouter', run: () => { switchTab('chart'); UI.filters.weights = 'closed'; if ($('flt-weights')) $('flt-weights').value = 'closed'; UI.xAxis = 'apiBlendedPerM'; UI.yAxis = 'intelIndex'; UI.zAxis = 'contextK'; if ($('axis-x')) $('axis-x').value = 'apiBlendedPerM'; if ($('axis-y')) $('axis-y').value = 'intelIndex'; if ($('axis-z')) $('axis-z').value = 'contextK'; renderControls(); renderActiveChart(); } },
      { id: 'cmd-flt-pre26', title: 'Filter: Pre-2026 Pioneers', sub: 'Show foundational pre-2026 releases', tag: 'Filter', kw: 'filter pre-2026 pioneer bitnet rwkv trilm year', run: () => { switchTab('chart'); UI.filters.year = 'pre-2026'; if ($('flt-year')) $('flt-year').value = 'pre-2026'; renderControls(); renderActiveChart(); } },
      { id: 'cmd-flt-26', title: 'Filter: 2026+ Releases Only', sub: 'Show only 2026 and newer models', tag: 'Filter', kw: 'filter 2026 release year new', run: () => { switchTab('chart'); UI.filters.year = '2026+'; if ($('flt-year')) $('flt-year').value = '2026+'; renderControls(); renderActiveChart(); } },
      { id: 'cmd-tab-table', title: 'Go to Model Registry Table', sub: 'Sortable table of all models & specs', tag: 'Tab', kw: 'tab registry table list models', run: () => switchTab('table') },
      { id: 'cmd-tab-wb', title: 'Go to Hardware, Physics & Calibration', sub: 'Edit GPUs, quants, engines & anchors', tag: 'Tab', kw: 'tab workbench hardware physics calibration rig', run: () => switchTab('workbench') },
      { id: 'cmd-tab-patch', title: 'Go to Patch, Sync & Self-Bake Hub', sub: 'Drop JSON patches or export HTML', tag: 'Tab', kw: 'tab patch json bake export hub', run: () => switchTab('patch') },
      { id: 'cmd-mtp', title: `Toggle Speculative Decoding MTP (${DB.activeMtpEnabled ? 'ON' : 'OFF'})`, sub: 'Enable/disable draft/MTP decode boost', tag: 'Sim', kw: 'toggle mtp speculative decoding draft', run: () => $('ctrl-mtp').click() },
      { id: 'cmd-lora', title: `Toggle LoRA Adapter Penalty (${DB.activeLoraEnabled ? 'ON' : 'OFF'})`, sub: 'Apply LoRA throughput overhead', tag: 'Sim', kw: 'toggle lora adapter penalty', run: () => $('ctrl-lora').click() }
    ];
    for (const h of DB.hardwareProfiles) {
      cmds.push({
        id: 'rig-' + h.id,
        title: 'Switch Rig: ' + h.name,
        sub: `${h.category || 'Rig'} · ${h.ramGiB}G RAM`,
        tag: 'Rig',
        kw: `rig gpu hardware switch ${h.name} ${h.category || ''} ${h.id}`,
        run: () => { DB.activeHardwareId = h.id; saveDB(); fullRefresh(); showToast('Active rig: ' + h.name); }
      });
    }
    return cmds;
  }

  function updateSearchUI() {
    const q = UI.searchQuery.trim();
    const ql = q.toLowerCase();
    currentMatches = q ? SIM_CACHE.filter(m => matchesQuery(m, q)) : SIM_CACHE;
    $('search-count-badge').textContent = `${currentMatches.length}/${SIM_CACHE.length}`;
    $('btn-search-clear').classList.toggle('show', q.length > 0);
    const dd = $('search-dropdown');
    if (document.activeElement !== $('global-search')) { dd.classList.remove('open'); return; }

    const allCmds = getCommandPaletteCatalog();
    const cmdHits = q
      ? allCmds.filter(c => (c.title + ' ' + c.sub + ' ' + c.kw + ' ' + c.tag).toLowerCase().includes(ql)).slice(0, 6)
      : allCmds.slice(0, 5);
    const modelHits = q ? currentMatches.slice(0, 8) : [];

    currentPaletteItems = [];
    let html = '';

    if (cmdHits.length) {
      html += `<div class="search-dd-sec">${q ? 'Functions, Views &amp; Rigs' : 'Quick Functions (type to search models or commands)'}</div>`;
      for (const c of cmdHits) {
        const idx = currentPaletteItems.length;
        currentPaletteItems.push({ kind: 'cmd', cmd: c });
        html += `<div class="search-dd-item search-dd-cmd" data-pal-idx="${idx}">
          <div style="min-width:0;"><div style="font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${esc(c.title)}</div><div class="mono muted" style="font-size:9.5px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${esc(c.sub)}</div></div>
          <span class="search-dd-tag">${esc(c.tag)}</span>
        </div>`;
      }
    }

    if (q) {
      html += `<div class="search-dd-sec">Models (${currentMatches.length})</div>`;
      if (!modelHits.length) {
        html += `<div class="search-dd-item muted" style="cursor:default;">No matching models</div>`;
      } else {
        for (const m of modelHits) {
          const idx = currentPaletteItems.length;
          currentPaletteItems.push({ kind: 'model', model: m });
          html += `<div class="search-dd-item" data-pal-idx="${idx}">
            <div style="min-width:0;"><div style="font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${esc(m.name)}</div><div class="mono muted" style="font-size:10px;">${esc(m.org)} · Intel ${m.intelligence.intelIndex ?? 'N/A'} · ${m.sim.decodeTps ? m.sim.decodeTps + ' t/s' : 'API'}</div></div>
            <span class="badge ${m.sim.tier}">${TIER_META[m.sim.tier].short}</span>
          </div>`;
        }
      }
    }

    UI.ddIndex = Math.max(0, Math.min(UI.ddIndex, Math.max(0, currentPaletteItems.length - 1)));
    dd.innerHTML = html;
    dd.querySelectorAll('[data-pal-idx]').forEach(el => {
      const idx = Number(el.dataset.palIdx);
      if (idx === UI.ddIndex) el.classList.add('active');
      el.onmousedown = (e) => {
        e.preventDefault();
        executePaletteItem(currentPaletteItems[idx]);
      };
    });
    dd.classList.toggle('open', currentPaletteItems.length > 0 || q.length > 0);
  }

  function executePaletteItem(item) {
    if (!item) return;
    $('search-dropdown').classList.remove('open');
    if (item.kind === 'cmd') {
      UI.searchQuery = '';
      $('global-search').value = '';
      $('global-search').blur();
      item.cmd.run();
      updateSearchUI();
    } else if (item.kind === 'model') {
      jumpToModel(item.model.id);
    }
  }

  function jumpToModel(id) {
    UI.selectedModelId = id; UI.pulseModelId = id;
    $('search-dropdown').classList.remove('open');
    renderInspector();
    if (UI.tab === 'chart') renderActiveChart();
    if (UI.tab === 'table') {
      renderTable();
      const row = document.querySelector(`tr[data-row-id="${CSS.escape(id)}"]`);
      if (row) row.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }
    clearTimeout(UI._pulseTimer);
    UI._pulseTimer = setTimeout(() => { UI.pulseModelId = null; if (UI.tab === 'chart') renderActiveChart(); }, 3200);
  }

  $('global-search').addEventListener('input', (e) => { UI.searchQuery = e.target.value; UI.ddIndex = 0; updateSearchUI(); if (UI.tab === 'chart') renderActiveChart(); if (UI.tab === 'table') renderTable(); });
  $('global-search').addEventListener('focus', () => updateSearchUI());
  $('global-search').addEventListener('blur', () => setTimeout(() => $('search-dropdown').classList.remove('open'), 130));
  $('global-search').addEventListener('keydown', (e) => {
    if (e.key === 'ArrowDown') { e.preventDefault(); UI.ddIndex++; updateSearchUI(); }
    else if (e.key === 'ArrowUp') { e.preventDefault(); UI.ddIndex = Math.max(0, UI.ddIndex - 1); updateSearchUI(); }
    else if (e.key === 'Enter') { e.preventDefault(); executePaletteItem(currentPaletteItems[UI.ddIndex] || currentPaletteItems[0]); }
    else if (e.key === 'Escape') { UI.searchQuery = ''; $('global-search').value = ''; $('global-search').blur(); updateSearchUI(); if (UI.tab === 'chart') renderActiveChart(); if (UI.tab === 'table') renderTable(); }
  });
  $('btn-search-clear').onclick = () => { UI.searchQuery = ''; $('global-search').value = ''; updateSearchUI(); if (UI.tab === 'chart') renderActiveChart(); if (UI.tab === 'table') renderTable(); };
  $('btn-search-mode').onclick = (e) => { UI.searchMode = UI.searchMode === 'highlight' ? 'filter' : 'highlight'; e.target.textContent = UI.searchMode === 'highlight' ? 'Highlight' : 'Filter'; e.target.classList.toggle('active', UI.searchMode === 'highlight'); if (UI.tab === 'chart') renderActiveChart(); if (UI.tab === 'table') renderTable(); };

  window.addEventListener('keydown', (e) => {
    const tag = (document.activeElement?.tagName || '').toLowerCase();
    const inInput = tag === 'input' || tag === 'textarea' || tag === 'select';
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); $('global-search').focus(); $('global-search').select(); }
    else if (e.key === '/' && !inInput) { e.preventDefault(); $('global-search').focus(); }
    else if (e.key === '[' && !inInput && UI.tab === 'chart') { UI.railOpen = !UI.railOpen; renderControls(); setTimeout(renderActiveChart, 10); }
    else if (e.key === 'Escape' && !inInput) { if ($('modal-backdrop').classList.contains('open')) closeModal(); else if (UI.selectedModelId) { UI.selectedModelId = null; renderInspector(); renderActiveChart(); } }
  });

  // Topbar & Sim Strip
  document.querySelectorAll('#nav-tabs .nav-tab').forEach(b => { b.onclick = () => switchTab(b.dataset.tab); });
  $('btn-toggle-rail').onclick = () => { UI.railOpen = !UI.railOpen; renderControls(); setTimeout(renderActiveChart, 10); };
  document.querySelectorAll('#ctrl-view-mode button').forEach(b => {
    b.onclick = () => { UI.viewMode = b.dataset.vmode; renderControls(); renderActiveChart(); };
  });
  $('ctrl-hw').onchange = (e) => { DB.activeHardwareId = e.target.value; saveDB(); fullRefresh(); };
  $('ctrl-engine').onchange = (e) => { DB.activeEngineId = e.target.value; saveDB(); fullRefresh(); };
  $('ctrl-quant').onchange = (e) => { DB.activeQuantId = e.target.value; saveDB(); fullRefresh(); };
  document.querySelectorAll('#ctrl-ctx button').forEach(b => { b.onclick = () => { DB.activeCtxTokens = Number(b.dataset.ctx); saveDB(); fullRefresh(); }; });
  $('ctrl-mtp').onclick = () => { DB.activeMtpEnabled = !DB.activeMtpEnabled; saveDB(); fullRefresh(); };
  $('ctrl-lora').onclick = () => { DB.activeLoraEnabled = !DB.activeLoraEnabled; saveDB(); fullRefresh(); };
  $('btn-detect-hw').onclick = openHardwareDetectModal;
  $('btn-wb-detect').onclick = openHardwareDetectModal;
  $('btn-compare-modal').onclick = openCompareModal;
  $('btn-share-link').onclick = () => { const url = buildShareUrl(); window.history.replaceState(null, '', url); copyText(url); showToast('Shareable URL copied'); };
  $('btn-quick-patch').onclick = () => switchTab('patch');

  // Presets & Axes
  const PRESETS = {
    'intel-speed':    { x: 'decodeTps',      y: 'intelIndex', z: 'footprintGiB', mode: '3d', face: 'xy' },
    'cube-trifecta':  { x: 'decodeTps',      y: 'intelIndex', z: 'footprintGiB', mode: '3d', face: 'iso' },
    'intel-timeline': { x: 'releaseDate',    y: 'intelIndex', z: 'footprintGiB', mode: '3d', face: 'xy' },
    'coding-vram':    { x: 'footprintGiB',   y: 'coding',     z: 'decodeTps',    mode: '3d', face: 'xy' },
    'reason-active':  { x: 'activeParamsB',  y: 'reasoning',  z: 'footprintGiB', mode: '3d', face: 'xy' },
    'elo-speed':      { x: 'decodeTps',      y: 'elo',        z: 'footprintGiB', mode: '3d', face: 'xy' },
    'intel-cost':     { x: 'apiBlendedPerM', y: 'intelIndex', z: 'contextK',     mode: '3d', face: 'xy' },
    'intel-eff':      { x: 'footprintGiB',   y: 'intelPerGiB', z: 'decodeTps',   mode: '3d', face: 'xy' }
  };
  document.querySelectorAll('[data-preset]').forEach(btn => {
    btn.onclick = () => {
      const p = PRESETS[btn.dataset.preset]; if (!p) return;
      UI.preset = btn.dataset.preset; UI.xAxis = p.x; UI.yAxis = p.y; UI.zAxis = p.z; UI.viewMode = p.mode;
      UI.zoom = 1; UI.panX = 0; UI.panY = 0;
      document.querySelectorAll('[data-preset]').forEach(b => b.classList.toggle('active', b === btn));
      renderControls(); renderActiveChart();
      if (p.mode === '3d' && p.face && window.LLMCube3D?.snapFace) window.LLMCube3D.snapFace(p.face);
    };
  });
  $('btn-swap-axes').onclick = () => {
    const tmp = UI.xAxis;
    if ($('axis-x').querySelector(`option[value="${UI.yAxis}"]`) && $('axis-y').querySelector(`option[value="${tmp}"]`)) {
      UI.xAxis = UI.yAxis; UI.yAxis = tmp; UI.zoom = 1; UI.panX = 0; UI.panY = 0;
      renderControls(); renderActiveChart();
    } else showToast('Cannot swap releaseDate onto Y-axis');
  };
  $('axis-x').onchange = (e) => { UI.xAxis = e.target.value; UI.zoom = 1; UI.panX = 0; UI.panY = 0; renderActiveChart(); };
  $('axis-y').onchange = (e) => { UI.yAxis = e.target.value; UI.zoom = 1; UI.panX = 0; UI.panY = 0; renderActiveChart(); };
  $('axis-z').onchange = (e) => { UI.zAxis = e.target.value; if (UI.viewMode !== '3d') { UI.viewMode = '3d'; renderControls(); } renderActiveChart(); };
  $('axis-size').onchange = (e) => { UI.sizeBy = e.target.value; renderActiveChart(); };
  $('axis-color').onchange = (e) => { UI.colorBy = e.target.value; renderActiveChart(); };

  // Overlays & Filters
  $('btn-pareto').onclick = (e) => { UI.showPareto = !UI.showPareto; e.target.textContent = `Pareto: ${UI.showPareto ? 'ON' : 'OFF'}`; e.target.classList.toggle('active', UI.showPareto); renderActiveChart(); };
  $('btn-ceiling').onclick = (e) => { UI.showCeiling = !UI.showCeiling; e.target.textContent = `Ceiling: ${UI.showCeiling ? 'ON' : 'OFF'}`; e.target.classList.toggle('active', UI.showCeiling); renderActiveChart(); };
  $('btn-thresholds').onclick = (e) => { UI.thresholds = !UI.thresholds; e.target.textContent = `Limits: ${UI.thresholds ? 'ON' : 'OFF'}`; e.target.classList.toggle('active', UI.thresholds); renderActiveChart(); };
  $('btn-repel').onclick = (e) => { UI.repel = !UI.repel; e.target.classList.toggle('active', UI.repel); renderActiveChart(); };
  $('btn-labels').onclick = (e) => {
    UI.labelMode = UI.labelMode === 'key' ? 'all' : UI.labelMode === 'all' ? 'none' : 'key';
    e.target.textContent = `Labels: ${UI.labelMode === 'key' ? 'Key (Smart)' : UI.labelMode === 'all' ? 'All (Smart)' : 'Off'}`;
    renderActiveChart();
  };
  $('flt-weights').onchange = (e) => { UI.filters.weights = e.target.value; renderControls(); renderActiveChart(); };
  $('flt-format').onchange = (e) => { UI.filters.format = e.target.value; renderControls(); renderActiveChart(); };
  $('flt-arch').onchange = (e) => { UI.filters.arch = e.target.value; renderControls(); renderActiveChart(); };
  $('flt-tier').onchange = (e) => { UI.filters.tier = e.target.value; renderControls(); renderActiveChart(); };
  $('flt-conf').onchange = (e) => { UI.filters.conf = e.target.value; renderControls(); renderActiveChart(); };
  if ($('flt-year')) $('flt-year').onchange = (e) => { UI.filters.year = e.target.value; renderControls(); renderActiveChart(); };
  $('btn-reset-filters').onclick = () => {
    UI.filters = { weights: 'all', format: 'all', arch: 'all', tier: 'all', conf: 'all', year: 'all', orgs: [] };
    $('flt-weights').value = 'all'; $('flt-format').value = 'all'; $('flt-arch').value = 'all'; $('flt-tier').value = 'all'; $('flt-conf').value = 'all'; if ($('flt-year')) $('flt-year').value = 'all';
    renderControls(); renderActiveChart();
  };

  // CAD Face, Axis & Grid Gizmo Controls
  $('cube-gizmo').querySelectorAll('[data-face]').forEach(btn => {
    btn.onclick = (e) => {
      e.stopPropagation();
      window.LLMCube3D.snapFace(btn.dataset.face);
    };
  });
  $('cube-gizmo').querySelectorAll('[data-axis]').forEach(btn => {
    btn.onclick = (e) => {
      e.stopPropagation();
      window.LLMCube3D.snapAxis(btn.dataset.axis);
    };
  });
  $('cube-gizmo').querySelectorAll('[data-grid]').forEach(btn => {
    btn.onclick = (e) => {
      e.stopPropagation();
      window.LLMCube3D.setGridMode(btn.dataset.grid);
    };
  });

  // Dual Viewport Interaction (2D Pan/Cursor-Zoom & 3D Orbit/Hit-Test)
  function zoom2DAt(factor, clientX, clientY) {
    const geom = window.LLMChart2D.getLastGeom();
    const rect = $('viewport-wrap').getBoundingClientRect();
    const mx = (clientX != null) ? (clientX - rect.left) : (geom.pad.left + geom.plotW / 2);
    const my = (clientY != null) ? (clientY - rect.top) : (geom.pad.top + geom.plotH / 2);
    const oldZ = UI.zoom, newZ = Math.max(0.7, Math.min(8, +(oldZ * factor).toFixed(3)));
    if (newZ === oldZ) return;
    const nx = (mx - geom.pad.left - UI.panX) / (geom.plotW * oldZ);
    const ny = (my - geom.pad.top - UI.panY) / (geom.plotH * oldZ);
    UI.zoom = newZ;
    UI.panX = mx - geom.pad.left - nx * geom.plotW * newZ;
    UI.panY = my - geom.pad.top - ny * geom.plotH * newZ;
    renderActiveChart();
  }

  $('btn-zoom-in').onclick = () => UI.viewMode === '3d' ? window.LLMCube3D.zoomBy(1.2) : zoom2DAt(1.3);
  $('btn-zoom-out').onclick = () => UI.viewMode === '3d' ? window.LLMCube3D.zoomBy(0.83) : zoom2DAt(0.77);
  $('btn-zoom-reset').onclick = () => {
    if (UI.viewMode === '3d') window.LLMCube3D.resetView();
    else { UI.zoom = 1; UI.panX = 0; UI.panY = 0; renderActiveChart(); }
  };

  const vp = $('viewport-wrap');
  let dragging = false, moved = false, lastX = 0, lastY = 0, dStart = { x: 0, y: 0, px: 0, py: 0 };

  vp.addEventListener('wheel', (e) => {
    e.preventDefault();
    if (UI.viewMode === '3d') window.LLMCube3D.zoomBy(e.deltaY < 0 ? 1.12 : 0.89);
    else zoom2DAt(e.deltaY < 0 ? 1.18 : 0.85, e.clientX, e.clientY);
  }, { passive: false });

  vp.addEventListener('dblclick', () => {
    if (UI.viewMode === '3d') window.LLMCube3D.resetView();
    else { UI.zoom = 1; UI.panX = 0; UI.panY = 0; renderActiveChart(); }
  });

  vp.addEventListener('mousedown', (e) => {
    if (e.target.closest('.pt') || e.target.closest('.cube-gizmo') || e.target.closest('.cube-tl-stack') || e.target.closest('.cube-orient-readout')) return;
    if (UI.viewMode === '3d' && e.target === $('cube-canvas')) { const r = vp.getBoundingClientRect(); if (window.LLMCube3D.hitTestGizmo?.(e.clientX - r.left, e.clientY - r.top)) return; }
    dragging = true; moved = false; vp.classList.add('dragging');
    lastX = e.clientX; lastY = e.clientY;
    dStart = { x: e.clientX, y: e.clientY, px: UI.panX, py: UI.panY };
  });

  window.addEventListener('mousemove', (e) => {
    if (dragging) {
      const dx = e.clientX - lastX, dy = e.clientY - lastY;
      if (Math.hypot(e.clientX - dStart.x, e.clientY - dStart.y) > 4) moved = true;
      lastX = e.clientX; lastY = e.clientY;
      if (UI.viewMode === '3d') {
        $('chart-tooltip').classList.remove('show');
        window.LLMCube3D.orbitBy(dx, dy);
      } else {
        UI.panX = dStart.px + (e.clientX - dStart.x);
        UI.panY = dStart.py + (e.clientY - dStart.y);
        renderActiveChart();
      }
      return;
    }
    if (UI.viewMode === '3d' && UI.tab === 'chart' && e.target === $('cube-canvas')) {
      const rect = vp.getBoundingClientRect();
      const lx = e.clientX - rect.left, ly = e.clientY - rect.top;
      if (window.LLMCube3D.hitTestGizmo && window.LLMCube3D.hitTestGizmo(lx, ly)) return;
      const hit = window.LLMCube3D.hitTest(lx, ly);
      const tip = $('chart-tooltip');
      if (hit) {
        vp.style.cursor = 'pointer';
        window.LLMCube3D.setHoveredId(hit.m.id);
        const tw = tip.offsetWidth || 280, th = tip.offsetHeight || 175;
        let tl = lx + 14;
        if (tl + tw > vp.clientWidth - 8) tl = lx - tw - 14;
        tip.style.left = Math.max(8, Math.min(vp.clientWidth - tw - 8, tl)) + 'px';
        tip.style.top = Math.max(8, Math.min(vp.clientHeight - th - 8, ly - 20)) + 'px';
        tip.innerHTML = buildTooltipHTML(hit.m);
        tip.classList.add('show');
      } else {
        vp.style.cursor = 'grab';
        window.LLMCube3D.setHoveredId(null);
        tip.classList.remove('show');
      }
    }
  });

  window.addEventListener('mouseup', (e) => {
    if (dragging && !moved) {
      if (UI.viewMode === '3d') {
        const rect = vp.getBoundingClientRect();
        if (window.LLMCube3D.hitTestGizmo?.(e.clientX - rect.left, e.clientY - rect.top)) { dragging = false; vp.classList.remove('dragging'); return; }
        const hit = window.LLMCube3D.hitTest(e.clientX - rect.left, e.clientY - rect.top);
        UI.selectedModelId = hit ? hit.m.id : null;
        renderInspector(); renderActiveChart();
      } else if (UI.selectedModelId) {
        UI.selectedModelId = null; renderInspector(); renderActiveChart();
      }
    }
    dragging = false; vp.classList.remove('dragging');
  });

  // Table, Workbench, Patch Hub Buttons
  $('btn-add-model').onclick = () => openModelEditor(null, true);
  $('btn-hf-import-tbl').onclick = openHFImportModal;
  document.querySelectorAll('th[data-sort]').forEach(th => {
    th.onclick = () => {
      const k = th.dataset.sort;
      UI.tableSort = UI.tableSort.key === k ? { key: k, dir: UI.tableSort.dir === 'asc' ? 'desc' : 'asc' } : { key: k, dir: 'desc' };
      renderTable();
    };
  });
  $('btn-clone-hw').onclick = () => {
    const c = JSON.parse(JSON.stringify(getActiveHW())); c.id = 'rig-' + Date.now(); c.name += ' (Copy)'; c.category = 'Custom';
    DB.hardwareProfiles.unshift(c); DB.activeHardwareId = c.id; saveDB(); fullRefresh(); showToast('Rig cloned');
  };
  $('btn-new-hw').onclick = () => {
    const id = 'rig-' + Date.now();
    DB.hardwareProfiles.unshift({ id, name: 'Custom Rig', category: 'Custom', os: 'Linux', cpu: 'Custom CPU', cpuCores: 8, unifiedMemory: false, ramGiB: 64, ramBandwidthGBs: 60, swapGiB: 32, nvmeReadGBs: 7.0, estPowerWatts: 350, estCostUsd: 1600, gpus: [{ id: 'CUDA0', name: 'GPU 24GB', vendor: 'nvidia', vramMiB: 24576, arch: 'sm_120', pcie: 'PCIe 4.0 x16', pcieBandwidthGBs: 24.0, bandwidthGBs: 700, usableVramMiB: 22500, reserveMiB: 256, hasDisplay: true, role: 'primary-compute-and-cache' }] });
    DB.activeHardwareId = id; saveDB(); fullRefresh(); showToast('Created custom rig');
  };
  $('btn-del-hw').onclick = () => {
    if (DB.hardwareProfiles.length <= 1) return;
    DB.hardwareProfiles = DB.hardwareProfiles.filter(h => h.id !== DB.activeHardwareId);
    DB.activeHardwareId = DB.hardwareProfiles[0].id; saveDB(); fullRefresh(); showToast('Rig deleted');
  };
  $('btn-reset-params').onclick = () => { DB.testingParams = loadSeedDB().testingParams; saveDB(); fullRefresh(); showToast('Parameters reset'); };
  $('btn-add-quant').onclick = () => openQuantEditor(null);
  $('btn-add-engine').onclick = () => openEngineEditor(null);
  $('btn-add-cal').onclick = () => openCalibrationEditor({
    id: 'cal-' + Date.now(), hardwareId: DB.activeHardwareId, modelId: DB.models[0]?.id || 'model',
    engineId: DB.activeEngineId, quantId: DB.activeQuantId, ctxTokens: DB.activeCtxTokens,
    ppTps: 500, tgTps: 50, vmSwapMiB: 0, freeRamGiB: 20, kvType: 'q8_0', topology: 'Single GPU', ncmoe: 0, mtp: false, note: 'Measured benchmark'
  });

  const dropzone = $('patch-dropzone'), fileInp = $('patch-file-input');
  dropzone.onclick = () => fileInp.click();
  fileInp.onchange = (e) => { const f = e.target.files[0]; if (!f) return; const r = new FileReader(); r.onload = () => { $('patch-textarea').value = r.result; handleDroppedJSON(r.result); }; r.readAsText(f); };
  $('btn-validate-patch').onclick = () => handleDroppedJSON($('patch-textarea').value);
  $('btn-parse-hf-text').onclick = () => { try { openModelEditor(window.LLMHFParser.parseHFConfigToModel(JSON.parse($('patch-textarea').value)), true); } catch (e) { showToast('Invalid JSON: ' + e.message); } };
  $('btn-clear-patch').onclick = () => { $('patch-textarea').value = ''; };
  $('btn-bake-html').onclick = bakeStandaloneHTML;
  $('btn-sync-remote').onclick = () => syncRemoteFeed(false);
  $('btn-export-db').onclick = () => downloadFile(`llm_landscape_db_${new Date().toISOString().slice(0, 10)}.json`, JSON.stringify(DB, null, 2));
  $('btn-export-template').onclick = () => downloadFile('llm_landscape_patch_template_v2.json', JSON.stringify({ schemaVersion: '2.0.0', mode: 'patch', models: [{ id: 'example-2027', name: 'Example Model', org: 'Example Lab', releaseDate: '2027-01-15', weights: 'open', weightFormat: 'fp16-bf16', license: 'Apache 2.0', archFamily: 'MoE', totalParamsB: 120, activeParamsB: 8, contextK: 512, kvArch: 'mla', kvGiBPer128kQ8: 0.45, hasMtp: true, capabilityScore: 95, verifiedIntelligence: true, intelligence: { intelIndex: 95, elo: 1490, reasoning: 94, coding: 93, agentic: 92, math: 95 }, notes: 'Schema 2.0.0 template.' }] }, null, 2));
  $('btn-factory-reset').onclick = () => { localStorage.removeItem(STORAGE_KEY); DB = loadSeedDB(); fullRefresh(); showToast('Reset to factory seed'); };

  let dragDepth = 0;
  window.addEventListener('dragenter', (e) => { e.preventDefault(); dragDepth++; $('global-drop-overlay').classList.add('show'); });
  window.addEventListener('dragover', (e) => e.preventDefault());
  window.addEventListener('dragleave', () => { dragDepth--; if (dragDepth <= 0) { dragDepth = 0; $('global-drop-overlay').classList.remove('show'); } });
  window.addEventListener('drop', (e) => {
    e.preventDefault(); dragDepth = 0; $('global-drop-overlay').classList.remove('show');
    const f = e.dataTransfer?.files?.[0]; if (!f) return;
    const r = new FileReader(); r.onload = () => { $('patch-textarea').value = r.result; handleDroppedJSON(r.result); }; r.readAsText(f);
  });

  function syncBackdrop() {
    const bd = $('drawer-backdrop');
    if (!bd) return;
    const compact = window.innerWidth <= 1180;
    const show = compact && UI.tab === 'chart' && (UI.railOpen || Boolean(UI.selectedModelId));
    bd.classList.toggle('show', show);
  }
  if ($('drawer-backdrop')) {
    $('drawer-backdrop').onclick = () => {
      UI.railOpen = false;
      UI.selectedModelId = null;
      renderControls();
      renderInspector();
      renderActiveChart();
    };
  }
  window.addEventListener('resize', () => {
    syncBackdrop();
    if (UI.tab === 'chart') renderActiveChart();
  });
  if (typeof ResizeObserver !== 'undefined') {
    new ResizeObserver(() => { if (UI.tab === 'chart') renderActiveChart(); }).observe(vp);
  }

  // Boot
  applyHashState();
  fullRefresh();
  syncRemoteFeed(true);
})();
