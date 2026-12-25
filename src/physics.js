(function (root) {
  'use strict';

  function fmtCtx(tok) {
    return tok >= 1048576 ? (tok / 1048576) + 'M' : Math.round(tok / 1024) + 'K';
  }

  function parseGpuIndex(g, fallbackIdx) {
    const m = String(g.id || '').match(/(\d+)/);
    return m ? m[1] : String(fallbackIdx);
  }

  function computeKvGiB(model, ctxTokens, kvType, tp) {
    const attn = model.attention || {};
    const bytesPerElem = kvType === 'q4_0' ? 0.52 : kvType === 'fp16' ? 2.0 : 1.04;
    const precScale = kvType === 'q4_0' ? 0.5 : kvType === 'fp16' ? 1.85 : 1.0;
    const kv128 = attn.kvGiBPer128kQ8 ?? model.kvGiBPer128kQ8;
    const nLayers = attn.nLayers ?? model.nLayers;
    const swaLayers = attn.swaLayers ?? model.swaLayers ?? 0;
    const swaWindow = attn.swaWindow ?? model.swaWindow ?? 2048;

    if (typeof kv128 === 'number' && kv128 > 0) {
      if (swaLayers > 0 && nLayers > 0 && swaWindow > 0) {
        const globalFrac = Math.max(0.05, (nLayers - swaLayers) / nLayers);
        const swaFrac = 1 - globalFrac;
        const refEff = globalFrac * 131072 + swaFrac * Math.min(131072, swaWindow);
        const curEff = globalFrac * ctxTokens + swaFrac * Math.min(ctxTokens, swaWindow);
        return +(Math.max(0.04, kv128 * (curEff / refEff) * precScale)).toFixed(2);
      }
      return +(Math.max(0.04, kv128 * (ctxTokens / 131072) * precScale)).toFixed(2);
    }

    const nKvHeads = attn.nKvHeads ?? model.nKvHeads;
    const headDim = attn.headDim ?? model.headDim;
    if (nLayers && nKvHeads && headDim) {
      const globL = Math.max(0, nLayers - swaLayers);
      const totalElems = 2 * nKvHeads * headDim * (globL * ctxTokens + swaLayers * Math.min(ctxTokens, swaWindow));
      return +(Math.max(0.04, (totalElems * bytesPerElem) / (1024 ** 3))).toFixed(2);
    }

    const attnFactor = model.linearOrSparseAttn ? tp.linearSparseKvCompression : 1.0;
    const paramScale = Math.pow(Math.min(model.totalParamsB || 35, 140) / 35, 0.42);
    return +(Math.max(0.12, ctxTokens * tp.kvBytesPerTokenBase * paramScale * precScale * attnFactor)).toFixed(2);
  }

  function computeCouponCollectorMoeHitRate(model, moeCacheMiB, weightsGiB, offloadedFrac, fallbackRate) {
    if (moeCacheMiB <= 0 || offloadedFrac <= 0.01) return 0;
    const nTot = model.nExpertsTotal || 0;
    const nAct = model.nExpertsActive || 0;
    if (nTot <= 1 || nAct <= 0) return fallbackRate;
    const cacheGiB = moeCacheMiB / 1024;
    const offloadedGiB = Math.max(0.1, weightsGiB * offloadedFrac);
    const cacheCoverage = Math.min(0.95, cacheGiB / offloadedGiB);
    const zipfSkew = Math.pow(cacheCoverage, 0.52);
    const activePressure = Math.max(0.45, 1 - (nAct / Math.max(8, nTot)) * 0.65);
    return Math.max(0.05, Math.min(0.92, zipfSkew * activePressure));
  }

  function checkEngineCompatibility(model, hw, eng) {
    const vendors = Array.isArray(eng.vendors) ? eng.vendors : ['nvidia', 'amd', 'apple', 'intel', 'cpu'];
    const hwVendors = (hw.gpus && hw.gpus.length)
      ? Array.from(new Set(hw.gpus.map(g => g.vendor || 'nvidia')))
      : ['cpu'];
    const isTernary = model.weightFormat === 'ternary-1.58' || model.weightFormat === 'binary-1bit';

    if (eng.ternaryOnly && !isTernary) {
      return { ok: false, reason: `${eng.name} only executes native 1.58-bit ternary models.` };
    }
    if (isTernary && !eng.supportsTernary) {
      return { ok: false, reason: `${eng.name} does not support native 1.58-bit ternary weight packing.` };
    }
    const vendorMatch = hwVendors.some(v => vendors.includes(v)) || vendors.includes('cpu');
    if (!vendorMatch) {
      return { ok: false, reason: `${eng.name} requires [${vendors.join('/')}] hardware; active rig has [${hwVendors.join('/')}].` };
    }
    return { ok: true, reason: null };
  }

  function buildLaunchCommand(model, hw, eng, quant, ctxTokens, cfg) {
    const safeSlug = model.id.replace(/[^a-z0-9-]/gi, '_');
    const hfRef = model.hfRepo || safeSlug;
    const isLongCtx = ctxTokens >= 524288;
    const activeGpus = (cfg.gpuAllocs || []).filter(a => a.usedGiB > 0.05);
    const primaryVendor = activeGpus[0]?.gpu?.vendor || 'cpu';
    const hasCuda = primaryVendor === 'nvidia';
    const cudaIds = activeGpus.length ? activeGpus.map(a => parseGpuIndex(a.gpu, a.idx)).join(',') : '0';
    const envPrefix = hasCuda ? `CUDA_VISIBLE_DEVICES=${cudaIds} ` : (primaryVendor === 'amd' ? `HIP_VISIBLE_DEVICES=${cudaIds} ` : '');
    const splitArg = activeGpus.length > 1
      ? ` --tensor-split ${activeGpus.map(a => a.usedGiB.toFixed(2)).join(',')}`
      : '';
    const kvTypeClean = cfg.kvTypeRaw || 'q8_0';
    const mtpArg = cfg.mtpApplied ? ' --spec-type draft-mtp --spec-draft-n-max 2' : '';
    const kvHostArg = cfg.kvHostMiB > 0 ? ` --kv-host-mib ${cfg.kvHostMiB}` : '';
    const cacheArg = cfg.moeCacheMiB > 0 ? ` --moe-cache-mib ${cfg.moeCacheMiB}` : '';
    const ncmoeArg = cfg.ncmoe > 0 ? ` -ncmoe ${cfg.ncmoe}` : '';
    const modelPath = `./models/${safeSlug}-${quant.id}.gguf`;
    const threads = Math.max(4, hw.cpuCores || 8);

    if (eng.cmdStyle === 'bitnet') {
      return `${eng.binary} -m ${modelPath} -t ${threads} -c ${ctxTokens} -n 512`;
    }
    if (eng.cmdStyle === 'ollama') {
      return `OLLAMA_CONTEXT_LENGTH=${ctxTokens} ${eng.binary} ${safeSlug}`;
    }
    if (eng.cmdStyle === 'mlx') {
      return `${eng.binary} --model ${hfRef} --max-kv-size ${ctxTokens}`;
    }
    if (eng.cmdStyle === 'vllm') {
      const tpSize = Math.max(1, activeGpus.length);
      return `${envPrefix}${eng.binary} ${hfRef} --tensor-parallel-size ${tpSize} --max-model-len ${ctxTokens} --gpu-memory-utilization 0.90`;
    }
    if (eng.cmdStyle === 'sglang') {
      const tpSize = Math.max(1, activeGpus.length);
      return `${envPrefix}${eng.binary} --model-path ${hfRef} --tp ${tpSize} --context-length ${ctxTokens}`;
    }
    if (eng.cmdStyle === 'exl3') {
      return `${envPrefix}${eng.binary} --model-name ${safeSlug} --max-seq-len ${ctxTokens} --cache-mode ${kvTypeClean.toUpperCase()}`;
    }
    if (eng.cmdStyle === 'ik_llama') {
      const moeCpuArg = cfg.ncmoe > 0 ? ' -ot "exps=CPU"' : '';
      const ngl = activeGpus.length ? 999 : 0;
      return `${envPrefix}${eng.binary} -m ${modelPath} -c ${ctxTokens} -ngl ${ngl}${splitArg} -fa --cache-type-k ${kvTypeClean} --cache-type-v ${kvTypeClean} -rtr${moeCpuArg} -t ${threads} -b 1024 -ub 256`;
    }
    if (eng.cmdStyle === 'llama') {
      const ngl = activeGpus.length ? 999 : 0;
      return `${envPrefix}${eng.binary} -m ${modelPath} -c ${ctxTokens} -ngl ${ngl}${splitArg} --flash-attn on --cache-type-k ${kvTypeClean} --cache-type-v ${kvTypeClean}${ncmoeArg} -t ${threads} -b 1024 -ub 128${mtpArg}`;
    }
    return `${envPrefix}${eng.binary} -m ${modelPath} -c ${ctxTokens} -ngl 999${splitArg} --flash-attn on --cache-type-k ${kvTypeClean} --cache-type-v ${kvTypeClean} --load-mode mmap${ncmoeArg}${cacheArg}${kvHostArg} --prefill-ubatch ${isLongCtx ? 2048 : 1024} -b 1024 -ub 128${mtpArg}`;
  }

  function simulatePhysicsRaw(model, hw, eng, quant, ctxTokens, mtpEnabled, loraEnabled, tp) {
    const isMoE = String(model.archFamily || model.arch || '').includes('MoE');
    const isBinary = model.weightFormat === 'binary-1bit';
    const isTernary = model.weightFormat === 'ternary-1.58' || isBinary;

    // Select effective bpw: ternary models never expand above 2.1 bpw on native ternary quants
    const effectiveBpw = isTernary
      ? (isBinary ? (quant.format === 'binary-1bit' ? quant.bpw : 1.125) : (quant.format === 'ternary-1.58' ? quant.bpw : 1.69))
      : quant.bpw;
    const drafterParams = (mtpEnabled && model.drafterParamsB) ? model.drafterParamsB : 0;
    const weightsGiB = +(((model.totalParamsB + drafterParams) * effectiveBpw) / 8 * 1.04).toFixed(2);
    const activeDecodeB = model.activeParamsDecodeB || model.activeParamsB || model.totalParamsB;
    const activePrefillB = model.activeParamsPrefillB || activeDecodeB;
    const activeBytesGiB = (activeDecodeB * effectiveBpw) / 8;

    const isLongCtx = ctxTokens >= 524288;
    const kvTypeRaw = isLongCtx ? 'q4_0' : 'q8_0';
    const kvGiB = computeKvGiB(model, ctxTokens, kvTypeRaw, tp);
    const computeBufGiB = isTernary ? 0.55 : (isLongCtx ? 2.1 : 1.35);
    const footprintGiB = +(weightsGiB + kvGiB + computeBufGiB).toFixed(2);

    const displayDeltaMiB = (tp.displayOverheadMiB - 1600);
    const rawGpus = (eng.cpuFirst || !Array.isArray(hw.gpus)) ? [] : hw.gpus;

    const gpuCaps = rawGpus.map((g, idx) => {
      const baseUsable = g.usableVramMiB != null ? g.usableVramMiB : Math.max(512, (g.vramMiB || 8192) - (g.hasDisplay ? 1600 : 256));
      const adjUsable = baseUsable - (g.hasDisplay && !hw.unifiedMemory ? displayDeltaMiB : 0) - Math.max(g.reserveMiB || 0, tp.cudaGraphReserveMiB);
      const pcieGBs = g.pcieBandwidthGBs || (String(g.pcie || '').includes('3.0 x4') ? tp.pcie3x4EffGBs : tp.pcie4x8EffGBs);
      return { gpu: g, idx, capGiB: Math.max(0.4, adjUsable / 1024), pcieGBs, weightsGiB: 0, kvGiB: 0, otherGiB: 0, usedGiB: 0, active: true };
    });

    for (let i = 1; i < gpuCaps.length; i++) {
      const gc = gpuCaps[i];
      if (isLongCtx && gc.gpu.role === 'static-layers-and-kv-only' && eng.supportsKvHostOffload && kvGiB > gc.capGiB * 0.85) {
        gc.active = false;
      }
    }

    const activeGpus = gpuCaps.filter(g => g.active);
    const primaryGpu = activeGpus[0] || null;
    const totalActiveVram = activeGpus.reduce((s, g) => s + g.capGiB, 0);
    const ramUsable = Math.max(2, hw.ramGiB - tp.osRamReserveGiB);

    const moeCacheMiB = (isMoE && eng.supportsMoeCache && primaryGpu && footprintGiB > totalActiveVram)
      ? Math.min(2048, eng.moeCacheMaxMiB || 2048) : 0;
    const moeCacheGiB = moeCacheMiB / 1024;

    if (primaryGpu) {
      primaryGpu.otherGiB = Math.min(primaryGpu.capGiB * 0.65, computeBufGiB + moeCacheGiB);
    }

    // Place KV cache
    let remKv = kvGiB;
    const kvPreferred = [...activeGpus].sort((a, b) => (b.gpu.role === 'static-layers-and-kv-only' ? 1 : 0) - (a.gpu.role === 'static-layers-and-kv-only' ? 1 : 0));
    const kvVramCap = (isLongCtx && eng.supportsKvHostOffload && kvGiB > totalActiveVram * 0.35) ? Math.min(kvGiB, 1.5) : kvGiB;
    let remKvVramTarget = kvVramCap;
    for (const gc of kvPreferred) {
      const free = Math.max(0, gc.capGiB - gc.otherGiB - gc.kvGiB);
      const take = Math.min(remKvVramTarget, free * (gc.idx === 0 ? 0.55 : 0.85));
      gc.kvGiB += take;
      remKvVramTarget -= take;
      remKv -= take;
    }
    const kvInRam = Math.max(0, remKv);
    const kvHostMiB = (kvInRam > 0.1 && eng.supportsKvHostOffload)
      ? Math.min(eng.kvHostMaxMiB || 8192, Math.round(kvGiB * 1024)) : 0;

    // Place weights across active GPUs
    let remW = weightsGiB;
    let totalWInVram = 0;
    for (const gc of activeGpus) {
      const free = Math.max(0, gc.capGiB - gc.otherGiB - gc.kvGiB);
      const take = Math.min(remW, free);
      gc.weightsGiB = take;
      totalWInVram += take;
      remW -= take;
      gc.usedGiB = +(gc.weightsGiB + gc.kvGiB + gc.otherGiB).toFixed(2);
    }

    // Spill remaining weights to RAM, then NVMe mmap
    const ramPoolForW = hw.unifiedMemory
      ? Math.max(0, ramUsable - totalWInVram - kvGiB - computeBufGiB)
      : Math.max(0, ramUsable - kvInRam - (primaryGpu ? 0 : computeBufGiB));
    const wOnRam = Math.min(remW, ramPoolForW);
    remW -= wOnRam;
    const ramGiB = +(wOnRam + kvInRam + (primaryGpu ? 0 : Math.min(computeBufGiB, ramUsable))).toFixed(2);
    const nvmeGiB = +Math.max(0, remW).toFixed(2);
    const swapOverflowGiB = (!eng.supportsMmapZeroSwap && (wOnRam > 0.2 || nvmeGiB > 0.05)) ? +(wOnRam + nvmeGiB).toFixed(2) : 0;

    const vramFrac = Math.min(1, totalWInVram / Math.max(0.1, weightsGiB));
    const ramFrac = Math.min(1 - vramFrac, wOnRam / Math.max(0.1, weightsGiB));
    const nvmeFrac = Math.max(0, 1 - vramFrac - ramFrac);

    // Weighted HARMONIC MEAN effective VRAM bandwidth for sequential layer pipeline
    let effVramBW = primaryGpu ? (primaryGpu.gpu.bandwidthGBs || 448) : (hw.ramBandwidthGBs || 42);
    if (totalWInVram > 0.05) {
      let invSum = 0;
      for (const gc of activeGpus) {
        if (gc.weightsGiB > 0.01) {
          invSum += (gc.weightsGiB / totalWInVram) / Math.max(10, gc.gpu.bandwidthGBs || 448);
        }
      }
      if (invSum > 0) effVramBW = 1 / invSum;
    }

    // Cross-GPU PCIe transfer overhead
    const usedGpuList = activeGpus.filter(g => g.weightsGiB > 0.05);
    let pciePenaltySec = 0;
    if (usedGpuList.length > 1 && !hw.unifiedMemory) {
      const minLinkGBs = Math.min(...usedGpuList.map(g => g.pcieGBs));
      const crossTransferGiB = 0.014 * Math.pow(activeDecodeB / 10, 0.5);
      pciePenaltySec = crossTransferGiB / Math.max(1.0, minLinkGBs);
    }

    // Coupon-collector MoE cache hit rate
    const offloadedFrac = Math.max(0, 1 - vramFrac);
    const moeHitRate = isMoE ? computeCouponCollectorMoeHitRate(model, moeCacheMiB, weightsGiB, offloadedFrac, tp.moeCacheBaseHitRate) : 0;
    const effVramFrac = (isMoE && moeCacheGiB > 0)
      ? Math.min(0.95, vramFrac + moeHitRate * offloadedFrac)
      : vramFrac;
    const remFrac = 1 - effVramFrac;
    const effRamFrac = (ramFrac + nvmeFrac > 0) ? remFrac * (ramFrac / (ramFrac + nvmeFrac)) : 0;
    const effNvmeFrac = Math.max(0, remFrac - effRamFrac);

    const vramBW = effVramBW * 0.80;
    const ramBW = primaryGpu && !hw.unifiedMemory
      ? Math.min(hw.ramBandwidthGBs * tp.ramEffFactor, primaryGpu.pcieGBs * 3.8)
      : (hw.ramBandwidthGBs * tp.ramEffFactor);
    const nvmeBW = primaryGpu
      ? Math.min(hw.nvmeReadGBs * tp.nvmeMmapEffFactor, primaryGpu.pcieGBs)
      : (hw.nvmeReadGBs * tp.nvmeMmapEffFactor);

    // Native Ternary LUT CPU acceleration (adds/subtracts replace float multiply-accumulate)
    const ternaryLutBoost = isTernary
      ? ((quant.ternaryLutBoost || 1.8) * Math.min(1.6, Math.max(0.7, (hw.cpuCores || 8) / 8)))
      : 1.0;

    const kvReadPerTok = (kvGiB * 0.10) / Math.max(1, (ctxTokens / 1024) / 32);
    const effRamBW = isTernary && !primaryGpu ? (ramBW * ternaryLutBoost) : ramBW;
    const secPerTok =
      (activeBytesGiB * effVramFrac + (primaryGpu ? kvReadPerTok : 0)) / Math.max(1, vramBW) +
      (activeBytesGiB * effRamFrac + (!primaryGpu ? kvReadPerTok : 0)) / Math.max(1, effRamBW) +
      (activeBytesGiB * effNvmeFrac) / Math.max(0.2, nvmeBW) +
      pciePenaltySec +
      (isTernary ? 0.0012 : 0.0020);

    let decodeTps = (1 / secPerTok) * (eng.decodeBoost || 1.0);
    const spec = model.speculative || {};
    const mtpMax = Math.min(eng.mtpMaxCtx || 131072, spec.mtpMaxCtx || 131072);
    const mtpApplied = mtpEnabled && eng.supportsMtp && (spec.hasMtp || model.hasMtp) && ctxTokens <= mtpMax;
    if (mtpApplied) decodeTps *= (spec.speedupFactor || tp.mtpSpeedupFactor);
    if (loraEnabled) decodeTps *= tp.loraPenaltyFactor;
    if (!eng.supportsMmapZeroSwap && (wOnRam > 0.2 || nvmeGiB > 0.05)) {
      decodeTps = 0.05;
    }
    decodeTps = Math.max(0.03, Math.min(420, +decodeTps.toFixed(decodeTps < 2 ? 2 : 1)));

    let prefillTps = decodeTps * (eng.prefillBoost ? 14.0 * eng.prefillBoost : 4.5);
    if (primaryGpu && nvmeGiB === 0 && wOnRam <= 0.1) {
      prefillTps = Math.min(4200, Math.max(250, tp.prefillComputeBaseTps / Math.pow(activePrefillB / 10, 0.58))) * (eng.prefillBoost || 1.0);
    } else if (!primaryGpu && isTernary && nvmeGiB === 0) {
      prefillTps = decodeTps * 5.2;
    } else if (activePrefillB < activeDecodeB) {
      prefillTps *= Math.min(1.6, activeDecodeB / activePrefillB);
    }
    if (loraEnabled) prefillTps *= tp.loraPenaltyFactor;
    prefillTps = +Math.max(0.3, Math.min(4200, prefillTps)).toFixed(1);

    let tier = 'T1_VRAM';
    if (!eng.supportsMmapZeroSwap && (wOnRam > 0.2 || nvmeGiB > 0.05)) {
      tier = 'T4_DISK_CRAWL';
    } else if (primaryGpu && nvmeGiB === 0 && wOnRam <= 0.1) {
      tier = 'T1_VRAM';
    } else if (nvmeGiB === 0 && decodeTps >= tp.interactiveMinTps) {
      tier = 'T2_HYBRID_FAST';
    } else if (decodeTps >= tp.batchMinTps) {
      tier = 'T3_MMAP_VIABLE';
    } else {
      tier = 'T4_DISK_CRAWL';
    }

    const estNcmoe = (isMoE && primaryGpu && tier !== 'T1_VRAM') ? Math.min(64, Math.max(4, Math.round((1 - vramFrac) * 40))) : 0;
    const topology = !primaryGpu
      ? `CPU (${hw.cpuCores || 8}c${isTernary ? ' LUT' : ''})`
      : usedGpuList.length > 1
        ? `${usedGpuList.length}-GPU (${usedGpuList.map(g => g.usedGiB.toFixed(1)).join(',')})`
        : `${primaryGpu.gpu.id} (${hw.unifiedMemory ? 'Unified' : 'Single'})`;

    return {
      weightsGiB, kvGiB, footprintGiB, decodeTps, prefillTps, tier,
      gpuAllocs: gpuCaps, ramGiB, nvmeGiB, wOnRam, swapOverflowGiB,
      kvTypeRaw, kvHostMiB, moeCacheMiB, moeHitRate: +(moeHitRate * 100).toFixed(0),
      effVramBW: Math.round(effVramBW), ncmoe: estNcmoe, topology, mtpApplied, effectiveBpw
    };
  }

  function simulateModel(db, model, opts = {}) {
    const hw = opts.hw || db.hardwareProfiles.find(h => h.id === db.activeHardwareId) || db.hardwareProfiles[0];
    const eng = opts.eng || db.engineProfiles.find(e => e.id === db.activeEngineId) || db.engineProfiles[0];
    const quant = opts.quant || db.quantProfiles.find(q => q.id === db.activeQuantId) || db.quantProfiles[0];
    const ctxTokens = opts.ctxTokens || db.activeCtxTokens;
    const mtpEnabled = opts.mtpEnabled !== undefined ? opts.mtpEnabled : db.activeMtpEnabled;
    const loraEnabled = opts.loraEnabled !== undefined ? opts.loraEnabled : db.activeLoraEnabled;
    const tp = db.testingParams;

    if (model.weights === 'closed' || !model.totalParamsB) {
      return {
        runnable: false, compatible: true, tier: 'T5_CLOSED', confidence: 'PHYSICS', isEmpirical: false,
        weightsGiB: null, kvGiB: null, footprintGiB: null, decodeTps: null, prefillTps: null,
        gpuAllocs: [], ramGiB: 0, nvmeGiB: 0, topology: 'Cloud API', kvType: 'N/A',
        ncmoe: 0, moeCacheMiB: 0, kvHostMiB: 0, moeHitRate: 0, effVramBW: 0, warnings: [],
        explanation: 'Proprietary closed-weight model served via hosted cloud API.', command: null
      };
    }

    const compat = checkEngineCompatibility(model, hw, eng);
    const phys = simulatePhysicsRaw(model, hw, eng, quant, ctxTokens, mtpEnabled, loraEnabled, tp);
    const warnings = [];
    if (!compat.ok) warnings.push(`Engine Compatibility: ${compat.reason}`);
    if (model.weights === 'pending') warnings.push('Weights promised but not yet released (hypothetical simulation).');
    if (ctxTokens >= tp.nvfp4DeepRecallWarnCtx) warnings.push('Deep Recall Guard: Avoid nvfp4 KV cache at >=128K; use q8_0 up to 256K and q4_0 for 512K-1M.');
    if (!eng.supportsMmapZeroSwap && (phys.wOnRam > 0.2 || phys.nvmeGiB > 0.05)) {
      warnings.push(`${eng.name} requires full VRAM residency; footprint (${phys.footprintGiB} GiB) exceeds available VRAM.`);
    }
    if (phys.swapOverflowGiB > tp.maxSwapAlertGiB) {
      warnings.push(`Swap Thrash Alert: Overflow (${phys.swapOverflowGiB} GiB) exceeds maxSwapAlertGiB (${tp.maxSwapAlertGiB} GiB).`);
    }
    const slowChipset = phys.gpuAllocs.find(a => a.active && a.usedGiB > 0.1 && a.gpu.role === 'static-layers-and-kv-only' && a.pcieGBs <= 4.0);
    if (slowChipset) {
      warnings.push(`PCIe Link Guard (${slowChipset.gpu.id} @ ${slowChipset.pcieGBs} GB/s): Keep static layers and KV parked; avoid dynamic expert streaming.`);
    }
    if (phys.nvmeGiB > 0 && eng.supportsMmapZeroSwap) {
      warnings.push(`NVMe Demand-Paging: ${phys.nvmeGiB} GiB cold weights stream from NVMe (${hw.nvmeReadGBs} GB/s) via --load-mode mmap.`);
    }

    // 1) Exact MEASURED calibration anchor
    const exactCal = (db.calibrationAnchors || []).find(c =>
      c.hardwareId === hw.id && c.modelId === model.id && c.engineId === eng.id &&
      c.quantId === quant.id && c.ctxTokens === ctxTokens
    );
    if (exactCal) {
      const useMtp = mtpEnabled && exactCal.mtp;
      let tgTps = useMtp ? exactCal.tgTps : (exactCal.mtp ? +(exactCal.tgTps / tp.mtpSpeedupFactor).toFixed(1) : exactCal.tgTps);
      let ppTps = exactCal.ppTps;
      if (loraEnabled) { tgTps = +(tgTps * tp.loraPenaltyFactor).toFixed(1); ppTps = +(ppTps * tp.loraPenaltyFactor).toFixed(1); }
      const tier = tgTps >= tp.interactiveMinTps ? (phys.nvmeGiB === 0 && phys.wOnRam <= 0.1 ? 'T1_VRAM' : 'T2_HYBRID_FAST') : 'T3_MMAP_VIABLE';
      return {
        runnable: true, compatible: compat.ok, tier, confidence: 'MEASURED', isEmpirical: true,
        weightsGiB: phys.weightsGiB, kvGiB: phys.kvGiB, footprintGiB: phys.footprintGiB,
        decodeTps: tgTps, prefillTps: ppTps, gpuAllocs: phys.gpuAllocs, ramGiB: phys.ramGiB, nvmeGiB: phys.nvmeGiB,
        topology: exactCal.topology, kvType: exactCal.kvHostMiB > 0 ? `${exactCal.kvType} (--kv-host-mib ${exactCal.kvHostMiB})` : exactCal.kvType,
        ncmoe: exactCal.ncmoe, moeCacheMiB: exactCal.moeCacheMiB, kvHostMiB: exactCal.kvHostMiB,
        moeHitRate: phys.moeHitRate, effVramBW: phys.effVramBW, warnings,
        explanation: `MEASURED on ${hw.name}: ${exactCal.note} (VmSwap: ${exactCal.vmSwapMiB} MiB).`,
        command: buildLaunchCommand(model, hw, eng, quant, ctxTokens, { ...phys, kvTypeRaw: exactCal.kvType, ncmoe: exactCal.ncmoe, moeCacheMiB: exactCal.moeCacheMiB, kvHostMiB: exactCal.kvHostMiB, mtpApplied: useMtp })
      };
    }

    // 2) INTERPOLATED calibration anchor (same rig + model + engine)
    const rigAnchors = (db.calibrationAnchors || []).filter(c => c.hardwareId === hw.id && c.modelId === model.id && c.engineId === eng.id);
    if (rigAnchors.length > 0 && compat.ok) {
      const sameQuant = rigAnchors.filter(c => c.quantId === quant.id).sort((a, b) => a.ctxTokens - b.ctxTokens);
      let tgTps = null, ppTps = null, interpNote = '', ncmoe = phys.ncmoe, moeCacheMiB = phys.moeCacheMiB, kvHostMiB = phys.kvHostMiB;

      if (sameQuant.length >= 2) {
        let lo = null, hi = null;
        for (const a of sameQuant) {
          if (a.ctxTokens < ctxTokens) lo = a;
          if (a.ctxTokens > ctxTokens && !hi) hi = a;
        }
        if (lo && hi) {
          const t = (Math.log2(ctxTokens) - Math.log2(lo.ctxTokens)) / (Math.log2(hi.ctxTokens) - Math.log2(lo.ctxTokens));
          const loTg = (mtpEnabled && lo.mtp) ? lo.tgTps : (lo.mtp ? lo.tgTps / tp.mtpSpeedupFactor : lo.tgTps);
          const hiTg = (mtpEnabled && hi.mtp) ? hi.tgTps : (hi.mtp ? hi.tgTps / tp.mtpSpeedupFactor : hi.tgTps);
          tgTps = +(loTg + t * (hiTg - loTg)).toFixed(1);
          ppTps = +(lo.ppTps + t * (hi.ppTps - lo.ppTps)).toFixed(1);
          ncmoe = Math.round(lo.ncmoe + t * (hi.ncmoe - lo.ncmoe));
          moeCacheMiB = Math.round(lo.moeCacheMiB + t * (hi.moeCacheMiB - lo.moeCacheMiB));
          kvHostMiB = Math.round(lo.kvHostMiB + t * (hi.kvHostMiB - lo.kvHostMiB));
          interpNote = `Log-interpolated between verified ${fmtCtx(lo.ctxTokens)} (${loTg.toFixed(1)} t/s) and ${fmtCtx(hi.ctxTokens)} (${hiTg.toFixed(1)} t/s) anchors.`;
        }
      }

      if (tgTps === null) {
        const nearest = rigAnchors.slice().sort((a, b) =>
          (a.quantId === quant.id ? 0 : 10) + Math.abs(Math.log2(a.ctxTokens) - Math.log2(ctxTokens)) -
          ((b.quantId === quant.id ? 0 : 10) + Math.abs(Math.log2(b.ctxTokens) - Math.log2(ctxTokens)))
        )[0];
        const anchorQuant = db.quantProfiles.find(q => q.id === nearest.quantId) || quant;
        const physAnchor = simulatePhysicsRaw(model, hw, eng, anchorQuant, nearest.ctxTokens, nearest.mtp, false, tp);
        const anchorTg = (mtpEnabled && nearest.mtp && ctxTokens <= (eng.mtpMaxCtx || 131072))
          ? nearest.tgTps : (nearest.mtp ? nearest.tgTps / tp.mtpSpeedupFactor : nearest.tgTps);
        const tgScale = Math.max(0.2, Math.min(3.0, phys.decodeTps / Math.max(0.1, physAnchor.decodeTps)));
        const ppScale = Math.max(0.2, Math.min(3.0, phys.prefillTps / Math.max(0.1, physAnchor.prefillTps)));
        tgTps = +(Math.max(0.05, anchorTg * tgScale)).toFixed(1);
        ppTps = +(Math.max(0.5, nearest.ppTps * ppScale)).toFixed(1);
        interpNote = `Physics-ratio scaled from verified ${nearest.quantId} @ ${fmtCtx(nearest.ctxTokens)} anchor.`;
      }

      if (loraEnabled) { tgTps = +(tgTps * tp.loraPenaltyFactor).toFixed(1); ppTps = +(ppTps * tp.loraPenaltyFactor).toFixed(1); }
      const tier = (phys.nvmeGiB === 0 && phys.wOnRam <= 0.1) ? 'T1_VRAM'
        : (phys.nvmeGiB === 0 && tgTps >= tp.interactiveMinTps) ? 'T2_HYBRID_FAST'
        : (tgTps >= tp.batchMinTps ? 'T3_MMAP_VIABLE' : 'T4_DISK_CRAWL');

      return {
        runnable: true, compatible: true, tier, confidence: 'INTERPOLATED', isEmpirical: true,
        weightsGiB: phys.weightsGiB, kvGiB: phys.kvGiB, footprintGiB: phys.footprintGiB,
        decodeTps: tgTps, prefillTps: ppTps, gpuAllocs: phys.gpuAllocs, ramGiB: phys.ramGiB, nvmeGiB: phys.nvmeGiB,
        topology: phys.topology, kvType: kvHostMiB > 0 ? `${phys.kvTypeRaw} (--kv-host-mib ${kvHostMiB})` : phys.kvTypeRaw,
        ncmoe, moeCacheMiB, kvHostMiB, moeHitRate: phys.moeHitRate, effVramBW: phys.effVramBW, warnings,
        explanation: `INTERPOLATED on ${hw.name}: ${interpNote}`,
        command: buildLaunchCommand(model, hw, eng, quant, ctxTokens, { ...phys, ncmoe, moeCacheMiB, kvHostMiB })
      };
    }

    // 3) Roofline Physics Estimate
    const kvArch = model.attention?.kvArch || model.kvArch || 'gqa';
    let explanation = '';
    if (!compat.ok) {
      explanation = `Incompatible Engine/Hardware: ${compat.reason}`;
    } else if (phys.tier === 'T1_VRAM') {
      explanation = `Full VRAM Resident: ${phys.weightsGiB} GiB weights + ${phys.kvGiB} GiB ${phys.kvTypeRaw} KV (${kvArch}) fit inside ${hw.name} (harmonic BW ${phys.effVramBW} GB/s).`;
    } else if (phys.tier === 'T2_HYBRID_FAST') {
      explanation = (model.weightFormat === 'ternary-1.58' || model.weightFormat === 'binary-1bit')
        ? `Ternary 1.58-bit Fast Execution: ${phys.weightsGiB} GiB packed weights + ${phys.kvGiB} GiB KV run interactively at ~${phys.decodeTps} t/s.`
        : `Hybrid VRAM+RAM Fast: ${phys.moeCacheMiB > 0 ? `${phys.moeCacheMiB} MiB MoE cache (~${phys.moeHitRate}% hit rate) + ` : ''}hot layers in VRAM; ${phys.ramGiB} GiB streams from host RAM.`;
    } else if (phys.tier === 'T3_MMAP_VIABLE') {
      explanation = `mmap Viable Streaming: Hot layers pinned in VRAM+RAM; ${phys.nvmeGiB} GiB cold weights demand-paged from NVMe at ~${phys.decodeTps} t/s.`;
    } else {
      explanation = !eng.supportsMmapZeroSwap
        ? `${eng.name} OOM: Footprint (${phys.footprintGiB} GiB) exceeds available VRAM and engine does not support mmap offload.`
        : `Disk-I/O Bound Crawl: ${phys.weightsGiB} GiB footprint streams ${phys.nvmeGiB} GiB from NVMe at ~${phys.decodeTps} t/s.`;
    }

    return {
      runnable: true, compatible: compat.ok, tier: phys.tier, confidence: 'PHYSICS', isEmpirical: false,
      weightsGiB: phys.weightsGiB, kvGiB: phys.kvGiB, footprintGiB: phys.footprintGiB,
      decodeTps: compat.ok ? phys.decodeTps : 0.03, prefillTps: compat.ok ? phys.prefillTps : 0.3,
      gpuAllocs: phys.gpuAllocs, ramGiB: phys.ramGiB, nvmeGiB: phys.nvmeGiB,
      topology: phys.topology, kvType: phys.kvHostMiB > 0 ? `${phys.kvTypeRaw} (--kv-host-mib ${phys.kvHostMiB})` : phys.kvTypeRaw,
      ncmoe: phys.ncmoe, moeCacheMiB: phys.moeCacheMiB, kvHostMiB: phys.kvHostMiB,
      moeHitRate: phys.moeHitRate, effVramBW: phys.effVramBW, warnings, explanation,
      command: buildLaunchCommand(model, hw, eng, quant, ctxTokens, phys)
    };
  }

  function computeTcoComparison(db, model, sim, opts = {}) {
    const hw = opts.hw || db.hardwareProfiles.find(h => h.id === db.activeHardwareId) || db.hardwareProfiles[0];
    const tp = db.testingParams;
    const dailyM = opts.dailyTokensM ?? tp.dailyTokensM ?? 0.5;
    const usdPerKwh = opts.electricityUsdPerKwh ?? tp.electricityUsdPerKwh ?? 0.16;
    const rigCost = hw.estCostUsd || 1500;
    const watts = hw.estPowerWatts || 300;

    // Pick model's own API pricing if available, else closest intelligence-matched closed model
    let refName = model.name;
    let inPerM = model.apiInputPerM;
    let outPerM = model.apiOutputPerM;
    if (inPerM == null || outPerM == null) {
      const targetIntel = model.intelligence?.intelIndex || model.capabilityScore || 80;
      const closedWithPrice = db.models.filter(m => m.apiInputPerM != null && m.apiOutputPerM != null);
      if (closedWithPrice.length) {
        closedWithPrice.sort((a, b) => Math.abs((a.intelligence?.intelIndex || a.capabilityScore) - targetIntel) - Math.abs((b.intelligence?.intelIndex || b.capabilityScore) - targetIntel));
        refName = `${closedWithPrice[0].name} (closest API peer)`;
        inPerM = closedWithPrice[0].apiInputPerM;
        outPerM = closedWithPrice[0].apiOutputPerM;
      } else {
        inPerM = 1.0; outPerM = 4.0; refName = 'Mid-Tier Cloud API';
      }
    }

    const blendedPerM = (inPerM * 0.75) + (outPerM * 0.25);
    const monthlyApiUsd = +(dailyM * 30 * blendedPerM).toFixed(2);
    const activeTps = Math.max(0.5, sim.decodeTps || 15);
    const genHoursPerMonth = (dailyM * 1e6 * 0.25 * 30) / (activeTps * 3600);
    const monthlyElecUsd = +((genHoursPerMonth * (watts / 1000)) * usdPerKwh).toFixed(2);
    const monthlySavingsUsd = +(monthlyApiUsd - monthlyElecUsd).toFixed(2);
    const breakEvenMonths = monthlySavingsUsd > 0.5 ? +(rigCost / monthlySavingsUsd).toFixed(1) : null;

    return {
      refName, blendedPerM: +blendedPerM.toFixed(2), dailyTokensM: dailyM,
      monthlyApiUsd, monthlyElecUsd, monthlySavingsUsd, rigCostUsd: rigCost, breakEvenMonths
    };
  }

  root.LLMPhysics = {
    fmtCtx, computeKvGiB, computeCouponCollectorMoeHitRate,
    checkEngineCompatibility, buildLaunchCommand, simulateModel, computeTcoComparison
  };
})(typeof window !== 'undefined' ? window : globalThis);
