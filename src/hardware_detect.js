(function (root) {
  'use strict';

  function detectOS() {
    const ua = (navigator.userAgent || '').toLowerCase();
    const plat = (navigator.userAgentData?.platform || navigator.platform || '').toLowerCase();
    if (ua.includes('android')) return 'android';
    if (plat.includes('mac') || ua.includes('mac os')) return 'macos';
    if (plat.includes('win') || ua.includes('windows')) return 'windows';
    if (plat.includes('linux') || ua.includes('linux')) return 'linux';
    return 'linux';
  }

  function matchGpuFromCatalog(rendererStr, catalog) {
    const s = String(rendererStr || '').toLowerCase();
    if (!s || !Array.isArray(catalog)) return null;
    const sorted = catalog.slice().sort((a, b) => b.pattern.length - a.pattern.length);
    return sorted.find(entry => s.includes(entry.pattern.toLowerCase())) || null;
  }

  async function detectBrowserHardware(db) {
    const os = detectOS();
    const logicalThreads = navigator.hardwareConcurrency || 8;
    const approxRamGiB = navigator.deviceMemory ? Math.max(8, navigator.deviceMemory * 2) : 16;
    let rawGpuStr = '';
    let detectMethod = 'CPU Fallback';

    if (typeof navigator !== 'undefined' && navigator.gpu) {
      try {
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
        if (adapter) {
          const info = adapter.info || (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : null);
          if (info) {
            rawGpuStr = [info.vendor, info.architecture, info.device, info.description].filter(Boolean).join(' ').trim();
            if (rawGpuStr) detectMethod = 'WebGPU';
          }
        }
      } catch (_) {}
    }

    if (!rawGpuStr && typeof document !== 'undefined') {
      try {
        const canvas = document.createElement('canvas');
        const gl = canvas.getContext('webgl2') || canvas.getContext('webgl');
        if (gl) {
          const ext = gl.getExtension('WEBGL_debug_renderer_info');
          if (ext) {
            rawGpuStr = String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) || '').trim();
            if (rawGpuStr) detectMethod = 'WebGL2';
          }
        }
      } catch (_) {}
    }

    const matched = matchGpuFromCatalog(rawGpuStr, db.gpuCatalog || []);
    const isApple = os === 'macos' && (matched?.vendor === 'apple' || rawGpuStr.toLowerCase().includes('apple'));
    const gpus = matched ? [{
      id: matched.vendor === 'apple' ? 'METAL0' : matched.vendor === 'amd' ? 'ROCM0' : 'CUDA0',
      name: matched.name,
      vendor: matched.vendor,
      vramMiB: matched.vramMiB,
      usableVramMiB: matched.unified ? matched.vramMiB : Math.max(1024, matched.vramMiB - 1600),
      reserveMiB: 256,
      arch: matched.arch,
      pcie: matched.unified ? 'Unified Memory' : 'PCIe Auto',
      pcieBandwidthGBs: matched.pcieBandwidthGBs || 16.0,
      bandwidthGBs: matched.bandwidthGBs,
      hasDisplay: true,
      role: 'primary-compute-and-cache'
    }] : [];

    const rig = {
      id: 'detected-browser-rig',
      name: matched ? `Detected: ${matched.name}` : `Detected: ${os.toUpperCase()} (${logicalThreads}t)`,
      category: 'Auto-Detected',
      os: os.toUpperCase(),
      cpu: `${logicalThreads} Logical Threads (Browser Estimate)`,
      cpuCores: Math.max(2, Math.round(logicalThreads / 2)),
      unifiedMemory: Boolean(matched?.unified || isApple),
      ramGiB: matched?.unified ? Math.max(16, Math.round((matched.vramMiB / 1024) * 1.33)) : approxRamGiB,
      ramBandwidthGBs: matched?.unified ? matched.bandwidthGBs : (approxRamGiB >= 32 ? 60 : 42),
      swapGiB: 16,
      nvmeReadGBs: 5.0,
      estPowerWatts: matched ? 320 : 95,
      estCostUsd: 1200,
      gpus
    };

    return {
      os, detectMethod, rawGpuStr, matchedGpu: matched, rig,
      exactProbeNeeded: true,
      note: 'Browser APIs cap RAM and hide secondary GPUs/NVMe speed. Run the OS probe command for exact multi-GPU specs.'
    };
  }

  function getOsProbeCommand(os) {
    if (os === 'windows') {
      return `powershell -NoProfile -Command "$ram=[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB); $cpu=(Get-CimInstance Win32_Processor | Select-Object -First 1); $gpus=@(); if(Get-Command nvidia-smi -ErrorAction SilentlyContinue){ $gpus=(nvidia-smi --query-gpu=index,name,memory.total,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader,nounits | ForEach-Object { $p=$_ -split ','; @{id=('CUDA'+$p[0].Trim());name=$p[1].Trim();vendor='nvidia';vramMiB=[int]$p[2].Trim();pcie=('PCIe '+$p[3].Trim()+'.0 x'+$p[4].Trim())} }) } else { $gpus=(Get-CimInstance Win32_VideoController | ForEach-Object { @{id='GPU0';name=$_.Name;vendor='unknown';vramMiB=[math]::Round($_.AdapterRAM/1MB);pcie='PCIe'} }) }; @{os='Windows';cpu=$cpu.Name.Trim();cpuCores=$cpu.NumberOfCores;ramGiB=$ram;gpus=$gpus} | ConvertTo-Json -Depth 4"`;
    }
    if (os === 'macos') {
      return `python3 -c "import json,subprocess; mem=int(subprocess.check_output(['sysctl','-n','hw.memsize']))//(1024**3); cores=int(subprocess.check_output(['sysctl','-n','hw.physicalcpu'])); cpu=subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string']).decode().strip(); print(json.dumps({'os':'macOS','cpu':cpu,'cpuCores':cores,'ramGiB':mem,'unifiedMemory':True,'gpus':[{'id':'METAL0','name':cpu+' GPU','vendor':'apple','vramMiB':int(mem*0.75*1024),'pcie':'Unified Memory'}]}))"`;
    }
    return `python3 -c "import json,os,shutil,subprocess; mem=round(os.sysconf('SC_PAGE_SIZE')*os.sysconf('SC_PHYS_PAGES')/(1024**3)); cores=os.cpu_count() or 8; cpu=next((l.split(':')[1].strip() for l in open('/proc/cpuinfo') if 'model name' in l),'Linux CPU'); gpus=[]; (shutil.which('nvidia-smi') and [gpus.append({'id':'CUDA'+p[0].strip(),'name':p[1].strip(),'vendor':'nvidia','vramMiB':int(p[2].strip()),'pcie':f'PCIe {p[3].strip()}.0 x{p[4].strip()}'}) for p in (line.split(',') for line in subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.total,pcie.link.gen.current,pcie.link.width.current','--format=csv,noheader,nounits']).decode().splitlines() if line.strip())]); print(json.dumps({'os':'Linux','cpu':cpu,'cpuCores':max(2,cores//2),'ramGiB':mem,'gpus':gpus}))"`;
  }

  function parsePcieBandwidth(pcieStr) {
    const m = String(pcieStr || '').match(/(\d)\.0\s*x(\d+)/i);
    if (!m) return 16.0;
    const gen = Number(m[1]), lanes = Number(m[2]);
    const perLane = gen >= 5 ? 3.1 : gen === 4 ? 1.55 : gen === 3 ? 0.78 : 0.4;
    return +(perLane * lanes).toFixed(1);
  }

  function parseHardwareProbeJSON(rawText, db) {
    const data = JSON.parse(rawText);
    const catalog = db.gpuCatalog || [];
    const rawGpus = Array.isArray(data.gpus) ? data.gpus : [];
    const unified = Boolean(data.unifiedMemory || String(data.os || '').toLowerCase().includes('mac'));
    const gpus = rawGpus.map((g, idx) => {
      const cat = matchGpuFromCatalog(g.name, catalog);
      const vram = Number(g.vramMiB) || cat?.vramMiB || 8192;
      const pcie = g.pcie || 'PCIe 4.0 x16';
      const pcieBW = unified ? (cat?.bandwidthGBs || 400) : parsePcieBandwidth(pcie);
      return {
        id: g.id || `GPU${idx}`,
        name: g.name || cat?.name || `GPU ${idx}`,
        vendor: g.vendor && g.vendor !== 'unknown' ? g.vendor : (cat?.vendor || 'nvidia'),
        vramMiB: vram,
        usableVramMiB: unified ? vram : Math.max(1024, vram - (idx === 0 ? 1600 : 256)),
        reserveMiB: 256,
        arch: g.arch || cat?.arch || 'auto',
        pcie,
        pcieBandwidthGBs: pcieBW,
        bandwidthGBs: Number(g.bandwidthGBs) || cat?.bandwidthGBs || 450,
        hasDisplay: idx === 0,
        role: idx === 0 ? 'primary-compute-and-cache' : (pcieBW <= 4.0 ? 'static-layers-and-kv-only' : 'secondary')
      };
    });

    const ramGiB = Math.max(4, Number(data.ramGiB) || 32);
    return {
      id: 'probed-' + Date.now().toString(36),
      name: gpus.length
        ? `Probed: ${gpus.map(g => g.name).join(' + ')} (${ramGiB}G RAM)`
        : `Probed: ${data.cpu || 'CPU-Only'} (${ramGiB}G RAM)`,
      category: 'Probed Local Rig',
      os: data.os || 'Linux',
      cpu: data.cpu || 'Unknown CPU',
      cpuCores: Number(data.cpuCores) || 8,
      unifiedMemory: unified,
      ramGiB,
      ramBandwidthGBs: Number(data.ramBandwidthGBs) || (unified ? (gpus[0]?.bandwidthGBs || 400) : (ramGiB >= 64 ? 75 : 48)),
      swapGiB: Number(data.swapGiB) || 32,
      nvmeReadGBs: Number(data.nvmeReadGBs) || 6.0,
      estPowerWatts: gpus.length ? 120 + gpus.length * 220 : 120,
      estCostUsd: 1500,
      gpus
    };
  }

  root.LLMHardwareDetect = {
    detectOS, matchGpuFromCatalog, detectBrowserHardware, getOsProbeCommand, parseHardwareProbeJSON
  };
})(typeof window !== 'undefined' ? window : globalThis);
