(function (root) {
  'use strict';

  function parseHFConfigToModel(cfg) {
    const archName = (Array.isArray(cfg.architectures) && cfg.architectures[0]) || cfg.model_type || 'Unknown';
    const nLayers = Number(cfg.num_hidden_layers || cfg.n_layer || 32);
    const hidden = Number(cfg.hidden_size || cfg.n_embd || 4096);
    const nHeads = Number(cfg.num_attention_heads || cfg.n_head || 32);
    const nKvHeads = Number(cfg.num_key_value_heads || nHeads);
    const headDim = Number(cfg.head_dim || Math.round(hidden / Math.max(1, nHeads)));
    const ctxTok = Number(cfg.max_position_embeddings || cfg.seq_length || 131072);
    const nExperts = Number(cfg.num_local_experts || cfg.n_routed_experts || cfg.num_experts || 0);
    const actExperts = Number(cfg.num_experts_per_tok || cfg.num_selected_experts || (nExperts ? 2 : 0));
    const vocab = Number(cfg.vocab_size || 128000);
    const ffnDim = Number(cfg.moe_intermediate_size || cfg.intermediate_size || hidden * 4);

    const isMoE = nExperts > 1;
    const isTernary = Boolean(
      String(cfg.model_type || '').toLowerCase().includes('bitnet') ||
      String(archName).toLowerCase().includes('bitnet') ||
      cfg.quantization_config?.quant_method === 'bitnet'
    );
    const swaWindow = Number(cfg.sliding_window || 0);
    let swaLayers = 0;
    if (Array.isArray(cfg.layer_types)) {
      swaLayers = cfg.layer_types.filter(t => String(t).includes('sliding')).length;
    } else if (swaWindow > 0 && cfg.sliding_window_pattern) {
      swaLayers = Math.round(nLayers * (1 - 1 / Number(cfg.sliding_window_pattern)));
    }

    let kvArch = 'gqa';
    let kvGiBPer128kQ8;
    if (cfg.kv_lora_rank) {
      kvArch = 'mla';
      const latent = Number(cfg.kv_lora_rank) + Number(cfg.qk_rope_head_dim || 64);
      kvGiBPer128kQ8 = +((nLayers * latent * 131072 * 1.04) / (1024 ** 3)).toFixed(2);
    } else if (swaLayers > 0) {
      kvArch = 'swa-gqa';
      const globL = Math.max(0, nLayers - swaLayers);
      kvGiBPer128kQ8 = +((2 * nKvHeads * headDim * (globL * 131072 + swaLayers * Math.min(131072, swaWindow || 2048)) * 1.04) / (1024 ** 3)).toFixed(2);
    } else {
      kvGiBPer128kQ8 = +((2 * nLayers * nKvHeads * headDim * 131072 * 1.04) / (1024 ** 3)).toFixed(2);
    }

    const attnPerLayer = hidden * (nHeads * headDim + 2 * nKvHeads * headDim + hidden);
    const mlpOne = 3 * hidden * ffnDim;
    const totalPerLayer = attnPerLayer + (isMoE ? mlpOne * nExperts : mlpOne);
    const activePerLayer = attnPerLayer + (isMoE ? mlpOne * Math.max(1, actExperts) : mlpOne);
    const embedParams = vocab * hidden * (cfg.tie_word_embeddings ? 1 : 2);
    const totalParamsB = +(((nLayers * totalPerLayer + embedParams) / 1e9)).toFixed(1);
    const activeParamsB = +(((nLayers * activePerLayer + embedParams) / 1e9)).toFixed(1);

    const slug = String(cfg._name_or_path || archName).toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '').slice(0, 38) || ('hf-' + Date.now());
    const hasMtp = Boolean(cfg.num_nextn_predict_layers);

    return {
      id: slug,
      name: cfg._name_or_path || archName,
      org: 'HF Import',
      releaseDate: new Date().toISOString().slice(0, 10),
      weights: 'open',
      license: 'Open',
      hfRepo: cfg._name_or_path || null,
      arch: isTernary ? 'Ternary-1.58 Dense' : (isMoE ? 'MoE' : 'Dense'),
      archFamily: isTernary ? 'Ternary-Dense' : (isMoE ? 'MoE' : 'Dense'),
      weightFormat: isTernary ? 'ternary-1.58' : 'fp16-bf16',
      totalParamsB,
      activeParamsB,
      activeParamsDecodeB: activeParamsB,
      activeParamsPrefillB: activeParamsB,
      drafterParamsB: 0,
      nExpertsTotal: isMoE ? nExperts : 0,
      nExpertsActive: isMoE ? actExperts : 0,
      contextK: Math.max(4, Math.round(ctxTok / 1024)),
      multimodal: cfg.vision_config ? ['text', 'vision'] : ['text'],
      linearOrSparseAttn: kvArch !== 'gqa',
      hasMtp,
      kvArch,
      kvGiBPer128kQ8,
      attention: { kvArch, kvGiBPer128kQ8, nLayers, nKvHeads, headDim, swaLayers, swaWindow, kvVerified: true },
      speculative: { hasMtp, mtpMaxCtx: hasMtp ? 131072 : 0, drafterName: hasMtp ? 'Native MTP' : null, estAcceptanceRate: hasMtp ? 0.65 : 0, speedupFactor: hasMtp ? 1.55 : 1.0 },
      capabilityScore: 78,
      codingScore: 72,
      verifiedIntelligence: false,
      intelligence: { intelIndex: 78, elo: 1415, reasoning: 76, coding: 76, agentic: 73, math: 77, verified: false, source: 'HF Import Default' },
      apiInputPerM: null,
      apiOutputPerM: null,
      operational: {
        recommendedQuants: isTernary ? ['I2_S', 'TL2', 'TQ1_0'] : ['UD-IQ4_XS', 'Q4_K_M'],
        recommendedKvType: 'q8_0',
        minZeroSwapGiB: +((totalParamsB * (isTernary ? 1.65 : 4.25) / 8) * 1.05 + kvGiBPer128kQ8 + 1.2).toFixed(1),
        deepRecallNotes: `Extracted from HF config.json: ${kvArch} KV = ${kvGiBPer128kQ8} GiB @ 128K q8_0.`,
        knownGotchas: isTernary ? 'Use bitnet.cpp or llama.cpp ternary kernels.' : 'Verify exact GGUF quant bpw and benchmark empirically.',
        supportedEngines: isTernary ? ['bitnet-cpp', 'llama-server', 'ik-llama-server'] : ['llama-server', 'ik-llama-server', 'bel-server', 'vllm-serve', 'sglang']
      },
      notes: `Imported from HF config.json (${archName}, ${nLayers}L, ${nKvHeads} KV heads, head_dim ${headDim}, ${kvArch}).`,
      tags: isTernary ? ['hf-import', 'ternary', '1.58-bit'] : ['hf-import']
    };
  }

  root.LLMHFParser = { parseHFConfigToModel };
})(typeof window !== 'undefined' ? window : globalThis);
