import argparse
import csv
import datetime
import io
import json
import math
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "db.json"
MODELS_DEV_URL = "https://models.dev/models.json"
MODELS_DEV_API_URL = "https://models.dev/api.json"
OPENROUTER_URL = "https://openrouter.ai/api/v1/models?output_modalities=all"
HF_RAW_URL = "https://huggingface.co/{repo}/raw/main/config.json"
HF_META_URL = "https://huggingface.co/api/models/{repo}?blobs=true"
LIVEBENCH_CONTENTS_URL = "https://api.github.com/repos/LiveBench/livebench.github.io/contents"
SWEBENCH_URL = "https://raw.githubusercontent.com/swe-bench/swe-bench.github.io/master/data/leaderboards.json"
HF_OLLB_URL = "https://datasets-server.huggingface.co/rows?dataset=open-llm-leaderboard%2Fcontents&config=default&split=train&offset=0&length=100"

CATALOG_CAP = 400
UA = "llm-landscape-sync/2.3 (+https://github.com/thewittyrobin/AI_ranking)"

HF_DISCOVERY_BUCKETS = [
    (
        "trending",
        [
            "https://huggingface.co/api/models?pipeline_tag=text-generation&sort=trendingScore&direction=-1&limit=40&full=true",
        ],
        40,
        4,
        False,
    ),
    (
        "binary_1bit",
        [
            "https://huggingface.co/api/models?search=1-bit&sort=likes&direction=-1&limit=20&full=true",
            "https://huggingface.co/api/models?search=1bit&sort=likes&direction=-1&limit=20&full=true",
            "https://huggingface.co/api/models?search=onebit&sort=likes&direction=-1&limit=12&full=true",
            "https://huggingface.co/api/models?search=billm&sort=likes&direction=-1&limit=12&full=true",
        ],
        15,
        3,
        True,
    ),
    (
        "ternary_158",
        [
            "https://huggingface.co/api/models?search=ternary&pipeline_tag=text-generation&sort=likes&direction=-1&limit=20&full=true",
            "https://huggingface.co/api/models?search=1.58&pipeline_tag=text-generation&sort=likes&direction=-1&limit=15&full=true",
            "https://huggingface.co/api/models?search=bitnet&pipeline_tag=text-generation&sort=likes&direction=-1&limit=15&full=true",
            "https://huggingface.co/api/models?search=bonsai&pipeline_tag=text-generation&sort=likes&direction=-1&limit=15&full=true",
            "https://huggingface.co/api/models?search=trilm&sort=likes&direction=-1&limit=10&full=true",
            "https://huggingface.co/api/models?search=maple&pipeline_tag=text-generation&sort=likes&direction=-1&limit=12&full=true",
        ],
        15,
        3,
        True,
    ),
    (
        "diffusion_llm",
        [
            "https://huggingface.co/api/models?search=diffusion&pipeline_tag=text-generation&sort=likes&direction=-1&limit=25&full=true",
        ],
        35,
        2,
        False,
    ),
    (
        "recurrent_ssm",
        [
            "https://huggingface.co/api/models?search=rwkv&pipeline_tag=text-generation&sort=likes&direction=-1&limit=15&full=true",
            "https://huggingface.co/api/models?search=xlstm&pipeline_tag=text-generation&sort=likes&direction=-1&limit=12&full=true",
            "https://huggingface.co/api/models?search=mamba&pipeline_tag=text-generation&sort=likes&direction=-1&limit=15&full=true",
            "https://huggingface.co/api/models?search=lfm&pipeline_tag=text-generation&sort=likes&direction=-1&limit=15&full=true",
        ],
        25,
        2,
        False,
    ),
    (
        "agent_coding",
        [
            "https://huggingface.co/api/models?search=agent&pipeline_tag=text-generation&sort=likes&direction=-1&limit=25&full=true",
            "https://huggingface.co/api/models?search=deepswe&pipeline_tag=text-generation&sort=likes&direction=-1&limit=12&full=true",
            "https://huggingface.co/api/models?search=deepcoder&pipeline_tag=text-generation&sort=likes&direction=-1&limit=12&full=true",
        ],
        100,
        3,
        False,
    ),
]

SKIP_HF_ORGS = {
    "unsloth", "bartowski", "lmstudio-community", "mlx-community", "thebloke",
    "mradermacher", "quantfactory", "ggml-org", "tensorblock", "maziyarpanahi",
    "neuralmagic", "hugging-quants", "turboderp", "lone-striker",
    "dealignai", "atomicchat", "os-software", "hikari07jp", "edwixx"
}
SKIP_REPO_TOKENS = (
    "gguf", "awq", "gptq", "exl2", "exl3", "bnb-4bit", "4bit", "8bit",
    "fp8", "int4", "int8", "mlx", "imatrix", "lora", "adapter", "abliterated"
)
NOISE_TOKENS = (
    "abliterated", "heretic", "uncensored", "crack", "lora", "adapter",
    "imatrix", "fake", "stable-diffusion", "magicprompt", "prompt-generator",
    "distilgpt2", "gpt2-", "llama-2-", "-image", "-asr", "-embedding",
    "-tts", "-ocr", "-whisper", "conll", "ner"
)
SKIP_OR_SUFFIXES = (":free", ":beta", ":extended", ":nitro", ":floor", ":online")
ALIAS_TOKENS = {"batch", "latest", "tee", "free", "beta", "extended", "nitro", "floor", "online", "exacto"}


def is_alias_slug(raw: str) -> bool:
    s = str(raw or "").lower()
    if any(s.endswith(suf) for suf in SKIP_OR_SUFFIXES):
        return True
    tail = s.split("/")[-1]
    parts = [p for p in re.split(r"[-:_]+", tail) if p]
    return bool(parts and parts[-1] in ALIAS_TOKENS)


def strip_pack_suffix(tail: str) -> str:
    s = str(tail or "")
    s = re.sub(r"(?i)-(gguf|unpacked|nvfp4|fp16|bf16|mlx(?:-\d+bit)?)$", "", s)
    s = re.sub(r"(?i)-(q\d_[a-z0-9_]+|tq\d_\d)$", "", s)
    return s


def fetch_text(url: str, timeout: int = 25, use_gh_token: bool = False) -> str:
    headers = {"User-Agent": UA, "Accept": "application/json,text/csv,*/*"}
    if use_gh_token and os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["GITHUB_TOKEN"]
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8")


def fetch_json(url: str, timeout: int = 25, use_gh_token: bool = False):
    return json.loads(fetch_text(url, timeout=timeout, use_gh_token=use_gh_token))


def norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


def slugify(s: str) -> str:
    val = re.sub(r"[^a-z0-9._-]+", "-", (s or "").lower()).strip(".-")
    return re.sub(r"-{2,}", "-", val)[:72]


def clamp_int(val: float, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(round(val))))


def parse_float(val):
    if val is None or val == "":
        return None
    try:
        num = float(str(val).strip().rstrip("%"))
    except (TypeError, ValueError):
        return None
    if math.isnan(num) or math.isinf(num):
        return None
    return num


def parse_or_price_per_m(val):
    num = parse_float(val)
    if num is None or num < 0:
        return None
    return round(num * 1_000_000.0, 4)


def parse_models_dev_price(val):
    num = parse_float(val)
    if num is None or num < 0:
        return None
    return round(num, 4)


def fetch_livebench_index():
    idx = {}
    items = fetch_json(LIVEBENCH_CONTENTS_URL, timeout=20, use_gh_token=True)
    if not isinstance(items, list):
        return idx, None
    csv_files = []
    for it in items:
        if isinstance(it, dict):
            nm = str(it.get("name") or "")
            if re.match(r"^table_\d{4}_\d{2}_\d{2}\.csv$", nm) and it.get("download_url"):
                csv_files.append((nm, it["download_url"]))
    if not csv_files:
        for sub in ("public", "src", "data"):
            try:
                sub_items = fetch_json(LIVEBENCH_CONTENTS_URL + "/" + sub, timeout=15, use_gh_token=True)
                if isinstance(sub_items, list):
                    for it in sub_items:
                        nm = str((it or {}).get("name") or "")
                        if re.match(r"^table_\d{4}_\d{2}_\d{2}\.csv$", nm) and it.get("download_url"):
                            csv_files.append((nm, it["download_url"]))
            except Exception:
                pass
    if not csv_files:
        return idx, None
    csv_files.sort(key=lambda x: x[0])
    latest_name, latest_url = csv_files[-1]
    raw_csv = fetch_text(latest_url, timeout=25)
    rows = list(csv.DictReader(io.StringIO(raw_csv)))
    if not rows:
        return idx, latest_name

    parsed = []
    for row in rows:
        mname = str(row.get("model") or row.get("Model") or next(iter(row.values()), "") or "").strip()
        if not mname:
            continue
        buckets = {"reasoning": [], "coding": [], "math": [], "agentic": [], "all": []}
        direct_global = None
        for col, val in row.items():
            if not col or col.lower() in ("model", "organization", "release_date", "license"):
                continue
            num = parse_float(val)
            if num is None:
                continue
            cl = col.lower()
            if ("global" in cl and "avg" in cl) or cl == "global_average":
                direct_global = num
                continue
            buckets["all"].append(num)
            if any(k in cl for k in ("reason", "zebra", "spatial", "web_of_lies", "connections")):
                buckets["reasoning"].append(num)
            if any(k in cl for k in ("code", "coding", "lcb", "python", "completion")):
                buckets["coding"].append(num)
            if any(k in cl for k in ("math", "amps", "olympiad", "smc")):
                buckets["math"].append(num)
            if any(k in cl for k in ("if", "instruction", "agent", "data_analysis", "table", "simplify")):
                buckets["agentic"].append(num)
        glob = direct_global if direct_global is not None else (sum(buckets["all"]) / len(buckets["all"]) if buckets["all"] else None)
        if glob is None:
            continue
        parsed.append({
            "name": mname,
            "global": glob,
            "reasoning": sum(buckets["reasoning"]) / len(buckets["reasoning"]) if buckets["reasoning"] else glob,
            "coding": sum(buckets["coding"]) / len(buckets["coding"]) if buckets["coding"] else glob,
            "math": sum(buckets["math"]) / len(buckets["math"]) if buckets["math"] else glob,
            "agentic": sum(buckets["agentic"]) / len(buckets["agentic"]) if buckets["agentic"] else glob,
        })

    if not parsed:
        return idx, latest_name
    top_g = max(72.0, max(p["global"] for p in parsed))
    top_r = max(72.0, max(p["reasoning"] for p in parsed))
    top_c = max(72.0, max(p["coding"] for p in parsed))
    top_m = max(72.0, max(p["math"] for p in parsed))
    top_a = max(72.0, max(p["agentic"] for p in parsed))

    for p in parsed:
        rec = {
            "intelIndex": clamp_int(38 + (p["global"] / top_g) * 58, 42, 97),
            "reasoning": clamp_int(36 + (p["reasoning"] / top_r) * 60, 40, 97),
            "coding": clamp_int(36 + (p["coding"] / top_c) * 60, 40, 97),
            "math": clamp_int(36 + (p["math"] / top_m) * 60, 40, 97),
            "agentic": clamp_int(36 + (p["agentic"] / top_a) * 60, 40, 97),
            "rawGlobal": round(p["global"], 2),
            "rawCoding": round(p["coding"], 2),
            "rawReasoning": round(p["reasoning"], 2),
            "rawMath": round(p["math"], 2),
            "sourceName": latest_name,
        }
        for key_candidate in (p["name"], p["name"].split("/")[-1], re.sub(r"-\d{4}-\d{2}-\d{2}$", "", p["name"])):
            nk = norm_key(key_candidate)
            if nk and (nk not in idx or rec["rawGlobal"] > idx[nk]["rawGlobal"]):
                idx[nk] = rec
    return idx, latest_name


def fetch_swebench_index():
    idx = {}
    payload = fetch_json(SWEBENCH_URL, timeout=20)
    for board in (payload.get("leaderboards", []) if isinstance(payload, dict) else []):
        if "verified" not in str((board or {}).get("name") or "").lower():
            continue
        for res in (board.get("results") or []):
            if not isinstance(res, dict):
                continue
            resolved = parse_float(res.get("resolved"))
            if resolved is None:
                continue
            names = [str(res.get("name") or "")]
            if isinstance(res.get("tags"), list):
                for t in res["tags"]:
                    if isinstance(t, str) and t.lower().startswith("model:"):
                        names.append(t.split(":", 1)[1].strip())
            for raw_n in names:
                nk = norm_key(raw_n)
                if nk and (nk not in idx or resolved > idx[nk]):
                    idx[nk] = round(resolved, 2)
    return idx


def fetch_hf_ollb_index():
    idx = {}
    payload = fetch_json(HF_OLLB_URL, timeout=20)
    for wrap in (payload.get("rows", []) if isinstance(payload, dict) else []):
        row = (wrap or {}).get("row") or {}
        if not isinstance(row, dict):
            continue
        full = str(row.get("fullname") or row.get("eval_name") or "").strip()
        avg = parse_float(row.get("Average ⬆️") or row.get("Average"))
        if not full or avg is None:
            continue
        math_s = parse_float(row.get("MATH Lvl 5"))
        bbh = parse_float(row.get("BBH"))
        ifeval = parse_float(row.get("IFEval"))
        rec = {
            "rawAvg": round(avg, 2),
            "intelIndex": clamp_int(42 + (avg / 75.0) * 50, 44, 94),
            "reasoning": clamp_int(40 + ((bbh if bbh is not None else avg) / 85.0) * 54, 42, 95),
            "math": clamp_int(40 + ((math_s if math_s is not None else avg) / 85.0) * 54, 42, 95),
            "agentic": clamp_int(40 + ((ifeval if ifeval is not None else avg) / 92.0) * 52, 42, 95),
        }
        for k in (full, full.split("/")[-1]):
            nk = norm_key(k)
            if nk and (nk not in idx or rec["rawAvg"] > idx[nk]["rawAvg"]):
                idx[nk] = rec
    return idx


def build_openrouter_index(payload):
    by_slug = {}
    by_name = {}
    raw_list = []
    for item in (payload.get("data", []) if isinstance(payload, dict) else []):
        if not isinstance(item, dict):
            continue
        oid = str(item.get("id") or "")
        tail = oid.split("/")[-1]
        entry = {
            "id": oid,
            "org": oid.split("/")[0] if "/" in oid else "Unknown",
            "tail": tail,
            "name": str(item.get("name") or tail),
            "created": item.get("created"),
            "context_length": item.get("context_length"),
            "prompt_m": parse_or_price_per_m((item.get("pricing") or {}).get("prompt")),
            "completion_m": parse_or_price_per_m((item.get("pricing") or {}).get("completion")),
            "modality": str((item.get("architecture") or {}).get("modality") or ""),
            "description": str(item.get("description") or ""),
        }
        raw_list.append(entry)
        if tail:
            by_slug[norm_key(tail)] = entry
        if oid:
            by_slug[norm_key(oid)] = entry
        if entry["name"]:
            by_name[norm_key(entry["name"])] = entry
    return by_slug, by_name, raw_list


def build_models_dev_index(models_payload, api_payload):
    by_key = {}
    if isinstance(models_payload, dict):
        for mid, info in models_payload.items():
            if not isinstance(info, dict):
                continue
            lim = info.get("limit") or {}
            cost = info.get("cost") or {}
            rec = {
                "context": lim.get("context"),
                "release_date": info.get("release_date"),
                "input_m": parse_models_dev_price(cost.get("input")),
                "output_m": parse_models_dev_price(cost.get("output")),
                "modalities": (info.get("modalities") or {}).get("input") or [],
            }
            for k in (mid, mid.split("/")[-1], info.get("name")):
                nk = norm_key(str(k or ""))
                if nk:
                    by_key[nk] = rec
    if isinstance(api_payload, dict):
        for _, pdata in api_payload.items():
            if not isinstance(pdata, dict):
                continue
            for mid, info in (pdata.get("models") or {}).items():
                if not isinstance(info, dict):
                    continue
                nk = norm_key(str(mid).split("/")[-1])
                if not nk:
                    continue
                cost = info.get("cost") or {}
                lim = info.get("limit") or {}
                existing = by_key.get(nk, {})
                in_m = parse_models_dev_price(cost.get("input"))
                out_m = parse_models_dev_price(cost.get("output"))
                if in_m is not None and existing.get("input_m") is None:
                    existing["input_m"] = in_m
                if out_m is not None and existing.get("output_m") is None:
                    existing["output_m"] = out_m
                if lim.get("context") and not existing.get("context"):
                    existing["context"] = lim.get("context")
                by_key[nk] = existing
    return by_key


def compute_hf_kv_128k_q8(cfg: dict):
    n_layers = cfg.get("num_hidden_layers") or cfg.get("n_layer")
    hidden = cfg.get("hidden_size") or cfg.get("n_embd")
    n_heads = cfg.get("num_attention_heads") or cfg.get("n_head")
    if not n_layers or not hidden or not n_heads:
        return None
    n_kv = cfg.get("num_key_value_heads") or n_heads
    head_dim = cfg.get("head_dim") or max(32, int(hidden) // int(n_heads))
    kv_lora_rank = cfg.get("kv_lora_rank")
    qk_rope_dim = cfg.get("qk_rope_head_dim") or 64
    swa_window = cfg.get("sliding_window") or 0
    layer_types = cfg.get("layer_types") or []
    swa_layers = sum(1 for lt in layer_types if "sliding" in str(lt).lower() or "linear" in str(lt).lower())

    ctx = 131072
    if kv_lora_rank:
        kv_arch = "mla"
        total_bytes = int(n_layers) * ctx * (int(kv_lora_rank) + int(qk_rope_dim)) * 1.06
    elif swa_window and swa_layers > 0:
        kv_arch = "swa-gqa"
        full_layers = max(1, int(n_layers) - swa_layers)
        full_bytes = full_layers * ctx * 2 * int(n_kv) * int(head_dim) * 1.06
        swa_bytes = swa_layers * min(ctx, int(swa_window)) * 2 * int(n_kv) * int(head_dim) * 1.06
        total_bytes = full_bytes + swa_bytes
    elif swa_layers > 0:
        kv_arch = "hybrid-linear"
        full_layers = max(1, int(n_layers) - swa_layers)
        total_bytes = full_layers * ctx * 2 * int(n_kv) * int(head_dim) * 1.06
    else:
        kv_arch = "gqa" if int(n_kv) < int(n_heads) else "mha"
        total_bytes = int(n_layers) * ctx * 2 * int(n_kv) * int(head_dim) * 1.06

    max_pos = cfg.get("max_position_embeddings") or cfg.get("max_sequence_length") or 131072
    try:
        ctx_k = max(16, int(round(int(max_pos) / 1024.0)))
    except (TypeError, ValueError):
        ctx_k = 128

    return {
        "kvArch": kv_arch,
        "nLayers": int(n_layers),
        "nKvHeads": int(n_kv),
        "headDim": int(head_dim),
        "swaLayers": int(swa_layers),
        "swaWindow": int(swa_window or 0),
        "kvGiBPer128kQ8": max(0.1, round(total_bytes / (1024 ** 3), 2)),
        "contextK": min(2048, ctx_k),
        "nExpertsTotal": cfg.get("num_local_experts") or cfg.get("n_routed_experts"),
        "nExpertsActive": cfg.get("num_experts_per_tok"),
    }


def extract_params_b(repo_id: str, hf_item: dict, cfg: dict):
    st = hf_item.get("safetensors") or {}
    total = st.get("total")
    if isinstance(total, (int, float)) and total >= 3e8:
        tot_b = round(total / 1e9, 2)
    else:
        m = re.search(r"(\d+(?:\.\d+)?)\s*[bB]\b", repo_id)
        if m:
            tot_b = round(float(m.group(1)), 2)
        else:
            nl = cfg.get("num_hidden_layers") or cfg.get("n_layer")
            hs = cfg.get("hidden_size") or cfg.get("n_embd")
            if nl and hs:
                tot_b = round((12.0 * int(nl) * int(hs) * int(hs)) / 1e9, 2)
            else:
                return None, None
    if tot_b < 0.4 or tot_b > 3000:
        return None, None
    act_m = re.search(r"[aA](\d+(?:\.\d+)?)\s*[bB]\b", repo_id)
    if act_m:
        act_b = min(tot_b, round(float(act_m.group(1)), 2))
    else:
        ne = cfg.get("num_local_experts") or cfg.get("n_routed_experts")
        na = cfg.get("num_experts_per_tok")
        if ne and na and int(ne) > int(na):
            act_b = max(0.5, min(tot_b, round(tot_b * (int(na) / int(ne)) * 1.3, 2)))
        else:
            act_b = tot_b
    return tot_b, act_b


def classify_precision(repo_id: str, cfg: dict, tags_raw: list):
    blob = (repo_id + " " + " ".join(tags_raw) + " " + json.dumps(cfg.get("quantization_config") or {})).lower()
    has_ter = any(k in blob for k in ("ternary", "bitnet", "1.58", "b1.58", "trilm", "tq1_0", "tq2_0", "maple"))
    has_bin = any(k in blob for k in ("1-bit", "1bit", "onebit", "billm", "q1_0"))
    if has_bin and not has_ter:
        return "binary-1bit"
    if has_ter:
        return "ternary-1.58"
    return "fp16-bf16"


def build_uniform_record(
    mid, name, org, rdate, weights, wfmt, lic, arch, tot_b, act_b, ctx_k,
    geo, api_in, api_out, hf_repo, notes, tags, source_label
):
    is_closed = weights == "closed"
    is_bin = wfmt == "binary-1bit"
    is_ter = wfmt == "ternary-1.58"
    kv_arch = (geo or {}).get("kvArch") or ("cloud" if is_closed else "gqa")
    kv128 = None if is_closed else ((geo or {}).get("kvGiBPer128kQ8") or 2.0)
    bpw_ref = 1.125 if is_bin else (1.71 if is_ter else 4.5)
    min_zero = None if is_closed else round(((tot_b or 7.0) * bpw_ref / 8.0) * 1.15 + (kv128 or 1.5), 1)
    rec_quants = [] if is_closed else (["Q1_0_g128"] if is_bin else (["TQ1_0", "TQ2_0", "BONSAI_T1_7"] if is_ter else ["UD-IQ4_XS", "Q4_K_M"]))
    engines = ["cloud-api"] if is_closed else (["llama-server", "mlx-lm", "bitnet-cpp"] if (is_bin or is_ter) else ["llama-server", "ik-llama", "vllm"])
    rec = {
        "id": mid,
        "name": name,
        "org": org,
        "releaseDate": rdate,
        "weights": weights,
        "weightFormat": wfmt,
        "license": lic,
        "arch": arch,
        "archFamily": arch,
        "totalParamsB": None if is_closed else tot_b,
        "activeParamsB": None if is_closed else act_b,
        "activeParamsPrefillB": None if is_closed else act_b,
        "activeParamsDecodeB": None if is_closed else act_b,
        "contextK": int(ctx_k or 128),
        "kvArch": kv_arch,
        "kvGiBPer128kQ8": kv128,
        "linearOrSparseAttn": kv_arch not in ("gqa", "mha", "cloud"),
        "hasMtp": False,
        "multimodal": ["text", "vision"] if "vision" in tags else ["text"],
        "capabilityScore": None,
        "codingScore": None,
        "verifiedIntelligence": False,
        "intelligence": {
            "intelIndex": None,
            "elo": None,
            "reasoning": None,
            "coding": None,
            "agentic": None,
            "math": None,
            "verified": False,
            "source": source_label,
            "evidenceTier": "unmeasured",
            "dataCoverage": "0/5",
        },
        "attention": {
            "kvArch": kv_arch,
            "kvGiBPer128kQ8": kv128,
            "nLayers": (geo or {}).get("nLayers"),
            "nKvHeads": (geo or {}).get("nKvHeads"),
            "headDim": (geo or {}).get("headDim"),
            "swaLayers": (geo or {}).get("swaLayers", 0),
            "swaWindow": (geo or {}).get("swaWindow", 0),
            "kvVerified": bool(geo and not is_closed),
        },
        "speculative": {
            "hasMtp": False,
            "mtpMaxCtx": 0,
            "drafterName": None,
            "estAcceptanceRate": 0.0,
            "speedupFactor": 1.0,
        },
        "operational": {
            "recommendedQuants": rec_quants,
            "recommendedKvType": "Hosted Cloud" if is_closed else ("q4_0" if (ctx_k or 128) >= 256 else "q8_0"),
            "minZeroSwapGiB": min_zero,
            "deepRecallNotes": "Auto-discovered live metadata (benchmarks pending).",
            "knownGotchas": notes[:220],
            "supportedEngines": engines,
        },
        "apiInputPerM": api_in,
        "apiOutputPerM": api_out,
        "hfRepo": hf_repo,
        "notes": notes[:280],
        "tags": sorted(set(tags)),
    }
    if geo and geo.get("nExpertsTotal"):
        rec["nExpertsTotal"] = int(geo["nExpertsTotal"])
        rec["nExpertsActive"] = int(geo.get("nExpertsActive") or 2)
    return rec


def discover_hf_models(db: dict, existing_keys: set, existing_repos: set, existing_ids: set, max_new_total: int):
    added = []
    seen_candidates = set()
    for bucket_name, urls, min_likes, quota, allow_packed in HF_DISCOVERY_BUCKETS:
        if len(added) >= max_new_total:
            break
        bucket_added = 0
        for url in urls:
            if bucket_added >= quota or len(added) >= max_new_total:
                break
            try:
                items = fetch_json(url, timeout=20)
            except Exception:
                continue
            if not isinstance(items, list):
                continue
            for item in items:
                if bucket_added >= quota or len(added) >= max_new_total:
                    break
                if not isinstance(item, dict):
                    continue
                repo_id = str(item.get("id") or "")
                if "/" not in repo_id or repo_id in seen_candidates:
                    continue
                seen_candidates.add(repo_id)
                org, tail = repo_id.split("/", 1)
                if org.lower() in SKIP_HF_ORGS:
                    continue
                tail_l = tail.lower()
                if any(tok in tail_l for tok in NOISE_TOKENS):
                    continue
                if not allow_packed and any(tok in tail_l for tok in SKIP_REPO_TOKENS):
                    continue
                ptag = str(item.get("pipeline_tag") or "").lower()
                if ptag and ptag not in ("text-generation", "image-text-to-text"):
                    continue
                clean_tail = strip_pack_suffix(tail)
                if repo_id.lower() in existing_repos or norm_key(tail) in existing_keys or norm_key(clean_tail) in existing_keys:
                    continue
                if item.get("gated") or item.get("private"):
                    continue
                likes = int(item.get("likes") or 0)
                if likes < min_likes:
                    continue
                try:
                    cfg = fetch_json(HF_RAW_URL.format(repo=repo_id), timeout=12)
                except Exception:
                    continue
                if not isinstance(cfg, dict):
                    continue
                geo = compute_hf_kv_128k_q8(cfg)
                if not geo:
                    continue
                full_item = item
                if not (item.get("safetensors") or {}).get("total"):
                    try:
                        meta = fetch_json(HF_META_URL.format(repo=repo_id), timeout=12)
                        if isinstance(meta, dict):
                            full_item = meta
                    except Exception:
                        pass
                tot_b, act_b = extract_params_b(repo_id, full_item, cfg)
                if not tot_b or not act_b:
                    continue

                tags_raw = [str(t).lower() for t in (full_item.get("tags") or item.get("tags") or [])]
                wfmt = classify_precision(repo_id, cfg, tags_raw)
                is_moe = bool(geo.get("nExpertsTotal")) or (act_b < tot_b * 0.85)
                if "diffusion" in tail_l or "diffusion" in str(cfg.get("model_type") or "").lower():
                    arch = "Diffusion-MoE" if is_moe else "Diffusion-dLLM"
                elif wfmt == "binary-1bit":
                    arch = "Binary-MoE" if is_moe else "Binary-Dense"
                elif wfmt == "ternary-1.58":
                    arch = "Ternary-MoE" if is_moe else "Ternary-Dense"
                elif any(k in tail_l for k in ("rwkv", "xlstm", "mamba")):
                    arch = "RNN-Linear"
                else:
                    arch = "MoE" if is_moe else "Dense"

                mid = slugify(clean_tail)
                if not mid or mid in existing_ids:
                    mid = slugify(repo_id.replace("/", "-"))
                if not mid or mid in existing_ids or is_alias_slug(mid):
                    continue

                created = str(full_item.get("createdAt") or item.get("createdAt") or item.get("lastModified") or "")[:10]
                if not re.match(r"^\d{4}-\d{2}-\d{2}$", created):
                    created = datetime.date.today().isoformat()
                lic = "Open"
                for t in tags_raw:
                    if t.startswith("license:"):
                        lic = t.split(":", 1)[1].upper()
                        break
                tags = ["auto-discovered", "huggingface", bucket_name]
                if wfmt == "binary-1bit":
                    tags.extend(["1-bit", "binary"])
                elif wfmt == "ternary-1.58":
                    tags.append("ternary")
                if is_moe:
                    tags.append("moe")
                if "diffusion" in arch.lower():
                    tags.append("diffusion")
                if "vision" in tail_l or "vl" in tail_l:
                    tags.append("vision")

                rec = build_uniform_record(
                    mid=mid,
                    name=clean_tail.replace("-", " "),
                    org=org,
                    rdate=created,
                    weights="open",
                    wfmt=wfmt,
                    lic=lic,
                    arch=arch,
                    tot_b=tot_b,
                    act_b=act_b,
                    ctx_k=geo["contextK"],
                    geo=geo,
                    api_in=None,
                    api_out=None,
                    hf_repo=repo_id,
                    notes=f"Auto-discovered [{bucket_name}] from Hugging Face ({repo_id}, {likes} likes) with live config.json KV geometry.",
                    tags=tags,
                    source_label=f"Auto-Discovered (HF {bucket_name})",
                )
                db["models"].append(rec)
                existing_ids.add(mid)
                existing_repos.add(repo_id.lower())
                existing_keys.add(norm_key(tail))
                existing_keys.add(norm_key(clean_tail))
                added.append(mid)
                bucket_added += 1
    return added


def discover_openrouter_models(db: dict, or_raw: list, existing_keys: set, existing_ids: set, max_new: int):
    added = []
    cutoff_ts = int((datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=150)).timestamp())
    candidates = sorted(
        [e for e in or_raw if isinstance(e.get("created"), (int, float)) and e["created"] >= cutoff_ts],
        key=lambda e: e["created"],
        reverse=True,
    )
    for e in candidates:
        if len(added) >= max_new:
            break
        oid = e["id"]
        if is_alias_slug(oid) or is_alias_slug(e["tail"]):
            continue
        mod_l = e.get("modality", "").lower()
        if "->" in mod_l and "text" not in mod_l.split("->", 1)[1]:
            continue
        if "auto" in oid.lower() or "router" in oid.lower() or "guard" in oid.lower():
            continue
        if e["prompt_m"] is None or e["completion_m"] is None:
            continue
        if (e.get("context_length") or 0) < 32768:
            continue
        if norm_key(e["tail"]) in existing_keys or norm_key(e["name"]) in existing_keys:
            continue
        mid = slugify(e["tail"])
        if not mid or mid in existing_ids or is_alias_slug(mid):
            continue
        rdate = datetime.datetime.fromtimestamp(e["created"], tz=datetime.timezone.utc).strftime("%Y-%m-%d")
        org = e["org"].replace("-", " ").title()
        clean_name = e["name"].split(":", 1)[-1].strip() if ":" in e["name"] else e["name"]
        tags = ["auto-discovered", "openrouter"]
        if "image" in mod_l:
            tags.append("vision")
        rec = build_uniform_record(
            mid=mid,
            name=clean_name,
            org=org,
            rdate=rdate,
            weights="closed",
            wfmt="fp16-bf16",
            lic="Proprietary / API",
            arch="API",
            tot_b=None,
            act_b=None,
            ctx_k=max(32, int(round(e["context_length"] / 1024.0))),
            geo=None,
            api_in=e["prompt_m"],
            api_out=e["completion_m"],
            hf_repo=None,
            notes=f"Auto-discovered live via OpenRouter ({oid}).",
            tags=tags,
            source_label="Auto-Discovered (OpenRouter)",
        )
        db["models"].append(rec)
        existing_ids.add(mid)
        existing_keys.add(norm_key(e["tail"]))
        existing_keys.add(norm_key(clean_name))
        added.append(mid)
    return added


def apply_live_benchmarks(db: dict, lb_idx: dict, swe_idx: dict, ollb_idx: dict):
    matched = 0
    direct_verified = set()
    today = datetime.date.today().isoformat()

    for m in db["models"]:
        keys = [norm_key(m.get("id", "")), norm_key(m.get("name", ""))]
        if m.get("hfRepo"):
            keys.append(norm_key(str(m["hfRepo"])))
            keys.append(norm_key(str(m["hfRepo"]).split("/")[-1]))

        lb_hit = next((lb_idx[k] for k in keys if k in lb_idx), None)
        swe_hit = next((swe_idx[k] for k in keys if k in swe_idx), None)
        ollb_hit = next((ollb_idx[k] for k in keys if k in ollb_idx), None)
        if not (lb_hit or swe_hit is not None or ollb_hit):
            continue

        intel = m.setdefault("intelligence", {})
        live_meta = intel.setdefault("liveBenchmarks", {})
        sources = []
        applied_fresh = False

        if lb_hit:
            live_meta["livebenchGlobal"] = lb_hit["rawGlobal"]
            live_meta["livebenchCoding"] = lb_hit["rawCoding"]
            live_meta["livebenchReasoning"] = lb_hit["rawReasoning"]
            live_meta["livebenchMath"] = lb_hit["rawMath"]
            live_meta["livebenchTable"] = lb_hit["sourceName"]
            m_dt = re.search(r"(\d{4})_(\d{2})_(\d{2})", lb_hit["sourceName"])
            lb_stale = True
            if m_dt:
                lb_date = datetime.date(int(m_dt.group(1)), int(m_dt.group(2)), int(m_dt.group(3)))
                lb_stale = (datetime.date.today() - lb_date).days > 90
            live_meta["livebenchStale"] = lb_stale
            if not lb_stale:
                intel["intelIndex"] = lb_hit["intelIndex"]
                intel["reasoning"] = lb_hit["reasoning"]
                intel["coding"] = lb_hit["coding"]
                intel["math"] = lb_hit["math"]
                intel["agentic"] = lb_hit["agentic"]
                intel["elo"] = clamp_int(1060 + lb_hit["intelIndex"] * 4.55, 1140, 1515)
                sources.append("LiveBench")
                applied_fresh = True
        if ollb_hit:
            live_meta["openLlmAvg"] = ollb_hit["rawAvg"]
            live_meta["openLlmStale"] = True
        if swe_hit is not None:
            live_meta["sweBenchVerified"] = swe_hit
            if applied_fresh:
                swe_scaled = clamp_int(38 + min(100.0, swe_hit) * 0.65, 42, 97)
                intel["coding"] = clamp_int((intel["coding"] + swe_scaled) / 2.0, 42, 97)
                intel["agentic"] = clamp_int((intel.get("agentic", swe_scaled) + swe_scaled) / 2.0, 42, 97)
                sources.append("SWE-bench Verified")
        live_meta["syncedAt"] = today
        if applied_fresh:
            intel["verified"] = True
            intel["source"] = "LIVE: " + " + ".join(sources)
            intel["evidenceTier"] = "multi-suite-live" if len(sources) >= 2 else ("single-benchmark-live" if "SWE-bench Verified" in sources else "multi-suite-live")
            present_n = sum(1 for k in ("reasoning", "coding", "agentic", "math", "elo") if isinstance(intel.get(k), (int, float)))
            intel["dataCoverage"] = f"{present_n}/5"
            m["verifiedIntelligence"] = True
            m["capabilityScore"] = intel["intelIndex"]
            m["codingScore"] = intel["coding"]
            direct_verified.add(m["id"])
        elif lb_hit and live_meta.get("livebenchStale") and str(intel.get("source") or "").startswith("LIVE: LiveBench"):
            intel["verified"] = False
            intel["source"] = "Baseline (LiveBench stale; raw kept)"
            intel["evidenceTier"] = "baseline-estimate"
            m["verifiedIntelligence"] = False
        matched += 1

    by_id = {m["id"]: m for m in db["models"]}
    parent_rescaled = 0
    for m in db["models"]:
        pid = m.get("baseModelId")
        if not pid or pid not in by_id or m["id"] in direct_verified:
            continue
        parent = by_id[pid]
        ratio = max(0.70, min(0.99, parse_float(m.get("retentionRatio")) or 0.95))
        pi = parent.get("intelligence") or {}
        ci = m.setdefault("intelligence", {})
        if not isinstance(pi.get("intelIndex"), (int, float)):
            continue
        new_ii = min(int(pi["intelIndex"]) - 1, clamp_int(pi["intelIndex"] * ratio, 40, 96))
        new_re = min(int(pi["reasoning"]), clamp_int(pi["reasoning"] * ratio, 40, 96)) if isinstance(pi.get("reasoning"), (int, float)) else None
        new_co = min(int(pi["coding"]), clamp_int(pi["coding"] * max(0.85, ratio - 0.02), 38, 96)) if isinstance(pi.get("coding"), (int, float)) else None
        new_ag = min(int(pi["agentic"]), clamp_int(pi["agentic"] * ratio, 38, 96)) if isinstance(pi.get("agentic"), (int, float)) else None
        new_ma = min(int(pi["math"]), clamp_int(pi["math"] * ratio, 40, 96)) if isinstance(pi.get("math"), (int, float)) else None
        if ci.get("intelIndex") != new_ii or ci.get("coding") != new_co:
            parent_rescaled += 1
        present_n = sum(1 for v in (new_re, new_co, new_ag, new_ma) if v is not None)
        ci.update({"intelIndex": new_ii, "reasoning": new_re, "coding": new_co, "agentic": new_ag, "math": new_ma, "elo": None, "verified": False, "source": f"Parent-scaled ({pid} x {round(ratio * 100, 1)}%)", "evidenceTier": "parent-scaled", "dataCoverage": f"{present_n}/5"})
        m["verifiedIntelligence"] = False
        m["capabilityScore"] = new_ii
        m["codingScore"] = new_co

    return matched, parent_rescaled


def validate_db(db: dict, min_models: int):
    if not isinstance(db, dict):
        raise ValueError("DB root must be a JSON object")
    models = db.get("models")
    if not isinstance(models, list) or len(models) < min_models:
        raise ValueError(f"Sanity gate failed: model count {len(models) if isinstance(models, list) else 0} < {min_models}")
    seen_ids = set()
    by_id = {}
    for m in models:
        mid = m.get("id")
        if not mid or mid in seen_ids or not re.match(r"^[a-z0-9][a-z0-9._-]*$", mid):
            raise ValueError(f"Invalid or duplicate model id: {mid}")
        if mid.lower().split("-")[-1] in ALIAS_TOKENS:
            raise ValueError(f"Endpoint alias model id rejected: {mid}")
        seen_ids.add(mid)
        by_id[mid] = m
        if not m.get("name") or not m.get("org"):
            raise ValueError(f"Model {mid} missing name or org")
        if m.get("weights") != "closed":
            if not (isinstance(m.get("totalParamsB"), (int, float)) and m["totalParamsB"] > 0):
                raise ValueError(f"Open model {mid} missing positive totalParamsB")
            if not (isinstance(m.get("activeParamsB"), (int, float)) and m["activeParamsB"] > 0):
                raise ValueError(f"Open model {mid} missing positive activeParamsB")
        intel = m.get("intelligence") or {}
        if intel.get("intelIndex") is not None and not isinstance(intel.get("intelIndex"), (int, float)):
            raise ValueError(f"Model {mid} has invalid intelligence.intelIndex")
    for m in models:
        pid = m.get("baseModelId")
        if pid and pid in by_id and not m.get("verifiedIntelligence"):
            ci_v = m["intelligence"].get("intelIndex")
            pi_v = by_id[pid]["intelligence"].get("intelIndex")
            if ci_v is not None and pi_v is not None and ci_v > pi_v:
                raise ValueError(f"Derivative {m['id']} exceeds parent {pid} intelIndex")
    serialized = json.dumps(db, ensure_ascii=False)
    for banned in ("/home/", "/Users/", "/root/"):
        if banned in serialized:
            raise ValueError(f"Local filesystem path leak detected: {banned}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-hf", action="store_true")
    parser.add_argument("--force-hf", action="store_true")
    parser.add_argument("--no-discover", action="store_true")
    parser.add_argument("--skip-benchmarks", action="store_true")
    parser.add_argument("--max-new-hf", type=int, default=14)
    parser.add_argument("--max-new-or", type=int, default=8)
    args = parser.parse_args()

    db = json.loads(DB_PATH.read_text(encoding="utf-8"))
    orig_count = len(db.get("models", []))
    sources_ok = 0

    or_slug, or_name, or_raw = {}, {}, []
    try:
        or_slug, or_name, or_raw = build_openrouter_index(fetch_json(OPENROUTER_URL))
        sources_ok += 1
        print(f"OpenRouter fetched: {len(or_slug)} index keys ({len(or_raw)} models)")
    except Exception as e:
        print(f"WARN OpenRouter fetch failed: {e}", file=sys.stderr)

    md_index = {}
    try:
        md_models = fetch_json(MODELS_DEV_URL)
        md_api = {}
        try:
            md_api = fetch_json(MODELS_DEV_API_URL)
        except Exception as e:
            print(f"WARN models.dev api.json skipped: {e}", file=sys.stderr)
        md_index = build_models_dev_index(md_models, md_api)
        sources_ok += 1
        print(f"models.dev fetched: {len(md_index)} index keys")
    except Exception as e:
        print(f"WARN models.dev fetch failed: {e}", file=sys.stderr)

    lb_idx, swe_idx, ollb_idx = {}, {}, {}
    if not args.skip_benchmarks:
        try:
            lb_idx, lb_file = fetch_livebench_index()
            print(f"LiveBench fetched: {len(lb_idx)} keys ({lb_file})")
            if lb_idx:
                sources_ok += 1
        except Exception as e:
            print(f"WARN LiveBench fetch failed: {e}", file=sys.stderr)
        try:
            swe_idx = fetch_swebench_index()
            print(f"SWE-bench Verified fetched: {len(swe_idx)} keys")
            if swe_idx:
                sources_ok += 1
        except Exception as e:
            print(f"WARN SWE-bench fetch failed: {e}", file=sys.stderr)
        try:
            ollb_idx = fetch_hf_ollb_index()
            print(f"HF OpenLLM v2 fetched: {len(ollb_idx)} keys")
            if ollb_idx:
                sources_ok += 1
        except Exception as e:
            print(f"WARN HF OpenLLM v2 fetch failed: {e}", file=sys.stderr)

    if sources_ok == 0 and args.skip_hf:
        sys.exit("All upstream feeds failed; aborting without modifying data/db.json")

    updated_pricing = 0
    updated_ctx = 0
    updated_hf = 0

    existing_keys = set()
    existing_repos = set()
    existing_ids = set()

    for m in db["models"]:
        existing_ids.add(m["id"])
        existing_keys.add(norm_key(m.get("id", "")))
        existing_keys.add(norm_key(m.get("name", "")))
        if m.get("hfRepo"):
            existing_repos.add(str(m["hfRepo"]).lower())
            tail = str(m["hfRepo"]).split("/")[-1]
            existing_keys.add(norm_key(tail))
            existing_keys.add(norm_key(strip_pack_suffix(tail)))

        keys = [norm_key(m.get("id", "")), norm_key(m.get("name", ""))]
        if m.get("hfRepo"):
            keys.append(norm_key(str(m["hfRepo"]).split("/")[-1]))

        or_hit = next((or_slug[k] for k in keys if k in or_slug), None) or next((or_name[k] for k in keys if k in or_name), None)
        md_hit = next((md_index[k] for k in keys if k in md_index), None)

        new_in = (or_hit or {}).get("prompt_m")
        new_out = (or_hit or {}).get("completion_m")
        if new_in is None:
            new_in = (md_hit or {}).get("input_m")
        if new_out is None:
            new_out = (md_hit or {}).get("output_m")
        if new_in is not None and new_out is not None:
            if m.get("apiInputPerM") != new_in or m.get("apiOutputPerM") != new_out:
                m["apiInputPerM"] = new_in
                m["apiOutputPerM"] = new_out
                updated_pricing += 1

        ctx_raw = (or_hit or {}).get("context_length") or (md_hit or {}).get("context")
        if isinstance(ctx_raw, (int, float)) and ctx_raw >= 16384:
            ctx_k = int(round(ctx_raw / 1024.0))
            if ctx_k > (m.get("contextK") or 0):
                m["contextK"] = ctx_k
                updated_ctx += 1

        if not args.skip_hf and m.get("hfRepo") and m.get("weights") == "open":
            attn = m.setdefault("attention", {})
            if args.force_hf or not attn.get("kvVerified"):
                try:
                    cfg = fetch_json(HF_RAW_URL.format(repo=m["hfRepo"]), timeout=15)
                    geo = compute_hf_kv_128k_q8(cfg)
                    if geo:
                        attn.update({
                            "kvArch": geo["kvArch"],
                            "nLayers": geo["nLayers"],
                            "nKvHeads": geo["nKvHeads"],
                            "headDim": geo["headDim"],
                            "swaLayers": geo["swaLayers"],
                            "swaWindow": geo["swaWindow"],
                            "kvGiBPer128kQ8": geo["kvGiBPer128kQ8"],
                            "kvVerified": True,
                        })
                        m["kvArch"] = geo["kvArch"]
                        m["kvGiBPer128kQ8"] = geo["kvGiBPer128kQ8"]
                        if geo["nExpertsTotal"]:
                            m["nExpertsTotal"] = int(geo["nExpertsTotal"])
                        if geo["nExpertsActive"]:
                            m["nExpertsActive"] = int(geo["nExpertsActive"])
                        updated_hf += 1
                except Exception:
                    pass

    new_hf_ids = []
    new_or_ids = []
    if not args.no_discover and len(db["models"]) < CATALOG_CAP:
        if not args.skip_hf and args.max_new_hf > 0:
            new_hf_ids = discover_hf_models(db, existing_keys, existing_repos, existing_ids, args.max_new_hf)
        if or_raw and args.max_new_or > 0:
            new_or_ids = discover_openrouter_models(db, or_raw, existing_keys, existing_ids, args.max_new_or)

    bench_matched, parent_rescaled = apply_live_benchmarks(db, lb_idx, swe_idx, ollb_idx)

    changed = (updated_pricing + updated_ctx + updated_hf + len(new_hf_ids) + len(new_or_ids) + bench_matched + parent_rescaled) > 0
    if changed:
        _now = datetime.datetime.now(datetime.timezone.utc)
        db.setdefault("meta", {})["lastUpdated"] = _now.strftime("%Y-%m-%d")
        db["meta"]["syncRevision"] = _now.strftime("%Y-%m-%dT%H:%M:%SZ")

    min_models = max(50, int(orig_count * 0.9))
    validate_db(db, min_models)

    print(
        f"Sync summary: pricing={updated_pricing}, context={updated_ctx}, hf_kv={updated_hf}, "
        f"new_hf={len(new_hf_ids)}, new_or={len(new_or_ids)}, live_bench={bench_matched}, "
        f"parent_rescaled={parent_rescaled}, models={len(db['models'])}"
    )
    if new_hf_ids:
        print("Discovered HF models:", ", ".join(new_hf_ids))
    if new_or_ids:
        print("Discovered OpenRouter models:", ", ".join(new_or_ids))

    if args.dry_run:
        print("Dry-run complete; data/db.json unchanged.")
        return

    if changed:
        tmp = DB_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(db, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, DB_PATH)
        print(f"Wrote updated {DB_PATH}")
    else:
        print("No upstream changes detected; data/db.json untouched.")


if __name__ == "__main__":
    main()
