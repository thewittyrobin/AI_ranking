import argparse
import datetime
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
UA = "llm-landscape-sync/2.0 (+https://github.com)"


def fetch_json(url: str, timeout: int = 25):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


def parse_or_price_per_m(val):
    if val is None or val == "":
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if num < 0 or math.isnan(num) or math.isinf(num):
        return None
    return round(num * 1_000_000.0, 4)


def parse_models_dev_price(val):
    if val is None or val == "":
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if num < 0 or math.isnan(num) or math.isinf(num):
        return None
    return round(num, 4)


def build_openrouter_index(payload):
    by_slug = {}
    by_name = {}
    items = payload.get("data", []) if isinstance(payload, dict) else []
    for item in items:
        if not isinstance(item, dict):
            continue
        oid = str(item.get("id") or "")
        tail = oid.split("/")[-1]
        entry = {
            "id": oid,
            "name": str(item.get("name") or tail),
            "context_length": item.get("context_length"),
            "prompt_m": parse_or_price_per_m((item.get("pricing") or {}).get("prompt")),
            "completion_m": parse_or_price_per_m((item.get("pricing") or {}).get("completion")),
            "modality": str((item.get("architecture") or {}).get("modality") or ""),
        }
        if tail:
            by_slug[norm_key(tail)] = entry
        if oid:
            by_slug[norm_key(oid)] = entry
        if entry["name"]:
            by_name[norm_key(entry["name"])] = entry
    return by_slug, by_name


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
            pmodels = pdata.get("models") or {}
            if not isinstance(pmodels, dict):
                continue
            for mid, info in pmodels.items():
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
    head_dim = cfg.get("head_dim") or (hidden // n_heads)
    kv_lora_rank = cfg.get("kv_lora_rank")
    qk_rope_dim = cfg.get("qk_rope_head_dim") or 64
    swa_window = cfg.get("sliding_window") or 0
    layer_types = cfg.get("layer_types") or []
    swa_layers = sum(1 for lt in layer_types if "sliding" in str(lt).lower())

    ctx = 131072
    if kv_lora_rank:
        kv_arch = "mla"
        total_bytes = n_layers * ctx * (kv_lora_rank + qk_rope_dim) * 1.06
    elif swa_window and swa_layers > 0:
        kv_arch = "swa-gqa"
        full_layers = max(1, n_layers - swa_layers)
        full_bytes = full_layers * ctx * 2 * n_kv * head_dim * 1.06
        swa_bytes = swa_layers * min(ctx, swa_window) * 2 * n_kv * head_dim * 1.06
        total_bytes = full_bytes + swa_bytes
    else:
        kv_arch = "gqa" if n_kv < n_heads else "mha"
        total_bytes = n_layers * ctx * 2 * n_kv * head_dim * 1.06

    return {
        "kvArch": kv_arch,
        "nLayers": int(n_layers),
        "nKvHeads": int(n_kv),
        "headDim": int(head_dim),
        "swaLayers": int(swa_layers),
        "swaWindow": int(swa_window or 0),
        "kvGiBPer128kQ8": round(total_bytes / (1024 ** 3), 2),
        "nExpertsTotal": cfg.get("num_local_experts") or cfg.get("n_routed_experts"),
        "nExpertsActive": cfg.get("num_experts_per_tok"),
    }


def validate_db(db: dict, min_models: int):
    if not isinstance(db, dict):
        raise ValueError("DB root must be a JSON object")
    models = db.get("models")
    if not isinstance(models, list) or len(models) < min_models:
        raise ValueError(f"Sanity gate failed: model count {len(models) if isinstance(models, list) else 0} < {min_models}")
    seen_ids = set()
    for m in models:
        mid = m.get("id")
        if not mid or mid in seen_ids:
            raise ValueError(f"Invalid or duplicate model id: {mid}")
        seen_ids.add(mid)
        if not m.get("name") or not m.get("org"):
            raise ValueError(f"Model {mid} missing name or org")
        intel = m.get("intelligence") or {}
        if not isinstance(intel.get("intelIndex"), (int, float)):
            raise ValueError(f"Model {mid} missing intelligence.intelIndex")
    serialized = json.dumps(db, ensure_ascii=False)
    for banned in ("/home/", "/Users/", "/root/"):
        if banned in serialized:
            raise ValueError(f"Personal path or hostname leak detected: {banned}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-hf", action="store_true")
    parser.add_argument("--force-hf", action="store_true")
    args = parser.parse_args()

    db = json.loads(DB_PATH.read_text(encoding="utf-8"))
    orig_count = len(db.get("models", []))
    sources_ok = 0

    or_slug, or_name = {}, {}
    try:
        or_payload = fetch_json(OPENROUTER_URL)
        or_slug, or_name = build_openrouter_index(or_payload)
        sources_ok += 1
        print(f"OpenRouter fetched: {len(or_slug)} index keys")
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

    if sources_ok == 0 and args.skip_hf:
        sys.exit("All upstream feeds failed; aborting without modifying data/db.json")

    updated_pricing = 0
    updated_ctx = 0
    updated_hf = 0

    for m in db["models"]:
        keys = [norm_key(m.get("id", "")), norm_key(m.get("name", ""))]
        if m.get("hfRepo"):
            keys.append(norm_key(str(m["hfRepo"]).split("/")[-1]))

        or_hit = None
        for k in keys:
            if k in or_slug:
                or_hit = or_slug[k]
                break
            if k in or_name:
                or_hit = or_name[k]
                break

        md_hit = None
        for k in keys:
            if k in md_index:
                md_hit = md_index[k]
                break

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
                        attn["kvArch"] = geo["kvArch"]
                        attn["nLayers"] = geo["nLayers"]
                        attn["nKvHeads"] = geo["nKvHeads"]
                        attn["headDim"] = geo["headDim"]
                        attn["swaLayers"] = geo["swaLayers"]
                        attn["swaWindow"] = geo["swaWindow"]
                        attn["kvGiBPer128kQ8"] = geo["kvGiBPer128kQ8"]
                        attn["kvVerified"] = True
                        m["kvArch"] = geo["kvArch"]
                        m["kvGiBPer128kQ8"] = geo["kvGiBPer128kQ8"]
                        if geo["nExpertsTotal"]:
                            m["nExpertsTotal"] = int(geo["nExpertsTotal"])
                        if geo["nExpertsActive"]:
                            m["nExpertsActive"] = int(geo["nExpertsActive"])
                        updated_hf += 1
                except Exception:
                    pass

    changed = (updated_pricing + updated_ctx + updated_hf) > 0
    if changed:
        db.setdefault("meta", {})["lastUpdated"] = datetime.date.today().isoformat()

    min_models = max(50, int(orig_count * 0.9))
    validate_db(db, min_models)

    print(f"Sync summary: pricing={updated_pricing}, context={updated_ctx}, hf_kv={updated_hf}, models={len(db['models'])}")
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
