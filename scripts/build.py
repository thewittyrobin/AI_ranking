#!/usr/bin/env python3
"""Zero-dependency build pipeline for LLM Landscape & Local Hardware Simulator.

Emits:
  - dist/llm_landscape_standalone.html (100% self-contained single-file offline build)
  - docs/index.html + docs/data/db.json (GitHub Pages live app with daily feed sync)
  - docs/models/<id>/index.html & docs/rigs/<id>/index.html (programmatic SEO landing pages)
  - docs/robots.txt & docs/sitemap.xml (search engine discovery)
"""
import html
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(ROOT, "src")
DATA_PATH = os.path.join(ROOT, "data", "db.json")
DIST_DIR = os.path.join(ROOT, "dist")
DOCS_DIR = os.path.join(ROOT, "docs")

SITE_BASE = os.environ.get("SITE_BASE_URL", "https://thewittyrobin.github.io/AI_ranking").rstrip("/")
JS_MODULES = ["physics.js", "hardware_detect.js", "hf_parser.js", "chart2d.js", "cube3d.js", "ui.js"]


def read_text(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def write_text(path, content):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def build_json_ld(db):
    return json.dumps({
        "@context": "https://schema.org",
        "@graph": [
            {
                "@type": "SoftwareApplication",
                "name": db["meta"]["title"],
                "applicationCategory": "DeveloperApplication",
                "operatingSystem": "Linux, Windows, macOS, Web",
                "description": (
                    f"Interactive 2D Pareto & Orthographic 3D Cube simulator for {len(db['models'])} open-weight, "
                    f"ternary 1.58-bit, and frontier LLMs across {len(db['hardwareProfiles'])} multi-GPU, Apple Silicon, "
                    f"and CPU hardware rigs."
                ),
                "url": f"{SITE_BASE}/",
                "softwareVersion": db["meta"]["schemaVersion"],
                "dateModified": db["meta"]["lastUpdated"],
                "offers": {"@type": "Offer", "price": "0", "priceCurrency": "USD"}
            },
            {
                "@type": "Dataset",
                "name": "Local LLM Hardware & Architecture Benchmark Dataset",
                "description": "Structured attention geometry, KV cache footprints, ternary 1.58-bit profiles, and local inference throughput benchmarks.",
                "url": f"{SITE_BASE}/data/db.json",
                "dateModified": db["meta"]["lastUpdated"],
                "license": "https://opensource.org/licenses/MIT"
            }
        ]
    }, indent=2)


def render_seo_model_page(m, db):
    op = m.get("operational", {})
    attn = m.get("attention", {})
    intel = m.get("intelligence", {})
    title = f"{m['name']} Local VRAM, KV Cache & Speed Simulator | {db['meta']['title']}"
    desc = (
        f"Check if your GPU or CPU can run {m['name']} ({m['org']}). "
        f"Architecture: {m.get('archFamily', m.get('arch'))}, KV: {attn.get('kvArch')}, "
        f"Context: {m.get('contextK')}K, Zero-Swap Floor: {op.get('minZeroSwapGiB') or 'Cloud API'} GiB."
    )
    deep_link = f"../../#model={m['id']}&mode=3d"
    rows = ""
    if m["weights"] != "closed" and m.get("totalParamsB"):
        for hw in db["hardwareProfiles"][:10]:
            vram_g = round(sum(g.get("usableVramMiB", g.get("vramMiB", 0)) for g in hw.get("gpus", [])) / 1024, 1)
            bpw = 1.65 if m.get("weightFormat") == "ternary-1.58" else 4.25
            w_g = round((m["totalParamsB"] * bpw / 8) * 1.04, 1)
            kv_g = attn.get("kvGiBPer128kQ8") or 1.5
            tot_g = round(w_g + kv_g + 1.35, 1)
            fit = "Full VRAM" if vram_g >= tot_g else ("Hybrid RAM" if (vram_g + hw["ramGiB"] - 6) >= tot_g else "NVMe mmap")
            rows += (
                f"<tr><td><a href=\"../../#rig={html.escape(hw['id'])}&model={html.escape(m['id'])}\">"
                f"{html.escape(hw['name'])}</a></td><td>{vram_g} GiB</td><td>{hw['ramGiB']} GiB</td>"
                f"<td>{tot_g} GiB</td><td>{fit}</td></tr>\n"
            )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{html.escape(title)}</title>
<meta name="description" content="{html.escape(desc)}">
<link rel="canonical" href="{SITE_BASE}/models/{html.escape(m['id'])}/">
<style>
  body {{ background:#070b12; color:#f8fafc; font-family:system-ui,sans-serif; max-width:960px; margin:0 auto; padding:24px; line-height:1.5; }}
  a {{ color:#22d3ee; }}
  .cta {{ display:inline-block; background:#0284c7; color:#fff; padding:10px 18px; border-radius:7px; text-decoration:none; font-weight:700; margin:12px 0; }}
  table {{ width:100%; border-collapse:collapse; margin-top:16px; font-family:monospace; font-size:13px; }}
  th, td {{ border-bottom:1px solid #1e293b; padding:8px; text-align:left; }}
  .card {{ background:#111827; border:1px solid #1e293b; border-radius:8px; padding:14px; margin:12px 0; }}
</style>
</head>
<body>
  <p><a href="../../">← Back to Interactive 2D/3D Simulator</a></p>
  <h1>{html.escape(m['name'])} — Local Hardware &amp; VRAM Guide</h1>
  <p>{html.escape(m.get('notes', ''))}</p>
  <a class="cta" href="{deep_link}">Open {html.escape(m['name'])} in 3D Interactive Simulator</a>
  <div class="card">
    <strong>Organization:</strong> {html.escape(m['org'])} |
    <strong>Architecture:</strong> {html.escape(m.get('archFamily', m.get('arch', '')))} |
    <strong>Format:</strong> {html.escape(m.get('weightFormat', 'fp16-bf16'))} |
    <strong>Context:</strong> {m.get('contextK')}K |
    <strong>Intelligence Index:</strong> {(str(intel.get('intelIndex')) + '/100') if intel.get('intelIndex') is not None else 'Unmeasured'} |
    <strong>KV @ 128K q8_0:</strong> {attn.get('kvGiBPer128kQ8') or 'Cloud'} GiB
  </div>
  {f"<h2>Hardware Fit Matrix (128K Context)</h2><table><thead><tr><th>Hardware Rig</th><th>Usable VRAM</th><th>System RAM</th><th>Est. Footprint</th><th>Placement</th></tr></thead><tbody>{rows}</tbody></table>" if rows else "<p>Closed-weight model available via Cloud API.</p>"}
</body>
</html>
"""


def render_seo_rig_page(hw, db):
    vram_g = round(sum(g.get("usableVramMiB", g.get("vramMiB", 0)) for g in hw.get("gpus", [])) / 1024, 1)
    title = f"Best Local LLMs for {hw['name']} | {db['meta']['title']}"
    desc = f"Top open-weight, MoE, and 1.58-bit ternary LLMs ranked for {hw['name']} ({vram_g} GiB VRAM, {hw['ramGiB']} GiB RAM)."
    deep_link = f"../../#rig={hw['id']}&mode=2d"
    rows = ""
    open_models = sorted([m for m in db["models"] if m["weights"] != "closed" and m.get("totalParamsB")], key=lambda x: -1 if x.get("capabilityScore") is None else x.get("capabilityScore"), reverse=True)
    for m in open_models[:20]:
        bpw = 1.65 if m.get("weightFormat") == "ternary-1.58" else 4.25
        kv_g = (m.get("attention") or {}).get("kvGiBPer128kQ8") or 1.5
        tot_g = round((m["totalParamsB"] * bpw / 8) * 1.04 + kv_g + 1.35, 1)
        fit = "Full VRAM" if vram_g >= tot_g else ("Hybrid RAM" if (vram_g + hw["ramGiB"] - 6) >= tot_g else "NVMe mmap")
        rows += (
            f"<tr><td><a href=\"../../models/{html.escape(m['id'])}/\">{html.escape(m['name'])}</a></td>"
            f"<td>{html.escape(m.get('archFamily', ''))}</td><td>{m.get('capabilityScore')}</td>"
            f"<td>{tot_g} GiB</td><td>{fit}</td></tr>\n"
        )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{html.escape(title)}</title>
<meta name="description" content="{html.escape(desc)}">
<link rel="canonical" href="{SITE_BASE}/rigs/{html.escape(hw['id'])}/">
<style>
  body {{ background:#070b12; color:#f8fafc; font-family:system-ui,sans-serif; max-width:960px; margin:0 auto; padding:24px; line-height:1.5; }}
  a {{ color:#22d3ee; }}
  .cta {{ display:inline-block; background:#0284c7; color:#fff; padding:10px 18px; border-radius:7px; text-decoration:none; font-weight:700; margin:12px 0; }}
  table {{ width:100%; border-collapse:collapse; margin-top:16px; font-family:monospace; font-size:13px; }}
  th, td {{ border-bottom:1px solid #1e293b; padding:8px; text-align:left; }}
</style>
</head>
<body>
  <p><a href="../../">← Back to Interactive 2D/3D Simulator</a></p>
  <h1>Best Local LLMs for {html.escape(hw['name'])}</h1>
  <p>Usable VRAM: <strong>{vram_g} GiB</strong> | System RAM: <strong>{hw['ramGiB']} GiB</strong> | NVMe: <strong>{hw['nvmeReadGBs']} GB/s</strong></p>
  <a class="cta" href="{deep_link}">Simulate This Rig Interactively</a>
  <table><thead><tr><th>Model</th><th>Architecture</th><th>Intel Index</th><th>Est. 128K Footprint</th><th>Placement</th></tr></thead><tbody>{rows}</tbody></table>
</body>
</html>
"""


def main():
    db = json.loads(read_text(DATA_PATH))
    tpl = read_text(os.path.join(SRC_DIR, "index.template.html"))
    css = read_text(os.path.join(SRC_DIR, "styles.css"))
    seed_json = json.dumps(db, indent=2, ensure_ascii=False)
    json_ld = build_json_ld(db)
    seo_title = f"{db['meta']['title']} — 2D Pareto & 3D Hardware Cube"
    seo_desc = (
        f"Compare {len(db['models'])} open-weight, 1.58-bit ternary, and frontier LLMs in an interactive 2D Pareto "
        f"& orthographic 3D hardware cube calibrated across {len(db['hardwareProfiles'])} GPU, Apple Silicon, and CPU rigs."
    )

    inline_scripts = "\n".join(
        f"<script>\n{read_text(os.path.join(SRC_DIR, mod))}\n</script>" for mod in JS_MODULES
    )

    built_html = (
        tpl.replace("__SEO_TITLE__", html.escape(seo_title))
           .replace("__SEO_DESC__", html.escape(seo_desc))
           .replace("__CANONICAL_URL__", f"{SITE_BASE}/")
           .replace("__JSON_LD__", json_ld)
           .replace("__STYLES_CSS__", css)
           .replace("__SEED_JSON__", seed_json)
           .replace("__SCRIPTS_BLOCK__", inline_scripts)
    )

    # 1. Emit single-file offline standalone HTML
    standalone_path = os.path.join(DIST_DIR, "llm_landscape_standalone.html")
    write_text(standalone_path, built_html)

    # 2. Emit GitHub Pages root app + live data feed
    write_text(os.path.join(DOCS_DIR, "index.html"), built_html)
    write_text(os.path.join(DOCS_DIR, "data", "db.json"), seed_json)

    # 3. Emit programmatic SEO pages
    urls = [f"{SITE_BASE}/"]
    for m in db["models"]:
        write_text(os.path.join(DOCS_DIR, "models", m["id"], "index.html"), render_seo_model_page(m, db))
        urls.append(f"{SITE_BASE}/models/{m['id']}/")
    for hw in db["hardwareProfiles"]:
        write_text(os.path.join(DOCS_DIR, "rigs", hw["id"], "index.html"), render_seo_rig_page(hw, db))
        urls.append(f"{SITE_BASE}/rigs/{hw['id']}/")

    # 4. Emit robots.txt & sitemap.xml
    write_text(os.path.join(DOCS_DIR, "robots.txt"), f"User-agent: *\nAllow: /\nSitemap: {SITE_BASE}/sitemap.xml\n")
    lastmod = db["meta"]["lastUpdated"]
    sitemap_entries = "\n".join(
        f"  <url><loc>{u}</loc><lastmod>{lastmod}</lastmod></url>" for u in urls
    )
    sitemap_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
{sitemap_entries}
</urlset>
"""
    write_text(os.path.join(DOCS_DIR, "sitemap.xml"), sitemap_xml)

    print(
        f"BUILD COMPLETE: standalone={len(built_html):,} bytes | "
        f"docs/index.html + {len(db['models'])} model SEO pages + {len(db['hardwareProfiles'])} rig SEO pages | "
        f"sitemap URLs={len(urls)}"
    )


if __name__ == "__main__":
    main()
