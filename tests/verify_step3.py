import json, os, re, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Run build script
res = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "build.py")], capture_output=True, text=True)
print(res.stdout.strip())
if res.returncode != 0:
    print(res.stderr)
    sys.exit(1)

standalone = open(os.path.join(ROOT, "dist", "llm_landscape_standalone.html"), encoding="utf-8").read()
docs_index = open(os.path.join(ROOT, "docs", "index.html"), encoding="utf-8").read()

# 1. Zero external script/link/img dependencies
ext = re.findall(r'<(?:script|link|img)[^>]+(?:src|href)\s*=\s*["\']https?://', standalone, re.I)
# Allow canonical link only
ext_non_canonical = [tag for tag in ext if 'rel="canonical"' not in tag]
assert not ext_non_canonical, f"External dependencies detected: {ext_non_canonical}"

# 2. Hygiene checks
for label, text in [("standalone", standalone), ("docs/index.html", docs_index)]:
    assert "/home/" not in text, f"Personal path leaked in {label}"
    assert "/Users/" not in text.lower(), f"Personal hostname leaked in {label}"
    assert "[cite:" not in text, f"Citation leaked in {label}"
    assert "__SEED_JSON__" not in text and "__SCRIPTS_BLOCK__" not in text, f"Unresolved placeholder in {label}"

# 3. Verify embedded seed DB and JSON-LD parse cleanly
m_seed = re.search(r'<script id="seed-database" type="application/json">(.*?)</script>', standalone, re.S)
assert m_seed, "Missing #seed-database"
db = json.loads(m_seed.group(1))
assert db["meta"]["schemaVersion"] == "2.0.0"

m_ld = re.search(r'<script type="application/ld\+json">(.*?)</script>', standalone, re.S)
assert m_ld, "Missing JSON-LD"
json.loads(m_ld.group(1))

# 4. Verify all DOM $('...') IDs in ui.js exist in standalone HTML
ui_src = open(os.path.join(ROOT, "src", "ui.js"), encoding="utf-8").read()
used_ids = set(re.findall(r"\$\('([a-zA-Z0-9_-]+)'\)", ui_src))
defined_ids = set(re.findall(r'id="([a-zA-Z0-9_-]+)"', standalone))
missing = sorted(used_ids - defined_ids)
assert not missing, f"Missing DOM IDs referenced in ui.js: {missing}"

# 5. Verify SEO artifacts exist
assert os.path.isfile(os.path.join(ROOT, "docs", "robots.txt"))
assert os.path.isfile(os.path.join(ROOT, "docs", "sitemap.xml"))
assert os.path.isfile(os.path.join(ROOT, "docs", "data", "db.json"))
assert os.path.isfile(os.path.join(ROOT, "docs", "models", "bitnet-b1.58-2b-4t", "index.html"))
assert os.path.isfile(os.path.join(ROOT, "docs", "rigs", "rtx-5060-ti-16g", "index.html"))

print(f"PASS STEP 3: 0 external deps | {len(used_ids)} DOM IDs verified | JSON-LD valid | SEO pages & sitemap verified")
