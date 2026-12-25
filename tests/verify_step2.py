import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(ROOT, "data", "db.json")

with open(DB_PATH, "r", encoding="utf-8") as f:
    raw = f.read()

assert "/home/" not in raw, "Personal path leaked into data/db.json"
assert "/Users/" not in raw.lower(), "Personal hostname leaked into data/db.json"

db = json.loads(raw)
assert db["meta"]["schemaVersion"] == "2.0.0", "Expected schemaVersion 2.0.0"
assert len(db["models"]) >= 80, f"Expected >=80 models, got {len(db['models'])}"
assert len(db["hardwareProfiles"]) >= 25, f"Expected >=25 rigs, got {len(db['hardwareProfiles'])}"
assert len(db["engineProfiles"]) >= 9, f"Expected >=9 engines, got {len(db['engineProfiles'])}"
assert len(db["gpuCatalog"]) >= 30, f"Expected >=30 GPU catalog entries, got {len(db['gpuCatalog'])}"

ternary_models = [m for m in db["models"] if m.get("weightFormat") == "ternary-1.58"]
assert len(ternary_models) >= 5, f"Expected >=5 ternary models, got {len(ternary_models)}"

required_keys = ["id", "name", "org", "releaseDate", "weights", "archFamily", "weightFormat", "attention", "speculative", "intelligence", "operational"]
for m in db["models"]:
    for k in required_keys:
        assert k in m, f"Model {m.get('id')} missing required uniform field: {k}"
    if m["weights"] != "closed":
        assert m["attention"]["kvGiBPer128kQ8"] is not None, f"Open model {m['id']} missing kvGiBPer128kQ8"
        assert m["operational"]["recommendedQuants"], f"Open model {m['id']} missing recommendedQuants"

for fn in ["physics.js", "hardware_detect.js", "hf_parser.js"]:
    p = os.path.join(ROOT, "src", fn)
    assert os.path.isfile(p), f"Missing src/{fn}"
    txt = open(p, encoding="utf-8").read()
    assert "/home/" not in txt, f"Personal path leaked into src/{fn}"
    assert "[cite:" not in txt, f"Citation leaked into src/{fn}"

print(f"PASS: Schema {db['meta']['schemaVersion']} | {len(db['models'])} uniform models ({len(ternary_models)} ternary) | {len(db['hardwareProfiles'])} rigs | {len(db['engineProfiles'])} engines | {len(db['quantProfiles'])} quants")
