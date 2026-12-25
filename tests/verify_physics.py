import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "db.json"


def check_static_invariants(db: dict):
    assert db.get("meta", {}).get("schemaVersion") == "2.0.0", "Expected schemaVersion 2.0.0"
    models = db.get("models", [])
    assert len(models) >= 50, f"Unexpectedly small model catalog: {len(models)}"
    ternary = [m for m in models if m.get("weightFormat") == "ternary-1.58"]
    assert len(ternary) >= 4, f"Expected >=4 ternary 1.58-bit models, found {len(ternary)}"
    binary = [m for m in models if m.get("weightFormat") == "binary-1bit"]
    assert len(binary) >= 3, f"Expected >=3 binary 1-bit models, found {len(binary)}"

    raw = json.dumps(db, ensure_ascii=False)
    for banned in ("/home/", "/Users/", "/root/"):
        assert banned not in raw, f"Personal identifier leaked in db.json: {banned}"

    required_model_keys = ("id", "name", "org", "releaseDate", "weights", "attention", "intelligence", "operational", "speculative")
    for m in models:
        for k in required_model_keys:
            assert k in m, f"Model {m.get('id')} missing required field {k}"

    by_id = {m["id"]: m for m in models}
    for m in models:
        pid = m.get("baseModelId")
        if pid and pid in by_id and not m.get("verifiedIntelligence"):
            ci_v = m["intelligence"].get("intelIndex")
            pi_v = by_id[pid]["intelligence"].get("intelIndex")
            if ci_v is not None and pi_v is not None:
                assert ci_v <= pi_v, f"Derivative {m['id']} exceeds parent {pid}"

    for m in models:
        intel = m["intelligence"]
        assert intel.get("evidenceTier"), f"Missing evidenceTier on {m['id']}"
        assert intel.get("dataCoverage"), f"Missing dataCoverage on {m['id']}"
        assert not (str(intel.get("source") or "").startswith("LIVE: LiveBench") and (intel.get("liveBenchmarks") or {}).get("livebenchStale")), f"Stale LiveBench label on {m['id']}"
    if "laguna-s-2.1" in by_id and "qwen4-35b-a3b" in by_id:
        lag = by_id["laguna-s-2.1"]["intelligence"]
        q4 = by_id["qwen4-35b-a3b"]["intelligence"]
        if lag.get("evidenceTier") != "multi-suite-live":
            assert lag.get("elo") is None, "Unverified laguna-s-2.1 must not fabricate Elo"
            assert (lag.get("intelIndex") or 0) < (q4.get("intelIndex") or 0), "Unverified laguna-s-2.1 must not outrank qwen4-35b-a3b"
        assert q4.get("reasoningTier") == "xhigh" and isinstance(q4.get("externalMetrics"), dict), "qwen4-35b-a3b missing xhigh externalMetrics"

    for c in db.get("calibrationAnchors", []):
        for k in ("id", "hardwareId", "modelId", "engineId", "quantId", "ctxTokens", "ppTps", "tgTps"):
            assert k in c, f"Calibration anchor {c.get('id')} missing {k}"
        assert c["tgTps"] > 0 and c["ppTps"] > 0, f"Calibration anchor {c.get('id')} has non-positive t/s"


def check_node_physics():
    node = shutil.which("node")
    if not node:
        print("INFO: node not installed; skipped live JS execution check.")
        return
    js = r"""
const fs = require('fs');
const vm = require('vm');
const db = JSON.parse(fs.readFileSync('data/db.json', 'utf8'));
const sandbox = { window: {}, globalThis: {}, console };
sandbox.window = sandbox;
sandbox.globalThis = sandbox;
vm.runInNewContext(fs.readFileSync('src/physics.js', 'utf8'), sandbox);
const P = sandbox.LLMPhysics;
if (!P || typeof P.simulateModel !== 'function') throw new Error('LLMPhysics export missing');

const ctxList = [32768, 131072, 1048576];
let openCount = 0, closedCount = 0, ternaryCount = 0, binaryCount = 0;

for (const m of db.models) {
  for (const ctx of ctxList) {
    const s = P.simulateModel(db, m, { ctxTokens: ctx });
    if (!s || !s.tier) throw new Error(`Missing tier for ${m.id} @ ${ctx}`);
    if (m.weights === 'closed') {
      if (s.tier !== 'T5_CLOSED') throw new Error(`Closed model ${m.id} resolved to ${s.tier}`);
      if (ctx === 131072) closedCount++;
    } else {
      if (!(s.decodeTps > 0 && Number.isFinite(s.decodeTps))) throw new Error(`Bad decodeTps for ${m.id} @ ${ctx}`);
      if (!(s.footprintGiB > 0 && Number.isFinite(s.footprintGiB))) throw new Error(`Bad footprintGiB for ${m.id} @ ${ctx}`);
      if (!(s.kvGiB > 0 && Number.isFinite(s.kvGiB))) throw new Error(`Bad kvGiB for ${m.id} @ ${ctx}`);
      if (ctx === 131072) {
        openCount++;
        if (m.weightFormat === 'ternary-1.58') ternaryCount++;
        if (m.weightFormat === 'binary-1bit') binaryCount++;
        const tco = P.computeTcoComparison(db, m, s);
        if (!tco || !Number.isFinite(tco.monthlyElecUsd)) throw new Error(`Bad TCO for ${m.id}`);
      }
    }
  }
}

const cpuRig = db.hardwareProfiles.find(h => !h.gpus || h.gpus.length === 0);
const binModel = db.models.find(m => m.weightFormat === 'binary-1bit');
if (cpuRig && binModel) {
  const sBin = P.simulateModel(db, binModel, { hw: cpuRig, ctxTokens: 32768 });
  if (!(sBin.decodeTps > 0 && sBin.footprintGiB > 0)) throw new Error('Binary CPU-only simulation failed');
}
const terModel = db.models.find(m => m.weightFormat === 'ternary-1.58');
if (cpuRig && terModel) {
  const sCpu = P.simulateModel(db, terModel, { hw: cpuRig, ctxTokens: 32768 });
  if (!(sCpu.decodeTps > 0)) throw new Error('Ternary CPU-only simulation failed');
}

const dualRig = db.hardwareProfiles.find(h => Array.isArray(h.gpus) && h.gpus.length >= 2);
const moeModel = db.models.find(m => m.weights === 'open' && String(m.archFamily || m.arch).includes('MoE'));
if (dualRig && moeModel) {
  const sDual = P.simulateModel(db, moeModel, { hw: dualRig, ctxTokens: 131072 });
  if (!(sDual.decodeTps > 0 && sDual.footprintGiB > 0)) throw new Error('Dual-GPU MoE simulation failed');
}

console.log(`NODE PHYSICS PASS: ${openCount} open (${ternaryCount} ternary, ${binaryCount} binary) + ${closedCount} closed verified across 32K/128K/1M`);
"""
    res = subprocess.run([node, "-e", js], cwd=ROOT, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout, file=sys.stderr)
        print(res.stderr, file=sys.stderr)
        sys.exit(res.returncode)
    print(res.stdout.strip())


def main():
    db = json.loads(DB_PATH.read_text(encoding="utf-8"))
    check_static_invariants(db)
    check_node_physics()
    print("PASS PHYSICS REGRESSION SUITE")


if __name__ == "__main__":
    main()
