"""Summarise throughput benchmarks from collected remote results (artifacts/remote)."""
import json, pathlib, collections
R = pathlib.Path(__file__).resolve().parents[1] / "artifacts" / "remote"
rows = []
for p in (R / "q" / "done").glob("*.json"):
    t = json.loads(p.read_text())
    if t["kind"] != "bench":
        continue
    r = json.loads((R / "o" / t["id"] / "result.json").read_text())
    per = [x["sps"] for x in r["per_learner"]]
    rows.append((t["key"], r["aggregate_sps"], sum(per) / len(per), r["gpu"] or r["cpu_model"][:28]))
for k, agg, per, hw in sorted(rows):
    print(f"{k:36s} aggregate={agg:7.0f}  per_learner={per:6.0f}  {hw}")
