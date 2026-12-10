"""Create the PyFunc endpoint from the UC model version registered on AI Runtime (env_pack).

python3 serving/deploy.py --profile <p> --uc-model <cat>.<schema>.irodori_tts_v5_small --version <v> \
    --endpoint <endpoint-name> [--workload-type GPU_MEDIUM] [--scale-to-zero]
Standard library + Databricks CLI only. Refuses to touch an existing endpoint unless --allow-update.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dbx  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--profile", required=True)
p.add_argument("--uc-model", required=True)
p.add_argument("--version", required=True)
p.add_argument("--endpoint", required=True)
p.add_argument("--workload-type", default="GPU_MEDIUM")  # A10
p.add_argument("--scale-to-zero", action="store_true")
p.add_argument("--ready-minutes", type=int, default=90)
p.add_argument("--allow-update", action="store_true")
a = p.parse_args()

entity = {"entity_name": a.uc_model, "entity_version": str(a.version), "workload_type": a.workload_type,
          "workload_size": "Small", "scale_to_zero_enabled": a.scale_to_zero}
st, _ = dbx.rest(a.profile, "GET", f"/api/2.0/serving-endpoints/{a.endpoint}")
if st == 200:
    if not a.allow_update:
        sys.exit(f"endpoint {a.endpoint} already exists; use --allow-update only for an endpoint you created")
    st, r = dbx.rest(a.profile, "PUT", f"/api/2.0/serving-endpoints/{a.endpoint}/config", {"served_entities": [entity]})
else:
    st, r = dbx.rest(a.profile, "POST", "/api/2.0/serving-endpoints",
                     {"name": a.endpoint, "config": {"served_entities": [entity]}})
print("create", st, json.dumps(r)[:600], flush=True)
if st >= 300:
    sys.exit(1)

t0 = time.time()
while time.time() - t0 < a.ready_minutes * 60:
    st, e = dbx.rest(a.profile, "GET", f"/api/2.0/serving-endpoints/{a.endpoint}")
    s = e.get("state", {})
    print(f"[{(time.time()-t0)/60:5.1f} min] ready={s.get('ready')} update={s.get('config_update')}", flush=True)
    if s.get("ready") == "READY" and s.get("config_update") != "IN_PROGRESS":
        print(json.dumps({"ready_after_sec": round(time.time() - t0, 1)}))
        sys.exit(0)
    if s.get("config_update") == "UPDATE_FAILED":
        sys.exit("UPDATE_FAILED — check the endpoint's build and server logs")
    time.sleep(30)
sys.exit("timed out waiting for READY")
