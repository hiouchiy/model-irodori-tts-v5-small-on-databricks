"""Smoke tests and the benchmark against the serving endpoint over REST (standard library only).

python3 serving/query.py --profile <p> --endpoint <name> [--out results/serving.json] [--wav-dir /tmp/irodori_serving]
Concurrency N = N client threads, one request each, against the endpoint.
"""
import argparse
import base64
import json
import os
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "serving"))
sys.path.insert(0, os.path.join(ROOT, "common"))
import cases  # noqa: E402
import dbx  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--profile", required=True)
p.add_argument("--endpoint", required=True)
p.add_argument("--out", default=os.path.join(ROOT, "results", "serving.json"))
p.add_argument("--bench-out", default=os.path.join(ROOT, "results", "benchmark_serving.json"))
p.add_argument("--wav-dir", default="/tmp/irodori_serving")
a = p.parse_args()
os.makedirs(a.wav_dir, exist_ok=True)
JST = time.strftime("%Y-%m-%dT%H:%M:%S+09:00", time.gmtime(time.time() + 9 * 3600))


def call(params_list, timeout=600):
    body = {"dataframe_records": [{"params_json": json.dumps(x, ensure_ascii=False)} for x in params_list]}
    t = time.time()
    st, r = dbx.rest(a.profile, "POST", f"/serving-endpoints/{a.endpoint}/invocations", body, timeout=timeout)
    lat = time.time() - t
    if st != 200:
        raise RuntimeError(f"HTTP {st}: {str(r)[:400]}")
    return r.get("predictions") or r, lat


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q / 100
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    return round(xs[f] + (xs[c] - xs[f]) * (k - f), 3)


res = {"endpoint_kind": "pyfunc (env_pack)", "started_at": JST, "tests": [], "status": "FAIL", "errors": []}
saved = {}
for name, params, _ref in cases.SMOKE:
    rec = {"name": name, "passed": False, "audio_sec": None, "latency_sec": None, "server_latency_sec": None,
           "error": None}
    try:
        q = dict(params)
        for k, v in list(q.items()):
            if isinstance(v, str) and v.startswith("<from:"):
                q.pop(k)
                q[k + "_b64"] = base64.b64encode(saved[v[6:-1]]).decode()
        preds, lat = call([q])
        row = preds[0]
        if not row.get("wav_b64"):
            raise RuntimeError(f"no audio: {row.get('messages')}")
        wav = base64.b64decode(row["wav_b64"])
        saved[name] = wav
        open(os.path.join(a.wav_dir, name + ".wav"), "wb").write(wav)
        rec.update(audio_sec=row["audio_sec"], latency_sec=round(lat, 3), server_latency_sec=row["latency_sec"],
                   sample_rate=row["sample_rate"], passed=row["audio_sec"] > 0.5 and wav[:4] == b"RIFF")
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"[:600]
    print(json.dumps(rec, ensure_ascii=False), flush=True)
    res["tests"].append(rec)

bench = {"conditions": {"texts": len(cases.BENCH_TEXTS), "params": cases.BENCH_PARAMS,
                        "mode": "N client threads, 1 request each; latency is end-to-end from the client"},
         "levels": []}
texts = cases.BENCH_TEXTS
for c in cases.CONCURRENCY:
    n_req = max(12, c)
    jobs = [{"text": texts[i % len(texts)], **cases.BENCH_PARAMS} for i in range(n_req)]
    lats, audio, errors, lock = [], [0.0], [0], threading.Lock()

    def worker(items):
        for j in items:
            try:
                preds, lat = call([j])
                with lock:
                    lats.append(lat)
                    audio[0] += float(preds[0]["audio_sec"] or 0)
            except Exception as e:
                with lock:
                    errors[0] += 1
                    res["errors"].append(f"bench c={c}: {e}"[:300])

    t0 = time.time()
    ths = [threading.Thread(target=worker, args=(jobs[k::c],)) for k in range(c)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    wall = time.time() - t0
    lvl = {"concurrency": c, "requests": n_req, "errors": errors[0], "error_rate": round(errors[0] / n_req, 3),
           "wall_sec": round(wall, 2), "req_per_sec": round((n_req - errors[0]) / wall, 3),
           "latency_p50_sec": pct(lats, 50), "latency_p95_sec": pct(lats, 95), "audio_sec_total": round(audio[0], 1),
           "rtfx": round(audio[0] / wall, 2)}
    print("BENCH", json.dumps(lvl), flush=True)
    bench["levels"].append(lvl)
ok = sum(t["passed"] for t in res["tests"])
res["status"] = "PASS" if ok == len(res["tests"]) else ("PARTIAL" if ok else "FAIL")
res["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S+09:00", time.gmtime(time.time() + 9 * 3600))
json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)
json.dump(bench, open(a.bench_out, "w"), ensure_ascii=False, indent=1)
print("status", res["status"])
