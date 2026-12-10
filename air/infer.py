"""Irodori-TTS-v5-Small on Databricks AI Runtime: load, smoke tests, ASR round-trip CER, batch benchmark.

Env: RESULTS_DIR (optional, e.g. a UC Volume path), PRECISION (fp32|bf16, default fp32)
"""
import base64
import json
import os
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "common"))
import cases  # noqa: E402
import core  # noqa: E402
from core import log  # noqa: E402


def gpu_info():
    return subprocess.run("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader",
                          shell=True, capture_output=True, text=True).stdout.strip()


def pct(xs, p):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * p / 100
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    return round(xs[f] + (xs[c] - xs[f]) * (k - f), 3)


def main():
    import torch
    import transformers
    res = {"model_id": core.MODEL_ID, "revision": core.MODEL_REVISION, "upstream_sha": core.UPSTREAM_SHA,
           "started_at": core.now_jst(), "environment": os.environ.get("AIR_ENV_VERSION", "databricks_ai_v6"),
           "gpu": gpu_info(), "status": "FAIL", "tests": [], "metrics": {}, "benchmark": None, "errors": []}
    res["engine"] = {"torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers.__version__}
    out_dir = "/tmp/irodori_out"
    os.makedirs(out_dir, exist_ok=True)
    try:
        core.prepare()
        precision = os.environ.get("PRECISION", "fp32")
        torch.cuda.reset_peak_memory_stats()
        rt, load_sec = core.load_runtime(precision=precision)
        res["metrics"].update(load_sec=round(load_sec, 1), precision=precision)
        wm = getattr(rt, "watermarker", None) or getattr(rt, "_watermarker", None)
        res["watermark_ready"] = bool(getattr(wm, "ready", False)) if wm is not None else None
        log("loaded", load_sec, "watermark", res["watermark_ready"])
        # warm-up (first call compiles kernels / allocates)
        w = core.synthesize(rt, [{"text": "テストです。", "seed": 0}])[0]
        res["metrics"]["warmup_latency_sec"] = w["latency_sec"]

        from transformers import pipeline
        asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo",
                       torch_dtype=torch.float16, device="cuda:0")

        def transcribe(wav):
            import io
            import numpy as np
            import soundfile as sf
            import torchaudio
            a, sr = sf.read(io.BytesIO(wav), dtype="float32")
            t = torchaudio.functional.resample(torch.from_numpy(np.asarray(a)), sr, 16000).numpy()
            return asr({"raw": t, "sampling_rate": 16000},
                       generate_kwargs={"language": "japanese", "task": "transcribe"})["text"]

        audio = {}
        for name, params, ref in cases.SMOKE:
            rec = {"name": name, "passed": False, "audio_sec": None, "latency_sec": None, "rtf": None,
                   "asr": None, "cer": None, "error": None}
            try:
                p = dict(params)
                for k, v in list(p.items()):
                    if isinstance(v, str) and v.startswith("<from:"):
                        src = os.path.join(out_dir, v[6:-1] + ".wav")
                        p[k] = src
                r = core.synthesize(rt, [p])[0]
                path = os.path.join(out_dir, name + ".wav")
                open(path, "wb").write(r["wav"])
                audio[name] = r["wav"]
                rec.update(audio_sec=r["audio_sec"], latency_sec=r["latency_sec"],
                           rtf=round(r["latency_sec"] / max(r["audio_sec"], 1e-6), 4), sample_rate=r["sample_rate"])
                rec["asr"] = transcribe(r["wav"])[:200]
                rec["cer"] = core.cer(ref, rec["asr"])
                rec["passed"] = r["audio_sec"] > 0.5 and rec["cer"] is not None and rec["cer"] <= 0.3
            except Exception as e:
                rec["error"] = f"{type(e).__name__}: {e}"[:800]
            log(json.dumps(rec, ensure_ascii=False))
            res["tests"].append(rec)
        res["metrics"]["gpu_mem_peak_mib_smoke"] = round(torch.cuda.max_memory_allocated() / 2**20)

        # Benchmark: the runtime serializes calls (internal lock), so "concurrency N" = one batched sampler run of
        # N requests (synthesize_batch). Rounds: 12 requests per level for 1 and 4, 16 for 16.
        bench = {"conditions": {"gpu": res["gpu"], "precision": precision, "texts": len(cases.BENCH_TEXTS),
                                "chars_per_text": [len(t) for t in cases.BENCH_TEXTS], "params": cases.BENCH_PARAMS,
                                "mode": "batched synthesize_batch (runtime is single-stream)"}, "levels": []}
        texts = cases.BENCH_TEXTS
        cers = []
        for c in cases.CONCURRENCY:
            n_req = max(12, c)
            reqs = [{"text": texts[i % len(texts)], **cases.BENCH_PARAMS} for i in range(n_req)]
            lats, audio_total, errors = [], 0.0, 0
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            for i in range(0, n_req, c):
                try:
                    out = core.synthesize(rt, reqs[i:i + c])
                    for j, o in enumerate(out):
                        lats.append(o["latency_sec"])
                        audio_total += o["audio_sec"]
                        if c == 1:
                            cers.append(core.cer(texts[(i + j) % len(texts)], transcribe(o["wav"])))
                except Exception as e:
                    errors += c
                    res["errors"].append(f"bench c={c}: {type(e).__name__}: {e}"[:400])
            wall = time.time() - t0
            lvl = {"concurrency": c, "requests": n_req, "errors": errors, "error_rate": round(errors / n_req, 3),
                   "wall_sec": round(wall, 2), "req_per_sec": round((n_req - errors) / wall, 3),
                   "latency_p50_sec": pct(lats, 50), "latency_p95_sec": pct(lats, 95),
                   "audio_sec_total": round(audio_total, 1), "rtfx": round(audio_total / wall, 2),
                   "gpu_mem_peak_mib": round(torch.cuda.max_memory_allocated() / 2**20)}
            log("BENCH", json.dumps(lvl))
            bench["levels"].append(lvl)
        valid = [x for x in cers if x is not None]
        bench["asr_cer_mean_c1"] = round(statistics.mean(valid), 4) if valid else None
        bench["asr_cer_note"] = "whisper-large-v3-turbo の書き起こしと原文の CER（品質の目安。ASR 自体の誤りを含む）"
        res["benchmark"] = bench
        ok = sum(t["passed"] for t in res["tests"])
        res["status"] = "PASS" if ok == len(res["tests"]) else ("PARTIAL" if ok else "FAIL")
    except Exception as e:
        import traceback
        res["errors"].append(traceback.format_exc()[-3000:])
    res["finished_at"] = core.now_jst()
    text = core.dump(res)
    log("===RESULT_JSON_BEGIN===")
    print(text, flush=True)
    log("===RESULT_JSON_END===")
    rd = os.environ.get("RESULTS_DIR")
    if rd:
        os.makedirs(rd, exist_ok=True)
        open(os.path.join(rd, "ai_runtime.json"), "w").write(text)
        for f in os.listdir(out_dir):
            data = open(os.path.join(out_dir, f), "rb").read()
            open(os.path.join(rd, f), "wb").write(data)
        log("copied results to", rd)


if __name__ == "__main__":
    main()
