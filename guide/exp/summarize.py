"""Summarize the experiment results downloaded from the Volume (standard library only).

python3 guide/exp/summarize.py <runs_dir>      # <runs_dir>/<group>/results.jsonl and <runs_dir>/<group>/wav/*.wav
Writes <runs_dir>/summary/<group>.md (one table per experiment), <runs_dir>/summary/all_jobs.csv,
and <runs_dir>/index.html + index.csv: every sample with its text, settings and measurements.
"""
import csv
import html
import json
import os
import statistics
import sys
from collections import OrderedDict, defaultdict

NUM = ["read_hit", "surf_hit", "read_all_hit", "cer", "audio_sec", "predicted_sec", "latency_sec", "sim_to_val",
       "sim_to2_val", "cand_pair_sim_mean"]
FEAT = ["dur_sec", "active_rms_db", "noise_floor_db", "f0_med_hz", "f0_std_st", "voiced_ratio", "max_pause_sec",
        "lead_sil_sec", "trail_sil_sec", "end_slope_st_per_s", "speech_span_sec"]


def load(runs):
    rows = []
    for g in sorted(os.listdir(runs)):
        p = os.path.join(runs, g, "results.jsonl")
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    r["_group"] = g
                    if r.get("path"):
                        r["_local"] = os.path.join(g, "wav", os.path.basename(r["path"]))
                    rows.append(r)
    return rows


def mean(xs):
    xs = [float(x) for x in xs if x is not None and not isinstance(x, str)]
    return round(statistics.fmean(xs), 3) if xs else None


def per_job(rows):
    jobs = OrderedDict()
    for r in rows:
        if r.get("kind") not in ("synth", "piece", "joined", "op", "predict"):
            continue
        jobs.setdefault((r["_group"], r["job"]), []).append(r)
    out = []
    for (g, job), rs in jobs.items():
        r0 = rs[0]
        rec = {"group": g, "job": job, "case": r0.get("case") or job.split("__")[0],
               "variant": r0.get("variant") or job.split("__")[-1], "kind": r0.get("kind"), "n": len(rs),
               "text": (r0.get("params") or {}).get("text", "") if r0.get("kind") != "joined" else "(joined)",
               "error": r0.get("error"), "runtime": r0.get("runtime")}
        for k in NUM:
            rec[k] = mean([x.get(k) for x in rs])
        for k in FEAT:
            rec[k] = mean([(x.get("feat") or {}).get(k) for x in rs])
        rec["leaked"] = sorted({m for x in rs for m in (x.get("leaked") or [])})
        rec["asr"] = " | ".join((x.get("asr") or "")[:80] for x in rs[:3])
        rec["kana"] = " | ".join((x.get("kana") or "")[:60] for x in rs[:3])
        rec["messages"] = sorted({m for x in rs for m in (x.get("messages") or [])})[:3]
        out.append(rec)
    return out


def fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.3g}" if abs(v) < 1000 else f"{v:.0f}"
    if isinstance(v, list):
        return ", ".join(map(str, v))
    return str(v).replace("|", "/").replace("\n", "⏎")


def table(recs, cols):
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    return head + "".join("| " + " | ".join(fmt(r.get(c)) for c in cols) + " |\n" for r in recs)


def cols_for(group):
    base = ["variant", "n"]
    if group in ("readA", "readB"):
        return base + ["read_hit", "surf_hit", "read_all_hit", "text", "asr", "kana"]
    if group == "tags":
        return base + ["cer", "dur_sec", "active_rms_db", "f0_med_hz", "f0_std_st", "voiced_ratio", "max_pause_sec",
                       "end_slope_st_per_s", "leaked", "text", "asr"]
    if group == "voice":
        return base + ["f0_med_hz", "f0_std_st", "active_rms_db", "noise_floor_db", "dur_sec", "sim_to_val",
                       "sim_to2_val", "cand_pair_sim_mean", "cer", "error", "asr"]
    if group == "long":
        return base + ["predicted_sec", "audio_sec", "cer", "sim_to_val", "sim_to2_val", "max_pause_sec",
                       "active_rms_db", "f0_std_st", "error", "messages", "asr"]
    return base + ["read_hit", "cer", "audio_sec", "predicted_sec", "latency_sec", "f0_std_st", "active_rms_db",
                   "dur_sec", "runtime", "error", "asr"]


def main(runs):
    rows = load(runs)
    jobs = per_job(rows)
    os.makedirs(os.path.join(runs, "summary"), exist_ok=True)
    by_group = defaultdict(list)
    for j in jobs:
        by_group[j["group"]].append(j)
    for g, js in by_group.items():
        by_case = OrderedDict()
        for j in js:
            by_case.setdefault(j["case"], []).append(j)
        with open(os.path.join(runs, "summary", f"{g}.md"), "w", encoding="utf-8") as f:
            f.write(f"# {g}\n\n")
            for case, rs in by_case.items():
                f.write(f"## {case}\n\n" + table(rs, cols_for(g)) + "\n")
            extra = [r for r in rows if r["_group"] == g and r.get("kind") in ("chain_sims", "note", "crash")]
            if extra:
                f.write("## chain similarities / notes\n\n")
                for r in extra:
                    f.write("- " + json.dumps({k: v for k, v in r.items() if k != "_group"}, ensure_ascii=False) + "\n")
    keys = ["group", "job", "case", "variant", "kind", "n", "runtime", "error"] + NUM + FEAT + ["leaked", "text", "asr",
                                                                                                 "kana"]
    with open(os.path.join(runs, "summary", "all_jobs.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for j in jobs:
            w.writerow({k: fmt(j.get(k)) for k in keys})
    # sample index (every file)
    files = [r for r in rows if r.get("_local")]
    with open(os.path.join(runs, "index.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "group", "job", "cand", "seed", "text", "settings", "audio_sec", "asr", "kana",
                    "read_hit", "cer", "sim_to"])
        for r in files:
            p = {k: v for k, v in (r.get("params") or {}).items() if k != "text"}
            w.writerow([r["_local"], r["_group"], r["job"], r.get("cand", ""), r.get("seed", ""),
                        (r.get("params") or {}).get("text", ""), json.dumps(p, ensure_ascii=False),
                        r.get("audio_sec"), r.get("asr", ""), r.get("kana", ""), r.get("read_hit", ""),
                        r.get("cer", ""), r.get("sim_to_val", "")])
    parts = ["<!doctype html><meta charset='utf-8'><title>Irodori-TTS v5 samples</title>",
             "<style>body{font-family:sans-serif;font-size:13px}td{vertical-align:top;border-bottom:1px solid #ddd;"
             "padding:4px}h2{margin-top:2em}audio{height:28px}</style><h1>Irodori-TTS v5 guide samples</h1>"]
    cur = None
    for r in files:
        if r["_group"] != cur:
            cur = r["_group"]
            parts.append(f"<h2>{html.escape(cur)}</h2><table>")
        p = {k: v for k, v in (r.get("params") or {}).items() if k not in ("text", "seed", "num_candidates")}
        parts.append("<tr><td>{}</td><td><audio controls preload=none src='{}'></audio></td><td>{}<br><small>{}</small>"
                     "</td><td><small>ASR: {}<br>かな: {}</small></td></tr>".format(
                         html.escape(f"{r['job']} c{r.get('cand', '')}"), html.escape(r["_local"]),
                         html.escape((r.get("params") or {}).get("text", "") or str(r.get("pieces", ""))[:300]),
                         html.escape(json.dumps(p, ensure_ascii=False)[:300]), html.escape(r.get("asr") or ""),
                         html.escape(r.get("kana") or "")))
    parts.append("</table>")
    with open(os.path.join(runs, "index.html"), "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    print(f"{len(jobs)} jobs, {len(files)} files -> {runs}/summary, {runs}/index.html")


if __name__ == "__main__":
    main(sys.argv[1])
