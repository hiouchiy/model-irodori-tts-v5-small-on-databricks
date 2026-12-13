"""Experiment runner for the Irodori-TTS v5 prompt guide (runs on Databricks AI Runtime, A10 x1).

GROUP selects the experiment set in cases.py. Every generated WAV is kept and copied to OUT_DIR/<GROUP>/.
Evaluation of every WAV:
  - Whisper large-v3: what was said (surface text), CER against the spoken text when the job gives one
  - wav2vec2 hiragana CTC: how it was read (kana), fuzzy match of the expected reading
  - WavLM x-vector: speaker embedding, similarity to a reference / between candidates / between pieces
  - librosa: duration, loudness, pitch (pyin), voiced ratio, pauses, end-of-utterance pitch slope

Env:
  GROUP        cache | readA | readB | tags | voice | long | params
  CACHE_DIR    UC Volume dir holding one tar per Hub repo (written by GROUP=cache, read by the others)
  OUT_DIR      UC Volume dir for results and WAVs
  UPSTREAM_SHA Irodori-TTS code commit (default: the one pinned in common/core.py)
"""
import os
import sys

LOCAL = "/local_disk0/guide" if os.path.isdir("/local_disk0") else "/tmp/guide"
HFC = os.path.join(LOCAL, "hf_cache")
os.makedirs(HFC, exist_ok=True)
os.environ["HF_HUB_CACHE"] = HFC                       # before huggingface_hub / transformers are imported
os.environ.setdefault("HF_HOME", os.path.join(LOCAL, "hf_home"))
GROUP = os.environ["GROUP"]
if GROUP != "cache":
    os.environ["HF_HUB_OFFLINE"] = "1"                 # everything comes from the Volume cache
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import unicodedata  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "common"))
sys.path.insert(0, HERE)
import core  # noqa: E402
from core import log  # noqa: E402

if os.environ.get("UPSTREAM_SHA"):
    core.UPSTREAM_SHA = os.environ["UPSTREAM_SHA"]

CACHE_DIR = os.environ["CACHE_DIR"]
OUT_ROOT = os.environ["OUT_DIR"]
WORK = os.path.join(LOCAL, GROUP)
WAV_DIR = os.path.join(WORK, "wav")
os.makedirs(WAV_DIR, exist_ok=True)

# Hub repos used here, pinned. (repo, revision, allow_patterns or None for everything)
REPOS = {
    "irodori": (core.MODEL_ID, core.MODEL_REVISION, ["model.safetensors", "tokenizer/*"]),
    "irodori_mf": ("Aratako/Irodori-TTS-v5-Small-MF", "add78d8687cf8b99808ca79adf2212e1c3ee2aa6",
                   ["model.safetensors", "tokenizer/*"]),
    "codec": (core.CODEC_REPO, core.CODEC_REVISION, ["weights.pth"]),
    "silentcipher": (core.WATERMARK_REPO, None, None),
    "whisper": ("openai/whisper-large-v3", "06f233fe06e710322aca913c1bc4249a0d71fce1",
                ["config.json", "generation_config.json", "preprocessor_config.json", "tokenizer.json",
                 "tokenizer_config.json", "vocab.json", "merges.txt", "normalizer.json", "added_tokens.json",
                 "special_tokens_map.json", "model.safetensors"]),
    "kana": ("vumichien/wav2vec2-large-xlsr-japanese-hiragana", "017225bb128a6b1c6de9d58391f891908d69bc7b",
             ["config.json", "preprocessor_config.json", "special_tokens_map.json", "tokenizer_config.json",
              "vocab.json", "model.safetensors"]),
    "wavlm": ("microsoft/wavlm-base-plus-sv", "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e",
              ["config.json", "preprocessor_config.json", "pytorch_model.bin"]),
}
NEED = {"cache": list(REPOS), "params2": list(REPOS)}
DEFAULT_NEED = ["irodori", "codec", "silentcipher", "whisper", "kana", "wavlm"]


def repo_dirname(repo):
    return "models--" + repo.replace("/", "--")


# ----------------------------------------------------------------------------------------------- cache

def build_cache():
    from huggingface_hub import snapshot_download
    os.makedirs(CACHE_DIR, exist_ok=True)
    info = {}
    for key, (repo, rev, allow) in REPOS.items():
        t = time.time()
        p = snapshot_download(repo, revision=rev, allow_patterns=allow)
        tar = os.path.join(LOCAL, f"{key}.tar")
        # Snapshot files are symlinks into blob stores (some at the cache root, e.g. blobs/d7/...), so store
        # them dereferenced and leave the blob stores out: the restored snapshot holds plain files.
        subprocess.run(["tar", "-chf", tar, "-C", HFC, "--exclude=*/blobs", "--exclude=*/blobs/*",
                        repo_dirname(repo)], check=True)
        shutil.copy(tar, os.path.join(CACHE_DIR, f"{key}.tar"))
        info[key] = {"repo": repo, "revision": os.path.basename(p), "tar_mb": round(os.path.getsize(tar) / 1e6),
                     "sec": round(time.time() - t, 1)}
        os.remove(tar)
        log("cached", key, info[key])
    with open(os.path.join(CACHE_DIR, "cache.json"), "w") as f:
        json.dump(info, f, indent=1)
    return info


def restore_cache(keys):
    for k in keys:
        if os.path.isdir(os.path.join(HFC, repo_dirname(REPOS[k][0]))):
            continue
        t = time.time()
        subprocess.run(["tar", "-xf", os.path.join(CACHE_DIR, f"{k}.tar"), "-C", HFC], check=True)
        log("restored", k, round(time.time() - t, 1), "s")


def snap(key):
    from huggingface_hub import snapshot_download
    repo, rev, allow = REPOS[key]
    return snapshot_download(repo, revision=rev, allow_patterns=allow)


# ----------------------------------------------------------------------------------------------- text utils

_ROWS = {"a": "あかさたなはまやらわがざだばぱぁゃゎ", "i": "いきしちにひみりぎじぢびぴぃ",
         "u": "うくすつぬふむゆるぐずづぶぷぅゅゔ", "e": "えけせてねへめれげぜでべぺぇ",
         "o": "おこそとのほもよろをごぞどぼぽぉょ"}
VOWEL = {c: v for v, cs in _ROWS.items() for c in cs}


def to_hira(s):
    s = unicodedata.normalize("NFKC", s)
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in s)


def canon(s):
    """Reading in a comparable form: hiragana only, long vowels spelled out, おう→おお, えい→ええ."""
    s = to_hira(s)
    s = "".join(c for c in s if ("ぁ" <= c <= "ゖ") or c == "ー")
    # を/お, づ/ず, ぢ/じ and は/わ are not told apart (the kana ASR writes the particle は as は)
    s = s.replace("を", "お").replace("づ", "ず").replace("ぢ", "じ").replace("ゔ", "ぶ").replace("わ", "は")
    out = []
    for c in s:
        prev = out[-1] if out else ""
        v = VOWEL.get(prev)
        if c == "ー":
            out.append({"a": "あ", "i": "い", "u": "う", "e": "え", "o": "お"}.get(v, ""))
        elif c == "う" and v == "o":
            out.append("お")
        elif c == "い" and v == "e":
            out.append("え")
        else:
            out.append(c)
    return "".join(out)


def substr_dist(pat, txt):
    """Smallest edit distance between pat and any substring of txt (Sellers)."""
    if not pat:
        return 0
    prev = [0] * (len(txt) + 1)
    for i, pc in enumerate(pat, 1):
        cur = [i] + [0] * len(txt)
        for j, tc in enumerate(txt, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (pc != tc))
        prev = cur
    return min(prev)


def allowed(target):
    """Edits tolerated when matching an expected reading: none for short words (さんぼん/さんほん must differ),
    about 12 % for long ones (the kana ASR itself is not perfect)."""
    return 0 if len(target) <= 6 else max(1, round(0.12 * len(target)))


def surf_norm(s):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", s or "").lower())


def strip_tags(s):
    return re.sub(r"\[[^\]]*\]|<[^>]+>", "", s)


# ----------------------------------------------------------------------------------------------- audio utils

def read_wav(path):
    import numpy as np
    import soundfile as sf
    y, sr = sf.read(path, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    return np.ascontiguousarray(y), sr


def write_wav(path, y, sr):
    import io
    import numpy as np
    import soundfile as sf
    buf = io.BytesIO()
    sf.write(buf, np.clip(y, -1, 1), sr, format="WAV", subtype="PCM_16")
    with open(path, "wb") as f:
        f.write(buf.getvalue())


def to16k(y, sr):
    import librosa
    return y if sr == 16000 else librosa.resample(y, orig_sr=sr, target_sr=16000)


def features(y16):
    import librosa
    import numpy as np
    hop, sr = 320, 16000
    n = len(y16)
    out = {"dur_sec": round(n / sr, 3)}
    if n < sr * 0.1:
        return out
    rms = librosa.feature.rms(y=y16, frame_length=1024, hop_length=hop)[0]
    db = 20 * np.log10(rms + 1e-9)
    top = float(np.max(db))
    act = db > top - 35
    out["peak_frame_db"] = round(top, 1)
    out["active_rms_db"] = round(float(20 * np.log10(np.sqrt(np.mean(rms[act] ** 2)) + 1e-9)), 1)
    out["noise_floor_db"] = round(float(np.percentile(db, 10)), 1)
    idx = np.where(act)[0]
    sil = ~(db > top - 40)
    if len(idx):
        a, b = idx[0], idx[-1]
        out["lead_sil_sec"] = round(a * hop / sr, 3)
        out["trail_sil_sec"] = round((len(db) - 1 - b) * hop / sr, 3)
        best = run = 0
        for v in sil[a:b + 1]:
            run = run + 1 if v else 0
            best = max(best, run)
        out["max_pause_sec"] = round(best * hop / sr, 3)
        out["speech_span_sec"] = round((b - a + 1) * hop / sr, 3)
    try:
        f0, vflag, _ = librosa.pyin(y16, fmin=60, fmax=800, sr=sr, frame_length=1024, hop_length=hop)
        m = min(len(f0), len(act))
        f0, vflag, actm = f0[:m], vflag[:m], act[:m]
        v = vflag & actm & ~np.isnan(f0)
        if v.sum() > 5:
            st = 12 * np.log2(f0[v] / 55.0)
            out["f0_med_hz"] = round(float(np.median(f0[v])), 1)
            # robust spread (pyin octave jumps would inflate a plain std): (p90 - p10) / 2.56
            out["f0_std_st"] = round(float((np.percentile(st, 90) - np.percentile(st, 10)) / 2.56), 2)
            out["voiced_ratio"] = round(float(v.sum() / max(1, actm.sum())), 3)
            vi = np.where(v)[0]
            tail = vi[vi >= vi[-1] - int(0.4 * sr / hop)]
            if len(tail) >= 5:
                x = tail * hop / sr
                yv = 12 * np.log2(f0[tail] / 55.0)
                out["end_slope_st_per_s"] = round(float(np.polyfit(x, yv, 1)[0]), 1)
        else:
            out["voiced_ratio"] = round(float(v.sum() / max(1, actm.sum())), 3)
    except Exception as e:
        out["f0_error"] = str(e)[:200]
    return out


def window_stats(y16, win=10.0):
    """Loudness and pitch per window (for drift over a long utterance)."""
    import numpy as np
    res = []
    step = int(win * 16000)
    for i in range(0, len(y16), step):
        seg = y16[i:i + step]
        if len(seg) < 16000:
            break
        f = features(seg)
        res.append({"t0": round(i / 16000, 1), "active_rms_db": f.get("active_rms_db"),
                    "f0_med_hz": f.get("f0_med_hz"), "f0_std_st": f.get("f0_std_st")})
    return res


# ----------------------------------------------------------------------------------------------- evaluators

class Evaluators:
    def __init__(self):
        import torch
        from transformers import (AutoFeatureExtractor, Wav2Vec2ForCTC, Wav2Vec2Processor, WavLMForXVector,
                                  WhisperForConditionalGeneration, WhisperProcessor)
        self.torch = torch
        t = time.time()
        wp = snap("whisper")
        self.wproc = WhisperProcessor.from_pretrained(wp)
        self.whisper = WhisperForConditionalGeneration.from_pretrained(wp, dtype=torch.float16).to("cuda").eval()
        kp = snap("kana")
        self.kproc = Wav2Vec2Processor.from_pretrained(kp)
        self.kana = Wav2Vec2ForCTC.from_pretrained(kp).to("cuda").eval()
        sp = snap("wavlm")
        self.sfe = AutoFeatureExtractor.from_pretrained(sp)
        self.sv = WavLMForXVector.from_pretrained(sp).to("cuda").eval()
        log("evaluators loaded", round(time.time() - t, 1), "s")

    def whisper_batch(self, ys):
        torch = self.torch
        out = [None] * len(ys)
        short = [i for i, y in enumerate(ys) if len(y) <= 30 * 16000]
        for k in range(0, len(short), 16):
            ids = short[k:k + 16]
            feats = self.wproc([ys[i] for i in ids], sampling_rate=16000, return_tensors="pt")
            with torch.inference_mode():
                gen = self.whisper.generate(feats.input_features.to("cuda", torch.float16), language="ja",
                                            task="transcribe", max_new_tokens=400)
            for i, t in zip(ids, self.wproc.batch_decode(gen, skip_special_tokens=True)):
                out[i] = t.strip()
        for i, y in enumerate(ys):
            if out[i] is not None:
                continue
            feats = self.wproc(y, sampling_rate=16000, return_tensors="pt", truncation=False, padding="longest",
                               return_attention_mask=True)
            with torch.inference_mode():
                gen = self.whisper.generate(feats.input_features.to("cuda", torch.float16),
                                            attention_mask=feats.attention_mask.to("cuda"), language="ja",
                                            task="transcribe", return_timestamps=True, condition_on_prev_tokens=False)
            out[i] = self.wproc.batch_decode(gen, skip_special_tokens=True)[0].strip()
        return out

    def kana_one(self, y):
        torch = self.torch
        inp = self.kproc(y, sampling_rate=16000, return_tensors="pt")
        with torch.inference_mode():
            logits = self.kana(inp.input_values.to("cuda")).logits
        return self.kproc.batch_decode(torch.argmax(logits, dim=-1))[0].replace(" ", "")

    def embed(self, y):
        torch = self.torch
        y = y[: 20 * 16000]
        inp = self.sfe(y, sampling_rate=16000, return_tensors="pt")
        with torch.inference_mode():
            e = self.sv(**{k: v.to("cuda") for k, v in inp.items()}).embeddings[0]
        e = torch.nn.functional.normalize(e, dim=-1)
        return e.float().cpu().numpy()


def cos(a, b):
    import numpy as np
    return round(float(np.dot(a, b)), 4)


# ----------------------------------------------------------------------------------------------- generation

class Gen:
    def __init__(self, precision="fp32", checkpoint_key="irodori", split_rare_tokens=False):
        core.patch_torchaudio_load()
        from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey
        t = time.time()
        d = snap(checkpoint_key)
        key = RuntimeKey(checkpoint=os.path.join(d, "model.safetensors"), model_device="cuda",
                         codec_repo=os.path.join(snap("codec"), "weights.pth"), model_precision=precision,
                         codec_device="cuda", codec_precision="fp32", split_rare_tokens=split_rare_tokens)
        self.rt = InferenceRuntime.from_key(key)
        self.load_sec = round(time.time() - t, 1)
        self.name = f"{checkpoint_key}_{precision}" + ("_split" if split_rare_tokens else "")
        log("runtime", self.name, "loaded in", self.load_sec, "s")

    def unload(self):
        import torch
        try:
            self.rt.unload()
        except Exception:
            pass
        self.rt = None
        torch.cuda.empty_cache()


class Runner:
    def __init__(self):
        self.reg = {}          # name -> wav path (saved outputs, for later jobs)
        self.rows = []         # one per generated file
        self.jobs_meta = {}
        self.gens = {}
        self.t0 = time.time()

    def gen(self, model="rf", precision="fp32"):
        key = (model, precision)
        if key not in self.gens:
            for k in list(self.gens):           # one runtime at a time on a 24 GB A10
                self.gens.pop(k).unload()
            self.gens[key] = Gen(precision, "irodori_mf" if model == "mf" else "irodori",
                                 split_rare_tokens=(model == "rf_split"))
        return self.gens[key]

    def resolve(self, v):
        if isinstance(v, str) and v.startswith("@"):
            return self.reg[v[1:]]
        if isinstance(v, list):
            return [self.resolve(x) for x in v]
        return v

    def request(self, params):
        from irodori_tts.inference_runtime import SamplingRequest
        p = {k: self.resolve(v) for k, v in params.items()}
        return SamplingRequest(**p)

    # --- helpers that build audio from earlier outputs
    def op(self, job):
        import numpy as np
        kind = job["op"]
        if kind == "crop":
            y, sr = read_wav(self.reg[job["src"]])
            a = int(job.get("start", 0) * sr)
            b = a + int(job["dur"] * sr)
            y = y[a:b]
        elif kind == "concat":
            parts = [read_wav(self.reg[s]) for s in job["srcs"]]
            sr = parts[0][1]
            gap = np.zeros(int(job.get("gap", 0.3) * sr), dtype="float32")
            y = np.concatenate([x for p in parts for x in (p[0], gap)][:-1])
        elif kind == "noise":
            y, sr = read_wav(self.reg[job["src"]])
            rng = np.random.default_rng(0)
            p_sig = np.mean(y ** 2)
            noise = rng.standard_normal(len(y)).astype("float32")
            noise *= math.sqrt(p_sig / (10 ** (job["snr_db"] / 10)) / np.mean(noise ** 2))
            y = y + noise
        else:
            raise ValueError(kind)
        path = os.path.join(WAV_DIR, f"{job['save_as']}.wav")
        write_wav(path, y, sr)
        self.reg[job["save_as"]] = path
        self.rows.append({"job": job["id"], "kind": "op", "path": path, "op": kind,
                          "audio_sec": round(len(y) / sr, 3), "spec": {k: v for k, v in job.items() if k != "id"}})

    def synth(self, job):
        """One request with num_candidates; every candidate saved."""
        g = self.gen(job.get("model", "rf"), job.get("precision", "fp32"))
        params = dict(job["params"])
        params.setdefault("num_candidates", job.get("n", 1))
        rec = {"job": job["id"], "kind": "synth", "group": GROUP, "case": job.get("case"),
               "variant": job.get("variant"), "params": params, "runtime": g.name, "eval": job.get("eval", {})}
        try:
            req = self.request(params)
            pred = None
            if job.get("predict", True) and not job.get("expect_error"):
                try:
                    tp = time.time()
                    pred = round(g.rt.predict_seconds(req), 3)
                    rec["predict_ms"] = round((time.time() - tp) * 1000, 1)
                except Exception as e:
                    rec["predict_error"] = f"{type(e).__name__}: {e}"[:300]
            t = time.time()
            res = g.rt.synthesize(req, log_fn=None)
            lat = round(time.time() - t, 3)
        except Exception as e:
            rec.update(error=f"{type(e).__name__}: {e}"[:600], expected_error=bool(job.get("expect_error")))
            self.rows.append(rec)
            log("ERROR", job["id"], rec["error"][:200])
            return
        if job.get("expect_error"):
            rec["unexpected_success"] = True
        for i, a in enumerate(res.audios):
            path = os.path.join(WAV_DIR, f"{job['id']}__c{i}.wav")
            with open(path, "wb") as f:
                f.write(core.wav_bytes(a, res.sample_rate))
            r = dict(rec, cand=i, path=path, seed=res.used_seed + 100000 * i, latency_sec=lat,
                     audio_sec=round(a.shape[-1] / res.sample_rate, 3), predicted_sec=pred,
                     messages=list(res.messages)[:12])
            self.rows.append(r)
            if i == 0 and job.get("save_as"):
                self.reg[job["save_as"]] = path
        log("ok", job["id"], f"{len(res.audios)} cand, {lat}s, pred={pred}, audio={self.rows[-1]['audio_sec']}s")

    def chain(self, job):
        """Long text in pieces: independent or continuation of the previous piece; pieces may be split by predicted length."""
        import numpy as np
        g = self.gen()
        base = dict(job.get("params", {}))
        pieces = job.get("pieces")
        if pieces is None:
            pieces = self.split_by_prediction(g, job["sentences"], job["max_piece_sec"], base)
            log("pieces", job["id"], len(pieces))
        rec0 = {"group": GROUP, "case": job.get("case"), "variant": job.get("variant"), "eval": job.get("eval", {})}
        outs, prev_path, prev_text = [], None, None
        for k, text in enumerate(pieces):
            p = dict(base, text=text, seed=job.get("seed", 7) + k)
            if job.get("repeat_tag") and k > 0 and not text.startswith("["):
                p["text"] = job["repeat_tag"] + text
            if job.get("continuation") and prev_path:
                p["continuation_wav"] = prev_path
                p["original_text"] = prev_text
                if job.get("cont_duration_scale"):
                    p["duration_scale"] = job["cont_duration_scale"]
            rid = f"{job['id']}__p{k:02d}"
            try:
                req = self.request(p)
                pred = round(g.rt.predict_seconds(req), 3)
                t = time.time()
                res = g.rt.synthesize(req, log_fn=None)
                lat = round(time.time() - t, 3)
            except Exception as e:
                self.rows.append(dict(rec0, job=rid, kind="piece", parent=job["id"], piece=k, params=p,
                                      error=f"{type(e).__name__}: {e}"[:600]))
                log("ERROR", rid, str(e)[:200])
                return
            path = os.path.join(WAV_DIR, f"{rid}.wav")
            with open(path, "wb") as f:
                f.write(core.wav_bytes(res.audio, res.sample_rate))
            self.rows.append(dict(rec0, job=rid, kind="piece", parent=job["id"], piece=k, params=p, path=path,
                                  seed=res.used_seed, latency_sec=lat, predicted_sec=pred,
                                  audio_sec=round(res.audio.shape[-1] / res.sample_rate, 3),
                                  messages=list(res.messages)[:12], eval={"cer_ref": strip_tags(text)}))
            outs.append(path)
            prev_path, prev_text = path, p["text"]      # transcript of what was just generated
        # joined file (pieces back to back, as a user would concatenate them)
        ys = [read_wav(p) for p in outs]
        sr = ys[0][1]
        gap = np.zeros(int(job.get("join_gap", 0.0) * sr), dtype="float32")
        joined = np.concatenate([x for y in ys for x in (y[0], gap)])
        jp = os.path.join(WAV_DIR, f"{job['id']}__joined.wav")
        write_wav(jp, joined, sr)
        self.rows.append(dict(rec0, job=f"{job['id']}__joined", kind="joined", parent=job["id"], path=jp,
                              pieces=pieces, audio_sec=round(len(joined) / sr, 3),
                              eval={"cer_ref": strip_tags("".join(pieces)), "windows": True}))
        self.jobs_meta[job["id"]] = {"pieces": outs, "texts": pieces}

    def split_by_prediction(self, g, sentences, max_sec, base):
        """Greedy: add sentences while the predicted length of the piece stays within max_sec."""
        pieces, cur = [], ""
        for s in sentences:
            cand = cur + s
            if cur and g.rt.predict_seconds(self.request(dict(base, text=cand))) > max_sec:
                pieces.append(cur)
                cur = s
            else:
                cur = cand
        if cur:
            pieces.append(cur)
        return pieces

    def predict_only(self, job):
        g = self.gen()
        rec = {"job": job["id"], "kind": "predict", "group": GROUP, "case": job.get("case"),
               "variant": job.get("variant"), "params": job["params"]}
        try:
            t = time.time()
            rec["predicted_sec"] = round(g.rt.predict_seconds(self.request(job["params"])), 3)
            rec["predict_ms"] = round((time.time() - t) * 1000, 1)
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"[:600]
        self.rows.append(rec)

    def run_jobs(self, jobs):
        for j in jobs:
            try:
                if "op" in j:
                    self.op(j)
                elif j.get("type") == "chain":
                    self.chain(j)
                elif j.get("type") == "predict":
                    self.predict_only(j)
                else:
                    self.synth(j)
            except Exception as e:
                self.rows.append({"job": j.get("id"), "kind": "crash", "error": f"{type(e).__name__}: {e}"[:600],
                                  "trace": traceback.format_exc()[-1500:]})
                log("CRASH", j.get("id"), e)
            if time.time() - self.t0 > float(os.environ.get("GEN_BUDGET_MIN", "70")) * 60:
                log("generation budget reached; stopping before", j.get("id"))
                self.rows.append({"job": "__budget__", "kind": "note", "note": f"stopped after {j.get('id')}"})
                break


# ----------------------------------------------------------------------------------------------- evaluation

def evaluate(rows):
    ev = Evaluators()
    files = [r for r in rows if r.get("path") and r.get("kind") in ("synth", "piece", "joined", "op")]
    ys = {}
    for r in files:
        y, sr = read_wav(r["path"])
        ys[r["path"]] = to16k(y, sr)
    log("evaluating", len(files), "files")
    paths = [r["path"] for r in files]
    texts = ev.whisper_batch([ys[p] for p in paths])
    emb = {}
    for r, txt in zip(files, texts):
        y = ys[r["path"]]
        r["asr"] = txt
        try:
            r["kana"] = ev.kana_one(y) if len(y) <= 70 * 16000 else None
        except Exception as e:
            r["kana_error"] = str(e)[:200]
        r["feat"] = features(y)
        try:
            emb[r["path"]] = ev.embed(y)
        except Exception:
            pass
        e = r.get("eval") or {}
        if e.get("windows"):
            r["windows"] = window_stats(y)
        if e.get("cer_ref"):
            r["cer"] = core.cer(e["cer_ref"], txt)
        kc = canon(r.get("kana") or "")
        r["kana_canon"] = kc
        if e.get("expect"):
            ds = [(substr_dist(canon(x), kc), canon(x)) for x in e["expect"]]
            d, best = min(ds)
            r["read_dist"] = d
            r["read_hit"] = d <= allowed(best)
        if e.get("expect_all"):
            r["read_all_hit"] = all(substr_dist(canon(x), kc) <= allowed(canon(x)) for x in e["expect_all"])
        if e.get("surf"):
            sn = surf_norm(txt)
            r["surf_hit"] = any(surf_norm(s) in sn for s in e["surf"])
        if e.get("must_not"):
            sn = surf_norm(txt)
            leaks = [m for m in e["must_not"] if surf_norm(m) in sn or (canon(m) and canon(m) in kc)]
            r["leaked"] = leaks
    # speaker similarity
    by_job = {}
    for r in files:
        by_job.setdefault(r["job"], []).append(r)
    reg_paths = {}
    for r in rows:
        if r.get("kind") == "op":
            reg_paths[r["spec"]["save_as"]] = r["path"]
        if r.get("kind") == "synth" and r.get("cand") == 0:
            reg_paths.setdefault("__job__" + r["job"], r["path"])
    for r in files:
        e = r.get("eval") or {}
        for key in ("sim_to", "sim_to2"):
            tgt = e.get(key)
            if tgt and r["path"] in emb:
                tp = RUN.reg.get(tgt) or reg_paths.get(tgt)
                if tp in emb:
                    r[key + "_val"] = cos(emb[r["path"]], emb[tp])
    for job, rs in by_job.items():
        es = [emb[x["path"]] for x in rs if x["path"] in emb]
        if len(es) >= 2:
            sims = [cos(es[i], es[j]) for i in range(len(es)) for j in range(i + 1, len(es))]
            for x in rs:
                x["cand_pair_sim_mean"] = round(sum(sims) / len(sims), 4)
    for parent, meta in RUN.jobs_meta.items():
        ps = [p for p in meta["pieces"] if p in emb]
        if len(ps) >= 2:
            first = emb[ps[0]]
            seq = [cos(emb[ps[i]], emb[ps[i + 1]]) for i in range(len(ps) - 1)]
            to_first = [cos(first, emb[p]) for p in ps[1:]]
            rows.append({"job": parent + "__chain_sims", "kind": "chain_sims", "consecutive": seq,
                         "to_first": to_first})
    return rows


# ----------------------------------------------------------------------------------------------- posthoc


def whisper_score(ev, y16, texts):
    """Total log-probability of each hiragana transcript under Whisper large-v3 (higher = more likely)."""
    torch = ev.torch
    feats = ev.wproc(y16, sampling_rate=16000, return_tensors="pt").input_features.to("cuda", torch.float16)
    tok = ev.wproc.tokenizer
    prefix = tok.convert_tokens_to_ids(["<|startoftranscript|>", "<|ja|>", "<|transcribe|>", "<|notimestamps|>"])
    out = []
    with torch.inference_mode():
        enc = ev.whisper.model.encoder(feats).last_hidden_state
        for t in texts:
            ids = tok(t, add_special_tokens=False).input_ids + [tok.eos_token_id]
            dec = torch.tensor([prefix + ids], device="cuda")
            from transformers.modeling_outputs import BaseModelOutput
            logits = ev.whisper(encoder_outputs=BaseModelOutput(last_hidden_state=enc),
                                decoder_input_ids=dec[:, :-1]).logits.float()
            lp = torch.log_softmax(logits, -1)[0, len(prefix) - 1:, :]
            tgt = dec[0, len(prefix):]
            out.append(round(float(lp.gather(1, tgt[:, None]).sum()), 3))
    return out


def rescore(ev, gen, rows_by_group):
    import cases
    res = []
    files = {}
    for g, rows in rows_by_group.items():
        for r in rows:
            if r.get("kind") == "synth" and r.get("path"):
                files.setdefault(r["job"], []).append(os.path.join(OUT_ROOT, g, "wav", os.path.basename(r["path"])))
    from irodori_tts.inference_runtime import SamplingRequest
    for item, alts, prefixes, controls in cases.RESCORE:
        for p in prefixes:
            for job, paths in files.items():
                if not job.startswith(p):
                    continue
                for k, path in enumerate(paths):
                    y, sr = read_wav(path)
                    sc = whisper_score(ev, to16k(y, sr), alts)
                    res.append({"item": item, "source": job, "cand": k, "alts": alts, "scores": sc,
                                "winner": alts[max(range(len(sc)), key=lambda i: sc[i])]})
        for ci, ctext in enumerate(controls):
            r = gen.rt.synthesize(SamplingRequest(text=ctext, ref_wav=os.path.join(CACHE_DIR, "ref_main.wav"), seed=11,
                                                  num_candidates=2), log_fn=None)
            for k, a in enumerate(r.audios):
                path = os.path.join(WAV_DIR, f"control_{len(res)}_{ci}_{k}.wav")
                with open(path, "wb") as f:
                    f.write(core.wav_bytes(a, r.sample_rate))
                y, sr = read_wav(path)
                sc = whisper_score(ev, to16k(y, sr), alts)
                res.append({"item": item, "source": f"control: {ctext}", "control_index": ci, "cand": k, "alts": alts,
                            "scores": sc, "winner": alts[max(range(len(sc)), key=lambda i: sc[i])],
                            "path": os.path.basename(path)})
    return res


def posthoc():
    """After all groups: speaker similarities that need files from the cache dir or other jobs, the similarity
    between the pieces of each long text, and token counts of captions / texts (limits are in tokens)."""
    import cases
    ev = Evaluators()
    name_to_job = {}
    rows_by_group = {}
    for g in ("readA", "readB", "tags", "voice", "long", "params", "params2", "verify", "long2"):
        p = os.path.join(OUT_ROOT, g, "results.jsonl")
        if not os.path.isfile(p):
            continue
        with open(p) as f:
            rows_by_group[g] = [json.loads(x) for x in f]
        for j in cases.jobs(g):
            if j.get("save_as"):
                name_to_job[(g, j["save_as"])] = j["id"]

    def vol(g, path):
        return os.path.join(OUT_ROOT, g, "wav", os.path.basename(path))

    cache_emb = {}

    def emb_of(path):
        if path not in cache_emb:
            y, sr = read_wav(path)
            cache_emb[path] = ev.embed(to16k(y, sr))
        return cache_emb[path]

    def target_path(g, name):
        if name in ("ref_main", "ref_male"):
            return os.path.join(CACHE_DIR, f"{name}.wav")
        jid = name_to_job.get((g, name))
        for r in rows_by_group.get(g, []):
            if jid and r.get("job") == jid and r.get("cand", 0) == 0 and r.get("path"):
                return vol(g, r["path"])
            if r.get("kind") == "op" and (r.get("spec") or {}).get("save_as") == name:
                return vol(g, r["path"])
        return None

    out = []
    for g, rows in rows_by_group.items():
        for r in rows:
            if not r.get("path"):
                continue
            e = r.get("eval") or {}
            rec = {"group": g, "job": r["job"], "cand": r.get("cand"), "kind": r.get("kind")}
            for key in ("sim_to", "sim_to2"):
                if e.get(key):
                    tp = target_path(g, e[key])
                    if tp:
                        rec[key] = e[key]
                        rec[key + "_val"] = cos(emb_of(vol(g, r["path"])), emb_of(tp))
            if r.get("kind") == "piece":
                rec["sim_ref_main"] = cos(emb_of(vol(g, r["path"])), emb_of(target_path(g, "ref_main")))
            if len(rec) > 4:
                out.append(rec)
        # pieces of each chain: consecutive and to the first piece
        chains = {}
        for r in rows:
            if r.get("kind") == "piece" and r.get("path"):
                chains.setdefault(r["parent"], []).append(r)
        for parent, ps in chains.items():
            ps.sort(key=lambda x: x["piece"])
            es = [emb_of(vol(g, x["path"])) for x in ps]
            out.append({"group": g, "job": parent, "kind": "chain",
                        "consecutive": [cos(es[i], es[i + 1]) for i in range(len(es) - 1)],
                        "to_first": [cos(es[0], x) for x in es[1:]], "n_pieces": len(es)})
        # similarity between candidates of the same job across a group (voice consistency by seed)
    # token counts (limits: text 1024, captions 256 incl. prefix)
    tok_info = []
    try:
        from transformers import AutoTokenizer
        tk = AutoTokenizer.from_pretrained(os.path.join(snap("irodori"), "tokenizer"))
        samples = {"caption_60x": "落ち着いた大人の女性の声。" * 60, "caption_ja_1": "落ち着いた大人の女性の声。",
                   "caption_en_1": "A calm, low-pitched adult female voice.",
                   "article_1x": cases.NARR + "".join(cases.ARTICLE),
                   "first8": cases.NARR + "".join(cases.ARTICLE[:8]),
                   "tag_one": "[calm, measured narration]", "scoped": "<whisper>テスト</whisper>"}
        for k, v in samples.items():
            tok_info.append({"name": k, "chars": len(v), "tokens": len(tk(v)["input_ids"])})
    except Exception as e:
        tok_info.append({"error": f"{type(e).__name__}: {e}"[:300]})
    # how long may a caption be? try growing captions
    g = Gen()
    from irodori_tts.inference_runtime import SamplingRequest
    for reps in (100, 150, 250):
        cap = "落ち着いた大人の女性の声。" * reps
        rec = {"name": f"caption_{reps}x", "chars": len(cap)}
        try:
            rec["predicted_sec"] = round(g.rt.predict_seconds(SamplingRequest(text="テストです。", voice_caption=cap)), 3)
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"[:300]
        tok_info.append(rec)
    resc = rescore(ev, g, rows_by_group)
    dst = os.path.join(OUT_ROOT, "posthoc")
    os.makedirs(dst, exist_ok=True)
    with open(os.path.join(dst, "rescore.jsonl"), "w") as f:
        for r in resc:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    copy_out(dst)
    with open(os.path.join(dst, "sims.jsonl"), "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(dst, "tokens.json"), "w") as f:
        json.dump(tok_info, f, ensure_ascii=False, indent=1)
    log("POSTHOC DONE", len(out), "sims", json.dumps(tok_info, ensure_ascii=False)[:1500])


# ----------------------------------------------------------------------------------------------- main

def copy_out(dst):
    os.makedirs(dst, exist_ok=True)
    subprocess.run(["cp", "-r", WAV_DIR, dst], check=False)


def main():
    global RUN
    started = core.now_jst()
    if GROUP == "posthoc":
        restore_cache(DEFAULT_NEED)
        core.prepare()
        posthoc()
        return
    if GROUP == "cache":
        info = build_cache()
    else:
        restore_cache(NEED.get(GROUP, DEFAULT_NEED))
    repo = core.prepare()
    sha = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    import cases  # noqa: E402
    import torch
    import transformers
    RUN = Runner()
    if GROUP == "cache":
        # base reference voices shared by every group (saved to the cache dir)
        RUN.run_jobs(cases.base_refs())
        for name in ("ref_main", "ref_male"):
            shutil.copy(RUN.reg[name], os.path.join(CACHE_DIR, f"{name}.wav"))
        jobs = []
    else:
        for name in ("ref_main", "ref_male", "security_ref"):
            if os.path.isfile(os.path.join(CACHE_DIR, f"{name}.wav")):
                RUN.reg[name] = os.path.join(CACHE_DIR, f"{name}.wav")
        jobs = cases.jobs(GROUP)
    log("jobs:", len(jobs))
    RUN.run_jobs(jobs)
    gen_min = round((time.time() - RUN.t0) / 60, 1)
    for g in list(RUN.gens):
        RUN.gens.pop(g).unload()
    rows = evaluate(RUN.rows)
    meta = {"group": GROUP, "started_at": started, "finished_at": core.now_jst(), "generation_min": gen_min,
            "upstream_sha": sha, "model_revision": core.MODEL_REVISION, "torch": torch.__version__,
            "transformers": transformers.__version__, "gpu": subprocess.run(
                "nvidia-smi --query-gpu=name --format=csv,noheader", shell=True, capture_output=True,
                text=True).stdout.strip(), "environment": "databricks_ai_v6", "n_rows": len(rows)}
    dst = os.path.join(OUT_ROOT, GROUP)
    os.makedirs(dst, exist_ok=True)
    with open(os.path.join(WORK, "results.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(WORK, "meta.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    shutil.copy(os.path.join(WORK, "results.jsonl"), os.path.join(dst, "results.jsonl"))
    shutil.copy(os.path.join(WORK, "meta.json"), os.path.join(dst, "meta.json"))
    copy_out(dst)
    log("DONE", json.dumps(meta, ensure_ascii=False))


RUN = None
if __name__ == "__main__":
    main()
