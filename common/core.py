"""Shared Irodori-TTS v5 helpers for the AI Runtime run (air/infer.py) and the serving PyFunc.

Pins: the upstream code commit and the Hugging Face revisions. Nothing workspace-specific lives here.
"""
import base64
import io
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone

UPSTREAM_REPO = "https://github.com/Aratako/Irodori-TTS"
UPSTREAM_SHA = "8761685dfca6fa5fd56a4f1db0316f8254a4ee6a"      # main, 2026-12-08 ("Require sentencepiece 0.2 or later")
MODEL_ID = "Aratako/Irodori-TTS-v5-Small"
MODEL_REVISION = "3cb234a8a617ae9acfbb96daf86580800ba4e482"
CODEC_REPO = "Aratako/Semantic-DACVAE-Japanese-32dim"           # MIT, not gated
CODEC_REVISION = "47376ee24834d7a05a48ebabfe3cde29b3c5e214"
WATERMARK_REPO = "sony/silentcipher"   # silentcipher.get_model() calls snapshot_download(repo_id=...) at its main branch

JST = timezone(timedelta(hours=9))


def now_jst():
    return datetime.now(JST).isoformat(timespec="seconds")


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def prepare(work="/tmp/irodori"):
    """Clone the upstream code at the pinned commit and make `irodori_tts` importable."""
    repo = os.path.join(work, "Irodori-TTS")
    if not os.path.isdir(repo):
        os.makedirs(work, exist_ok=True)
        subprocess.run(["git", "clone", "-q", UPSTREAM_REPO, repo], check=True)
    subprocess.run(["git", "-C", repo, "checkout", "-q", UPSTREAM_SHA], check=True)
    if repo not in sys.path:
        sys.path.insert(0, repo)
    return repo


def checkpoint_path():
    """model.safetensors with its bundled tokenizer/ beside it (upstream looks for tokenizer/ next to the file)."""
    from huggingface_hub import snapshot_download
    d = snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=["model.safetensors", "tokenizer/*"])
    return os.path.join(d, "model.safetensors")


def codec_path():
    from huggingface_hub import hf_hub_download
    return hf_hub_download(CODEC_REPO, "weights.pth", revision=CODEC_REVISION)


def populate_cache():
    """Download every Hub file inference needs into the current HF_HUB_CACHE; returns the resolved revisions.
    Used at log time so the serving model can run with HF_HUB_OFFLINE=1 from a bundled cache."""
    from huggingface_hub import snapshot_download
    checkpoint_path()
    codec_path()
    wm = snapshot_download(WATERMARK_REPO)
    return {MODEL_ID: MODEL_REVISION, CODEC_REPO: CODEC_REVISION, WATERMARK_REPO: os.path.basename(wm)}


def patch_torchaudio_load():
    """AI v6's torchaudio 2.11 reads files only through TorchCodec, which is not installed. It then raises ImportError,
    while upstream `irodori_tts.audio_io.load_audio` falls back to soundfile only on RuntimeError. Re-raise as
    RuntimeError so the upstream fallback runs (reference audio and continuation audio are WAV files)."""
    import torchaudio
    if getattr(torchaudio.load, "_irodori_patched", False):
        return
    orig = torchaudio.load

    def load(*a, **k):
        try:
            return orig(*a, **k)
        except ImportError as e:
            raise RuntimeError(f"torchaudio backend unavailable: {e}") from e

    load._irodori_patched = True
    torchaudio.load = load


def load_runtime(precision="fp32", codec_device="cuda"):
    """Build the InferenceRuntime. Returns (runtime, load_seconds)."""
    patch_torchaudio_load()
    from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey
    t = time.time()
    key = RuntimeKey(checkpoint=checkpoint_path(), model_device="cuda", codec_repo=codec_path(),
                     model_precision=precision, codec_device=codec_device, codec_precision="fp32")
    rt = InferenceRuntime.from_key(key)
    return rt, time.time() - t


def wav_bytes(audio, sr):
    """(1, n) or (n,) float tensor -> 16-bit PCM WAV bytes, written in memory (UC Volume FUSE rejects seeks)."""
    import numpy as np
    import soundfile as sf
    a = audio.detach().float().cpu().numpy().reshape(-1)
    buf = io.BytesIO()
    sf.write(buf, np.clip(a, -1, 1), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def request_fields():
    from dataclasses import fields
    from irodori_tts.inference_runtime import SamplingRequest
    return {f.name for f in fields(SamplingRequest)}


def build_request(params, tmpdir="/tmp/irodori_req"):
    """A dict of SamplingRequest fields (+ ref_wav_b64 / continuation_wav_b64) -> SamplingRequest."""
    from irodori_tts.inference_runtime import SamplingRequest
    p = dict(params)
    os.makedirs(tmpdir, exist_ok=True)
    for b64_key, field in (("ref_wav_b64", "ref_wav"), ("continuation_wav_b64", "continuation_wav")):
        if p.get(b64_key):
            path = os.path.join(tmpdir, f"{field}_{time.time_ns()}.wav")
            with open(path, "wb") as f:
                f.write(base64.b64decode(p.pop(b64_key)))
            p[field] = path
        p.pop(b64_key, None)
    allowed = request_fields()
    unknown = sorted(set(p) - allowed)
    if unknown:
        raise ValueError(f"unknown request fields: {unknown}")
    return SamplingRequest(**p)


def synthesize(rt, params_list):
    """Synthesize one or more requests in one sampler run when they are batch-compatible, else one by one.

    Returns a list of dicts: wav bytes, sample_rate, audio_sec, latency_sec (wall time of the call), seed, messages.
    """
    from irodori_tts.inference_runtime import batch_compatibility_key
    reqs = [build_request(p) for p in params_list]
    out = []
    keys = {repr(batch_compatibility_key(r)) for r in reqs}
    groups = [reqs] if len(keys) == 1 else [[r] for r in reqs]
    for g in groups:
        t = time.time()
        res = rt.synthesize_batch(g)
        lat = time.time() - t
        for r in res:
            n = r.audio.shape[-1]
            out.append({"wav": wav_bytes(r.audio, r.sample_rate), "sample_rate": r.sample_rate,
                        "audio_sec": round(n / r.sample_rate, 3), "latency_sec": round(lat, 3),
                        "seed": r.used_seed, "messages": list(r.messages)[:10]})
    return out


def cer(ref, hyp):
    """Character error rate after removing spaces/punctuation and inline tags."""
    import re
    def norm(s):
        s = re.sub(r"\[[^\]]*\]|<[^>]+>", "", s)
        return re.sub(r"[\s、。，．,.!?！？「」『』…・ー〜~\-]", "", s)
    r, h = norm(ref), norm(hyp)
    if not r:
        return None
    d = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hc in enumerate(h, 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (rc != hc))
            prev, d[j] = d[j], cur
    return round(d[len(h)] / len(r), 4)


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, indent=1)
