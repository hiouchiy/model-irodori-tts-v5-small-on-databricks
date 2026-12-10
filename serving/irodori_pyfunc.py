"""MLflow PyFunc (models-from-code) for Irodori-TTS-v5-Small.

Request (dataframe_records): each row = {"params_json": "<JSON object>"}. The object takes any SamplingRequest
field (text, voice_caption, style_caption, seed, ...) plus `ref_wav_b64` / `continuation_wav_b64` (base64 WAV).
A single JSON string column keeps MLflow schema enforcement from dropping fields.
Response: one row per request with wav_b64 (16-bit PCM WAV), sample_rate, audio_sec, latency_sec, seed, messages.
Rows that are batch-compatible run in one sampler call.
The Hub files it needs are bundled as the `hf_cache` artifact and read with HF_HUB_OFFLINE=1 (no download at load).
"""
import base64
import json

import mlflow.pyfunc
import pandas as pd


class IrodoriTTSV5(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        import os
        # Weights (model, codec, watermark) are bundled in the model artifacts at pinned revisions; never call the Hub.
        cache = context.artifacts.get("hf_cache") if context is not None else None
        if cache:
            os.environ["HF_HUB_CACHE"] = cache
            os.environ["HF_HUB_OFFLINE"] = "1"
            try:  # huggingface_hub may already be imported (constants are read at import time)
                import huggingface_hub.constants as c
                c.HF_HUB_CACHE, c.HF_HUB_OFFLINE = cache, True
            except Exception:
                pass
        import core
        self._core = core
        cfg = (getattr(context, "model_config", None) or {}) if context is not None else {}
        self._rt, self._load_sec = core.load_runtime(precision=cfg.get("precision", "fp32"))

    def predict(self, context, model_input, params=None):
        if isinstance(model_input, pd.DataFrame):
            rows = model_input.to_dict(orient="records")
        elif isinstance(model_input, dict):
            rows = [model_input]
        else:
            rows = list(model_input)
        reqs = [json.loads(r.get("params_json") or "{}") for r in rows]
        try:
            outs = self._core.synthesize(self._rt, reqs)
        except Exception as e:  # return the error per row instead of a 500, so callers see the cause
            return pd.DataFrame([{"wav_b64": None, "sample_rate": None, "audio_sec": None, "latency_sec": None,
                                  "seed": None, "messages": json.dumps([f"error: {type(e).__name__}: {e}"[:500]])}
                                 for _ in reqs])
        return pd.DataFrame([{"wav_b64": base64.b64encode(o["wav"]).decode(), "sample_rate": o["sample_rate"],
                              "audio_sec": o["audio_sec"], "latency_sec": o["latency_sec"], "seed": o["seed"],
                              "messages": json.dumps(o["messages"], ensure_ascii=False)} for o in outs])


mlflow.models.set_model(IrodoriTTSV5())
