"""Log the serving PyFunc with its weights bundled, check it offline, and register it to UC with env_pack.

- Weights: every Hub file inference needs (model + tokenizer, DACVAE codec, SilentCipher watermark model) is
  downloaded at pinned revisions into a fresh HF cache, which is logged as the `hf_cache` artifact. The endpoint
  reads it with HF_HUB_OFFLINE=1, so it never downloads from the Hub at load time (no anonymous-quota dependency).
- env_pack="databricks_model_serving" packs this run's environment (AI v6 + common/install.sh); git dependencies
  make env_pack's dependency step fail, so install_dependencies=False.
Env: UC_MODEL (<catalog>.<schema>.<name>), RESULTS_DIR (optional)
"""
import os

BUNDLE = os.environ.get("BUNDLE_DIR", "/local_disk0/irodori_hf_cache" if os.path.isdir("/local_disk0")
                        else "/tmp/irodori_hf_cache")
os.environ["HF_HUB_CACHE"] = BUNDLE          # before huggingface_hub is imported
os.makedirs(BUNDLE, exist_ok=True)

import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "common"))
import core  # noqa: E402
from core import log  # noqa: E402

OFFLINE_CHECK = r'''
import json, os, sys, time
import mlflow, pandas as pd
m = mlflow.pyfunc.load_model(sys.argv[1])
ex = pd.DataFrame([{"params_json": json.dumps({"text": "オフラインでの読み込みを確認します。", "seed": 0}, ensure_ascii=False)}])
t = time.time(); out = m.predict(ex)
print("OFFLINE_RESULT " + json.dumps({"latency_sec": round(time.time() - t, 2), "audio_sec": float(out["audio_sec"][0]),
                                     "ok": out["wav_b64"][0] is not None, "messages": out["messages"][0]}))
'''


def du(path):
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs
               if not os.path.islink(os.path.join(d, f)))


def main():
    res = {"started_at": core.now_jst(), "uc_model": os.environ["UC_MODEL"], "registered": None, "offline_check": None,
           "bundled_revisions": None, "errors": []}
    try:
        import mlflow
        import pandas as pd
        res["mlflow"] = mlflow.__version__
        try:
            import databricks.sdk as s
            res["databricks_sdk"] = s.version.__version__
        except Exception:
            pass
        repo = core.prepare()
        t = time.time()
        res["bundled_revisions"] = core.populate_cache()
        res["bundle_download_sec"] = round(time.time() - t, 1)
        # Warm load from the bundle alone: proves nothing else is fetched from the Hub.
        import huggingface_hub.constants as c
        c.HF_HUB_OFFLINE = True
        os.environ["HF_HUB_OFFLINE"] = "1"
        rt, load_sec = core.load_runtime()
        res["warm_load_offline_sec"] = round(load_sec, 1)
        core.synthesize(rt, [{"text": "テストです。", "seed": 0}])
        del rt
        import torch
        torch.cuda.empty_cache()
        res["bundle_bytes"] = du(BUNDLE)
        log("bundle", res["bundled_revisions"], res["bundle_bytes"])

        code_paths = [os.path.join(ROOT, "common", "core.py"), os.path.join(repo, "irodori_tts")]
        example = pd.DataFrame([{"params_json": json.dumps({"text": "テストです。", "seed": 0}, ensure_ascii=False)}])
        mlflow.set_registry_uri("databricks-uc")
        t = time.time()
        info = mlflow.pyfunc.log_model(name="irodori_tts_v5_small",
                                       python_model=os.path.join(ROOT, "serving", "irodori_pyfunc.py"),
                                       artifacts={"hf_cache": BUNDLE}, code_paths=code_paths,
                                       model_config={"precision": "fp32"}, input_example=example,
                                       pip_requirements=[f"mlflow=={mlflow.__version__}"])
        res["log_model_sec"] = round(time.time() - t, 1)
        # Offline check of the logged model in a clean process: no Hub access, empty default cache.
        env = dict(os.environ, HF_HUB_OFFLINE="1", HF_HUB_CACHE="/tmp/empty_hf_cache", HF_HOME="/tmp/empty_hf_home")
        p = subprocess.run([sys.executable, "-c", OFFLINE_CHECK, info.model_uri], env=env, capture_output=True,
                           text=True, timeout=1800)
        line = [x for x in p.stdout.splitlines() if x.startswith("OFFLINE_RESULT ")]
        res["offline_check"] = json.loads(line[-1][15:]) if line else {"ok": False, "stderr": p.stderr[-2000:]}
        log("offline check", res["offline_check"])
        if not res["offline_check"].get("ok"):
            raise RuntimeError("offline load of the logged model failed; not registering")
        try:
            from mlflow.utils.env_pack import EnvPackConfig
            env_pack = EnvPackConfig(name="databricks_model_serving", install_dependencies=False)
        except Exception as e:
            res["errors"].append(f"EnvPackConfig unavailable, using string form: {e}"[:300])
            env_pack = "databricks_model_serving"
        t = time.time()
        mv = mlflow.register_model(info.model_uri, os.environ["UC_MODEL"], env_pack=env_pack)
        res["register_sec"] = round(time.time() - t, 1)
        res["registered"] = {"uc_model": os.environ["UC_MODEL"], "version": str(mv.version)}
        log("REGISTERED", res["registered"])
    except Exception:
        import traceback
        res["errors"].append(traceback.format_exc()[-3000:])
    res["finished_at"] = core.now_jst()
    text = core.dump(res)
    log("===RESULT_JSON_BEGIN===")
    print(text, flush=True)
    log("===RESULT_JSON_END===")
    if os.environ.get("RESULTS_DIR"):
        os.makedirs(os.environ["RESULTS_DIR"], exist_ok=True)
        open(os.path.join(os.environ["RESULTS_DIR"], "register.json"), "w").write(text)


if __name__ == "__main__":
    main()
