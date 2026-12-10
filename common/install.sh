#!/bin/bash
# Minimal additions on top of the Databricks AI environment (databricks_ai_v6). Every package and why:
#   transformers==5.27.0   upstream requires >=5.12.1,<6; AI v6 ships an older 5.x
#   sentencepiece>=0.2.0   upstream requirement (tokenizer); installed only if AI v6's is older
#   descript-audiotools deps (julius, ffmpy, flatten-dict, importlib-resources, pyloudnorm, randomname, markdown2,
#     rich, pystoi, torch-stoi, tensorboard==2.20.0 (audiotools imports torch.utils.tensorboard at import time; newer
#     tensorboard was generated with protobuf 6.33.6 and refuses AI v6's protobuf 6.33.5 runtime), matplotlib,
#     librosa), argbind deps (docstring-parser), silentcipher deps (pydub, pyaml, flask): imported
#     at runtime by dacvae / silentcipher. pip skips the ones the image already has.
#   --no-deps: dacvae (codec), silentcipher (watermark), descript-audiotools==0.7.2, argbind==0.3.9.
#     audiotools pins protobuf<3.20, which would break databricks-sdk / mlflow; it only uses protobuf for
#     tensorboard logging, which inference never touches.
# torch / torchaudio / CUDA are pinned to the versions the image already has (constraints), so nothing replaces them.
set -euo pipefail
PY=${PYTHON:-python}
CONS=/tmp/irodori_constraints.txt
"$PY" - > "$CONS" <<'PYEOF'
import importlib.metadata as m
for p in ("torch", "torchaudio", "torchvision", "numpy", "protobuf", "mlflow", "mlflow-skinny", "databricks-sdk"):
    try:
        print(f"{p}=={m.version(p)}")
    except m.PackageNotFoundError:
        pass
PYEOF
echo "[install] constraints:"; cat "$CONS"
"$PY" -m pip install -q --no-cache-dir -c "$CONS" "transformers==5.27.0" "sentencepiece>=0.2.0" \
  julius ffmpy flatten-dict importlib-resources pyloudnorm randomname markdown2 rich pystoi torch-stoi \
  docstring-parser pydub pyaml flask "tensorboard==2.20.0" matplotlib librosa "soundfile>=0.12.0" 2>&1 | tail -15
"$PY" -m pip install -q --no-cache-dir --no-deps \
  "git+https://github.com/facebookresearch/dacvae@414c20785fc3a28373073ea8ef7a1316eeeaca6e" \
  "git+https://github.com/SesameAILabs/silentcipher.git@d46d7d0893a583d8968ab3a6626e2289faec9152" \
  "descript-audiotools==0.7.2" "argbind==0.3.9" 2>&1 | tail -10
"$PY" -c "import torch, transformers, dacvae, silentcipher, audiotools; print('[install] torch', torch.__version__, 'transformers', transformers.__version__, 'cuda', torch.cuda.is_available())"
