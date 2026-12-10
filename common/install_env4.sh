#!/bin/bash
# FALLBACK ONLY (documented in docs/VERIFICATION_REPORT.md): environment 4 for the Serving registration, used because
# the model logged from the databricks_ai_v6 run did not start on Model Serving. Environment 4 ships torch 2.7.1;
# upstream needs torch>=2.10, so torch 2.10 / cu128 (upstream's cu128 extra) replaces it, as in the earlier
# Irodori-TTS v4 recipe that served with env_pack.
#   torchvision 0.25.0: the image's torchvision is built for torch 2.7.1 and breaks against 2.10
#   mlflow 3.13.0 / databricks-sdk 0.122.0: same versions as the AI v6 run (sdk>=0.102 avoids the env_pack upload timeout)
#   protobuf>=5.29.5,<6: keeps databricks-sdk / tensorboard importable; audiotools' protobuf<3.20 pin is skipped (--no-deps)
#   the rest: same as common/install.sh
set -euo pipefail
PY=${PYTHON:-python}
"$PY" -m pip install -q --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cu128 \
  "torch==2.10.0" "torchvision==0.25.0" "torchaudio==2.10.0" "transformers==5.27.0" "sentencepiece>=0.2.0" \
  "mlflow==3.13.0" "databricks-sdk==0.122.0" "protobuf>=5.29.5,<6" "huggingface-hub" "safetensors>=0.7.0" \
  "soundfile>=0.12.0" "numba>=0.57.0" "llvmlite>=0.40.0" "peft>=0.18.0" "einops>=0.8.0" "pyyaml>=6.0" "tqdm" \
  julius ffmpy flatten-dict importlib-resources pyloudnorm randomname markdown2 rich pystoi torch-stoi \
  docstring-parser pydub pyaml flask tensorboard matplotlib librosa scipy 2>&1 | tail -15
"$PY" -m pip install -q --no-cache-dir --no-deps \
  "git+https://github.com/facebookresearch/dacvae@414c20785fc3a28373073ea8ef7a1316eeeaca6e" \
  "git+https://github.com/SesameAILabs/silentcipher.git@d46d7d0893a583d8968ab3a6626e2289faec9152" \
  "descript-audiotools==0.7.2" "argbind==0.3.9" 2>&1 | tail -10
"$PY" -c "import torch, torchvision, transformers, dacvae, silentcipher, audiotools, mlflow; print('[install] torch', torch.__version__, 'torchvision', torchvision.__version__, 'transformers', transformers.__version__, 'mlflow', mlflow.__version__, 'cuda', torch.cuda.is_available())"
