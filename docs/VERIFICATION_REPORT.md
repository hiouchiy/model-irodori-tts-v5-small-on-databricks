# 検証ログ: Irodori-TTS-v5-Small on Databricks

個人の検証結果であり、所属組織の公式見解やサポートを示すものではありません。

- 対象: [Aratako/Irodori-TTS-v5-Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) @ `3cb234a8a617ae9acfbb96daf86580800ba4e482`
- コード: [Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS) @ `8761685dfca6fa5fd56a4f1db0316f8254a4ee6a`（実行時に clone）
- codec: [Aratako/Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim) @ `47376ee24834d7a05a48ebabfe3cde29b3c5e214`（MIT、非 gated）
- 透かし: [sony/silentcipher](https://huggingface.co/sony/silentcipher)（SilentCipher が実行時に main を取得。Serving 用には登録時の版を同梱。版は `results/register.json` の `bundled_revisions`）
- テキスト用 tokenizer はモデルリポジトリの `tokenizer/` に同梱（元は `sbintuitions/modernbert-ja-310m`、MIT、非 gated）
- 検証日: 2026-12-10（JST）

## 1. 事前調査（V3）

- 推論エンジン: vLLM などの汎用エンジンは対象外。上流の `irodori_tts.inference_runtime.InferenceRuntime` を Python から直接呼びます。`synthesize_batch` で複数リクエストを 1 回のサンプラー実行にまとめられます。runtime は内部ロックで呼び出しを直列化します。
- 依存関係（上流 `pyproject.toml`）: torch>=2.10、transformers>=5.12.1,<6、dacvae（git）、silentcipher（git、commit 固定）、sentencepiece>=0.2.0、torchcodec<0.11 など。
- メモリ見積もり: 重みは fp32 で約 4.7 GB（`model.safetensors` 4,747,968,826 bytes）、codec は約 0.43 GB。A10（24 GB）で十分と判断し、ladder の最小 `GPU_1xA10` を選びました。
- Serving 方式: TTS は vLLM の OpenAI 互換サーバーに載らないため、Custom LLM Serving ではなく MLflow PyFunc（GPU workload）を選びました（VERIFICATION の V3-3 の扱い）。

## 2. AI Runtime（`databricks air run`、`databricks_ai_v6`、GPU_1xA10）

| run | 結果 | 内容 |
|---|---|---|
| 31962233116654 | FAIL | `import dacvae` → `audiotools` → `torch.utils.tensorboard` で `ModuleNotFoundError: tensorboard` |
| 381611271487807 | FAIL | 最新の tensorboard を入れたところ `Detected incompatible Protobuf Gencode/Runtime versions ... gencode 6.33.6 runtime 6.33.5`。AI v6 の protobuf 6.33.5 は変えず、`tensorboard==2.20.0` に固定して解決 |
| 292392561057044 | PARTIAL（3/5） | voice design / style + tag / 英語 caption は PASS。参照音声とcontinuation は `ImportError: TorchCodec is required for load_with_torchcodec`。ベンチマークは完走 |
| **785804343632134** | **PASS（5/5）** | `common/core.py` で torchaudio.load の ImportError を RuntimeError に読み替え、上流の soundfile フォールバックを効かせて解決 |

修正の再実行は 3 回（上限どおり）です。

### 追加インストール（AI v6 に足したもの）
torch / torchaudio / numpy / protobuf / mlflow-skinny / databricks-sdk は、イメージの版を pip の constraints に固定して変えていません（torch 2.11.0+cu130、protobuf 6.33.5、mlflow-skinny 3.13.0、databricks-sdk 0.122.0）。

| パッケージ | 理由 |
|---|---|
| transformers==5.27.0 | 上流が >=5.12.1 を要求。AI v6 は 5.8.1 |
| dacvae @ 414c207、silentcipher @ d46d7d0、descript-audiotools==0.7.2、argbind==0.3.9（いずれも `--no-deps`） | codec と透かし。audiotools は protobuf<3.20 を要求するが、推論では使わないため依存解決から外した |
| tensorboard==2.20.0 | audiotools が import 時に読み込む。最新版は protobuf 6.33.6 以上が必要 |
| julius、ffmpy、flatten-dict、pyloudnorm、randomname、markdown2、pystoi、torch-stoi、docstring-parser、pydub、pyaml、flask など | audiotools / silentcipher の import 時依存。入っているものは pip がスキップ |

pip は `datasets 4.8.5 requires huggingface-hub<2.0` の衝突を報告します（transformers 5.27.0 が huggingface-hub 2.6.0 を入れるため）。datasets は推論で使わないので、そのままにしています。

### 回避策: torchaudio と TorchCodec
AI v6 の torchaudio 2.11 は、ファイルの読み込みを TorchCodec に任せます。TorchCodec が入っていないと `ImportError` になりますが、上流の `load_audio` は `RuntimeError` のときだけ soundfile にフォールバックします。TorchCodec と FFmpeg を足す代わりに、`common/core.py` の `patch_torchaudio_load()` で例外の種類を読み替えました。参照音声と continuation の WAV はこれで読めます。

### スモークテスト（run 785804343632134、fp32、A10G）
ロード 44.6 秒（初回のダウンロードを含む）、ウォームアップ 4.6 秒、SilentCipher の透かしは有効（`watermark_ready: true`）、GPU メモリのピーク 7,363 MiB。

| テスト | 音声長(秒) | 合成時間(秒) | RTF | 書き起こし CER |
|---|---|---|---|---|
| voice_design_ja（Voice + Style caption） | 5.52 | 1.587 | 0.288 | 0.0 |
| style_and_tags（タグ・`<emphasis>`） | 4.16 | 1.361 | 0.327 | 0.0 |
| english_caption（英語の caption） | 4.44 | 1.469 | 0.331 | 0.0 |
| voice_clone（1 件目の出力を参照音声に） | 4.84 | 1.463 | 0.302 | 0.0 |
| continuation（1 件目の続き） | 2.96 | 1.381 | 0.467 | 0.0 |

CER は `openai/whisper-large-v3-turbo` での書き起こしと原文の比較で、句読点とタグを除いています。ASR の誤りも含む目安です。声質や感情表現が指示どおりかは、この方法では評価していません（サンプル WAV は UC Volume に保存し、リポジトリには含めていません）。

### ベンチマーク（同 run、12 文・固定 seed）
| 並列度（1 バッチの件数） | req/s | 合成レイテンシ p50 / p95(秒) | RTFx | エラー率 | GPU ピーク(MiB) |
|---|---|---|---|---|---|
| 1 | 0.591 | 1.418 / 1.437 | 3.26 | 0 | 7,413 |
| 4 | 1.295 | 3.090 / 3.118 | 7.14 | 0 | 7,412 |
| 16 | 1.409 | 11.323 / 11.323 | 7.82 | 0 | 8,084 |

- 並列度 1 の req/s と RTFx には、CER 計測の書き起こし時間が含まれます。
- 12 文の書き起こし CER の平均は 0.0189 でした。
- バッチを 4 にするとスループットは約 2.2 倍になりますが、16 ではほとんど伸びません。A10 では 4〜8 件程度で頭打ちになりそうです。

## 3. Model Serving（結果: FAIL — GPU のリソースが確保できず、モデルサーバーは起動しなかった）

### 登録
- 方式: MLflow PyFunc（models-from-code、`serving/irodori_pyfunc.py`）。TTS は vLLM で配信できないため、Custom LLM Serving ではなく PyFunc を使いました。
- 重み: HF の匿名ダウンロード上限の警告（§4）を受けて、エンドポイントが起動時に Hub からダウンロードしない構成にしました。登録の run で、空の HF キャッシュにモデル（`3cb234a8`、`tokenizer/` を含む）、codec（`47376ee2`）、SilentCipher のモデル（`sony/silentcipher` @ `a1c4d021`）を取得し、約 5.25 GB を artifact `hf_cache` として同梱しています。エンドポイントは `HF_HUB_OFFLINE=1` で読み込みます。
- 登録の前に、log したモデルを**別プロセス**（`HF_HUB_OFFLINE=1`、既定のキャッシュは空）で読み込み、音声を 1 件生成できることを確かめました（AI v6: 1.45 秒で 2.72 秒の音声、environment 4: 1.42 秒）。モデル自体は、Hub なしで動く状態で登録されています。
- env_pack: `EnvPackConfig(name="databricks_model_serving", install_dependencies=False)`。git の依存があると env_pack の依存解決が失敗するため、依存のインストールは無効にしています。

| UC version | log した環境 | air run | log_model | register（env_pack） |
|---|---|---|---|---|
| 1 | `databricks_ai_v6`（AI Runtime と同じ環境） | 783091588338887 | 159.0 秒 | 1,220.8 秒 |
| 2 | environment 4 + torch 2.10.0+cu128（フォールバック） | 589582970001359 | 74.6 秒 | 293.7 秒 |

登録の試行として、ほかに 2 回の run を途中で cancel しています（817911561507373: torchaudio の回避策を入れる前のコード、129609824751655: 重みを Hub からダウンロードする旧構成）。

### エンドポイント（GPU_MEDIUM、Small、scale-to-zero 有効）
| 試行 | モデル | 結果 |
|---|---|---|
| 1 | v1（AI v6） | `Uploading model artifacts` → `Provisioning resources for served entities.` のまま 62.3 分後に `UPDATE_FAILED` |
| 2 | v1（AI v6、同じモデルで再試行） | 同じく `DEPLOYMENT_ABORTED` |
| 3 | v2（environment 4、フォールバック。別名のエンドポイント） | 同じく `DEPLOYMENT_ABORTED` |

- 3 回とも、served entity の状態は `DEPLOYMENT_ABORTED`、メッセージは "served entity creation aborted because the resource did not become available in time" でした。replica のログは "No logs available from replica" で、モデルサーバーは一度も起動していません。
- つまり、失敗したのは GPU（GPU_MEDIUM）のリソース確保の段階です。モデルのコードや環境の問題かどうかは、この結果からは判断できません。同じ日、同じワークスペースで検証した別のモデル（Nanbeige4.3-3B）も、GPU_MEDIUM の確保で同じ失敗をしています。
- AI v6 で log したモデルと environment 4 で log したモデルが同じ失敗をしたので、「AI v6 から env_pack で log したモデルだけが起動しない」という過去の検証の事象とは、少なくとも今回は区別できません。
- フォールバック（environment 4）を試した理由: 過去の検証で、AI v6 の air run から log したモデルが Serving で起動しない事象があり、environment 4 から log した PyFunc は READY になっていたためです（`config.verification.ai_runtime.allow_non_ai_environment: only_with_documented_reason`）。
- 時間の上限に達したため、これ以上の再試行はしていません。Serving のスモークテストとベンチマークは実行できませんでした（`results/serving.json` は FAIL、`results/benchmark_serving.json` は NOT_RUN）。
- 作成したエンドポイントは 3 つとも削除し、存在しないことを確認しました（試行 1 はこのリポジトリの `serving/cleanup.py`、試行 2・3 は検証ワークフロー側で削除）。UC のモデル（v1、v2）は残しています。
- 次に試すこと: GPU に余裕のある時間帯やリージョンでの再デプロイ、GPU_SMALL（T4）での起動確認、プロビジョニングの失敗が続く場合のサポートへの問い合わせ。

## 4. リスクと注意点

- **Hugging Face の匿名ダウンロード上限**: 検証中、AI Runtime のログに「Your IP address has downloaded a large amount without being logged in over the last 30 days ... downloads will be throttled or blocked」という警告が出ました。サーバーレス GPU の送信元 IP は共有されるため、トークンなしのダウンロードは制限される可能性があります。対策として、Serving のモデルには重み（モデル・codec・透かし）を固定した版で同梱し、エンドポイントは `HF_HUB_OFFLINE=1` で読み込むようにしました。HF のトークンは追加していません。AI Runtime 側の再実行は、今後も制限の影響を受けることがあります。
- 声のクローンは、本人の同意のない利用やなりすましに使わないでください。上流は SilentCipher による透かしを出力に埋め込みます（このラッパーでもそのまま有効です）。
