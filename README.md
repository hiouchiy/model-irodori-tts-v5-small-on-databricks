# Irodori-TTS-v5-Small on Databricks

日本語 TTS [Aratako/Irodori-TTS-v5-Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small)（約 1.19B、Rectified Flow DiT）を、Databricks の AI Runtime（サーバーレス GPU）と Model Serving で動かした検証のコードと結果です。

個人の検証結果であり、所属組織の公式見解やサポートを示すものではありません。

> **使い方ガイド:** プロンプト（本文・タグ・caption）の書き方、英字・数字・記号・難読漢字の書き換え、長い音声と続き生成のコツを、約 2,900 本の実測サンプルつきでまとめました → [guide/IRODORI_V5_GUIDE.md](guide/IRODORI_V5_GUIDE.md)

## 検証結果

| 項目 | AI Runtime（A10G x1） | Model Serving（GPU_MEDIUM） |
|---|---|---|
| 結果 | **PASS**（スモークテスト 5/5） | **FAIL**（GPU が確保できず `DEPLOYMENT_ABORTED`。モデルサーバーは起動せず） |
| 環境 | `databricks_ai_v6`（torch 2.11.0+cu130） | AI v6 で log（v1）、environment 4 で log（v2、フォールバック）の両方を試行 |
| ロード時間 | 44.6 秒（初回ダウンロードを含む） | — |
| 1 文の合成（約 4〜5.5 秒の音声） | 1.36〜1.59 秒（RTF 0.29〜0.33） | — |
| スループット（12 文、1 バッチ 4 件） | 1.30 req/s、RTFx 7.1 | NOT_RUN |
| 書き起こし CER（whisper-large-v3-turbo） | スモーク 5 件とも 0.0、ベンチ 12 文の平均 0.019 | — |
| GPU メモリのピーク | 約 7.4 GB（バッチ 16 で 8.1 GB） | — |

- テスト内容: Voice caption による声の設計、Style caption とタグ、英語の caption、声のクローン（参照音声）、continuation。
- 生データ: [results/ai_runtime.json](results/ai_runtime.json)、[results/benchmark_ai_runtime.json](results/benchmark_ai_runtime.json)、[results/serving.json](results/serving.json)、[results/register.json](results/register.json)、[results/register_env4.json](results/register_env4.json)
- Serving は、登録前の別プロセスでのオフライン読み込み（Hub へのアクセスなし）では音声を生成できています。失敗したのはエンドポイントの GPU 確保の段階です。同じ日に同じワークスペースで別のモデルも同じ失敗をしています。

詳しいログ・試行錯誤・失敗の記録は [docs/VERIFICATION_REPORT.md](docs/VERIFICATION_REPORT.md)、Zenn 記事の下書きは [docs/zenn_article.md](docs/zenn_article.md) にあります。

## 構成

```
air/workload.yaml    AI Runtime のジョブ定義（A10 x1、databricks_ai_v6 を明示）
air/infer.py         ロード・スモークテスト・書き起こし CER・ベンチマーク
air/register.yaml    Serving 用モデルの登録ジョブ（同じ AI v6 環境）
air/register.py      重みを同梱して MLflow に log、オフライン読み込みを確認、env_pack で UC に登録
air/register_env4.yaml  フォールバック: environment 4（torch 2.10 / cu128）で登録（理由は検証ログ）
common/core.py       共通処理（上流コードの clone、版の固定、runtime の構築、回避策）
common/cases.py      スモークテストとベンチマークの入力
common/install.sh    AI v6 に足すパッケージ（理由つき）
common/install_env4.sh  フォールバック用（environment 4）
serving/irodori_pyfunc.py  Serving の PyFunc（models-from-code）
serving/deploy.py    エンドポイントの作成と READY 待ち
serving/query.py     REST でのスモークテストとベンチマーク
serving/cleanup.py   エンドポイントの削除と確認
results/             実測値（JSON）
bench/               ベンチマークの説明
```

## 再現手順

前提: Databricks CLI（`databricks air` が使えるもの）と、モデルを登録できる Unity Catalog の schema と Volume。ワークスペースやカタログ名はコードに書かず、引数と環境変数で渡します。

```bash
P=<profile>
# 1. AI Runtime で動かす
databricks air run -f air/workload.yaml --watch -p $P \
  --override env_variables.RESULTS_DIR=/Volumes/<catalog>/<schema>/<volume>/irodori_tts_v5/ai_runtime
# 2. Serving 用に登録（重みを同梱。20〜30 分かかります）
databricks air run -f air/register.yaml --watch -p $P \
  --override env_variables.UC_MODEL=<catalog>.<schema>.irodori_tts_v5_small
# 3. エンドポイントを作り、試し、消す
python3 serving/deploy.py --profile $P --uc-model <catalog>.<schema>.irodori_tts_v5_small --version <v> \
  --endpoint <endpoint-name> --workload-type GPU_MEDIUM --scale-to-zero
python3 serving/query.py --profile $P --endpoint <endpoint-name>
python3 serving/cleanup.py --profile $P --endpoint <endpoint-name>
```

リクエストの形式（`dataframe_records`）:

```json
{"dataframe_records": [{"params_json": "{\"text\": \"[calm, measured narration]こんにちは。\", \"voice_caption\": \"落ち着いた大人の女性の声。\", \"seed\": 1}"}]}
```

`params_json` には上流の `SamplingRequest` の項目をそのまま書けます。参照音声と continuation の音声は `ref_wav_b64` / `continuation_wav_b64`（base64 の WAV）で渡します。応答は `wav_b64`（16bit PCM WAV、48kHz）、`audio_sec`、`latency_sec`、`seed`、`messages` です。

## 実行環境と追加インストール

- AI Runtime: `databricks_ai_v6`（torch 2.11.0+cu130、protobuf 6.33.5、mlflow-skinny 3.13.0 はイメージのまま。constraints で固定）
- 追加インストール（理由は [common/install.sh](common/install.sh)）:
  - `transformers==5.27.0`（上流が 5.12.1 以上を要求。AI v6 は 5.8.1）
  - `dacvae`、`silentcipher`、`descript-audiotools==0.7.2`、`argbind==0.3.9`（`--no-deps`。codec と透かし）
  - `tensorboard==2.20.0`（audiotools が import 時に必要。最新版は AI v6 の protobuf と合わない）
  - audiotools / silentcipher の import 時依存（julius、pyloudnorm、pydub など。入っていれば pip がスキップ）
- 回避策: AI v6 の torchaudio は TorchCodec がないとファイルを読めないため、`common/core.py` で上流の soundfile フォールバックが効くようにしています。
- Serving のモデルも同じ AI v6 の run で log し、`env_pack="databricks_model_serving"` で登録しています。

## 重みの扱い（Serving）

エンドポイントは起動時に Hugging Face からダウンロードしません。登録時に、モデル（`3cb234a8`）・codec（`Aratako/Semantic-DACVAE-Japanese-32dim` @ `47376ee2`）・透かしモデル（`sony/silentcipher` @ `a1c4d021`）を固定した版で取得し、MLflow の artifact として同梱しています（約 5.25 GB）。エンドポイントは `HF_HUB_OFFLINE=1` で読み込みます。検証中に HF の匿名ダウンロード上限の警告が出たための対策で、HF のトークンは使っていません。

## ライセンスと注意

- モデルの重み: MIT（[Model Card](https://huggingface.co/Aratako/Irodori-TTS-v5-Small)）
- 推論コード: MIT（[Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS)）。このリポジトリには上流のコードを含めず、実行時に commit `8761685d` を clone します
- codec: MIT（[Aratako/Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim)）。dacvae のコードは Apache-2.0（[facebookresearch/dacvae](https://github.com/facebookresearch/dacvae)）
- 透かし: SilentCipher（MIT、[SesameAILabs/silentcipher](https://github.com/SesameAILabs/silentcipher)、モデルは [sony/silentcipher](https://huggingface.co/sony/silentcipher)）。上流は生成音声に透かしを入れます。このラッパーでも無効にしていません
- 声のクローン: 本人の同意なく他人の声を再現したり、なりすましや誤解を招く音声を作ったりしないでください。利用前に上流の Model Card と README の注意事項を確認してください
- このリポジトリで書いたコードは MIT で提供します
