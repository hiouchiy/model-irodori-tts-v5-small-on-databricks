# Irodori-TTS v5 ガイド（このフォルダ）

> 生成したサンプル一式（`samples/`、約 3,100 ファイル・1.3 GB）は、Google Drive の同期を詰まらせないよう、Documents の外の `~/Workspaces/Experiments/irodori-tts-v5-small/samples/` に移した（2026-12-13）。下の表の `samples/` はこの場所を指す。サンプルをダウンロードし直すときも、Documents の中には置かない。

| ファイル | 内容 |
|---|---|
| `IRODORI_V5_GUIDE.md` | **ガイド本体**（プロンプトの書き方、本文の書き換え、タグ、声、長尺・続き生成、パラメータ、テンプレート） |
| `irodori_text_prep.py` | 本文の前処理スクリプト（標準ライブラリのみ）。ガイド 12 章 |
| `samples/index.html` | 生成した全サンプル（約 2,900 本）を、本文・設定・書き起こし付きで再生できる一覧 |
| `samples/index.csv` | 同じ内容の表 |
| `samples/summary/*.md` `all_jobs.csv` | 実験ごとの集計表 |
| `samples/posthoc/` | 話者類似度（`sims.jsonl`）、読みの候補比較（`rescore.jsonl`）、トークン数（`tokens.json`） |
| `samples/<group>/wav/` | 音声ファイル（git には含めない。UC Volume にも同じものがある） |
| `exp/cases.py` `exp/run.py` | 実験の定義と実行コード（Databricks AI Runtime で実行） |
| `exp/summarize.py` | 集計とサンプル一覧の作成（ローカル、標準ライブラリのみ） |

## 実験の再現

リポジトリのルートで実行します。`<...>` は自分の環境の値に置き換えます。

```bash
VOL=/Volumes/<catalog>/<schema>/<volume>/irodori_tts_v5
# 1. モデルを Volume にキャッシュし、共通の参照音声を作る
databricks air run -f air/guide.yaml -p <profile> \
  --override env_variables.GROUP=cache \
  --override env_variables.CACHE_DIR=$VOL/guide_cache --override env_variables.OUT_DIR=$VOL/guide_runs/<run>
# 2. 各グループ（並列に実行できる）
for G in readA readB tags voice long params params2 verify long2; do
  databricks air run -f air/guide.yaml -p <profile> --override env_variables.GROUP=$G \
    --override env_variables.CACHE_DIR=$VOL/guide_cache --override env_variables.OUT_DIR=$VOL/guide_runs/<run>
done
# 3. 話者類似度と読みの候補比較（全グループの後）
databricks air run -f air/guide.yaml -p <profile> --override env_variables.GROUP=posthoc \
  --override env_variables.CACHE_DIR=$VOL/guide_cache --override env_variables.OUT_DIR=$VOL/guide_runs/<run>
# 4. 結果をダウンロードして集計（Documents の外に置く）
SAMPLES=~/Workspaces/Experiments/irodori-tts-v5-small/samples
databricks fs cp -r dbfs:$VOL/guide_runs/<run> $SAMPLES -p <profile>
python3 guide/exp/summarize.py $SAMPLES
```

実行環境: Databricks AI 環境 `databricks_ai_v6`、`GPU_1xA10`。追加でインストールするパッケージは `common/install.sh`（理由つき）。モデルと評価用モデル（Whisper large-v3、ひらがな音声認識、WavLM 話者照合）は revision を固定しています（`exp/run.py` の `REPOS`）。
