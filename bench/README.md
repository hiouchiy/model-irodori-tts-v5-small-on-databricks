# ベンチマークの入力と実行方法

- 入力データ: [`common/cases.py`](../common/cases.py) の `BENCH_TEXTS`（30〜40 字の日本語 12 文）と `BENCH_PARAMS`（固定の Voice / Style caption、seed=42）。並列度は `CONCURRENCY = [1, 4, 16]`。
- AI Runtime: [`air/infer.py`](../air/infer.py) の後半。runtime が内部ロックで逐次処理するため、並列度 N は「N 件を 1 回の `synthesize_batch` にまとめる」形で測っています。
- Model Serving: [`serving/query.py`](../serving/query.py)。並列度 N は N 本のクライアントスレッドが 1 件ずつ送る形です。
- 結果: `results/benchmark_ai_runtime.json`、`results/benchmark_serving.json`
