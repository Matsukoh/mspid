# NC-LQLの高速化版

既存の `run_nclql_socialnav.py`、`nclql/`、`socialnav/` は変更せず、学習用の別エントリーポイント `run_nclql_socialnav_fast.py` と実装 `nclql_fast/` を追加しています。JAXへの移植は行わず、PyTorchの重複計算を削減しました。

## 実行

これまでの学習コマンドのファイル名を変更してください。既存の `--train.*`、`--sim.*`、`--model.*`、`--eval.*`、`--log.*` 設定が使えます。

```bash
uv run run_nclql_socialnav_fast.py \
  --train.random-seed 17 \
  --log.save-model \
  --fast.output-dir models/nclql_fast/seed17
```

CPUの小さいネットワークではスレッド管理の負荷も影響するため、まず1スレッドで計測できます。

```bash
uv run run_nclql_socialnav_fast.py \
  --fast.device cpu --fast.num-threads 1 \
  --train.random-seed 17 --log.save-model \
  --fast.output-dir models/nclql_fast/seed17
```

W&Bへの記録は従来通り `--log.wandb` を追加した場合だけ有効です。`--fast.output-dir` は `--log.save-model` と併用します。省略時は `models/<日時>_NCLQL_fast/trained_models`（W&B利用時はその実行の `local_checkpoints/trained_models`）です。

## 何を高速化したか

- 行動に依存しないGAT特徴量を、Langevinサンプリング1回につき1回だけ計算します。既定の `L=10, T=2` では20回から1回になります。
- 時刻埋め込みはノイズレベルごとに1回だけ計算してバッチに展開します。
- TD目標用の複数行動サンプルは、GAT特徴量を計算してから繰り返します。`td_sample_size` を増やした際も同じ観測のGAT再計算を避けます。
- TD損失とノイズ整合性損失で、勾配を持つ現在観測のGAT特徴量を共有します。GATへの勾配は両損失から伝播します。
- リプレイバッチのデバイス転送をまとめ、損失のCPU同期はログ出力時に行います。

Langevinの反復数・ノイズ・行動制限、TD目標の `min(mean(Q1), mean(Q2))`、TD損失と整合性損失、エピソードごとに1回という学習更新頻度を維持します。キャッシュは各サンプリング呼び出し内に限定し、重み更新後に古い特徴量を再利用しません。丸め誤差は発生するため、長期学習の軌跡や最終性能の完全一致は保証しません。

互換性を維持するため、既存criticで両Q枝が `final_layer1` を使う動作も引き継ぎます。この箇所のモデル修正は含みません。キャッシュ再利用が同じ計算になる、既定のdropoutなし・BatchNormなしのモデルを対象とし、それらが有効なモデルは明示的にエラーにします。

## 重みと設定の互換性

`model_best.pth` と `model_<step>.pth` は既存と同じ `critic_state_dict, config, algorithm, step` を持ち、`config.json` も既存の設定形式です。高速化専用オプションは別の `fast_options.json` に保存します。従来のガイダンス評価・`evaluation_suite`・共通checkpoint loaderで読み込めます。

```bash
uv run -m guidance.evaluate \
  --algorithm nclql --run-path models/nclql_fast/seed17 \
  --episodes 10 --compare
```

`--eval.run-path` を指定した評価専用実行も共通loaderを使い、従来通り保存済みconfigと明示的な実行時上書きを適用します。この経路の評価は共通loader側の既存サンプラーを使います。

短い学習でも最終エピソードに検証を実施するため、`total_it < eval_interval` でも最良重みが未定義になりません。最終評価本数は `--eval.final-eval-num` に従います。`--train.polyak` もtrainerに渡します。

## 専用オプション

| オプション | 内容 |
| --- | --- |
| `--fast.device auto/cpu/cuda/mps` | 学習デバイス。autoはCUDA→MPS→CPUの順 |
| `--fast.num-threads N` | PyTorchのCPUスレッド数。省略時は変更しない |
| `--fast.output-dir PATH` | `--log.save-model` の保存先 |
| `--fast.skip-final-eval` | 学習後のtest評価を省略。学習中と最終episodeのvalは実行 |
| `--fast.compile-step` | 任意。繰り返す行動勾配部分だけを `torch.compile` |
| `--fast.compile-backend NAME` | コンパイルbackend。既定inductor |

既定はコンパイル不要です。コンパイルを有効にする場合は初回コンパイル時間と実行時間を分けて計測してください。小さい繰り返し部分に適用する方針は [PyTorch公式ドキュメント](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/compile/programming_model.where_to_apply_compile.html) に基づいています。

この端末ではnative InductorのコンパイルがmacOS SDKのC++ヘッダー参照エラーで失敗したため、その速度は未測定です。コンパイル経路の数値整合性は `aot_eager` backendで確認しました。CUDA/MPSはこの実行環境では利用できず、GPU上の速度・動作は未検証です。

## 速度の計測

```bash
uv run -m nclql_fast.benchmark \
  --device cpu --threads 1 --repeats 8 --warmup 2 \
  --batch-size 256 --human-num 5 --td-sample-size 1 \
  --output evaluations/nclql_fast_benchmark.json
```

同じ構造・初期重みのcritic、合成観測を使用し、同期後の中央値を記録します。測定対象はサンプリング、および固定リプレイバッチに対する学習更新＋ターゲット更新です。リプレイのランダム抽出や環境シミュレーションは含みません。比較対象は既存の**eager実装**です。`--compile-reference` で元の `forward` を明示的にコンパイルした比較も追加できます。高速化側のコンパイルは `--compile-step` で有効化します。

macOS arm64、PyTorch 2.13.0、CPU1スレッド、既定のcriticサイズ・L=10・T=2での計測:

| 処理 | 元のeager版 | 高速化版（コンパイルなし） | 速度比 |
| --- | ---: | ---: | ---: |
| 行動生成、batch=1 | 16.19 ms | 9.08 ms | 1.78倍 |
| 行動生成、batch=256 | 82.77 ms | 48.89 ms | 1.69倍 |
| 学習更新＋target更新、batch=256 | 106.16 ms | 60.29 ms | 1.76倍 |

環境シミュレーション・検証・描画などの割合によって学習全体の短縮率は変わります。長期学習を複数seedで実施した性能比較は未実施です。

## 検証

```bash
uv run python -m unittest discover -s nclql_fast/tests -v
```

5テストで、同一乱数に対する行動・乱数消費、既定L/Tでの計算整合性、重み変更後の特徴量更新、TD/整合性の両損失・勾配・Adam更新・Polyak更新（TDサンプル数1と3）、state_dictキー、コンパイル経路、非対応の確率的encoderの拒否を確認します。

短時間の実環境学習（2エピソード）、検証、重み保存、最終評価、保存した重みの既存ガイダンス評価からの読み込みも確認済みです。この短時間実行は動作確認用で、性能評価用の学習ではありません。
