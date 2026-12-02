# ガイダンスなしの人数別・複数学習試行・複数手法評価

`evaluation_suite/` は、保存済みSocialNavモデルをReWACSの通常シナリオで評価する独立した実行コードです。既存の学習コード・モデル・チェックポイント処理は変更せずに利用します。壁回避・追跡ガイダンスは呼び出しません。

## 複数モデルを比較する

リポジトリ直下から実行します。各モデルについて「シナリオ × 歩行者数」の全組合せを評価します。

```bash
.venv/bin/python -m evaluation_suite.run \
  --model-group nclql wandb/nclql/1 wandb/nclql/2 \
  --model-group mspid wandb/mspid_w-50/1 wandb/mspid_w-50/2 \
  --model-group qsm wandb/qsm/1 wandb/qsm/2 \
  --human-counts 1 3 5 10 \
  --scenarios circle_crossing square_crossing \
  --episodes 100 --device cpu --seed 17 \
  --compare \
  --output-dir evaluations/population_comparison
```

`--compare` は人数に対する成功率・衝突率・成功時の移動時間について、手法ごとの平均±学習試行間標準偏差の比較グラフを追加します。複数の `--model` だけでもモデル別の結果と共通の集計CSVは保存します。`--model` は `[ラベル:]アルゴリズム=保存先` の形式で、保存先にはpthファイルまたは既存のrunディレクトリを指定できます。

従来の `--model` も引き続き利用できます。同じアルゴリズムの異なる学習済みモデルを指定すると、既定では同じ手法グループにまとめて集計します。個別モデルの曲線も別ファイルで保存します。

```bash
.venv/bin/python -m evaluation_suite.run \
  --model nc_seed17:nclql=wandb/nclql/1 \
  --model nc_seed42:nclql=wandb/nclql/2 \
  --human-counts 1 5 10 --scenarios circle_crossing \
  --episodes 100 --device cpu --seed 17 --compare \
  --output-dir evaluations/nclql_seed_comparison
```

対応する登録名:

| 登録名 | 手法 |
| --- | --- |
| `nclql` | NC-LQL |
| `lql` | LQL |
| `mspid` | MSPID |
| `mspid-bi` | MSPID-BI |
| `mspid-rmflow` | MSPID-RMFlow |
| `qsm` | QSM |
| `sac` | SAC |

`--list-algorithms` で登録済みの一覧を表示できます。各手法の復元は既存の `socialnav.checkpoints.build_evaluation_policy` を再利用します。MSPID-BIの `uniform_z` は保存済みconfigから復元し、RMFlowのノイズ標準偏差は読込済みの `sigma` / `sigma_min` から再計算します。既存ファイルは変更せず、このランナーのアダプター内で適用します。

## 単一モデルとシナリオ

これまでに近い単一モデル指定も使えます。

```bash
.venv/bin/python -m evaluation_suite.run \
  --algorithm nclql --run-path wandb/nclql/1 \
  --human-counts 0 1 3 5 \
  --scenarios circle_crossing square_crossing \
  --episodes 50 --device cpu \
  --output-dir evaluations/nclql_population
```

歩行者数0も対応します。`--human-counts` の既定は `1 3 5 10` です。`--scenarios` を省略すると各モデルの保存済み `sim.test_scenario` を使用します。通常のcircle crossing、square crossingに加え、ReWACSの `circle_crossing_fixed`、`corridor`、`monotonic`、`alone` も指定できます。`monotonic` は1人、`alone` は0人だけ指定してください。

## 学習時configと実行時の上書き

学習時設定の参照順は既存のチェックポイント処理と同じです。

1. 明示的な `--config-path` / `--model-config` / マニフェストの `config_path`
2. pth内の `config`
3. pthと同じディレクトリ、またはその親の `config.json` / `config.yaml` / `config.yml`

W&Bの `{value: ...}` 形式のYAMLも読み込めます。実行にあたって `.env` や `EXPERIMENT_*` 環境変数から設定を再取得せず、保存済み設定を使います。SACの `eval.deterministic` など、評価時設定も保存値を継承します。W&Bへの送信とモデル保存は無効です。

上書きの優先順位は次の通りです。

1. 学習時config
2. `--override-file` の共通上書き
3. `--set section.field=VALUE` の共通上書き（後の指定を優先）
4. マニフェストのモデル別 `overrides`
5. `--model-set LABEL:section.field=VALUE` のモデル別上書き
6. 人数スイープ、明示したシナリオ・episodes・device・seed・renderなどの評価オプション

型、未知の項目、アルゴリズムの整合性は検証します。値はYAML/JSON形式で解釈し、数値・bool・配列などを指定できます。ニューラルネットの構造を変える上書きは、pthの重みと互換性が必要です。重みは既存処理と同様に厳密に読み込みます。

```bash
.venv/bin/python -m evaluation_suite.run \
  --model nclql=wandb/nclql/1 \
  --model mspid=wandb/mspid_w-50/1 \
  --human-counts 1 5 --scenarios square_crossing \
  --set sim.square_width=10 \
  --set env.time_limit=40 \
  --model-set nclql:model.w=50 \
  --model-set nclql:model.q_grad_norm=false \
  --episodes 100 --device cpu --compare \
  --output-dir evaluations/square_width10
```

モデル固有の項目には `--model-set` を使用してください。例えばSACに存在しない `model.w` を共通の `--set` で指定すると、検証エラーになります。

単一モデルの外部設定は `--config-path training.json`、複数モデルなら `--model-config nclql=training_nclql.json` のように指定できます。`--checkpoint model_50000.pth` はrunディレクトリから探すファイル名を全モデル共通で変更します。

`--eval.run-path`、`--eval.config-path`、`--eval.checkpoint`、`--eval.episodes`、`--eval.device`、`--eval.output-dir`、`--eval.render`、`--eval.render-type`、`--sim.human-num`、`--sim.test-scenario` という別名も利用できます。その他の入れ子設定の上書きには `--set` / `--model-set` を使用します。

## 比較条件の確認

複数モデルを指定すると、実行前に同じ人数・シナリオについて、環境の時間刻み・制限時間、歩行者・ロボットの半径や速度、報酬、circle radius / square widthなどが一致するか検証します。差がある場合は停止するため、共通の `--set` 等で合わせてください。シナリオやエピソード数が保存設定によって異なる場合も、比較時には明示的に指定して揃えられます。

設定差を残す実験が必要な場合は `--allow-env-mismatch` を明示できます。差分はマニフェストに保存し、グラフにも条件差がある旨を表示します。

各条件は `--case-start`（既定0）から連続した同じReWACSテストケースIDを使います。各エピソードのロボット・全歩行者の初期位置、目的地、半径等を記録し、モデル間でそのハッシュも照合します。歩行者はロボットの動作に応じて反応するため、移動開始後の軌跡はモデルごとに異なります。

方策の乱数は各ケースで `sampling_seed + case_id` に設定します。`--seed` を省略した場合、単一モデルは自身の保存済み `train.random_seed`、複数モデルは最初のモデルの解決済み `train.random_seed` を全モデル共通の基準値にします。学習時seedとは別の評価用seedで、ディレクトリ名からは決めません。比較の際に乱数設定も揃える場合は `--seed 17` のように指定してください。歩行者の初期配置の乱数はReWACS標準のテストケースIDに基づきます。

実行前にconfigの参照先と上書き結果を確認するには `--dry-run` を追加します。推論や出力ファイルの作成は行わず、解決済みモデル設定と評価計画を表示します。

## 動画・出力

`--render --render-type video --render-episodes 2` を追加すると、各「モデル × シナリオ × 人数」の最初の2試行をMP4に保存します。`--render-type traj` は軌跡PNGです。既存ReWACSの描画を使い、ファイル保存時は非GUIのAggを使います。動画保存にはffmpegが必要です。`--render-episodes` の既定は1です。

`--save-trajectories`（別名 `--eval.save-robot-trajs`）は全試行のロボット・歩行者軌跡をJSONに追加します。省略時は保存済み `eval.save_robot_trajs` を引き継ぎ、`--no-save-trajectories` で無効化できます。再実行時の上書き混在を防ぐため、出力先は空または未作成のディレクトリを指定してください。省略すると `evaluations/baseline_sweep/日時/` に作成します。

```text
output/
  run_manifest.json                  # config参照先、上書き、全評価計画、条件差
  summary.csv / summary.json         # 全学習試行・全条件の個別指標
  algorithm_summary.csv / .json      # 手法ごとの平均・分散・標準偏差・試行数
  completion.json                   # 完了条件数と失敗一覧
  comparisons/
    circle_crossing.png              # 手法の平均±学習試行間SD
    by_model/circle_crossing.png     # 従来の個別学習試行の曲線
    square_crossing.png
  nclql/circle_crossing/humans_0005/
    config.json                     # この条件で実際に使用した設定
    results.json                    # 集計値とエピソード別結果・初期状態
    renders/case_00000.mp4
```

指標は既存評価に合わせた平均報酬、累積割引報酬、平均ステップリターン、成功率、衝突率、時間切れ率、成功時の平均移動時間です。割引率は既定0.99で、`--discount` で変更できます。成功が0件の場合、`avg_nav_time` は既存処理と同じくtime limitを記録しますが、比較曲線上の成功時移動時間は欠測として描きます。成功・衝突・時間切れの件数、全終了理由を含む平均試行時間、報酬の標準偏差も保存します。

各条件が終わるたびに結果と共通CSVを保存します。通常はエラー時に停止しますが、`--continue-on-error` なら残りの条件を続け、`failures.json` に失敗を記録します。失敗がある場合の終了コードは1です。

## マニフェスト

モデル数が多い場合は、同梱の `models.example.yaml` を編集して使えます。パスはマニフェスト自身の位置を基準に解決します。

```bash
.venv/bin/python -m evaluation_suite.run \
  --manifest evaluation_suite/models.example.yaml \
  --human-counts 1 3 5 --scenarios circle_crossing square_crossing \
  --episodes 100 --device cpu --compare \
  --output-dir evaluations/manifest_comparison
```

各モデルには `label`、`algorithm`、`run_path` を指定します。任意の `checkpoint`、`config_path`、入れ子の `overrides` も指定できます。

```yaml
models:
  - label: nc_custom
    algorithm: nclql
    run_path: ../wandb/nclql/1
    checkpoint: model_best.pth
    overrides:
      model:
        w: 50
```

## 新アルゴリズムの追加

`registry.py` の登録APIをプラグインから使うため、ランナーや評価ループを修正する必要はありません。プラグインはPythonのインポート可能なモジュールとし、次の関数を公開します。

```python
# my_algorithm/evaluation_plugin.py
from my_algorithm.config import TotalConfig
from my_algorithm.model import Policy


def build_policy(cfg, checkpoint, device):
    policy = Policy(cfg).to(device)
    policy.load_state_dict(checkpoint["actor_state_dict"], strict=True)
    return policy.eval()


def register_algorithms(registry):
    registry.register(
        "my-algorithm",
        config_type=TotalConfig,  # "my_algorithm.config:TotalConfig" も可
        builder=build_policy,
    )
```

```bash
.venv/bin/python -m evaluation_suite.run \
  --plugin my_algorithm.evaluation_plugin \
  --model new:my-algorithm=path/to/checkpoint.pth \
  --human-counts 1 5 --scenarios circle_crossing --episodes 100
```

契約:

- configは既存SocialNavと同じ `env / sim / humans / robot / reward / transfunc / model / train / eval / log` の枠組みを持ち、既存チェックポイント設定の復元に対応するPydanticモデルにします。`train.training_alg` の既定値はpthのアルゴリズム名と一致させます。
- `builder(cfg, checkpoint, device)` は推論用のPyTorchモジュールを返します。組込み手法は既存の共通ビルダーを利用し、新規手法は自身の読込処理を指定できます。
- 既定では `policy.sample(observations, shape=(1, 2))` を呼びます。返り値は有限な `Tensor[1, 2]`、行動はロボット座標系の `ActionXY` です。
- APIが違う場合は `sampler(policy, observations, shape)` を登録してください。観測形式も変える場合は `observation_builder(cfg, device)` から状態→観測の変換関数を返して登録できます。
- NC-LQL / LQLの行動勾配を壊さないよう、評価ループ全体を `inference_mode` で包んでいません。推論時のパラメーター勾配管理は方策側で行います。

テストでは組込み7手法のチェックポイント復元・サンプリングに加え、追加プラグインのカスタムsamplerで人数・シナリオ比較を完走することを確認します。

```bash
.venv/bin/python -m unittest discover -s evaluation_suite/tests -v
```


## 複数学習試行をまとめた手法比較

### 入力は任意のパスと任意の試行数

`--model-group [GROUP:]ALGORITHM PATH [PATH ...]` に、同じ手法の学習済み重みを任意の数だけ列挙できます。`nclql/1`、`nclql/2` の数字を学習seedと解釈する処理はありません。`experiment_A`、`another-name/model_best.pth` など任意のディレクトリ名・pthファイル名で構いません。学習seedはpth内のconfigにあれば参考情報として保存し、集計単位は登録した各チェックポイントです。

各モデルの出力ラベルは `nclql__run001` のように生成します。これは登録順の識別子であり、学習seedではありません。手法間で試行数が異なっていても集計できます。`--model-group` を同じ手法について繰り返すこともできます。

同じ重みを重複して学習試行に数えないため、同じグループ内に同一の解決済みチェックポイントパスを複数登録するとエラーになります。別ファイルに複製した同じ学習結果を独立試行として登録しないようにしてください。同じ学習seed番号の記録がある別の重みは、その番号だけで重複扱いにはしません。

マニフェストでも指定できます。`models.multirun.example.yaml` は手法ごとに2・3・2試行を登録する例です。

```bash
.venv/bin/python -m evaluation_suite.run \
  --manifest evaluation_suite/models.multirun.example.yaml \
  --human-counts 1 3 5 10 \
  --scenarios circle_crossing square_crossing \
  --episodes 100 --seed 17 --device cpu --compare \
  --output-dir evaluations/multi_run_comparison
```

```yaml
groups:
  - algorithm: nclql
    runs:
      - ../wandb/nclql/1
      - ../wandb/nclql/another-name
  - group: mspid
    algorithm: mspid
    overrides:
      model:
        w: 50
    runs:
      - ../wandb/mspid_w-50/first
      - label: my_other_run
        run_path: ../wandb/mspid_w-50/other-folder
        config_path: ../configs_saved/other.json
```

パスはマニフェストからの相対位置で解決します。`runs` の各要素はパス文字列、または `run_path` と任意の `label / checkpoint / config_path / overrides` を持つ辞書です。グループ全体の `overrides` と、個別試行の `overrides` を指定できます。従来の平坦な `models` と新しい `groups` は同じファイル内でも併用できます。

### 集計方法

各「グループ × シナリオ × 人数」で、まず各重みを指定エピソード数で評価して試行別のスコアを求めます。次に、学習試行のスコアを**試行ごとの等重み**で集計します。全エピソードを手法全体へ直接プールする方式ではありません。

N個の学習試行のスコアを `x_1, ..., x_N` とすると、平均は `sum(x_i) / N`、分散は `sum((x_i - mean)^2) / (N - 1)` です。**学習試行間の不偏分散（ddof=1）**を保存し、グラフの帯とエラーバーにはその平方根である標本標準偏差を使います。帯は信頼区間ではなく、率の平均±SDは0〜1の範囲をはみ出す場合があります。

1試行しかない場合も平均は保存しますが、分散・標準偏差は推定不能なのでJSONでは `null`、CSVでは空欄とします。ゼロ分散とは区別し、グラフではその点のSDを表示しません。手法ごとの試行数が異なる場合も、他の手法の試行数に合わせるための重複や水増しは行いません。

成功時移動時間だけは、成功が1件以上ある学習試行を対象に集計します。成功0件の既存 `avg_nav_time=time_limit` という代替値を混ぜません。このため、成功時移動時間の有効試行数は他の指標より小さくなる場合があり、`avg_nav_time_n` に保存します。すべての終了理由を含む試行時間は `mean_episode_time_s` で別途集計します。

この分散は、各重みのエピソード平均スコアが学習試行間でどれだけ変動するかを表します。有限エピソードの評価ノイズも含まれるため、学習乱数だけの効果を完全に分離した推定ではありません。比較時には十分な評価エピソード数を指定し、全重みに同じテストケースを用います。

### 出力と欠落試行

`algorithm_summary.csv` / `algorithm_summary.json` が手法比較の主な出力です。

- `group / algorithm / scenario / human_num`: 比較条件。
- `run_count / expected_runs / complete`: 完了した学習試行数、予定数、全件完了かどうか。
- `*_mean / *_variance / *_std / *_n`: 各指標の平均・不偏分散・標準偏差・有効試行数。
- `models / missing_models`: 集計した試行ラベルと欠落した試行ラベル。
- `episode_count_total`: 完了試行で評価したエピソード数の合計。平均の重みには使用しません。

指標は平均報酬・CDR・平均ステップリターン・成功率・衝突率・時間切れ率・成功時移動時間・全試行の平均所要時間です。従来の `summary.csv` / `summary.json` は個別学習試行の結果として維持します。特に、個別表の `episode_reward_std` はエピソード間の変動、手法集計表の `episode_reward_std` は各学習試行の平均報酬の試行間変動という違いがあります。

評価中も集計ファイルを更新します。途中の試行、または `--continue-on-error` で失敗した重みは0点として補完せず、`complete=false` と欠落一覧で示します。完了済みの部分集計は保存しますが、主比較グラフには全予定試行が完了した条件だけを表示します。個別モデルの曲線は `comparisons/by_model/` に保存します。

### 上書きとグループ分け

グループ全試行に同じ上書きを適用する場合は、例えば `--group-set nclql:model.w=50` を指定します。マニフェストや共通上書きの後に適用され、さらに個別の `--model-set nclql__run001:model.w=100` で上書きできます。

同じアルゴリズムでも設定違いを別の手法系列として比較したい場合は、`--model-group w50:nclql PATH1 PATH2` / `--model-group w100:nclql PATH1 PATH2` のようにグループ名を明示します。従来の `--model` には `--group LABEL=GROUP` でグループを割り当てられます。同じグループ名に異なる登録アルゴリズムを混ぜることはできません。

学習seedと評価seedは別です。`--seed 17` を指定すれば全重みを共通の方策サンプリング乱数条件で評価します。未指定の複数モデル実行でも、最初のモデルの解決済みconfigから取ったseedを共通に使用します。元の学習seedは `checkpoint_training_seed` に記録し、フォルダ名や出力ラベルからは推測しません。
