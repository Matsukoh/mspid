# 学習済みモデルの行動生成速度の比較

`python -m action_benchmark.run` で、学習済み重みを読み込み、ガイダンスなしの `policy.sample()` の時間を比較します。既存の学習・評価コードは変更していません。

対応: `nclql`, `nclql-fast`, `lql`, `mspid`, `mspid-bi`, `mspid-rmflow`, `qsm`, `sac`。

## 基本の実行

```bash
uv run -m action_benchmark.run \
  --model nclql=wandb/nclql/1 \
  --model nclql-fast=wandb/nclql/1 \
  --model mspid=wandb/mspid_w-50/1 \
  --model qsm=wandb/qsm/1 \
  --human-counts 1 3 5 10 \
  --batch-sizes 1 \
  --warmup 20 --repeats 200 \
  --device cpu --num-threads 1 \
  --output-dir evaluations/action_latency
```

`nclql-fast` は同じNC-LQL重みを `nclql_fast` のキャッシュ付きサンプラーで実行します。既存版・高速化版で学習したNC-LQL重みのどちらも指定できます。同じ重みで両実装を比較する場合は、上記のように同じパスを別アルゴリズムとして指定してください。

単独実行は `--algorithm nclql --run-path wandb/nclql/1` でも指定できます。モデル指定は `[任意ラベル:]アルゴリズム=パス` です。

## 複数の学習試行をまとめて比較

```bash
uv run -m action_benchmark.run \
  --model-group nclql wandb/nclql/1 wandb/nclql/2 \
  --model-group nclql-fast wandb/nclql/1 wandb/nclql/2 \
  --model-group mspid wandb/mspid_w-50/1 wandb/mspid_w-50/2 \
  --human-counts 1 5 10 --batch-sizes 1 32 \
  --warmup 20 --repeats 200 \
  --device cpu --num-threads 1 \
  --output-dir evaluations/action_latency_multirun
```

ディレクトリ名は数字でなくてもよく、各手法で重みの個数が異なっていても実行できます。`--model-group [GROUP:]ALGORITHM PATH ...` で任意のグループ名を付けられます。同じグループ内で同じcheckpointを二重に数える指定は拒否します。

既存の `evaluation_suite` と同じYAML/JSON manifestも使えます。ファイル中のパスはmanifestの位置から解決します。

```bash
uv run -m action_benchmark.run \
  --manifest action_benchmark/models.example.yaml \
  --human-counts 1 5 10 --batch-sizes 1 \
  --output-dir evaluations/action_latency_manifest
```

## 保存済みconfigと上書き

既存のcheckpoint loaderを使い、configは明示指定→pth内→隣接JSON/YAMLの順で参照します。モデルの構造・Langevin反復数・拡散ステップ数などは保存済み設定を使います。モデルの種類と重みが食い違う場合はエラーにします。実行シェルのCLIや環境変数で保存設定を意図せず変更しません。

- 全モデル: `--set model.T=1`
- 指定モデル: `--model-set original:model.T=1`（`--model original:nclql=...` の場合）
- 指定グループ: `--group-set nclql:model.T=1`
- 重みファイル名: `--checkpoint model_10000.pth`
- 明示的なconfig: `--config-path path/to/config.json`
- モデル別configやcheckpoint: manifestの `config_path` / `checkpoint` に指定

上書き優先度は、保存設定→全モデルの `--set`→manifest内のモデル別設定・`--group-set`→`--model-set` です。モデルに存在しない項目は指定できません。異なる構造への変更は重みのshape検証で拒否します。

## 計測対象

ReWACSのテストシーンを事前生成し、各モデルの保存設定に従って観測に変換してデバイスに配置します。既定の観測プールは異なるtest caseの開始状態16件です。入力バッチはこのプールから循環して作るため、バッチサイズがプール数を超える場合は同じ観測を含みます。`--observation-pool-size N` で変更できます。

指定回数のウォームアップ後、`policy.sample()` 1回ごとに壁時計時間を測ります。CUDA/MPSは計測前後に同期し、CPUからGPUへの処理投入時間だけを測ることを避けます。ウォームアップと計測はそれぞれ同じseedから開始するため、ウォームアップ回数を変えても計測開始時の乱数系列は変わりません。数値・shapeの検証はタイマーの外で行います。実装方針は [PyTorchのベンチマーク手順](https://docs.pytorch.org/tutorials/recipes/recipes/benchmark.html) を参考にしています。

含む: policy内部の乱数生成、特徴抽出、全サンプリング反復、行動の制限、処理完了を待つ同期。

含まない: checkpoint読み込み、シーン生成、観測変換、入力のデバイス転送、出力のCPU転送、環境step、描画、ガイダンス。

モデルはevalモード、外側は `no_grad` で実行します。NC-LQL/LQLの行動勾配を計算できるように `inference_mode` は使いません。組み込み実装はeager実行です。`nclql-fast` も追加のコンパイルなしで比較します。

## 指標と出力

| ファイル | 内容 |
| --- | --- |
| `results.json` | 計測条件、全モデル・全条件の指標、各呼び出し時間、グループ集約 |
| `runs.csv` | 各学習済み重みの結果 |
| `groups.csv` | 各手法の複数学習試行を均等重みで集約した平均・分散・標準偏差 |
| `timings.csv` | 計測呼び出し1回ごとの時間 |
| `configs/<label>/*.json` | 上書きを適用した実行設定 |
| `latency_<scenario>_batch<B>.png` | 歩行者数別の呼び出し時間、学習試行間の平均±標準偏差 |

主な列:

- `call_mean_ms`, `call_median_ms`, `call_p95_ms`, `call_min_ms`, `call_max_ms`: バッチ全体を1回生成する時間。
- `call_std_ms`: 同じ重みの反復呼び出し間の標本標準偏差。
- `amortized_mean_ms_per_action`: 平均呼び出し時間÷バッチサイズ。単体実行のレイテンシとは異なります。
- `actions_per_second`: バッチサイズ÷平均呼び出し秒数。逐次的に呼び出した場合のスループットです。
- `warmup_s`: ウォームアップ所要時間。推論指標の平均・中央値には含めません。
- `input_scene_hash`: 使用した物理シーンのハッシュ。同じ条件のモデル間で一致することを確認できます。

単体ロボットの行動生成速度を比べる場合は `--batch-sizes 1` を使ってください。保存設定の半径・シナリオ寸法などが異なるモデルは、同じseedでもシーンのハッシュが異なり得ます。必要な実験条件は `--set` で明示的に揃えます。入力次元・前処理はそれぞれの保存設定に従います。

グループ集約は各checkpointの計測平均等をまず求め、checkpoint間で均等に平均・標本分散（ddof=1）を計算します。重みが1個の場合の試行間分散・標準偏差は未定義としてnull/空欄です。95パーセンタイルのグループ平均は「各checkpointの95パーセンタイルの平均」で、全時間の混合分布の95パーセンタイルではありません。反復計測のばらつきと学習試行間のばらつきは分けて保存します。

完了した条件は逐次保存し、全件終了した時だけ `metadata.complete=true` にします。途中でエラーになった場合は、それまでの出力を部分結果として利用できます。

## ハードウェア型番とカタログ仕様の保存

追加オプションなしで、実行開始時にハードウェア情報を収集し、`<output-dir>/hardware.json` と `results.json` の `metadata.hardware` に同じ内容を保存します。収集は速度計測の前に1回だけ行います。`runs.csv` にもCPU型番・実行デバイス名・hardware.jsonの場所を記録します。

- **実機情報**: CPU型番、物理/論理コア数、取得可能ならP/Eコア数、システムのメモリ容量、GPU型番・コア数・GPUメモリ、システム機種識別名。
- **実行環境**: 実際に選択したCPU/CUDA/MPSデバイス、PyTorch/CUDAビルドのバージョン、CPUスレッド数。CUDAはPyTorchから見えるデバイス順を使います。
- **カタログ値**: 型番とバリエーションが一致した機材について、コア数、クロック、メモリ帯域、電力、演算性能など、出典付きプロファイルにある項目を保存します。`catalog.specs`、`source_url`、`source_title`、`checked_on` を参照してください。

macOSでは `system_profiler`、Linuxでは `lscpu --json` と利用可能なら `nvidia-smi`、CUDAではPyTorchのデバイス属性を使います。GPUを使わないCPU計測でも、検出できた搭載GPU情報を記録します。シリアル番号・端末UUIDは保存しません。コマンド失敗・権限不足・タイムアウト時は取得できない項目をnull/未記録とし、`probe_errors` に取得失敗を残して計測を続けます。

実機から取得した `reported_max_*` クロックや電力上限はドライバーの報告値で、カタログ仕様とは分けて保存します。観測されたコア数やメモリ容量も実機情報側です。Appleの統合メモリはシステムメモリに記録し、GPU専用VRAMとしては扱いません。GB/s・GHz・W・TFLOPS等はキー名に単位を含め、容量の `*_bytes` はバイト数です。

同梱の `hardware_catalog.yaml` は、Apple M4 Pro（CPU12/14コア・GPU16/20コアの各構成）とデスクトップ版NVIDIA GeForce RTX 4090のプロファイルを持ちます。Appleは[公式技術仕様](https://support.apple.com/en-us/121553)、RTX 4090は[NVIDIAのリファレンス仕様](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090/)を参照しています。RTX 4090の値はリファレンス設計の値で、個別メーカーのOCモデル等の仕様を断定するものではありません。

型番は大文字小文字と前後空白を除いて完全一致させます。Laptop版をデスクトップ版に推測で対応付けたり、SM数からCUDAコア数・TFLOPSを推計したりしません。バリエーションを識別するコア数が不明なら、その構成のカタログは適用しません。未対応の型番は `catalog.status=unavailable`、`catalog.specs=null` です。対応プロファイルでも、公表されていない/登録していない項目は出力しません。FP32とTensor/FP16の性能値を混ぜないよう、同梱RTX 4090の演算性能は `shader_fp32_peak_tflops` と明示しています。これらのカタログ性能は、モデルの実測速度とは別の値です。

別のCPU/GPUは、メーカーの資料で確認したプロファイルをYAML/JSONに記載して追加できます。実行時のネットワーク接続は不要です。

```bash
uv run -m action_benchmark.run \
  --algorithm nclql --run-path wandb/nclql/1 \
  --hardware-specs path/to/my_hardware_specs.yaml \
  --human-counts 5 --output-dir evaluations/action_latency
```

ファイルの形式（型番・仕様・URLは自分の機材の公表資料に合わせて設定）:

```yaml
profiles:
  - match:
      kind: cpu                 # gpuも指定可
      name: "取得されたCPU型番と同じ文字列"
    specs:
      base_clock_ghz: null      # 確認できた値を記入
      boost_clock_ghz: null
      fp32_peak_tflops: null
      tdp_w: null
    source_url: "https://manufacturer.example/specification"
    source_title: "参照資料のタイトル"
    checked_on: "2026-12-02"
```

`match` に `physical_cores`（CPU）や `cores`（GPU）も指定すると、同じ型番の構成違いを区別できます。条件の多い一致を優先し、条件数も同じなら後から指定したファイルを優先します。ユーザー追加仕様はファイルの内容を記録するもので、出典内容の自動検証は行いません。資料の確認日も自動更新しません。

## その他のオプションと拡張

- `--scenarios circle_crossing square_crossing`: シーンを指定。省略時は各モデルの保存済みテストシナリオ。
- `--human-counts`: 歩行者数。既定1,3,5,10。0人も可。
- `--batch-sizes`: 既定1。
- `--warmup`, `--repeats`: 既定10,100。
- `--seed`: 既定17。保存済みの学習seedとは別の計測seed。
- `--device cpu/cuda/mps/auto`: 既定cpu。autoはCUDA→MPS→CPU。
- `--num-threads`: 既定1。CPU比較条件を固定。
- `--no-plot`: PNG生成を省略。
- `--list-algorithms`: 対応するアルゴリズムを表示。

`evaluation_suite` の `AlgorithmRegistry` を再利用しています。新手法は `register_algorithms(registry)` を持つモジュールを `--plugin MODULE` で指定して追加できます。builder、sampler、config_type、必要ならobservation_builderを登録してください。観測adapterは先頭次元1のtensor、またはそのtuple/list/dictを返します。プラグイン内でコンパイルなどを行う場合は、その設定と初回準備時間を別途管理してください。

## 検証

```bash
uv run python -m unittest discover -s action_benchmark/tests -v
```

統計量・同期・ウォームアップ除外・観測バッチ化、0人を含む複数学習試行と高速版のCLI実行、configの保持と上書き、SAC/RMFlowの初期重みからのadapter動作を確認します。

学習済みNC-LQL・高速化NC-LQL・mspid・QSM・LQLについて、人数1/5人×バッチ1/8の20条件、mspid-BIについて5人×バッチ1で実行・CSV/JSON/PNG生成を確認しました。SAC/RMFlowは初期重みでの動作確認です。この環境はCPUのみ利用可能で、CUDA/MPS上の実測は未実施です。少数回の動作確認結果は、本計測の代わりには使用しないでください。
