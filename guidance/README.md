# NC-LQL / MSPID / QSM の壁回避・歩行者追跡ガイダンス

追加コードはすべて `guidance/` 内にあります。既存のモデル、学習コード、環境、チェックポイントの形式は変更しません。再学習せず、保存済み SocialNav モデルを利用できます。

## 実行

リポジトリ直下で実行します。

```bash
.venv/bin/python -m guidance.evaluate \
  --algorithm nclql \
  --run-path wandb/nclql/1 \
  --walls guidance/walls.example.json --pedestrian-scenario original \
  --episodes 10 --compare \
  --output-dir evaluations/wall_guidance/nclql

.venv/bin/python -m guidance.evaluate \
  --algorithm mspid \
  --run-path wandb/mspid_w-50/1 \
  --walls guidance/walls.example.json --pedestrian-scenario original \
  --episodes 10 --compare \
  --output-dir evaluations/wall_guidance/mspid
```

`--run-path` は手元の保存先に置き換えてください。モデルファイルの直接指定も可能です。チェックポイント名は `--checkpoint`、学習時設定が内包されていない場合は `--config-path original_config.json` で指定できます。復元には既存の `socialnav.checkpoints` を使用します。対応アルゴリズムは NC-LQL・MSPID・QSM、行動は2次元の `ActionXY` です。

`--compare` は同じテストケースと乱数シードでガイダンスなし・ありを評価します。評価中の軌跡により乱数の消費量が変わる場合があるため、全時刻の乱数列がペアで一致する保証はありません。CPUが既定です。`--device cuda` / `--device mps` も指定できます。

出力:

- `results.json`: 通常の評価指標、壁衝突率、エピソード別の最小壁クリアランス、終了理由、世界座標の軌跡、ガイダンス設定。
- `config.json`: 復元した学習設定。
- `guided_trajectories.pdf` / `baseline_trajectories.pdf`: 黒線が壁、緑が成功、赤が衝突、橙が時間切れ。終点の円はロボット半径。

壁は世界座標 [m] で有限長の線分として指定します。複数線分を並べて角や障害物の外周を表現できます。面の内部判定はなく、初期位置は外周の外側に配置してください。

```json
{
  "walls": [
    [[-2.5, 0.0], [2.5, 0.0]],
    [[3.0, 1.0], [3.0, 3.0]]
  ]
}
```

ロボットの半径はチェックポイントの設定から取得します。壁の厚みはゼロで、ロボット半径と `--margin` によってコストの回避距離を設定します。

## 実装

参考: `RL-Navigation_diffusion-guidance/QSM/guidance_models/diffusion_wall_clean.py` の `compute_cost` / `n_step_guided_p_sample`。予測行動による移動先のコストを微分し、コストを下げる方向に補正する考え方を引き継いでいます。QSM固有のDDPM更新や、バッチ先頭のみを扱う条件分岐は移植していません。

- `geometry.py`: ロボット座標系の速度を世界座標へ変換し、一定速度で `horizon` 秒先まで予測。壁の内側に投影される位置では開始時の側に対する符号付き距離、端点の外側では端点までの距離を使用します。`softplus((radius + margin - distance) / temperature) * temperature` を予測時刻で平均、壁ごとに加算します。これにより壁を越えた先でも元の側へ押し戻し、線分の端を迂回できます。
- `policies.py` の NC-LQL: Langevin更新を `a += 0.5 * step * (w * grad(Q1+Q2) - strength * grad(C_wall)) + sqrt(step) * noise` にします。Q勾配の正規化はQ側だけに適用します。最後にノイズのない行動補正を追加します。
- `policies.py` の MSPID: 既存の1ステップMeanFlowで生成したクリーンな行動を `a -= step_size * strength * grad(C_wall)` で反復補正します。**生成後の行動空間での補正**であり、ベクトル場の再学習や潜在ノイズに対するモデルJacobianの計算はしません。
- `evaluate.py`: ReWACS本体を変更せず、評価ループでロボットの移動線分と壁の最短距離を計算します。壁への接触や1ステップ内での通り抜けを衝突終了とし、既存の衝突報酬を使います。壁衝突判定には安全マージンを含めません。

`strength=0`、`steps=0`、または壁が空の場合、既存のサンプラーをそのまま呼び出します。同じ乱数状態で既存の出力と一致します。推論は `torch.no_grad()` 内でも利用でき、壁コストの微分時だけ勾配計算を有効にします。`torch.inference_mode()` では呼び出さないでください。モデルの重みやパラメーター勾配は更新しません。

## 調整

| オプション | 既定値 | 意味 |
| --- | --- | --- |
| `--strength` | 1.0 | 壁コストの重み。NC-LQLのQ勾配との釣り合いにも影響 |
| `--step-size` | 0.1 | 最終行動補正の更新幅 |
| `--steps` | 10 | 最終行動補正の反復数 |
| `--horizon` | 1.0 | 予測秒数。環境の1ステップ以上が目安 |
| `--rollout-steps` | 8 | 予測時刻の分割数 |
| `--margin` | 0.2 | ロボット半径に追加する安全距離 [m] |
| `--temperature` | 0.1 | 距離コストの滑らかさ [m] |
| `--max-grad-norm` | 10.0 | 壁勾配のノルム上限 |

壁への接近が強い場合は `--strength 5 --steps 20` などで比較してください。これは局所的な勾配ガイダンスであり、衝突回避やゴール到達を保証する経路計画器ではありません。壁の正面で止まる・複数壁に挟まれて停滞する場合があります。遠回りの経路選択は元の方策に依存します。

従来配置を使う `--pedestrian-scenario original` では、壁判定はロボットにだけ適用されます。壁が指定されている場合の既定 `oncoming` は、後述の歩行者と壁を統合した環境を使います。

## Python から利用

```python
from guidance import GuidanceConfig, WallCost, GuidedMSPIDPolicy, GuidedNCLQLPolicy

cost = WallCost(
    walls=[[[-2.5, 0.0], [2.5, 0.0]]],
    robot_radius=0.3,
    config=GuidanceConfig(strength=5.0, steps=20),
).to(device)

# policy は復元済みの MeanFlowPolicy / AnnealedLangevinDynamics
model = GuidedMSPIDPolicy(policy, cost)  # NC-LQLは GuidedNCLQLPolicy
# obs: 既存の (robot_obs, human_obs)。位置・角度は同じバッチ順で渡します。
action = model.sample(
    obs, shape=(batch_size, 2),
    robot_pos=world_positions,   # [B, 2] または共有 [1, 2]
    robot_theta=world_yaws,      # [B] または共有 [1]、ラジアン
)
```

テスト:

```bash
.venv/bin/python -m unittest discover -s guidance/tests -v
```

## 廊下環境

廊下の設定を2種類用意しています。両方とも世界座標の y 軸に沿った長さ12 mの廊下で、開始 `(0, -4)`、ゴール `(0, 4)` の既定設定が収まります。左右の壁に加えて y = ±6 m に端の壁を設け、外側へ回り込めない構成にしています。既存の評価ループで壁への接触を衝突終了として扱うため、ロボットの行動可能範囲が制限されます。

| 設定ファイル | 壁間の幅 | 半径0.3 mのロボット中心が通れる幅 | margin=0.2 mも確保できる中心の幅 |
| --- | --- | --- | --- |
| `guidance/walls.corridor.json` | 2.0 m | 1.4 m（−0.7 < x < 0.7） | 1.0 m |
| `guidance/walls.corridor.narrow.json` | 1.2 m | 0.6 m（−0.3 < x < 0.3） | 0.2 m |

接触は衝突です。安全マージンはガイダンス用のコストにのみ適用されます。

```bash
.venv/bin/python -m guidance.evaluate \
  --algorithm nclql --run-path wandb/nclql/1 \
  --walls guidance/walls.corridor.json \
  --episodes 10 --compare --strength 5 --steps 20 \
  --output-dir evaluations/corridor/nclql

.venv/bin/python -m guidance.evaluate \
  --algorithm mspid --run-path wandb/mspid_w-50/1 \
  --walls guidance/walls.corridor.json \
  --episodes 10 --compare --strength 5 --steps 20 \
  --output-dir evaluations/corridor/mspid
```

狭い廊下は `--walls guidance/walls.corridor.narrow.json` に置き換えてください。結果のPDFには廊下の壁とロボット軌跡を重ねて描きます。

幅や長さを変更する場合は、専用コマンドでJSONを生成できます。

```bash
.venv/bin/python -m guidance.corridor \
  --width 1.6 --length 12 \
  --output guidance/walls.corridor.custom.json
```

`--open-ends` を付けると左右2本の壁だけになります。壁間の幅はロボットの直径より大きく設定してください。安全距離も確保する場合は `width > 2 * (robot_radius + margin)` が目安です。開始・ゴールが廊下内に収まるよう、学習設定の `sim.circle_radius` に対して十分な長さを指定してください。長さ12 mは既定の `circle_radius=4` を想定しています。

壁を指定した場合の既定 `--pedestrian-scenario oncoming` では、歩行者の配置とORCAにも廊下の壁を適用します。


## 歩行者と壁を統合した ReWACS 環境

`rewacs_env.py` の `CorridorCrowdSim` が既存の `CrowdSim` を継承しています。ReWACS本体は変更していません。ロボットは `(0, -circle_radius)` から `(0, +circle_radius)` に進み、歩行者は廊下の +y 側から −y 側へ向かいます。初期位置・目的地は壁や他エージェントと重ならないよう配置します。狭い廊下に人数を詰め込みすぎた場合、配置回数に上限を設け、人数や幅の変更を案内するエラーを返します。

歩行者制御はReWACSと同じ中央集約ORCAです。すべての壁線分を `addObstacle` / `processObstacles` で登録し、歩行者が壁と他の歩行者・可視のロボットを考慮します。移動線分による追加チェックで、歩行者の数値誤差による壁の通り抜けも抑えます。ロボットと歩行者の衝突・報酬・時間切れは既存の `CrowdSim.step` を利用し、ロボットと壁の衝突判定を追加しています。対応する歩行者方策は `humans.policy=orca` です。

歩行者5人、対向配置、動画保存付きの例:

```bash
.venv/bin/python -m guidance.evaluate \
  --algorithm nclql --run-path wandb/nclql/1 \
  --walls guidance/walls.corridor.json \
  --pedestrian-scenario oncoming \
  --sim.human-num 5 --eval.episodes 10 \
  --compare --strength 5 --steps 20 \
  --eval.render --eval.render-type video --render-episodes 2 \
  --output-dir evaluations/corridor_oncoming/nclql
```

mspidでは `--algorithm mspid --run-path wandb/mspid_w-50/1` に置き換えてください。

| オプション | 意味 |
| --- | --- |
| `--pedestrian-scenario oncoming` | 既定。廊下内の対向配置と壁対応ORCA |
| `--pedestrian-scenario original` | 従来のReWACS配置。歩行者への壁制約はなし |
| `--human-num N` / `--sim.human-num N` | 歩行者数。省略時は保存済み設定。0人も可能 |
| `--episodes N` / `--eval.episodes N` | テストエピソード数 |
| `--render` / `--eval.render` | 動画または軌跡画像を保存 |
| `--render-type video` / `--eval.render-type video` | MP4動画を保存。ffmpegが必要 |
| `--render-type traj` / `--eval.render-type traj` | 歩行者と壁を含む軌跡PNGを保存 |
| `--render-episodes N` | 動画・`--render-type traj` の先頭Nエピソードだけ保存。省略時は全件 |
| `--save-trajectories` / `--eval.save-robot-trajs` | 全エピソードの軌跡JSON・CSV・PNGを保存。動画の本数制限から独立 |

`--compare` 指定時の動画は `<output-dir>/baseline/renders/0000.mp4` と `<output-dir>/guided/renders/0000.mp4` に保存します。`traj` の場合は同じ場所にPNGを保存します。既存の `env.render(mode, output_file)` と `FFMpegWriter(fps=10)` に合わせ、壁・ロボット・歩行者・時刻を描画します。ファイル保存時は非GUIのAgg描画を選択するため、macOSのGUIが使えない実行環境でも保存できます。

動画と全エピソードの軌跡を同時保存する例（NC-LQL・QSMも同じオプション）:

```bash
.venv/bin/python -m guidance.evaluate \
  --algorithm mspid --run-path wandb/mspid_w-50/1 \
  --guidance-mode tracking --pedestrian-scenario circle-crossing-tracking \
  --human-num 5 --episodes 10 --compare \
  --render --render-type video --render-episodes 2 \
  --save-trajectories --output-dir evaluations/tracking_with_trajectories
```

`<output-dir>/{baseline,guided}/trajectories/0000.{json,csv,png}` のように、0始まりのエピソード番号で保存します。動画の `renders/0000.mp4` と同じ番号が対応します。`--compare` 省略時は `guided` のみです。`--save-trajectories` は `--render` なしでも使え、`--render-episodes` に関係なく全件保存します。`--render --render-type traj` の場合は、描画対象エピソードのJSON・CSVも自動保存します。

JSONには開始時刻0から終了状態まで、各ステップの実時刻、ロボットと全歩行者のID・世界座標位置・速度・半径・向き・開始位置・各時点のゴール、壁、結果、追跡対象のインデックスを保存します。単位はm・s・radです。CSVは「1時刻×1エージェント」を1行とし、`frame,time_s,agent_type,id,px,py,vx,vy,radius,gx,gy,theta,start_x,start_y,is_target` を記録します。`seed` は評価開始時の乱数シードで、エピソードごとに再設定しません。既存の集約 `results.json` の軌跡配列は引き続き保存し、個別ファイル一覧を `trajectory_files` に追加します。

PNGはReWACSの `traj` を参考に、黒いロボット軌跡、HSV配色の歩行者軌跡、4ステップごとの輪郭円（終了時も表示）、4秒ごとと終了時の時刻を描画します。ロボットの開始点は黒い四角、歩行者の開始点は色付き丸、ゴールは星です。壁を黒線、追跡対象を太い輪郭で追加し、表示範囲を全軌跡・壁・ゴールに合わせます。追跡対象のゴールが途中で切り替わる場合は両方の星を表示し、歩行者の再スポーン前後を線で結びません。

`results.json` には歩行者軌跡 `human_trajectories`、歩行者と壁の最小クリアランス `min_human_wall_clearances`、壁との通り抜け防止処理が作動した回数 `human_wall_limited_steps`、保存ファイル一覧も記録します。非表示ロボットはReWACSと同様に歩行者の回避対象に含めません。狭い廊下ではすれ違いによる停滞や衝突が起こり得るため、成功率・衝突率・時間切れ率を比較してください。


動画中のエージェント描画はReWACSの `CrowdSim.render` に合わせています。ロボットは黒い塗りつぶしなしの円、開始点は黒い四角、ゴールは黒い星、歩行者はHSV配色の塗りつぶしなしの円です。進行方向の矢印、円の左上の歩行者番号、`Time:` 表示、`Robot / Goal` の凡例も踏襲しています。歩行者の開始点・ゴールはReWACSの動画の既定と同様に表示しません。表示範囲は廊下に合わせて拡大し、壁を黒線で追加しています。


## 指定した歩行者の追跡ガイダンス

`tracking.py` に対象歩行者だけの位置・速度から作る追従コストを追加しています。参考は `RL-Navigation_diffusion-guidance/QSM/guidance_models/score_matching_learner_accompy.py` と `diffusion_accompany_clean_test.py` です。参考実装の「対象から追従先を作り、予測行動と二乗誤差を取る」考え方を使い、世界座標での移動速度と追従距離を明示しました。参考コードの固定オフセットや座標変換をそのまま移植したものではありません。

NC-LQLではLangevin更新と最終行動補正、mspidでは生成後の行動補正に適用します。どちらも既存のチェックポイントがそのまま使えます。追跡対象を歩行者の観測から除外せず、対象・その他の歩行者との衝突判定も通常通り行います。

追跡対象以外は追従コストに入りません。他の歩行者の観測は学習済み方策へ渡し、その方策による通常の回避に任せます。追跡を強くしすぎると方策の回避行動より追従が優先される場合があり、他の歩行者との無衝突を保証するものではありません。

壁回避と追跡を併用し、歩行者0を1 m後方から追従する例:

```bash
.venv/bin/python -m guidance.evaluate \
  --algorithm nclql --run-path wandb/nclql/1 \
  --walls guidance/walls.corridor.json \
  --guidance-mode wall-tracking --target-id 0 \
  --pedestrian-scenario following --human-num 3 \
  --follow-distance 1.0 --tracking-strength 5 \
  --strength 5 --steps 20 --episodes 10 --compare \
  --render --render-type video --render-episodes 2 \
  --output-dir evaluations/tracking/nclql
```

mspidは `--algorithm mspid --run-path wandb/mspid_w-50/1` に置き換えてください。

| オプション | 既定値 | 意味 |
| --- | --- | --- |
| `--guidance-mode wall` | wall | これまで通り壁回避のみ |
| `--guidance-mode tracking` | — | 追跡のみ。壁は環境の衝突判定には残るが、壁回避コストは加えない |
| `--guidance-mode wall-tracking` | — | 壁回避と追跡を加算 |
| `--target-id` | 0 | 固定した歩行者リストの番号。0から人数−1まで。最も近い歩行者へ切り替える処理はない |
| `--tracking-strength` | 5.0 | 追跡コストの重み。`--strength` は壁コストの重み |
| `--follow-distance` | 1.0 | 対象との中心間の追従距離 [m]。両者の半径の和より大きくする |
| `--tracking-horizon` | 1.0 | 対象位置の誤差を速度に変換する時間 [s] |
| `--pedestrian-scenario following` | 追跡モード時の既定 | 対象だけ前方から+y方向へ進み、その他の歩行者は+y側から−y側へ進む |

壁を指定した場合、壁回避モードの配置は `oncoming` が既定です。`oncoming` / `original` を明示すれば、その配置のまま任意の歩行者を追跡できます。`following` の対象配置はガイダンスなしの比較でも共通で、歩行者の制御は壁対応ORCAのままです。

壁のない追跡専用環境でも `--walls` を省略できます。追跡モードは壁の有無にかかわらず `following` が既定です。明示する場合は以下のように指定します。

```bash
.venv/bin/python -m guidance.evaluate \
  --algorithm mspid --run-path wandb/mspid_w-50/1 \
  --guidance-mode tracking --pedestrian-scenario following \
  --target-id 0 --human-num 3 --episodes 10 --compare \
  --output-dir evaluations/tracking/free_space
```

### コストと評価

対象位置を `p_h`、対象の世界座標速度を `v_h`、ロボット位置を `p_r`、対象の進行方向を `e_h`、追従距離を `d`、追跡時間を `H` とすると、追従したい速度は `v_desired = v_h + (p_h - d * e_h - p_r) / H` です。対象が停止しているときは、ロボットから対象への方向を `e_h` に使います。追跡コストは `tracking_strength * ||v_robot_world(a) - v_desired||²` です。対象が移動していればその後方の位置を目指し、停止していれば一定距離で停止するよう補正します。

`wall-tracking` では `strength * C_wall + tracking_strength * C_tracking` を微分します。重み付きの合成勾配に `max_grad_norm` を適用し、行動上限・下限の範囲へクリップします。ネットワークの重みや勾配バッファは変更しません。`steps=0` または追跡のみで `tracking_strength=0` の場合、元のサンプラーに戻ります。

結果には `tracking_target_id`、エピソードごとの平均対象距離 `mean_target_distances`、設定距離との差のRMSE `target_distance_rmse` を追加しています。既存の成功率はロボット本来のゴールに到達した割合です。追跡の達成率ではないので、距離指標と衝突率も確認してください。

統合廊下環境の動画では対象番号に `*` を付け、同じ輪郭円のまま線を太くし、凡例に `Target N` を表示します。その他のReWACS準拠の形状・配色は維持します。従来ReWACSの `original` 配置では既存レンダラーを使うため、対象の強調表示はありません。

Pythonからは `TrackingGuidanceCost(walls, robot_radius, guidance_cfg, tracking_cfg, include_walls=True)` を既存の `GuidedNCLQLPolicy` / `GuidedMSPIDPolicy` に渡し、`sample` に `target_pos` と `target_velocity` を世界座標の `[B, 2]`（または共有 `[1, 2]`）で渡します。


`--walls` は任意です。省略時（または `{"walls": []}` のJSONを指定した場合）は壁のない環境になります。追跡モード (`tracking` / `wall-tracking`) では、壁の有無にかかわらず専用の `following` シナリオを自動選択します。壁回避モード (`wall`) は、壁ありなら `oncoming`、壁なしならガイダンスなしの `original` を選択します。`following` / `oncoming` を明示する場合も壁JSONは必須ではありません。従来の自由配置で追跡したい場合のみ `--pedestrian-scenario original` を指定してください。

`following` は指定した対象をロボットの正面・同じx座標・通常1.5 m前方に配置し、対象の目的地を+y方向に設定します。対象以外の歩行者は従来通り対向配置です。`--human-num` は対象を含む総人数で、最低1人必要です。`--target-id` が後ろの番号でも、その対象の初期位置を先に予約して他の歩行者との重複を防ぎます。壁がない場合の表示・生成範囲はロボット経路に合わせて設定しますが、その範囲には物理的な壁や移動制限はありません。壁なしでも動画の対象強調表示が利用できます。

## Circle crossingで近くの歩行者を追跡する実験

`--pedestrian-scenario circle-crossing-tracking` を明示すると、通常のReWACS `circle_crossing` を使い、指定対象だけをロボットの近くに配置します。これまでの `following`（対象だけ同方向、他は対向配置）とは別の実験シナリオです。

全員をまずReWACSの通常のcircle crossingで生成し、その後に指定対象だけを再配置します。**対象以外の歩行者の初期状態と目的地は通常生成のまま**です。対象は円周上に置き、ロボットのゴールを経由して、その先まで進む経路に設定します。対象以外の歩行者の目的地は通常通り円の反対側です。ロボットの開始位置・ゴールや、壁のない場合の歩行者プランナーも通常のReWACS設定を使います。

```bash
.venv/bin/python -m guidance.evaluate \
  --algorithm nclql --run-path wandb/nclql/1 \
  --guidance-mode tracking \
  --pedestrian-scenario circle-crossing-tracking \
  --target-id 0 --human-num 5 \
  --follow-distance 1.0 --tracking-strength 5 --steps 20 \
  --episodes 10 --compare \
  --render --render-type video --render-episodes 2 \
  --output-dir evaluations/circle_crossing_tracking/nclql
```

mspidは `--algorithm mspid --run-path wandb/mspid_w-50/1` に置き換えてください。壁の入力は不要です。

対象は、ロボットの円周上の位置から左右両方向を距離の小さい順に探索し、ロボット・他の歩行者・それぞれの目的地と初期位置が重ならない位置に配置します。対象の経由地点だけは、意図的にロボットのゴールと共有します。既定の最小中心間距離は `robot_radius + target_radius + discomfort_dist + 0.05 m` です。半径各0.3 m、discomfort_dist=0.2 mなら約0.85 mになります。他の歩行者の位置によっては、それより離れた場所を選びます。探索は有限分割なので、厳密な連続最適化ではなく、最も近い有効候補を採用します。

距離を少し広げる場合は、例えば `--target-spawn-distance 1.2` を追加してください。これは**初期距離の下限**で、物理的に必要な安全距離がこれより大きい場合や、他の歩行者が近くにいる場合は、さらに遠い候補を使います。`--follow-distance` は移動中の目標追従距離であり、初期配置の指定とは別です。

`--compare` では、対象を近くに配置する処理をガイダンスなしにも同様に適用します。ReWACSのテストケースごとのシードで配置を再現し、`results.json` の `baseline.initial_conditions` と `guided.initial_conditions` にロボット・全歩行者の初期位置、目的地、対象ID、実際の初期対象距離を保存します。これらの値が一致することで比較条件を確認できます。

追跡距離の平均・RMSE、衝突率、ゴール到達率はこれまで通り保存します。ゴール到達率はロボット本来のゴールに対する指標です。元の方策のゴールへ進む傾向と追跡ガイダンスが競合する場合があるため、対象距離と動画も合わせて確認してください。対象との衝突も、他の歩行者との衝突と同じく終了条件に含めます。

動画では対象の番号に `*` を付け、輪郭を太くして表示します。`--walls` を指定することもできますが、通常の円周配置と各エージェントの開始・目的地が壁と重ならないシーンを使ってください。壁ありでは歩行者にも壁対応ORCAを使い、壁回避ガイダンスも併用する場合は `--guidance-mode wall-tracking` を指定します。


### 対象がロボットのゴールを通過する経路

`circle-crossing-tracking` の対象経路は「近くの円周上の初期位置 → ロボットのゴール → ゴールの先の最終目的地」です。最終目的地だけを変更するとロボットのゴールを斜めに通り過ぎてしまうため、ロボットのゴールを明示的な経由地点にしています。そのゴール領域（ロボット半径以内）に到達すると、対象の目的地を先の点へ切り替えます。他の歩行者は通常のcircle crossingを続けます。

ゴールより先へ進む距離は `--target-goal-extension` [m] で指定できます。省略時は `max(1.5, follow_distance + 0.5)` mです。追従距離が1 mなら1.5 m先まで進み、対象を追いながらロボットもゴール領域へ入れる余裕を設けます。

```bash
.venv/bin/python -m guidance.evaluate \
  --algorithm nclql --run-path wandb/nclql/1 \
  --guidance-mode tracking \
  --pedestrian-scenario circle-crossing-tracking \
  --target-id 0 --human-num 5 \
  --follow-distance 1.0 --target-goal-extension 1.5 \
  --tracking-strength 5 --steps 20 \
  --episodes 10 --compare --render --render-episodes 2 \
  --output-dir evaluations/circle_tracking_goal_passage/nclql
```

`--compare` の両条件でこの経路を共通に使います。`initial_conditions[].target_route` に経由地点・最終目的地・延長距離を保存し、エピソードごとの `target_passed_robot_goal` には対象がゴール領域に到達して先の目的地へ切り替わったかを記録します。ReWACSの `nonstop_human` が有効でも、対象は経由地点で再スポーンせず、その先へ進み、最終目的地で停止します。背景の歩行者の再生成は既存の設定に従います。

この経路はロボットがゴールする余地を作るための設定であり、ORCAの他者回避による寄り道や衝突、時間切れをなくすものではありません。対象の経路通過フラグ、追従距離、ロボットのゴール到達率を合わせて確認してください。このオプションは `circle-crossing-tracking` 用です。


## 追跡対象との距離評価

追跡評価では従来のナビゲーション指標に加え、**同じ時刻の世界座標**でロボットと指定対象の距離を計算します。新たなオプションなしで、ガイダンスあり・なしの両方に同じ定義を適用します。追跡対象以外の歩行者はこの距離集計に入れず、通常の衝突率などで評価します。

中心間距離は `d(t) = ||p_robot(t) - p_target(t)||` [m]、表面間距離は `c(t) = d(t) - robot_radius - target_radius` [m] です。半径各0.3 m、中心間距離1 mなら表面間距離は0.4 mになります。負の表面間距離は身体の重なりを表します。

### 指標

| JSONの指標名 | 意味 |
| --- | --- |
| `mean_center_distance_m` | 中心間距離の時間平均 [m] |
| `mean_surface_clearance_m` | 半径を差し引いた表面間距離の時間平均 [m] |
| `distance_mae_m` | `abs(d(t) - follow_distance)` の時間平均 [m] |
| `distance_rmse_m` | `sqrt(時間平均((d(t) - follow_distance)^2))` [m]。追従距離の主な誤差指標 |
| `min_center_distance_m` / `min_surface_clearance_m` | ステップ途中も含む最接近距離 [m] |
| `within_distance_band_ratio` | 目標距離±許容幅にいた時間割合（0〜1） |
| `safe_tracking_ratio` | 上記の距離帯かつ表面間の安全距離も確保できた時間割合（0〜1） |
| `unsafe_proximity_ratio` | 表面間距離が安全距離未満だった時間割合（0〜1） |
| `too_far_ratio` | 目標距離＋許容幅より遠かった時間割合（0〜1） |
| `overlap_time_ratio` | 表面間距離が負だった時間割合（0〜1） |
| `following_position_rmse_m` | 対象の実際の進行方向に対して、目標距離だけ後方の位置からのずれのRMSE [m] |
| `observed_time_s` / `elapsed_time_s` | 有効な観測時間／終了までの時間 [s] |

距離が近いだけでは、対象に近づきすぎたり横に並んだりしていても良い評価になってしまいます。そのため主に **距離RMSE・安全に追跡できた時間割合・衝突率・ゴール到達率**を併せて確認する構成です。後方位置のRMSEは、同じ距離でも対象の横や前にいる状態を区別する補助指標です。対象が停止している区間では、後方位置の誤差は距離誤差に戻します。

### 時間・ステップ途中の扱い

ReWACSの各ステップ内は、開始・終了位置を結ぶ等速移動として扱います。両者の相対移動から距離の時間積分、距離帯を出入りした時刻、最接近距離を求めるため、記録点の単純平均や「条件を満たしたフレーム数」には依存しません。ステップの始めと終わりだけ離れていても、途中で接触した場合は最小クリアランスに反映します。開始直後・終了直前も含め、ウォームアップの除外は行いません。

対象の再スポーンによる瞬間移動区間は移動として補間せず、集計から除外します。`excluded_intervals` と `observation_coverage` に除外数と有効時間割合を保存します。通常の `following` や再スポーンを抑制した `circle-crossing-tracking` では、原則として全区間が有効です。

### 保存と集計

- `results.json`: 各条件の `tracking_metrics.episodes` にエピソード別指標、`summary` に全体統計、`by_outcome` に成功・衝突・時間切れ別の統計を保存します。
- `tracking_summary.csv`: ガイダンス有無の全体比較。従来の成功率・衝突率も同じ行に保存します。
- `tracking_episodes.csv`: 条件・エピソード・終了理由・距離指標を1行ずつ保存します。
- `tracking_distances.png`: 最初の最大6ケースについて、時間に対する中心間距離と目標距離帯を描画します。各曲線は実際の終了時刻まで表示します。
- `tracking_distance_traces`: `results.json` 内に時刻・中心間距離・表面間距離・距離誤差・有効区間フラグを保存します。

主集計の `summary.episode_mean` / `episode_std` は各エピソードを等重みで集計します。別途 `summary.pooled_time` に全観測時間で重み付けした指標を保存します。プールしたRMSEは各RMSEの平均ではなく、二乗誤差を時間で合算してから平方根を取ります。`pooled_time.min_surface_clearance_m` は全エピソードの最小値です。

衝突で早く終わった試行の距離誤差が小さくても、追跡成功とはみなしません。未観測の残り時間を補完せず、観測時間・終了理由・条件別の衝突率と合わせて示します。成功試行だけの集計と、全試行の集計の両方を参照できます。従来の `mean_target_distances` / `target_distance_rmse` も残していますが、今後の値は新しい時間積分によるエピソード指標と一致します。

距離帯の許容幅と安全距離は、以下で変更できます。省略時は許容幅0.2 m、安全距離は保存設定の `reward.discomfort_dist`（通常0.2 m）です。

```bash
# これまでの追跡実験コマンドに必要に応じて追加
--tracking-distance-tolerance 0.2 --tracking-safe-clearance 0.2
```

例えば `follow_distance=1.0`、許容幅0.2 mなら中心間距離0.8〜1.2 mが距離帯です。`safe_tracking_ratio` には、さらに表面間距離が安全距離以上という条件を課します。計算方法の識別子は `piecewise_linear_world_coordinates_v1` として保存します。


## QSMでガイダンスを実行する

`--algorithm qsm` で、現在の `run_qsm_socialnav.py` が保存したQSMチェックポイントを利用できます。NC-LQL・mspidと同じ壁回避、追跡、両者の併用、ガイダンス有無の比較、動画保存、距離指標の集計・CSV・グラフ出力に対応しています。既存のQSM学習コードや `DiffusionActor` 本体は変更せず、`qsm_policy.py` の `GuidedQSMPolicy` で推論を包んでいます。

circle crossingで近くの対象を追跡し、ガイダンスなしと比較する例:

```bash
.venv/bin/python -m guidance.evaluate \
  --algorithm qsm --run-path wandb/qsm/1 \
  --guidance-mode tracking \
  --pedestrian-scenario circle-crossing-tracking \
  --target-id 0 --human-num 5 \
  --follow-distance 1.0 --target-goal-extension 1.5 \
  --tracking-strength 5 --steps 20 --qsm-guide-steps 1 \
  --episodes 10 --compare \
  --render --render-episodes 2 \
  --output-dir evaluations/circle_crossing_tracking/qsm
```

廊下の壁回避のみの例:

```bash
.venv/bin/python -m guidance.evaluate \
  --algorithm qsm --run-path wandb/qsm/1 \
  --guidance-mode wall --walls guidance/walls.corridor.json \
  --human-num 3 --strength 5 --steps 20 \
  --episodes 10 --compare \
  --output-dir evaluations/corridor/qsm
```

壁と追跡を併用する場合は `--guidance-mode wall-tracking --walls guidance/walls.corridor.json` を指定してください。配置の既定は他手法と同じで、追跡なら `following`、壁回避なら `oncoming`、`circle-crossing-tracking` は明示指定です。壁入力は任意です。

### QSMの補正位置と設定

各逆拡散ステップで既存ネットワークからクリーン行動 `x0` を予測し、その行動に対する壁・追跡コストの勾配で補正します。補正した `x0` と現在の拡散状態 `xt` から既存の `q_posterior` を使って次の状態を生成します。最後にも、他手法と共通の行動補正を行います。

勾配計算はクリーン行動空間で行い、推論用ネットワークは `no_grad` で評価します。モデルの重み・勾配バッファは更新しません。予測行動と最終行動はチェックポイントに対応する行動範囲へクリップします。

| オプション | 既定値 | 意味 |
| --- | --- | --- |
| `--qsm-guide-steps` | 1 | 各逆拡散ステップ内で予測行動を補正する回数 |
| `--qsm-guide-steps 0` | — | 既存QSMで生成してから、最終行動だけを補正 |
| `--steps` | 10 | 最終行動の補正回数。0ならガイダンス全体を無効化 |
| `--step-size` | 0.1 | 逆拡散中と最終行動補正の更新幅 |

壁強度 `--strength`、追跡強度 `--tracking-strength`、追従距離などの意味は共通です。逆拡散中と最終行動で補正回数が異なるため、他手法と同じ強度でも行動への影響が同じになるとは限りません。距離指標・衝突率で比較してください。

QSMの学習済み重みと拡散スケジュールのバッファはpthから復元し、`n_timesteps`、`beta_schedule`、`clip_denoised`、`random_sample`、`sampling_noise_scale` などの設定は既存のチェックポイント読込処理に従います。ガイダンスが無効の場合は元の `policy.sample` を直接呼び、同じ乱数状態で出力と乱数消費が一致します。

この読込経路の対象は現在のSocialNav QSMの `actor_state_dict` と学習設定を含むチェックポイントです。`RL-Navigation_diffusion-guidance` の旧ネットワーク構造のpthを直接読み込む形式ではありません。
