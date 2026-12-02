# RL-Navigation_diffusion-guidance

学習済みモデルの評価・応用コードです。

## 事前準備

```bash
mkdir diffusion
```

※ モデル・動画の保存先として使用されます

## 実行方法

### 歩行者追従

```bash
sh eval_guide_accompany.sh
```

### 壁回避

```bash
sh eval_guide_wall.sh
```

### 多峰性評価

```bash
sh eval_multi.sh
```

## 注意

- 環境（壁配置・歩行者）が学習時と異なります
- 各 `.sh` ファイル内のモデルパスを確認してください
