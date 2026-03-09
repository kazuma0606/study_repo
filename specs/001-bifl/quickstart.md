# Quickstart: BIFL - Bayesian Input Filter Layer

**Feature**: 001-bifl
**Date**: 2026-03-09

このガイドはBIFLの動作確認を最短で行うためのスクリプトです。
実装完了後にこの手順が全て通ることを検証してください。

---

## 前提条件

- Python 3.11+
- CUDA対応GPU（NVIDIA RTX 5070推奨） または CPU（遅いが動作可能）
- 必要パッケージのインストール済み

```bash
pip install torch torchvision pyro-ppl hypothesis pytest pyyaml
```

---

## Step 1: VAEモデルの学習

```bash
# CIFAR-10 dog/cat でVAEを学習（初回は ~30分、GPU使用時）
python src/bifl/train.py \
  --dataset cifar10_dogcat \
  --epochs 50 \
  --latent-dim 128 \
  --output models/vae_cifar_dogcat.pt
```

**期待する出力**:
```
Epoch 50/50 | ELBO: -1234.56 | Recon: -1100.23 | KL: 134.33
Model saved to models/vae_cifar_dogcat.pt
```

---

## Step 2: 設定ファイルの作成

```bash
cp config/experiment.example.yaml config/experiment.yaml
```

`config/experiment.yaml` の内容:

```yaml
run_id: "quickstart-001"
elbo_threshold: -1500.0   # Step 3で調整する
model_path: "models/vae_cifar_dogcat.pt"
db_path: "data/detection.db"
latent_dim: 128
device: "cuda"
batch_size: 64
```

---

## Step 3: 閾値の統計的導出

```bash
# 検証データでELBO分布を計算し、推奨閾値を出力する
python src/bifl/calibrate.py \
  --model models/vae_cifar_dogcat.pt \
  --clean-dataset cifar10_dogcat_val \
  --ood-dataset mnist_val \
  --config config/experiment.yaml
```

**期待する出力**:
```
Clean ELBO: mean=-1234.56, std=45.23
OOD ELBO:   mean=-2567.89, std=89.12
Recommended threshold: -1800.0 (clean_pass_rate=97.2%, ood_block_rate=95.8%)
config/experiment.yaml updated with threshold=-1800.0
```

---

## Step 4: フィルタの動作確認（単体）

```bash
python -c "
from bifl.filter import BIFLFilter
import torchvision

filter = BIFLFilter.from_config_file('config/experiment.yaml')

# クリーンデータのテスト
clean_img = torchvision.datasets.CIFAR10('./data', train=False)[0][0]  # dog画像
result = filter.filter(clean_img)
print(f'Clean: accepted={result.accepted}, elbo={result.elbo:.2f}')
assert result.accepted, 'FAIL: clean image was rejected!'

print('Step 4 PASSED')
"
```

**期待する出力**:
```
Clean: accepted=True, elbo=-1245.67
Step 4 PASSED
```

---

## Step 5: OOD遮断の確認

```bash
python -c "
from bifl.filter import BIFLFilter
import torchvision, torch

filter = BIFLFilter.from_config_file('config/experiment.yaml')

# MNIST（OOD）のテスト
mnist_img = torchvision.datasets.MNIST('./data', train=False)[0][0]
mnist_rgb = mnist_img.repeat(3, 1, 1)                    # グレースケール→RGB
mnist_resized = torch.nn.functional.interpolate(          # 28x28→32x32
    mnist_rgb.unsqueeze(0), size=32).squeeze(0)

result = filter.filter(mnist_resized)
print(f'MNIST: accepted={result.accepted}, elbo={result.elbo:.2f}')
assert not result.accepted, 'FAIL: OOD image was not rejected!'

print('Step 5 PASSED')
"
```

**期待する出力**:
```
MNIST: accepted=False, elbo=-2589.34
BLOCKED: ELBO=-2589.34 (threshold=-1800.0)
Step 5 PASSED
```

---

## Step 6: プロパティテストの実行

```bash
# 4つの必須プロパティを Hypothesis で検証
pytest tests/properties/ -v --hypothesis-seed=42
```

**期待する出力**:
```
tests/properties/test_in_distribution.py::test_clean_pass_rate PASSED
tests/properties/test_ood_blocking.py::test_mnist_blocked PASSED
tests/properties/test_noise_monotonicity.py::test_elbo_monotone_decreasing PASSED
tests/properties/test_trigger_sensitivity.py::test_trigger_lowers_elbo PASSED

4 passed in 45.23s
```

---

## Step 7: SQLiteログの確認

```bash
python -c "
import sqlite3
conn = sqlite3.connect('data/detection.db')
rows = conn.execute('''
    SELECT sample_source,
           COUNT(*) as total,
           SUM(accepted) as passed,
           AVG(elbo) as avg_elbo
    FROM detection_logs
    WHERE run_id='quickstart-001'
    GROUP BY sample_source
''').fetchall()
for r in rows:
    print(f'{r[0]:20s} total={r[1]:4d} passed={r[2]:4d} avg_elbo={r[3]:.2f}')
"
```

**期待する出力**:
```
cifar10_dog          total= 100 passed= 97 avg_elbo=-1245.67
cifar10_cat          total= 100 passed= 96 avg_elbo=-1267.34
mnist                total= 100 passed=  4 avg_elbo=-2589.12
```

---

## 検証基準（全 Step が通れば実装完了）

| Step | 検証内容 | 成功基準 |
|------|---------|---------|
| 1 | VAE学習完了 | モデルファイルが生成される |
| 2 | 設定ファイル | threshold が数値として設定される |
| 3 | 閾値導出 | clean_pass_rate ≥ 95%, ood_block_rate ≥ 90% |
| 4 | クリーン通過 | assert result.accepted が成功 |
| 5 | OOD遮断 | assert not result.accepted が成功 |
| 6 | PtDD | 4プロパティ全て PASSED |
| 7 | ログ確認 | SQLiteに全判定が記録されている |
