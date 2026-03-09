# Contract: BIFL Filter Python API

**Feature**: 001-bifl
**Date**: 2026-03-09
**Type**: Python Library API Contract

---

## Overview

BIFLFilterは単一の公開インターフェースを持つPythonクラスとして提供される。
後段モデルはこのクラスをインポートして使用する。

---

## Public Interface

### `BIFLFilter` クラス

```python
class BIFLFilter:
    """
    Bayesian Input Filter Layer.
    入力画像がクリーンデータ分布に属するかをELBOで判定するフィルタ。
    """

    def __init__(self, config: ExperimentConfig) -> None:
        """
        フィルタを初期化する。

        Args:
            config: ExperimentConfig — 実験設定オブジェクト

        Raises:
            FileNotFoundError: config.model_path が存在しない場合
            ValueError: config.elbo_threshold が未設定の場合
            RuntimeError: CUDAデバイス要求時にGPUが利用不可の場合
        """
        ...

    def filter(self, image: torch.Tensor) -> FilterResult:
        """
        単一画像を評価して判定結果を返す。

        Args:
            image: torch.Tensor — shape (3, 32, 32), 値域 [0, 1]

        Returns:
            FilterResult — 判定結果オブジェクト（accepted, elbo, 等）

        Raises:
            ValueError: image の shape が (3, 32, 32) でない場合
            RuntimeError: モデルが loaded 状態でない場合

        Side effects:
            - FilterResult を DetectionLog として SQLite に書き込む
            - accepted=False の場合、標準エラー出力にアラートを出力する
        """
        ...

    def filter_batch(
        self,
        images: torch.Tensor,
        sources: list[str] | None = None
    ) -> list[FilterResult]:
        """
        バッチ画像を評価する。

        Args:
            images: torch.Tensor — shape (N, 3, 32, 32), 値域 [0, 1]
            sources: list[str] | None — 各画像のソース識別子。省略時は "unknown"

        Returns:
            list[FilterResult] — N件の判定結果リスト

        Side effects:
            - 全結果を SQLite に一括書き込み（トランザクション）
        """
        ...

    @classmethod
    def from_config_file(cls, path: str) -> "BIFLFilter":
        """
        設定ファイル（YAML/TOML）からフィルタを初期化するファクトリメソッド。

        Args:
            path: str — 設定ファイルのパス

        Returns:
            BIFLFilter — 初期化済みフィルタ
        """
        ...
```

---

## `FilterResult` データクラス

```python
@dataclass(frozen=True)
class FilterResult:
    accepted: bool          # True = 通過, False = 遮断
    elbo: float             # ELBO値（高いほどクリーンデータに近い）
    reconstruction_err: float  # -E[log p(x|z)]
    kl_divergence: float    # KL(q(z|x) || p(z))
    elapsed_ms: float       # 処理時間（ミリ秒）
    sample_source: str      # 入力ソース識別子
```

---

## `ExperimentConfig` データクラス

```python
@dataclass
class ExperimentConfig:
    elbo_threshold: float          # 必須: ELBO判定閾値
    model_path: str                # 必須: 学習済みモデルパス
    db_path: str                   # 必須: SQLiteDBパス
    run_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    latent_dim: int = 128
    device: str = "cuda"           # "cuda" or "cpu"
    batch_size: int = 64
```

---

## 動作保証（プロパティ）

以下のプロパティは Hypothesis によるテストで検証される。
実装はこれらの不変条件を常に満たさなければならない。

| # | プロパティ | 検証方法 |
|---|-----------|---------|
| P1 | `filter(x).accepted == (filter(x).elbo > config.elbo_threshold)` | 任意の入力に対して成立 |
| P2 | `filter(x).elbo == -(filter(x).reconstruction_err + filter(x).kl_divergence)` | 符号規約の一貫性 |
| P3 | SQLiteに記録されたレコード数は `filter()` 呼び出し回数と等しい | 観測可能性 |

---

## エラーコード

| 例外クラス | 発生条件 |
|-----------|---------|
| `ValueError` | 入力テンソルの shape 不正、threshold 未設定 |
| `FileNotFoundError` | model_path が存在しない |
| `RuntimeError` | GPUが要求されたが利用不可、モデル未ロード |
| `StorageError` | SQLite書き込み失敗（独自例外） |

---

## 使用例（参考）

```python
# 設定ファイルからフィルタを初期化
filter = BIFLFilter.from_config_file("config/experiment.yaml")

# 単一画像の判定
image = torchvision.transforms.ToTensor()(pil_image)  # (3, 32, 32)
result = filter.filter(image)

if result.accepted:
    prediction = downstream_model(image)
else:
    print(f"BLOCKED: ELBO={result.elbo:.4f} (threshold={config.elbo_threshold})")

# バッチ判定
results = filter.filter_batch(image_batch, sources=["cifar10_dog"] * 64)
pass_rate = sum(r.accepted for r in results) / len(results)
```
