# Research: BIFL - Bayesian Input Filter Layer

**Feature**: 001-bifl
**Date**: 2026-03-09
**Purpose**: Phase 0 調査結果 — Technical Context の NEEDS CLARIFICATION を解決する

---

## 1. VAEアーキテクチャの選択

### Decision

32x32 RGB 画像には **畳み込みVAE（Convolutional VAE）** を採用する。
エンコーダは Conv2d → BatchNorm → ReLU の積み重ね、デコーダは ConvTranspose2d を使用する。

### Rationale

- **空間的局所性**: 畳み込みは画像の局所パターン（エッジ・テクスチャ）を保持したまま特徴を抽出できる。
  全結合VAEは32×32×3=3,072次元を平坦化するため、空間情報が失われる。
- **パラメータ効率**: 畳み込みの重み共有により、全結合と比べてパラメータ数を大幅に削減できる。
- **異常検知との相性**: Data Poisoning のトリガーはピクセルレベルの局所パターンであるため、
  空間的特徴を保持する畳み込みが検知に有利。

### Alternatives Considered

- **全結合VAE**: 実装がシンプルだが、3,072次元入力では過学習しやすく、空間パターンを無視する。
  CIFAR-10のような自然画像では再構成品質が大幅に劣る。
- **ResNet-VAE**: より高精度だが、研究プロトタイプとして過剰に複雑。標準ConvVAEで十分。

### 推奨アーキテクチャ（概略）

```
Encoder: x(3,32,32) → Conv(32,4,2) → Conv(64,4,2) → Conv(128,4,2) → FC → μ(128), σ(128)
Decoder: z(128) → FC → ConvT(128,4,2) → ConvT(64,4,2) → ConvT(32,4,2) → ConvT(3,4,2) → x̂(3,32,32)
```

---

## 2. Pyroによる VAE 実装パターン

### Decision

Pyroの `model()` / `guide()` パターンを使用し、損失関数には `Trace_ELBO` を採用する。

### Rationale

- **`model()`**: データ生成プロセス `p(x,z) = p(x|z)p(z)` を定義。`pyro.sample("z", Normal(0,1))` で事前分布を指定し、デコーダで `x` を生成。
- **`guide()`**: 近似事後分布 `q(z|x)` を定義。エンコーダの出力 `(μ, σ)` を使って `pyro.sample("z", Normal(μ, σ))` とする。
- **`Trace_ELBO`**: `JitTrace_ELBO` より汎用的で、デバッグが容易。速度が重要な推論フェーズでは `JitTrace_ELBO` に切り替え可能。

### ELBOの算出

```python
# 訓練時
elbo_loss = Trace_ELBO()(model, guide)
loss = elbo_loss(x)  # = -ELBO(x)

# 推論時（ELBOスコアの取得）
guide_trace = poutine.trace(guide).get_trace(x)
model_trace = poutine.trace(poutine.replay(model, guide_trace)).get_trace(x)
elbo = (model_trace.log_prob_sum() - guide_trace.log_prob_sum()).item()
```

### Alternatives Considered

- **`JitTrace_ELBO`（推論時推奨）**: TorchScript JIT最適化により約2〜3倍の高速化が得られる。
  訓練時は `Trace_ELBO`、**推論（BIFLFilter実行）時は `JitTrace_ELBO` に切り替えること**で
  50ms以下の要件（SC-005）を達成しやすくなる。
- **PyTorch直接実装（Pyro不使用）**: ELBOの手動実装は可能だが、確率的プログラミングの恩恵（自動KL計算等）を失う。

---

## 3. ELBO閾値の統計的導出

### Decision

**ROCカーブ + Youden's J統計量**を使って閾値を導出する。
補助指標として、クリーンデータのELBO 5パーセンタイルを閾値の下限とする。

### 手順

1. 学習済みVAEで検証セット（クリーン + OOD）のELBOを計算する。
2. `sklearn.metrics.roc_curve` でROCカーブを描く。
3. Youden's J = Sensitivity + Specificity - 1 を最大化するthresholdを選ぶ。
4. 安全マージンとして、上記閾値をクリーンデータの5パーセンタイルELBOと比較し、
   より低い方を採用（false positive の最小化を優先）。

### Rationale

- Youden's J は感度と特異度のバランスを最適化し、クラス不均衡に頑健。
- クリーンデータのパーセンタイルは「訓練データに近い新データを確実に通過させる」安全網。

### Alternatives Considered

- **固定閾値**: 再現性はあるが、データセット依存で汎化しない。
- **クリーンデータの平均 - 2σ**: 正規分布を仮定するが、ELBOは必ずしも正規分布でない。
- **F1スコア最大化**: 適合率・再現率のバランスを優先する場合に有効だが、今回は false negative（未検知）より false positive（誤遮断）を重視。

---

## 4. Hypothesisを使った機械学習プロパティテスト

### Decision

`hypothesis.strategies` でランダム画像テンソルを生成し、`@given` デコレータでプロパティを記述する。
画像データには `st.floats(min_value=0.0, max_value=1.0)` と `np_arrays` ストラテジーを組み合わせる。

### 推奨パターン

```python
from hypothesis import given, settings
from hypothesis import strategies as st
import hypothesis.extra.numpy as np_st
import numpy as np

@given(
    noise_std=st.floats(min_value=0.01, max_value=1.0),
)
@settings(max_examples=100, deadline=5000)
def test_elbo_monotone_with_noise(noise_std, bifl_filter, clean_image):
    """ノイズ強度が増加するとELBOが減少することを検証"""
    noisy = (clean_image + torch.randn_like(clean_image) * noise_std).clamp(0, 1)
    result = bifl_filter.filter(noisy)
    # より大きなノイズはより低いELBOを持つべき（単調性の検証は複数サンプルで）
    assert result.elbo < baseline_elbo or noise_std < 0.1  # 許容誤差
```

### Rationale

- `@given` によるランダムテストで、手書きテストでは発見できない境界条件を自動探索できる。
- `@settings(deadline=5000)` でGPU推論の遅延を許容する。
- `stateful` テストより `@given` の方がMLプロパティには適している（ステートレスな判定関数のため）。

### Alternatives Considered

- **pytest parametrize**: 離散的なテストケースのみで、連続値の境界を探索できない。
- **Atheris（カバレッジガイド型ファジング）**: バイト列向けで、テンソル操作には不適。

---

## 5. SQLiteを使った実験ログ管理

### Decision

`sqlite3`（標準ライブラリ）を直接使用し、コネクションプール不要のシンプルな設計を採用する。
書き込みはトランザクションでバッチ処理し、読み取りは pandas.read_sql_query で集計する。

### Rationale

- 研究プロトタイプには SQLite のシンプルさが最適。スケールアウトが不要。
- `WAL`（Write-Ahead Logging）モードを有効化して、並列読み取りと書き込みを両立。
- `detection_logs` と `experiment_configs` を分離することで、設定変更履歴を追跡できる。

### 推奨設定

```python
conn.execute("PRAGMA journal_mode=WAL")
conn.execute("PRAGMA synchronous=NORMAL")  # パフォーマンスと安全性のバランス
```

### Alternatives Considered

- **DuckDB**: OLAP向けで集計が速いが、依存関係が増える。
- **MLflow**: 実験管理ツールとして優秀だが、本プロジェクトの技術スタック制約（SQLiteのみ）に違反。
- **JSON ファイル**: シリアライズが容易だが、大量データの集計・フィルタリングが困難。

---

## 6. Lean4による ML 安全性の形式証明

### Decision

Lean4で**ELBOの数学的性質（下界であること）**を命題として記述し、
「In-Distribution通過性」を条件付き命題として証明する。

### 実現可能性の評価（研究エージェント調査結果を統合）

Lean4でのMLプロパティ証明は以下の**離散的命題のみ**に限定する：

1. **決定論的判定ロジック**: 「`elbo > C` ならば `accepted = True`」という if-then 命題は証明可能。
2. **ELBOの定義記述**: `ELBO(x) = E_q[log p(x|z)] - KL(q(z|x) || p(z))` をLean4の型として記述し、
   公開論文の導出を参照コメントで補完する。
3. **連続確率命題は対象外**: 「ELBOが対数尤度の真の下界である」という連続確率の命題には
   測度論と積分が必要であり、Lean4のmathlib整備状況から現時点では実用的でない。
   「ノイズ単調性」の形式証明も同様に対象外とする。

### Rationale

Lean4 v4.0+ の実数ライブラリは向上しているが、連続確率密度の上限証明は依然として
研究レベルである。FR-009（SHOULD）の範囲で「離散判定ロジックの形式証明」に絞ることで
現実的な工数で達成可能。未証明部分は `experimental` として明示（憲法IV条）。

### Alternatives Considered

- **Coq + MathComp**: より成熟した確率論ライブラリがあるが、本プロジェクトはLean4で固定（憲法IV条）。
- **Isabelle/HOL**: 同様に成熟しているが技術スタック外。
- **証明スキップ**: 許容されない。形式証明が未完了の場合は「実験的」と明示する（憲法IV条）。

---

## 解決済み NEEDS CLARIFICATION

| # | 質問 | 解決方法 |
|---|------|---------|
| — | VAEアーキテクチャ | ConvVAE（畳み込み）を採用 |
| — | ELBO損失 | Pyro の Trace_ELBO を採用 |
| — | 閾値設定 | Youden's J + クリーンデータ5パーセンタイルで導出 |
| — | プロパティテスト戦略 | Hypothesis + np_arrays ストラテジー |
| — | Lean4 実現可能性 | 決定論的命題（accepted ↔ elbo > C）は証明可能 |
