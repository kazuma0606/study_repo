# Data Model: BIFL - Bayesian Input Filter Layer

**Feature**: 001-bifl
**Date**: 2026-03-09

---

## Entities

### 1. VAEModel（変分オートエンコーダモデル）

学習済みのベイズ生成モデル。入力画像の潜在表現を学習し、ELBOを算出する。

| フィールド | 型 | 説明 |
|-----------|-----|------|
| encoder | nn.Module | 入力画像 → 潜在変数 μ, σ のマッピング |
| decoder | nn.Module | 潜在変数 z → 再構成画像のマッピング |
| latent_dim | int | 潜在空間の次元数（デフォルト: 128） |
| input_channels | int | 入力チャンネル数（RGB: 3） |
| input_size | int | 入力画像の一辺サイズ（32） |

**状態遷移**:
- `untrained` → `training` → `trained`（学習完了）
- `trained` 状態でのみ `compute_elbo()` が呼び出し可能

**バリデーション**:
- `latent_dim` は 16 以上でなければならない
- `input_size` は 32 に固定（前処理で正規化済み前提）

---

### 2. BIFLFilter（入力フィルタ）

VAEModelをラップし、閾値判定・ログ記録・アラート発報を担うメインコンポーネント。

| フィールド | 型 | 説明 |
|-----------|-----|------|
| vae | VAEModel | 学習済みVAEモデル |
| threshold | float | ELBO判定閾値（C）。外部設定から読み込む |
| storage | DetectionStorage | SQLiteログ管理コンポーネント |
| run_id | str | 実験識別子（UUID） |
| device | str | 実行デバイス（"cuda" or "cpu"） |

**メソッドシグネチャ（概念レベル）**:
- `filter(image) -> FilterResult` — 1枚の画像を評価して判定結果を返す
- `filter_batch(images) -> list[FilterResult]` — バッチ処理版

**バリデーション**:
- `threshold` はハードコード禁止。設定ファイルまたは環境変数から読み込む
- `run_id` は実験開始時に生成し、セッション中変更不可

---

### 3. FilterResult（判定結果）

BIFLFilterの単一判定結果を表す値オブジェクト。

| フィールド | 型 | 説明 |
|-----------|-----|------|
| accepted | bool | True = 通過（Clean）、False = 遮断（Anomaly） |
| elbo | float | 算出されたELBO値 |
| reconstruction_err | float | 再構成誤差成分（-E[log p(x|z)]） |
| kl_divergence | float | KLダイバージェンス成分（KL(q(z|x)||p(z))） |
| elapsed_ms | float | 処理時間（ミリ秒） |
| sample_source | str | 入力ソース識別子（例: "cifar10_dog", "mnist", "noise"） |

**不変条件**:
- `elbo = -(reconstruction_err + kl_divergence)`（符号規約）
- `accepted = (elbo > threshold)` が常に成立

---

### 4. DetectionLog（検知ログ）

SQLiteに永続化されるログレコード。FilterResultを永続化したもの。

| フィールド | 型 | SQLite型 | 説明 |
|-----------|-----|---------|------|
| id | int | INTEGER PRIMARY KEY AUTOINCREMENT | レコードID |
| run_id | str | TEXT NOT NULL | 実験識別子 |
| sample_source | str | TEXT NOT NULL | 入力ソース識別子 |
| elbo | float | REAL NOT NULL | ELBO値 |
| reconstruction_err | float | REAL NOT NULL | 再構成誤差 |
| kl_divergence | float | REAL NOT NULL | KLダイバージェンス |
| accepted | int | INTEGER NOT NULL | 1=通過, 0=遮断 |
| elapsed_ms | float | REAL | 処理時間（ミリ秒） |
| created_at | str | TEXT | ISO8601タイムスタンプ |

**インデックス**:
- `(run_id, sample_source)` — 実験別・ソース別集計に使用
- `(run_id, accepted)` — 通過率計算に使用

---

### 5. ExperimentConfig（実験設定）

実験ごとの設定を管理する設定オブジェクト。外部ファイル（YAML/TOML）から読み込む。

| フィールド | 型 | 説明 |
|-----------|-----|------|
| run_id | str | 実験識別子（省略時はUUID自動生成） |
| elbo_threshold | float | 判定閾値 C |
| latent_dim | int | VAE潜在次元数 |
| model_path | str | 学習済みモデルのファイルパス |
| db_path | str | SQLiteデータベースのファイルパス |
| device | str | "cuda" or "cpu" |
| batch_size | int | バッチ推論のサイズ（デフォルト: 64） |

**バリデーション**:
- `elbo_threshold` は必須フィールド（省略不可）
- `model_path` のファイルが存在すること
- `db_path` の親ディレクトリへの書き込み権限があること

---

## Entity Relationships

```
ExperimentConfig
    └── 1:1 → BIFLFilter
                ├── 1:1 → VAEModel
                ├── 1:1 → DetectionStorage
                └── produces → FilterResult
                                    └── persisted as → DetectionLog (1:N)
```

---

## State Transitions

### VAEModel Training Flow

```
[untrained]
    │ train(dataset)
    ▼
[training]
    │ converged (ELBO plateau)
    ▼
[trained] ──── compute_elbo(x) ──── returns float
    │
    └── saved to model_path
```

### BIFLFilter Lifecycle

```
[initialized]
    │ load_model(path)
    ▼
[ready]
    │ filter(image) / filter_batch(images)
    ▼
[filtering] ──── FilterResult ──── DetectionLog (persisted)
    │
    └── alert if accepted=False
```

---

## SQLite Schema

```sql
CREATE TABLE detection_logs (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id            TEXT    NOT NULL,
    sample_source     TEXT    NOT NULL,
    elbo              REAL    NOT NULL,
    reconstruction_err REAL   NOT NULL,
    kl_divergence     REAL    NOT NULL,
    accepted          INTEGER NOT NULL CHECK (accepted IN (0, 1)),
    elapsed_ms        REAL,
    created_at        TEXT    DEFAULT (datetime('now'))
);

CREATE INDEX idx_run_source ON detection_logs (run_id, sample_source);
CREATE INDEX idx_run_accepted ON detection_logs (run_id, accepted);

CREATE TABLE experiment_configs (
    run_id          TEXT PRIMARY KEY,
    elbo_threshold  REAL    NOT NULL,
    latent_dim      INTEGER NOT NULL,
    model_path      TEXT    NOT NULL,
    device          TEXT    NOT NULL,
    batch_size      INTEGER NOT NULL DEFAULT 64,
    created_at      TEXT    DEFAULT (datetime('now'))
);
```
