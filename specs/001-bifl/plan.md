# Implementation Plan: BIFL - Bayesian Input Filter Layer

**Branch**: `001-bifl` | **Date**: 2026-03-09 | **Spec**: [spec.md](./spec.md)
**Input**: Feature specification from `/specs/001-bifl/spec.md`

## Summary

深層ベイズ生成モデル（畳み込みVAE）を入力層に配置し、ELBOスコアによって
クリーンデータ（CIFAR-10 dog/cat）とドメイン外データ（MNIST・SVHN・ノイズ等）を判別する
モデル非依存な入力フィルタコンポーネント（BIFL）を実装する。

技術アプローチ:
- PyTorch + Pyro による畳み込みVAE（Trace_ELBO）でクリーンデータ分布を学習
- Youden's J 統計量によるELBO閾値の統計的導出
- Hypothesis による4プロパティのPtDD検証
- SQLite（WALモード）による全判定ログの永続化
- Lean4 による決定論的命題（accepted ↔ elbo > C）の形式証明

## Technical Context

**Language/Version**: Python 3.11
**Primary Dependencies**: PyTorch 2.x, Pyro 1.9+, torchvision 0.18+, Hypothesis 6.x, SQLite3（標準ライブラリ）
**Storage**: SQLite（ローカルファイル、WALモード）
**Testing**: pytest + Hypothesis（プロパティテスト）
**Target Platform**: Windows 11 / Linux、NVIDIA CUDA（RTX 5070推奨）、CPU フォールバック対応
**Project Type**: research library + CLI tool
**Performance Goals**: GPU使用時に1枚あたり50ms以下の判定処理（RTX 5070基準）
**Constraints**: CIFAR-10 dog/cat のみで学習（多クラス拡張は対象外）、入力は32x32 RGBに正規化済み前提
**Scale/Scope**: 研究プロトタイプ、1実験あたり最大10,000枚の画像処理

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

### Phase 0 実施前チェック

| 原則 | 準拠状況 | 確認事項 |
|------|---------|---------|
| I. ベイズファースト | ✅ PASS | VAE + ELBO を主コンポーネントとして採用。ヒューリスティック閾値なし |
| II. モデル非依存性 | ✅ PASS | BIFLFilterは後段モデルに依存しないインターフェース（contracts参照） |
| III. PtDD | ✅ PASS | 4プロパティをHypothesisで定義し、実装前に失敗確認を義務付け |
| IV. 形式的安全性 | ✅ PASS | Lean4で「accepted ↔ elbo > C」の命題を証明予定。未証明部分は「experimental」明示 |
| V. 観測可能性 | ✅ PASS | 全判定をSQLite detection_logs に永続化。閾値変更もログ記録 |

### Phase 1 設計後チェック（再評価）

| 原則 | 準拠状況 | 確認事項 |
|------|---------|---------|
| I. ベイズファースト | ✅ PASS | ConvVAEアーキテクチャがPyro Trace_ELBOで実装される設計 |
| II. モデル非依存性 | ✅ PASS | contracts/filter-api.md のインターフェースで後段モデル非依存を保証 |
| III. PtDD | ✅ PASS | tests/properties/ に4プロパティを定義。実装前に失敗確認フロー |
| IV. 形式的安全性 | ✅ PASS | lean4/ ディレクトリに命題ファイルを配置。未証明は experimental 明示 |
| V. 観測可能性 | ✅ PASS | data-model.md の detection_logs スキーマで全フィールド記録 |

**ゲート判定**: 全原則 PASS。実装フェーズへ進行可能。

## Project Structure

### Documentation (this feature)

```text
specs/001-bifl/
├── plan.md              # This file (/speckit.plan command output)
├── research.md          # Phase 0 output
├── data-model.md        # Phase 1 output
├── quickstart.md        # Phase 1 output
├── contracts/
│   └── filter-api.md    # BIFLFilter Python API contract
└── tasks.md             # Phase 2 output (/speckit.tasks command)
```

### Source Code (repository root)

```text
src/
└── bifl/
    ├── __init__.py
    ├── models/
    │   ├── __init__.py
    │   ├── encoder.py        # ConvVAE エンコーダ（μ, σ の出力）
    │   └── decoder.py        # ConvVAE デコーダ（再構成画像の出力）
    ├── vae.py                # VAE モデル本体（Pyro model/guide）
    ├── filter.py             # BIFLFilter クラス（メインコンポーネント）
    ├── storage.py            # SQLite ログ管理（DetectionStorage）
    ├── threshold.py          # ELBO閾値導出（Youden's J）
    ├── config.py             # ExperimentConfig データクラス
    └── train.py              # VAE学習スクリプト（CLIエントリポイント）

tests/
├── properties/               # Hypothesis プロパティテスト（PtDD必須）
│   ├── conftest.py           # フィルタのフィクスチャ定義
│   ├── test_in_distribution.py    # P1: In-Distribution通過性
│   ├── test_ood_blocking.py       # P2: OOD遮断性
│   ├── test_noise_monotonicity.py # P3: ノイズ単調性
│   └── test_trigger_sensitivity.py # P4: トリガー感度
└── unit/
    ├── test_vae.py           # VAE の ELBO 算出ユニットテスト
    ├── test_filter.py        # BIFLFilter の判定ロジックテスト
    └── test_storage.py       # SQLite 書き込み・読み取りテスト

lean4/
├── BIFL.lean                 # メインモジュール
└── Theorems/
    └── ElboThreshold.lean    # 「accepted ↔ elbo > C」の形式証明

config/
└── experiment.example.yaml   # 設定ファイルのサンプル

models/                       # 学習済みモデル保存ディレクトリ（.gitignore対象）
data/                         # データセット・SQLiteDB（.gitignore対象）
```

**Structure Decision**: 研究プロトタイプのため単一プロジェクト構成を採用。
`src/bifl/` はライブラリとしてインポート可能な設計とし、`train.py` と `calibrate.py` が
CLIエントリポイントを提供する。

## Complexity Tracking

> *Constitution Check に違反がないため、このテーブルへの記載は不要。*

---

## Phase 0: Research（完了）

**出力**: [research.md](./research.md)

| 調査項目 | 決定内容 |
|---------|---------|
| VAEアーキテクチャ | 畳み込みVAE（Conv2d/ConvTranspose2d） |
| Pyro 実装パターン | model()/guide() + Trace_ELBO |
| ELBO閾値導出 | Youden's J + クリーンデータ5パーセンタイル |
| Hypothesis戦略 | np_arrays ストラテジー + @given/@settings |
| SQLite設計 | WALモード + バッチトランザクション |
| Lean4実現可能性 | 決定論的命題（accepted ↔ elbo > C）は証明可能 |

---

## Phase 1: Design（完了）

**出力**:
- [data-model.md](./data-model.md) — エンティティ定義・SQLiteスキーマ
- [contracts/filter-api.md](./contracts/filter-api.md) — Python API コントラクト
- [quickstart.md](./quickstart.md) — 動作確認手順（Step 1〜7）

### 設計上の重要な決定

#### 1. ELBO の符号規約

Pyroの `Trace_ELBO` は `loss = -ELBO` を返す（最小化のため）。
BIFLFilterは推論時に `elbo = -loss` として正のELBOスコアを返す。
`accepted = (elbo > threshold)` で「高ELBOほどクリーン」という直感に合わせる。

#### 2. 閾値のライフサイクル

1. `train.py` でVAEを学習
2. `calibrate.py` で検証セットからELBO分布を計算し、閾値を `config/experiment.yaml` に書き込む
3. `BIFLFilter.from_config_file()` で閾値をロード（ハードコード禁止）

#### 3. プロパティテストの実行順序

**実装前**: 4プロパティテストを全て作成し、全て FAIL することを確認してから実装に入る。
（PtDD原則 III の MUST 要件）

#### 4. Lean4の段階的証明

- **Phase 3 完了前**: 「`accepted ↔ elbo > C`」の命題定義のみ（証明なし）
- **Phase 5 完了後**: 「In-Distribution通過性の命題」の完全証明
- 証明完了まで `experimental` フラグを付与

---

## 実装フェーズ概要（tasks.md で詳細化）

| フェーズ | 内容 | 対応 User Story |
|---------|------|----------------|
| Setup | プロジェクト構造・依存関係 | — |
| Foundational | SQLiteストレージ・設定管理 | US4（ログ基盤） |
| Phase 3 | VAE + BIFLFilter + P1/P2プロパティテスト | US1, US2 |
| Phase 4 | ノイズ・トリガーテスト + 閾値導出CLI | US3 |
| Phase 5 | Lean4形式証明 + 観測可能性強化 | — |
| Polish | ドキュメント・CLIエントリポイント整備 | — |
