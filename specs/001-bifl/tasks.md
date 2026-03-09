---
description: "Task list for BIFL - Bayesian Input Filter Layer"
---

# Tasks: BIFL - Bayesian Input Filter Layer

**Input**: Design documents from `specs/001-bifl/`
**Prerequisites**: plan.md ✅ spec.md ✅ research.md ✅ data-model.md ✅ contracts/ ✅

**Tests**: PtDD（プロパティテスト）は **必須**（憲法 III 条）。
実装前に4プロパティテストを作成し、全て FAIL することを確認してから実装に入ること。

**Organization**: User Story 単位でフェーズを分割。各フェーズは独立して実装・テスト可能。

## Format: `[ID] [P?] [Story?] Description`

- **[P]**: 並列実行可能（異なるファイル、依存なし）
- **[Story]**: 対応ユーザーストーリー（US1〜US4）
- 各タスクには正確なファイルパスを含める

## Path Conventions

- Library: `src/bifl/`
- Property tests (PtDD): `tests/properties/`
- Unit tests: `tests/unit/`
- Formal proofs: `lean4/`
- Config: `config/`

---

## Phase 1: Setup（共有インフラ）

**Purpose**: プロジェクト初期化と基本構造の作成

- [ ] T001 `src/bifl/`, `src/bifl/models/`, `tests/properties/`, `tests/unit/`, `lean4/Theorems/`, `config/`, `models/`, `data/` ディレクトリを作成する
- [ ] T002 `pyproject.toml`（または `requirements.txt`）に依存関係を記述する（torch>=2.0, pyro-ppl>=1.9, torchvision>=0.18, hypothesis>=6.0, pytest, pyyaml, scipy）
- [ ] T003 [P] `.gitignore` に `models/`, `data/`, `*.pt`, `*.db` を追加する
- [ ] T004 [P] `config/experiment.example.yaml` を作成する（`elbo_threshold`, `model_path`, `db_path`, `latent_dim`, `device`, `batch_size` フィールド込み）

---

## Phase 2: Foundational（全 User Story のブロッキング前提条件）

**Purpose**: ストレージ・設定管理の基盤。全 User Story はここが完了してから開始可能。

**⚠️ CRITICAL**: このフェーズが完了するまで、いかなる User Story の実装も開始しないこと。

- [ ] T005 `src/bifl/config.py` に `ExperimentConfig` dataclass を実装する（フィールド: `elbo_threshold`, `model_path`, `db_path`, `run_id`, `latent_dim`, `device`, `batch_size`。YAML読み込みの `from_file()` クラスメソッドを含む）
- [ ] T006 `src/bifl/storage.py` に `DetectionStorage` クラスを実装する（`__init__` で SQLite接続・WALモード有効化・スキーマ作成を実行）
- [ ] T007 `src/bifl/storage.py` の `DetectionStorage` に `detection_logs` テーブルと `experiment_configs` テーブルのDDL（`data-model.md` のスキーマ準拠）を実装し、インデックスも作成する
- [ ] T008 [P] `src/bifl/storage.py` の `DetectionStorage` に `save_result()` と `query_by_run()` メソッドを実装する（トランザクション・バッチ書き込み対応）
- [ ] T009 [P] `tests/unit/test_storage.py` にユニットテストを作成する（インメモリSQLiteを使用：WALモード有効化、レコード書き込み後の読み取り確認、`run_id` でのフィルタリング確認）

**⚠️ PtDD GATE: 以下のプロパティテストを全て作成し、FAIL することを確認してから Phase 3 に進むこと**

- [ ] T010 [P] `tests/properties/conftest.py` にフィクスチャを作成する（`bifl_filter` フィクスチャ：未実装のため `pytest.skip` か `None` を返す。`clean_image_batch` / `mnist_image_batch` のテストデータ生成ヘルパーを含む）
- [ ] T011 [P] `tests/properties/test_in_distribution.py` に P1 プロパティテストを作成する（`@given(st.floats(...))` でCIFAR-10様のランダム画像を生成し `accepted=True` をアサート。この時点では FAIL すること）
- [ ] T012 [P] `tests/properties/test_ood_blocking.py` に P2 プロパティテストを作成する（MNIST様のランダム画像で `accepted=False` をアサート。この時点では FAIL すること）
- [ ] T013 [P] `tests/properties/test_noise_monotonicity.py` に P3 プロパティテストを作成する（`@given(noise_std=st.floats(0.01, 1.0))` でノイズ強度とELBOの単調減少をアサート。この時点では FAIL すること）
- [ ] T014 [P] `tests/properties/test_trigger_sensitivity.py` に P4 プロパティテストを作成する（クリーン画像に3x3白ピクセルトリガーを挿入し、ELBOが有意に低下することをアサート。この時点では FAIL すること）

**Checkpoint**: 全 4 プロパティテストが FAIL であることを確認 → User Story 実装開始

---

## Phase 3: User Story 1 - クリーンデータの通過確認（Priority: P1）🎯 MVP

**Goal**: 学習済みVAEでCIFAR-10 dog/cat 画像を95%以上通過させる

**Independent Test**: `pytest tests/properties/test_in_distribution.py` が PASS すること
（CIFAR-10 dog/cat 100枚の通過率 ≥ 95%）

### Implementation for User Story 1

- [ ] T015 [P] [US1] `src/bifl/models/encoder.py` に `ConvVAEEncoder` クラスを実装する（Conv2d(3→32, k=4, s=2)→Conv2d(32→64, k=4, s=2)→Conv2d(64→128, k=4, s=2)→FC→(μ, log_σ²) の畳み込みエンコーダ。`latent_dim` を引数で受け取る）
- [ ] T016 [P] [US1] `src/bifl/models/decoder.py` に `ConvVAEDecoder` クラスを実装する（FC→ConvTranspose2d(128→64)→ConvTranspose2d(64→32)→ConvTranspose2d(32→3)→Sigmoid の畳み込みデコーダ。出力 shape (3, 32, 32)）
- [ ] T017 [US1] `src/bifl/vae.py` に `ConvVAE` クラスを実装する（Pyro の `model()` / `guide()` パターン、`Trace_ELBO` 損失、`compute_elbo()` メソッドで推論時は `JitTrace_ELBO` を使用。T015, T016 に依存）
- [ ] T018 [US1] `src/bifl/filter.py` に `FilterResult` dataclass と `BIFLFilter` クラスを実装する（`contracts/filter-api.md` のインターフェース準拠。`filter()` メソッドはELBO算出→閾値比較→SQLite記録→アラート発報を実行。T017 に依存）
- [ ] T019 [US1] `src/bifl/train.py` を実装する（argparse CLI：`--dataset`, `--epochs`, `--latent-dim`, `--output` 引数。CIFAR-10 dog/cat（クラスID=3,5）のみを抽出してVAEを学習し、モデルを `model_path` に保存。T017 に依存）
- [ ] T020 [US1] `tests/properties/conftest.py` を更新して学習済みモデルを使う `bifl_filter` フィクスチャを実装する（pytest fixture scope="session" でモデルを1回だけロード）
- [ ] T021 [US1] `tests/properties/test_in_distribution.py` が PASS することを確認する（`pytest tests/properties/test_in_distribution.py -v` を実行し、全アサーションが通ることを確認）

**Checkpoint**: User Story 1 が独立して動作・テスト可能 → MVP デモ可能

---

## Phase 4: User Story 2 - OOD Detection（Priority: P2）

**Goal**: MNIST画像を90%以上遮断し、ノイズ単調性を満たす閾値を自動導出する

**Independent Test**:
- `pytest tests/properties/test_ood_blocking.py` が PASS すること（MNIST遮断率 ≥ 90%）
- `pytest tests/properties/test_noise_monotonicity.py` が PASS すること（Spearman相関 < -0.8）

### Implementation for User Story 2

- [ ] T022 [P] [US2] `src/bifl/datasets.py` にデータセットユーティリティを実装する（CIFAR-10 dog/cat のサブセット抽出、MNISTの32x32 RGB変換、ガウスノイズ画像生成の関数を含む）
- [ ] T023 [US2] `src/bifl/threshold.py` に `derive_threshold()` 関数を実装する（クリーンデータとOODデータのELBOリストを受け取り、ROCカーブ + Youden's J 統計量で最適閾値を算出。scipy.stats 使用。T017 に依存）
- [ ] T024 [US2] `src/bifl/calibrate.py` を実装する（CLI：`--model`, `--clean-dataset`, `--ood-dataset`, `--config` 引数。検証セットのELBOを算出し `threshold.py` で閾値を導出、`config/experiment.yaml` に書き込む。T022, T023 に依存）
- [ ] T025 [US2] `tests/properties/test_ood_blocking.py` が PASS することを確認する（`pytest tests/properties/test_ood_blocking.py -v` を実行）
- [ ] T026 [US2] `tests/properties/test_noise_monotonicity.py` が PASS することを確認する（`pytest tests/properties/test_noise_monotonicity.py -v` を実行）

**Checkpoint**: User Story 1 & 2 が両立して動作 → 2ストーリー同時デモ可能

---

## Phase 5: User Story 3 - バックドアトリガーの検知（Priority: P3）

**Goal**: 1%未満の領域に書き込まれたピクセルパターンを有意差ありで検知する

**Independent Test**: `pytest tests/properties/test_trigger_sensitivity.py` が PASS すること
（t検定 p < 0.05 でトリガー挿入画像のELBOがオリジナルより有意に低い）

### Implementation for User Story 3

- [ ] T027 [US3] `src/bifl/attacks.py` に `inject_backdoor_trigger()` 関数を実装する（引数：`image: torch.Tensor`, `trigger_size: int = 3`, `position: tuple = (0,0)`, `fill_value: float = 1.0`。左上3x3ピクセルを白（1.0）で塗りつぶす。入力の shape 変更なし。T018 に依存）
- [ ] T028 [US3] `tests/properties/test_trigger_sensitivity.py` が PASS することを確認する（`pytest tests/properties/test_trigger_sensitivity.py -v` を実行。t検定のp値を出力して確認）

**Checkpoint**: 全 3 User Story が独立して動作 → Data Poisoning 防御実証可能

---

## Phase 6: User Story 4 - 実験ログの参照と分析（Priority: P4）

**Goal**: `run_id` 指定で ELBO 統計をSQLiteから取得し、実験を定量評価できる

**Independent Test**: `sqlite3 data/detection.db` からクエリして統計値が得られること
（`run_id` 指定で全フィールドが取得可能、通過率・平均ELBOが計算可能）

### Implementation for User Story 4

- [ ] T029 [P] [US4] `src/bifl/storage.py` の `DetectionStorage` に `get_statistics()` メソッドを追加する（引数：`run_id: str`, `sample_source: str | None`。戻り値：`dict` で `total`, `passed`, `pass_rate`, `mean_elbo`, `std_elbo` を含む）
- [ ] T030 [P] [US4] `src/bifl/storage.py` の `DetectionStorage` に `save_config()` メソッドを追加する（実験開始時に `experiment_configs` テーブルへ閾値・モデルパス・デバイス等を記録）
- [ ] T031 [US4] `src/bifl/analyze.py` を実装する（CLI：`--db`, `--run-id` 引数。`run_id` ごとの sample_source 別統計（total, passed, avg_elbo）をテーブル形式で標準出力へ出力。T029, T030 に依存）
- [ ] T032 [US4] `tests/unit/test_storage.py` に `get_statistics()` のテストを追加する（複数レコード挿入後に `pass_rate` と `mean_elbo` の正確性を確認）
- [ ] T033 [US4] `specs/001-bifl/quickstart.md` の Step 7 をエンドツーエンドで実行し、出力フォーマットが期待通りであることを確認する

**Checkpoint**: 全 4 User Story が独立して動作 → 完全な実験サイクルが回せる状態

---

## Phase 7: Lean4 形式証明（クロスカッティング）

**Purpose**: 憲法 IV 条の遵守。`accepted ↔ elbo > C` の離散命題を形式証明する。

- [ ] T034 `lean4/` ディレクトリに `lakefile.lean` と `lake-manifest.json` を作成して Lean4 プロジェクトを初期化する（`lake init bifl` コマンドを使用）
- [ ] T035 [P] `lean4/BIFL.lean` に ELBO と Threshold の型定義を記述する（`structure FilterResult`, `def accepted (elbo threshold : Float) : Bool := elbo > threshold` を定義し、`@[experimental]` アノテーションを付与）
- [ ] T036 `lean4/Theorems/ElboThreshold.lean` に `theorem accepted_iff_elbo_gt_threshold` を証明する（`∀ elbo threshold : Float, accepted elbo threshold = true ↔ elbo > threshold` の命題を simp/rfl で証明）
- [ ] T037 `src/bifl/__init__.py` の `ConvVAE` クラスから `@experimental` ドキュメントコメントを削除し、Lean4 証明ファイルへの参照リンクを追記する（T036 完了後）

---

## Phase 8: Polish & Cross-Cutting Concerns

**Purpose**: 複数 User Story に跨る改善と最終バリデーション

- [ ] T038 [P] `src/bifl/__init__.py` の公開 API エクスポートを確定する（`BIFLFilter`, `FilterResult`, `ExperimentConfig` を `__all__` に列挙）
- [ ] T039 [P] `tests/unit/test_vae.py` にVAE ELBOのユニットテストを追加する（ランダムテンソルを入力してELBOが負の有限値であることを確認、`reconstruction_err + kl_divergence = -elbo` の符号規約を確認）
- [ ] T040 [P] `tests/unit/test_filter.py` に `BIFLFilter` ユニットテストを追加する（`accepted = (elbo > threshold)` の不変条件、SQLite記録の確認、エラーハンドリング確認）
- [ ] T041 パフォーマンステストを実行する（GPU使用時に100枚処理して `elapsed_ms` の平均が50ms以下であることを確認。`pytest tests/unit/test_filter.py -k perf -v` でSC-005を検証）
- [ ] T042 `specs/001-bifl/quickstart.md` の Step 1〜7 を全て順番に実行して検証する（各ステップの「期待する出力」と実際の出力が一致することを確認）

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: 依存なし — 即時開始可能
- **Foundational (Phase 2)**: Setup 完了後 — **全 User Story をブロック**
- **PtDD Gate**: Foundational 完了後 — T010〜T014 で4プロパティテストを作成・FAIL確認
- **US1 (Phase 3)**: PtDD Gate 完了後 — 他 User Story に依存しない
- **US2 (Phase 4)**: US1 完了後（BIFLFilterと閾値CLIが必要）
- **US3 (Phase 5)**: US1 完了後（BIFLFilterが必要）— US2 と並列実行可能
- **US4 (Phase 6)**: Foundational 完了後（Storageのみ依存）— 実質 US1 と並列可能
- **Lean4 (Phase 7)**: US1 完了後（`accepted` の定義が確定してから）
- **Polish (Phase 8)**: 全 User Story 完了後

### User Story Dependencies

- **US1 (P1)**: Foundational + PtDD Gate 完了後 — 独立
- **US2 (P2)**: US1 完了後（`BIFLFilter`, `ConvVAE` が必要）
- **US3 (P3)**: US1 完了後（`BIFLFilter` が必要）— US2 と並列可能
- **US4 (P4)**: Foundational 完了後（`DetectionStorage` のみ必要）— US1 と並列可能

### Within Each User Story

- プロパティテストは **実装前に FAIL** を確認してから実装を開始する（PtDD原則）
- Encoder/Decoder は並列実装可能 → VAE → Filter の順
- Service 実装が完了してから統合テスト（PASS確認）を行う

---

## Parallel Opportunities

### Phase 2 内

```bash
# 以下を同時に実行可能:
Task: "T005 ExperimentConfig を src/bifl/config.py に実装"
Task: "T009 tests/unit/test_storage.py を作成"
```

### PtDD Gate 内

```bash
# 4プロパティテストを並列で作成:
Task: "T011 tests/properties/test_in_distribution.py を作成"
Task: "T012 tests/properties/test_ood_blocking.py を作成"
Task: "T013 tests/properties/test_noise_monotonicity.py を作成"
Task: "T014 tests/properties/test_trigger_sensitivity.py を作成"
```

### Phase 3（US1）内

```bash
# Encoder と Decoder を並列実装:
Task: "T015 src/bifl/models/encoder.py を実装"
Task: "T016 src/bifl/models/decoder.py を実装"
```

### US3 と US4 を並列実行

```bash
# US1 完了後:
Developer A: "T027 US3 - src/bifl/attacks.py を実装"
Developer B: "T029, T030, T031 US4 - storage分析 + analyze.py を実装"
```

---

## Implementation Strategy

### MVP First（US1 のみ）

1. Phase 1: Setup 完了
2. Phase 2: Foundational + PtDD Gate（FAIL確認）
3. Phase 3: US1 実装 → `test_in_distribution.py` PASS
4. **STOP and VALIDATE**: CIFAR-10 dog/cat 100枚を手動で評価
5. MVP デモ: クリーンデータが通過することを確認

### Incremental Delivery

1. Setup + Foundational + PtDD Gate → 基盤完成
2. US1 実装 → 「クリーンデータ通過」デモ（MVP）
3. US2 実装 → 「OOD遮断 + 閾値自動導出」デモ
4. US3 実装 → 「バックドア検知」デモ
5. US4 実装 → 「実験ログ分析」デモ
6. Lean4 + Polish → 形式証明付き完成版

---

## Notes

- [P] タスクは異なるファイルを扱い、依存関係なし
- [Story] ラベルはタスクと User Story のトレーサビリティを確保
- PtDD原則: テストは **必ず実装前に作成し、FAIL を確認してから実装を開始** すること
- `JitTrace_ELBO` は推論時（`BIFLFilter.filter()` 内）に使用し、訓練時は `Trace_ELBO` を使用
- ELBO 符号規約: `accepted = (elbo > threshold)`、高ELBOほどクリーン
- Lean4 形式証明が未完了の間は `src/bifl/__init__.py` に `@experimental` を明記すること
- Quickstart.md の全 Step が通ることが実装完了の最終基準（SC-001〜007 の検証）
