# Feature Specification: BIFL - Bayesian Input Filter Layer

**Feature Branch**: `001-bifl`
**Created**: 2026-03-09
**Status**: Draft
**Source**: `draft/proposal_bifl.md`

## ユーザーシナリオ & テスト *(必須)*

### User Story 1 - クリーンデータの通過確認 (Priority: P1)

MLパイプラインの管理者として、正常なドメイン内データ（犬・猫の画像）が
フィルタを通過し、後段モデルに到達することを確認したい。

**Why this priority**: フィルタとしての基本機能。誤遮断（false positive）が多すぎると
実用的でなくなるため、最初に保証すべき性質である。

**Independent Test**: CIFAR-10 の `dog`・`cat` クラスの画像100枚をBIFLに入力し、
全てが「安全（Clean）」と判定されれば単独で検証可能。

**Acceptance Scenarios**:

1. **Given** 学習済みBIFL（CIFAR-10 dog/cat で訓練済み）が起動している状態で、
   **When** CIFAR-10 の `dog` 画像を入力すると、
   **Then** `accepted = 1`（通過）が記録され、後段モデルに渡される。

2. **Given** 同条件で、
   **When** CIFAR-10 の `cat` 画像を入力すると、
   **Then** `accepted = 1`（通過）が記録される。

---

### User Story 2 - ドメイン外データの遮断（OOD Detection）(Priority: P2)

セキュリティ担当者として、明らかに異なるドメイン（数字画像・ノイズ等）が
後段モデルに到達する前にリジェクトされることを確認したい。

**Why this priority**: フィルタの主目的。OOD遮断が機能しなければBIFLの存在意義がない。

**Independent Test**: MNIST の数字画像50枚をBIFLに入力し、
90%以上が「危険（Anomaly）」と判定されれば単独で検証可能。

**Acceptance Scenarios**:

1. **Given** 学習済みBIFLが起動している状態で、
   **When** MNIST の数字画像を入力すると、
   **Then** `accepted = 0`（遮断）が記録され、SQLiteにログが残る。

2. **Given** 同条件で、
   **When** ガウスノイズ画像（標準偏差 σ=0.5以上）を入力すると、
   **Then** `accepted = 0`（遮断）が記録される。

3. **Given** 同条件で、
   **When** CIFAR-10 の「車」や「船」（意味的ポイズニング）を入力すると、
   **Then** 犬・猫と比較して有意に低いELBOが記録される。

---

### User Story 3 - バックドアトリガーの検知 (Priority: P3)

セキュリティ研究者として、画像の1%未満の領域に書き込まれた
意図的なピクセルパターン（バックドアトリガー）を検知したい。

**Why this priority**: Data Poisoning攻撃への対応。OOD検知より難易度が高いため P3。

**Independent Test**: 犬・猫画像にトリガーパターンを埋め込んだ画像50枚を入力し、
トリガー未挿入版と比較してELBOが有意に低下すれば単独で検証可能。

**Acceptance Scenarios**:

1. **Given** 学習済みBIFLが起動している状態で、
   **When** CIFAR-10 dog画像の左上3x3ピクセルに白い点（バックドアトリガー）を挿入して入力すると、
   **Then** オリジナル画像より有意に低いELBO（統計的有意差あり）が記録される。

---

### User Story 4 - 実験ログの参照と分析 (Priority: P4)

研究者として、実験ごとのELBO分布・判定結果をSQLiteで参照し、
フィルタ性能を定量的に評価したい。

**Why this priority**: 研究プロジェクトとしての再現性確保。実験なしには改善サイクルが回らない。

**Independent Test**: `run_id` を指定してSQLiteをクエリし、
ELBO統計（平均・標準偏差・通過率）が取得できれば単独で検証可能。

**Acceptance Scenarios**:

1. **Given** 実験を実行済みで検知ログがSQLiteに記録されている状態で、
   **When** `run_id` を指定してログをクエリすると、
   **Then** `elbo`, `reconstruction_err`, `kl_divergence`, `accepted`, `elapsed_ms` が全件取得できる。

---

### Edge Cases

- VAEの学習が未完了（エポック不足）の状態でフィルタを使用した場合、
  全データが同じELBOを示す可能性がある。
- 閾値（threshold C）の設定が不適切な場合、全データが通過または全データが遮断される。
- CIFAR-10とMNISTの解像度差（32x32 vs 28x28）を正規化せずに入力した場合の挙動。
- RTX 5070が利用不可（CPU実行）の場合のパフォーマンス劣化。
- SQLiteデータベースファイルへの書き込み権限がない場合のエラーハンドリング。

## 要件 *(必須)*

### 機能要件

- **FR-001**: システムは入力画像に対してELBO（Evidence Lower Bound）を算出し、閾値との比較により通過/遮断を判定しなければならない（MUST）。
- **FR-002**: システムはVAE（変分オートエンコーダ）を用いてクリーンデータ分布を学習しなければならない（MUST）。
- **FR-003**: システムは全判定結果（ELBO・再構成誤差・KLダイバージェンス・判定結果・処理時間・run_id・入力ソース）をSQLiteに永続化しなければならない（MUST）。
- **FR-004**: システムは後段モデル（CNN・Transformer等）とは独立して動作しなければならない（MUST）。
- **FR-005**: 判定閾値はハードコードせず、外部設定から変更可能でなければならない（MUST）。
- **FR-006**: システムはプロパティテスト（Hypothesis）で以下の4つの性質を検証可能でなければならない（MUST）:
  - In-Distribution通過性（犬・猫画像の通過率）
  - OOD遮断性（MNIST等の遮断率）
  - ノイズ単調性（ノイズ強度とELBOの単調減少）
  - トリガー感度（バックドアトリガー検知）
- **FR-007**: ELBOの算出はGPU（CUDA）を利用してリアルタイムに実行可能でなければならない（MUST）。
- **FR-008**: システムはリジェクト時にアラートを発報しなければならない（SHOULD）。
- **FR-009**: 少なくとも「In-Distribution通過性」のELBO閾値保証はLean4で形式的に記述されなければならない（SHOULD）。

### Key Entities

- **VAEモデル**: エンコーダ・デコーダ構造を持つ深層ベイズ生成モデル。潜在変数 `z` の事後分布を推定し、ELBOを算出する。
- **BIFLフィルタ**: VAEをラップしたフィルタコンポーネント。閾値判定・ログ記録・アラート発報を担当する。
- **検知ログ（detection_logs）**: SQLiteテーブル。`run_id`, `sample_source`, `elbo`, `reconstruction_err`, `kl_divergence`, `accepted`, `elapsed_ms` を保持する。
- **実験セット**: クリーンデータ（CIFAR-10 dog/cat）と異常データ（MNIST, SVHN, ノイズ, トリガー挿入済み画像）の組み合わせ。
- **ELBO閾値（C）**: フィルタの判定基準。検証データから統計的に導出し、設定ファイルで管理する。

## 成功基準 *(必須)*

### 測定可能な成果

- **SC-001**: クリーンデータ（CIFAR-10 dog/cat）の通過率が95%以上であること（false positive率 ≤ 5%）。
- **SC-002**: MNISTデータの遮断率が90%以上であること（true positive率 ≥ 90%）。
- **SC-003**: ガウスノイズ強度の増加に対し、ELBOが統計的に有意な単調減少を示すこと（Spearman相関係数 < -0.8）。
- **SC-004**: バックドアトリガー挿入済み画像のELBOが、非挿入画像と比較して有意に低いこと（t検定 p < 0.05）。
- **SC-005**: 1枚あたりの判定処理時間がGPU使用時に50ms以下であること。
- **SC-006**: 全実験結果がSQLiteで再現可能（同一 `run_id` で同一結果が得られる）であること。
- **SC-007**: 4つの必須プロパティテストが全てパスすること。

## 前提条件と仮定

- RTX 5070（またはCUDA対応GPU）が利用可能であることを前提とする。
- 入力画像は32x32 RGBに正規化済みであることを前提とする（前処理は本コンポーネントの範囲外）。
- VAEはCIFAR-10 dog/catクラスのみで訓練する（多クラス汎化は本仕様の範囲外）。
- SQLiteはローカルファイルシステムに書き込み可能であることを前提とする。
- Lean4形式証明は「In-Distribution通過性」の命題に限定し、全性質の完全証明は対象外とする。
