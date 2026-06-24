# agentstorm

複数の LLM エージェントが固有のペルソナを演じ、ブレインストーミングを自律進行するマルチエージェントシステムです。

## 特徴

- **19 種のプリセットペルソナ**（P-01〜P-16: 一般参加者、P-17〜P-19: 批評専用）が各自の立場・価値観から発言
- **bid（発言意欲）自己申告**：各エージェントが毎ターン「どのスタンスで話したいか」を LLM 経由で自己申告し、ファシリテーターが次話者を選択
- **3 フェーズ自動進行**：発散（アイデア拡散）→ 批判（弱点検証）→ 統合（収束）をターン数に応じて自動切替
- **中間評価ラウンド**：N ターンごとにエージェント間の相互投票でアイデアを featured / discarded に分類
- **段階的収束投票**：トーナメント式にアイデアを絞り込み、上位 N 案へ収束
- **分岐アイデアツリー**：終了後に LLM が会話全体を親→子→孫のツリーに再構成し、マインドマップとして可視化（収束モードの有無に関係なく常に生成）
- **履歴圧縮**：長いセッションでも文脈長を自動管理（表示・抽出は常に元発言を使用）
- **自律終了判定**：会話の収束・エネルギー低下を検出してクロージングシーケンスを実行（Web では既定オフ＝指定ターン完走）
- **セッション品質評価**：終了後に中立な審査員 LLM が 4 軸（自然さ・アイデア創出度・テーマ適合度・ペルソナ忠実度）で採点
- **Web UI**：ダッシュボード → セッション設定 → ライブ観戦（割り込み可）→ 結果（参加ペルソナ・分岐マインドマップ・品質スコア・Markdown 出力）の 4 画面
- **プロバイダー非依存**：Anthropic / OpenAI 互換 / vLLM（ローカル）に対応

## 必要環境

- Python 3.11+
- [uv](https://github.com/astral-sh/uv)

```bash
git clone <this-repo>
cd agentstorm
uv venv && uv pip install -e ".[dev]"
# Anthropic プロバイダを使う場合のみ追加（既定は OpenAI 互換で anthropic 不要）:
uv pip install -e ".[dev,anthropic]"
```

## クイックスタート（ライブ実行）

```bash
export OPENAI_API_BASE=https://api.openai.com/v1
export OPENAI_API_KEY=sk-...
export OPENAI_MODEL=gpt-4o-mini

.venv/Scripts/python.exe scripts/run_live_brainstorm.py \
  --theme "週末の過ごし方を変える新サービス" \
  --personas P-01 P-05 P-09 P-13 \
  --turns 20 \
  --verbose
```

利用可能なペルソナ一覧:

```bash
.venv/Scripts/python.exe scripts/run_live_brainstorm.py --list-personas
```

### オプション

| オプション | デフォルト | 説明 |
|---|---|---|
| `--theme TEXT` | 必須 | ブレストのテーマ |
| `--personas ID...` | 最初の4件 | 使用するペルソナ ID（複数可） |
| `--turns N` | 6 | 最大ターン数 |
| `--seed N` | ランダム | 乱数シード（再現性用） |
| `--verbose` | off | bid・ファシリテーター判断・コンテキスト長を表示 |
| `--phase-boundaries F F` | `0.4 0.7` | フェーズ境界（turn_limit の比率） |
| `--eval-interval N` | 0（無効） | N ターンごとに評価ラウンドを実行 |
| `--converge N` | 0（無効） | 段階的収束投票で上位 N 案へ絞り込む（`--eval-interval` 必須） |
| `--add-dynamic-persona` | off | テーマと既存4ペルソナのギャップを埋める5人目を LLM が動的生成 |
| `--compress` | off | 非同期の履歴圧縮を有効化（ターンごとに要約 LLM 呼び出しを追加） |
| `--extract` | off | セッション後に LLM でアイデア／種／インサイトを抽出（section 8） |
| `--evaluate` | off | セッション後に審査員 LLM が品質を4軸採点（自然さ・アイデア創出度・テーマ適合度・ペルソナ忠実度） |

### 批評ペルソナを混在させる例

P-17（CFO）・P-18（弁護士）・P-19（CS マネージャー）は批評専用ペルソナです。
提案系ペルソナと混在させることで「提案 → 批評 → 改善」のサイクルが生まれます。

```bash
.venv/Scripts/python.exe scripts/run_live_brainstorm.py \
  --theme "社内AIツール導入計画" \
  --personas P-05 P-08 P-16 P-17 P-18 \
  --turns 30 \
  --phase-boundaries 0.3 0.65 \
  --eval-interval 6 \
  --verbose
```

## フェーズ制御

ターン進行率に応じて bid の重みが自動調整されます。

| フェーズ | 範囲 | 優遇スタンス | 抑制スタンス |
|---|---|---|---|
| diverge（発散） | 0〜40% | wildcard × 1.5、extend × 1.3 | agree × 0.7 |
| critique（批判） | 41〜70% | disagree × 1.9、question × 1.5 | agree × 0.4 |
| synthesize（統合） | 71〜100% | agree × 1.4、extend × 1.4 | wildcard × 0.5 |

`--phase-boundaries 0.3 0.65` のように変更可能。

## プロジェクト構成

```
src/brainstorm/
├── personas/          # ペルソナ定義・プリセット19種 (P-01〜P-19)
├── llm/               # LLMアダプター（Anthropic / OpenAI互換 / Fake）
├── facilitator/       # bid評価・次話者選択アルゴリズム
├── session/
│   ├── orchestrator.py  # ターンループ本体
│   ├── bidding.py       # LLM bid 生成・パース
│   ├── phases.py        # フェーズ制御 (F13)
│   ├── evaluation.py    # 中間評価ラウンド (F15) + 段階的収束投票 (F17)
│   ├── compression.py   # 履歴圧縮 (F8)
│   ├── termination.py   # 終了スコアリング (F9)
│   ├── closing.py       # クロージングシーケンス (F9)
│   └── quality.py       # セッション品質評価 LLM-as-judge (F16)
├── extraction/        # アイデア抽出 (F10) + 分岐アイデアツリー tree.py (F18)
└── web/
    ├── app.py            # FastAPI エンドポイント
    └── session_manager.py # セッションのタスク管理・イベント配信・永続化 (F11)
web/                   # フロントエンド（素のJS / index.html, app.js, styles.css）
scripts/
└── run_live_brainstorm.py  # CLIスモークテスト
tests/                 # pytest テストスイート
```

## Web UI / API サーバー

```bash
.venv/Scripts/python.exe -m uvicorn brainstorm.web.app:app --app-dir src --port 8000
# OPENAI_API_BASE / OPENAI_API_KEY / OPENAI_MODEL を設定すると実 LLM、未設定なら FakeAdapter で動作
```

ブラウザで `http://localhost:8000/` を開くと 4 画面の Web UI が利用できます。

1. **ダッシュボード**：過去・実行中セッションの一覧（ステータス表示、Live / 結果へ遷移）
2. **セッション設定**：テーマ入力 → ペルソナ推薦（実 LLM 時は LLM 推薦／未設定時はヒューリスティック）→ ペルソナ（19 種・2 列・批評ペルソナ含む）・モデル・各種オプション選択
3. **ライブ観戦**：WebSocket でターンをリアルタイム表示（スタンスバッジ・ファシリテーター判断・生成中スピナー）。任意の介入（方向転換／特定参加者の指名／参加者追加／ペース調整／終了）を送信可能（§5-6）
4. **結果**：参加ペルソナ、アイデア／種／インサイト、分岐マインドマップ（cytoscape + dagre、全画面・SVG 保存）、品質スコアカード、Markdown 出力（各セクションは独立に遅延ロード）

セッションはバックグラウンドの asyncio タスクとして実行され、完了後はディスク（`.sessions/{id}.json`）に永続化されます（抽出・ツリーはキャッシュされ再表示は即座）。

### 主なエンドポイント

```
GET  /api/health                      # 死活確認
GET  /api/personas                    # プリセットペルソナ一覧
POST /api/sessions/recommend          # テーマに対するペルソナ推薦
POST /api/sessions                    # セッション開始（バックグラウンド）→ session_id
GET  /api/sessions                    # セッション一覧（ステータス・進捗付き）
GET  /api/sessions/{id}               # セッション状態／結果（参加ペルソナ情報を含む）
WS   /ws/{id}                         # ライブイベント配信＋介入受信（双方向）
GET  /api/sessions/{id}/export        # アイデア抽出（section 8-3 JSON）／ ?format=md で Markdown
GET  /api/sessions/{id}/mindmap       # 分岐アイデアツリーのグラフ（常時生成・収束ステータスを重畳）
GET  /api/sessions/{id}/quality       # 品質スコアカード（実 LLM 設定時のみ採点）
```

> 品質スコア（`/quality`）は実 LLM プロバイダ設定時のみ採点します。FakeAdapter モードでは
> `available:false` を返し、ダミーのスコアを本物として提示することはありません。

## テスト

```bash
.venv/Scripts/python.exe -m pytest -q          # 全テスト
.venv/Scripts/python.exe -m pytest -q -k phase  # フィルタ
```

## LLM 設定

| 環境変数 | 説明 | デフォルト |
|---|---|---|
| `OPENAI_API_BASE` | エンドポイント URL | `https://api.openai.com/v1` |
| `OPENAI_API_KEY` | 認証トークン | （なしでも可、ローカル vLLM など） |
| `OPENAI_MODEL` | モデル名（必須） | — |
| `OPENAI_TIMEOUT` | タイムアウト秒 | `300` |

Anthropic を使う場合は `anthropic` パッケージ（optional extra）を入れ（`pip install -e ".[anthropic]"`）、CLI なら `--provider anthropic`（`ANTHROPIC_MODEL`/`ANTHROPIC_API_KEY` を設定）、コードからは `LLMConfig(provider="anthropic", ...)` で `AnthropicAdapter` を構築します。未インストールで Anthropic を選ぶと、導入方法を案内する明示エラーになります。既定（OpenAI 互換）では `anthropic` は不要です。

## ペルソナ一覧

| ID | 名称 | 属性 |
|---|---|---|
| P-01 | 都市部会社員 | 30代女性・マーケ職・子育て中 |
| P-02 | 地方自営業 | 50代男性・小売業・地域密着 |
| P-03 | 大学生（理系） | 20代・研究志向・副業模索中 |
| P-04 | 専業主婦 | 40代・PTA・家計管理担当 |
| P-05 | スタートアップ創業者 | 30代・シリーズA・B2B SaaS |
| P-06 | 大企業管理職 | 50代・製造業・部下100名 |
| P-07 | 医療従事者 | 30代女性・看護師・夜勤あり |
| P-08 | フリーランスデザイナー | 20代・UI/UX専業・フルリモート |
| P-09 | NPO職員 | 30代・環境系・社会課題起点 |
| P-10 | 定年退職者 | 65代男性・元公務員・年金生活 |
| P-11 | 外国籍在住者 | 30代・東南アジア出身・IT企業 |
| P-12 | 高校生 | 17歳・Z世代・SNSネイティブ |
| P-13 | 経済学者 | 40代・行動経済学・データ志向 |
| P-14 | 弁護士 | 40代・消費者法・リスク管理 |
| P-15 | ジャーナリスト | 30代女性・社会部・調査報道 |
| P-16 | エンジニア | 20代・Web系・OSS・技術楽観主義 |
| P-17 ★ | CFO | 批評専用：費用対効果・ROI・数値根拠 |
| P-18 ★ | 弁護士（批評役） | 批評専用：法令遵守・リスク可視化 |
| P-19 ★ | CSマネージャー | 批評専用：使いやすさ・顧客視点 |

★ = `critic_mode=True`（批評専用ペルソナ）

> ペルソナ名は氏名ではなく役割ラベルで統一しています（動的生成される5人目も同様）。

## ライセンス

MIT License（[LICENSE](LICENSE) を参照）。
