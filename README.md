# loom-qwen38-27b-dflash2

**Loom (`hrx-loom 0.3.0`)** 向けの **Qwen3.8-27B (UD-Q4_K_XL, KV int8) + DFlash 2** 先読みデコード（Speculative Decoding）パッケージジェネレータおよび単一 GPU 最適化カーネル集です。

Loom ランタイム・コンパイラ本体には一切手を入れず、`.loom` IR と `model.json` の生成だけで以下を実現します：

- **DFlash 2 フル対応**：2 タップ動的畳み込み、フル 248,320 語彙共有 `output.weight`、GPU 完結の 2 段階厳密 top-16 ＋ 低ランクセレクタ（ホスト同期ゼロ）
- **Q4_K_M 下書き（1.054 GiB）＋ SWA-2048 固定リングバッファ**：下書き KV を本体ページド KV プールから完全隔離し、24 GiB 単一 GPU で **170k コンテキスト（40 問 QA 40/40 全問正解）** を維持
- **単一 GPU 追加最適化（`--opt-draft` ＋ `--opt-verify-attn`）**：
  - 下書き FFN 融合 SwiGLU (`k5120`)・専用 `k4096`/`k25600` matvec・融合 `conv+Q8` カーネル
  - 長文（`pos >= 4095`）向け 4-wave 協調 LDS 共有 int8 KV Verify アテンション（110k デコードを最適化前比 **+13.0%** 高速化、短文は既存カーネルへ排他ディスパッチし **100% ビット完全一致** を維持）

---

## ベンチマーク結果（AMD RX 7900 XTX 24 GiB 単一 GPU・温度 0）

計測環境：RX 7900 XTX (24 GiB, gfx1100) × 1 / `hrx-loom 0.3.0` / 本体 `Qwen3.8-27B-UD-Q4_K_XL` (KV int8) / 下書き `Qwen3.8-27B-DFlash2-Q4_K_M.gguf`（1.054 GiB）。数値一覧は [results/summary.json](results/summary.json) に収録しています。

### 1. 標準 5 項目（短文 256 tok / 8k 要約 160 tok・`df32k`）

| テスト項目 | ベースライン (`n32k`, 先読みなし) | DFlash 2 Q4_K_M 標準 | **DFlash 2 Q4_K_M + 単一 GPU 最適化 (`--recommended`)** | 倍率（vs ベース） | 一致性 |
|---|---:|---:|---:|---:|---|
| `prose_ja` *(日本語散文・非思考)* | 41.72 tok/s | 42.97 tok/s | **43.66 tok/s** | **1.05x** | **完全一致** |
| `count_ja` *(日本語規則列)* | 41.71 tok/s | 200.56 tok/s | **205.31 tok/s** | **4.92x** | **完全一致** |
| `code_py` *(Python 実装)* | 41.72 tok/s | 143.89 tok/s | **147.12 tok/s** | **3.53x** | **完全一致** |
| `think_math` *(数学・思考 ON)* | 41.68 tok/s | 173.46 tok/s | **178.22 tok/s** | **4.28x** | **完全一致** |
| `ctx8k_summary` **prefill** *(7,298 tok)* | 1466.9 tok/s | 1452.3 tok/s | **1456.7 tok/s** | 0.99x (-0.7%) | — |
| `ctx8k_summary` **decode** *(160 tok)* | 39.50 tok/s | 59.60 tok/s | **60.21 tok/s** | **1.52x** | 冒頭 370 字一致 *(※1)* |

### 2. 思考あり 8 項目（`enable_thinking: True`, 各 512 tok）＋ 110k 長文非思考（`df192k-p512`）

| テスト項目 | 入力 tok | ベースライン **prefill / decode** | Q4_K_M 標準 **prefill / decode** | **Q4_K_M + 最適化 (`--recommended`)** **prefill / decode** | decode 最適化前比 / **ベース比** | 受理長 $\tau$ |
|---|---:|---:|---:|---:|---:|---:|
| `think_ja_prose` *(日本語散文)* | 72 | — / 41.73 | — / 69.74 | — / **72.10 tok/s** | +3.4% / **1.73x** *(完全一致)* | 2.72 |
| `think_ja_tech` *(日本語技術解説)* | 80 | — / 41.76 | — / 72.73 | — / **75.13 tok/s** | +3.3% / **1.80x** *(完全一致)* | 2.84 |
| `think_en_tech` *(英語技術解説)* | 79 | — / 41.75 | — / 63.87 | — / **65.30 tok/s** | +2.2% / **1.56x** *(完全一致)* | 2.47 |
| `think_code_py` *(Python 実装)* | 82 | — / 41.74 | — / 129.10 | — / **130.04 tok/s** | +0.7% / **3.12x** *(完全一致)* | 4.91 |
| `think_math` *(数学証明)* | 74 | — / 41.76 | — / 96.33 | — / **98.15 tok/s** | +1.9% / **2.35x** *(完全一致)* | 3.70 |
| `think_ctx8k` *(8k 文書分析)* | 8,108 | 1475.9 / 39.50 | 1389.5 / 65.62 | **1383.9** / **68.96 tok/s** | **+5.1%** / **1.75x** | 2.92 |
| `think_ctx32k` *(32k 文書分析)* | 28,874 | 1304.3 / 36.36 | 1227.3 / 53.80 | **1226.3** / **58.49 tok/s** | **+8.7%** / **1.61x** | 2.92 |
| `think_ctx64k` *(64k 文書分析)* | 59,863 | 1101.0 / 32.52 | 1036.4 / 43.71 | **1037.6** / **46.25 tok/s** | **+5.8%** / **1.42x** | 2.84 |
| `ctx110k_summary` *(110k 非思考)* | 104,809 | 873.7 / 28.25 | 844.8 / 32.43 | **844.7** / **36.65 tok/s** | **+13.0%** / **1.30x** | — |

### 3. 長文精度検証（40 問 QA・最大 170k コンテキスト）
- `df192k-p256`（`--weight_slab_bytes=128mib --state_slab_bytes=8mib`）で、四則演算・知識短答・8k/32k/64k/110k/**170k（161,441 tok）** Needle-in-a-Haystack の **40 / 40 全問正解** を確認（ピーク VRAM **23.70 / 24.00 GiB**、平均受理長 $\tau = 3.14$）。

*(※1) `--opt-verify-attn` の長文経路（`pos >= 4095`）は 4 トークン間で 64 分割グリッドを共有するため、f32 加算順の微小丸め差（$\sim 10^{-7}$）により長文の近接ロジット箇所で同義語分岐が生じる場合があります。短文 9 項目はすべて 100% ビット完全一致します。長文でも 100% ビット一致を最優先する場合は `--opt-verify-attn` を外して `--with-selector --swa-ring --draft-quant q4_k_m --opt-draft` で生成してください。*

---

## リポジトリ構成

```text
.
├── README.md
├── LICENSE
├── src/
│   ├── build_27b_dflash2.py    # Loom パッケージジェネレータ本体
│   └── opt_kernels.py          # 単一 GPU 向け下書き融合 & 4-wave LDS Verify 注意カーネル
├── scripts/
│   ├── serve.sh                # loom-serve 起動ヘルパー
│   ├── bench_compare.py        # 短文 4 項目 + 8k 要約ベンチマーク
│   ├── bench_think.py          # 思考 ON 8 項目（短文 5 + 8k/32k/64k）ベンチマーク
│   └── bench_long_decode.py    # 32k / 64k / 110k 長文 prefill & decode ベンチマーク
├── results/
│   └── summary.json            # 実測ベンチマークサマリ
└── docs/
    └── TECHNICAL_NOTES.md      # 実装詳細・最適化試行錯誤・VRAM 収支・今後の課題
```

---

## クイックスタート

### 前提要件
1. **Loom (`hrx-loom 0.3.0`)** がインストール済みであること（`loom-serve` が利用可能）
2. 以下のモデルパッケージ・重みがローカルに用意されていること（本リポジトリには重みファイルは含みません）：
   - **本体ベースパッケージ**：Qwen3.8-27B UD-Q4_K_XL KV-int8 用 Loom パッケージ（`model-x24.json`, `program/*.loom`, `parameter/Qwen3.8-27B-UD-Q4_K_XL.gguf` を含む）
   - **DFlash 1 参照パッケージ**：Qwen3.6-35B-A3B Loom パッケージ（DFlash 基礎カーネル抽出元）
   - **DFlash 2 下書き GGUF**：Hugging Face [`incoai/Qwen3.8-27B-DFlash2-GGUF`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2-GGUF) から `Qwen3.8-27B-DFlash2-Q4_K_M.gguf`（推奨・1.054 GiB）または `Qwen3.8-27B-DFlash2-Q8_0.gguf`

```bash
# 例: Q4_K_M 下書き GGUF の取得
hf download incoai/Qwen3.8-27B-DFlash2-GGUF Qwen3.8-27B-DFlash2-Q4_K_M.gguf --local-dir ./dl
```

### 1. パッケージ生成

```bash
python3 src/build_27b_dflash2.py ./out/pkg-27b-df2-q4-opt \
  --base-pkg /path/to/Qwen3.8-27B-UD-Q4_K_XL-loom-kvq8 \
  --ref-35b  /path/to/Qwen3.6-35B-A3B-loom \
  --draft-gguf ./dl/Qwen3.8-27B-DFlash2-Q4_K_M.gguf \
  --recommended
```

主なオプション：
- `--recommended`：`--with-selector --swa-ring --draft-quant q4_k_m --opt-draft --opt-verify-attn` を一括有効化
- `--draft-quant {q4_k_m,q8_0}`：下書き量子化形式（既定 `q4_k_m`）
- `--with-selector`：GPU 完結 2 段階厳密 top-16 ＋ 低ランクセレクタを有効化
- `--swa-ring`：下書き KV を固定 40 MiB/slot の SWA-2048 リングバッファへ隔離
- `--opt-draft`：下書き融合 SwiGLU / `k4096` / `k25600` / 融合 `conv+Q8` カーネルを有効化
- `--opt-verify-attn`：長文（`pos >= 4095`）向け 4-wave LDS 共有 int8 KV Verify 注意を有効化

### 2. サーバー起動

```bash
# 短文〜32k 最速運用
./scripts/serve.sh ./out/pkg-27b-df2-q4-opt/model-x24.json df32k

# 長文（〜110k・思考ありバランス構成）
STATE_SLAB_BYTES=16mib ./scripts/serve.sh ./out/pkg-27b-df2-q4-opt/model-x24.json df192k-p512

# 超長文（〜170k on 24 GiB VRAM）
STATE_SLAB_BYTES=8mib ./scripts/serve.sh ./out/pkg-27b-df2-q4-opt/model-x24.json df192k-p256
```

> **マルチ GPU 環境での注意**：`loom-serve` の `amdgpu://` バックエンドは `ROCR_VISIBLE_DEVICES` ではなくデバイス序数で開く場合があります。特定の GPU を指定する際は `LOOM_DEVICE="amdgpu://<index>?completion_spin_ns=4294967295"` を明示してください。

### 3. ベンチマーク実行

```bash
# 短文 4 項目（WIKITEXT_PATH を指定すると 8k 要約も実行）
WIKITEXT_PATH=/path/to/wiki.test.raw \
  python3 scripts/bench_compare.py http://127.0.0.1:8080/v1/chat/completions qwen3.8-27b-ud-q4_k_xl bench_out.json loom

# 思考 ON 8 項目（短文 5 + 8k / 32k / 64k）
WIKITEXT_PATH=/path/to/wiki.train.raw \
  python3 scripts/bench_think.py http://127.0.0.1:8080/v1/chat/completions qwen3.8-27b-ud-q4_k_xl bench_think_out.json

# 長文 32k / 64k / 110k prefill & decode
WIKITEXT_PATH=/path/to/wiki.train.raw \
  python3 scripts/bench_long_decode.py http://127.0.0.1:8080/v1/chat/completions qwen3.8-27b-ud-q4_k_xl bench_long_out.json
```

---

## 既知の制限事項

- **温度 > 0（非貪欲サンプリング）**：現行の `@g_spec_accept` は貪欲デコード（`temperature = 0`）での厳密一致を前提としています。温度 > 0 での厳密な棄却サンプリング＋残差再サンプリングは未実装です（設計詳細は [docs/TECHNICAL_NOTES.md](docs/TECHNICAL_NOTES.md) を参照）。
- **`rows > 1` 同時実行**：24 GiB 単一 GPU の標準プリセットは `rows = 1` 構成です。複数同時スロット・チェックポイント復帰時の SWA リング複製は未検証です。

---

## ライセンス・クレジット

- 本リポジトリ内のスクリプト・ドキュメントは [MIT License](LICENSE) の下で公開されています。
- Loom (`hrx-loom`)、Qwen3.8-27B、Unsloth 量子化モデル、および `incoai/Qwen3.8-27B-DFlash2` の各モデル重み・ベース `.loom` パッケージはそれぞれの配布元ライセンスに従います。
