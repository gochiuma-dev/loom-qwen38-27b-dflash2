# Technical Notes: Loom Qwen3.8-27B + DFlash 2

本ドキュメントは、Loom (`hrx-loom 0.3.0`) の `.loom` パッケージ記述と `model.json` のみを用いて、**Qwen3.8-27B (UD-Q4_K_XL, KV int8)** に **DFlash 2** 先読みデコードを統合し、24 GiB 単一 GPU（RX 7900 XTX / gfx1100）で長文・思考あり含め高速動作させるための技術詳細をまとめたものである。

---

## 1. 全体アーキテクチャ

Loom ランタイム自体の改修は一切不要であり、既存の DFlash 1 制御基盤（`draft_kind = 2` の `@encode_epoch` / `@publish_epoch` / `@epoch`、KV 巻き戻し、GDN リカレント状態の capture/restore/replay）を土台に、以下の DFlash 2 固有コンポーネントを `.loom` IR で実装している。

```text
[1] Target Verify (@llm_verify, width = 1 + draft_depth = 8 tokens)
    入力: [確定トークン t0, 下書き候補 d1..d7]
      ├─ 本体途中層 (layers 6, 20, 34, 48, 62 の入力) で g_dfl_tap → %features (5×5120×f32)
      ├─ 本体 Attention (int8 KV):
      │    pos0 < 4095  → @g_attention_split_short (元カーネルと完全同一)
      │    pos0 >= 4095 → @g_attention_split_t8 (4-wave 協調 LDS int8 KV 共有)
      ├─ 本体 GDN (capture → 8 位置更新) + Head (output.weight Q6_K) → 予測 p0..p7
      └─ @g_spec_accept: 受理長 L ∈ [1, 8] 決定・GDN 巻き戻しリプレイ・次 anchor 出力
                     │
                     ▼
[2] Draft Warm (@llm_dflash_warm, 受理 L トークン)
    %features[0..L) → fc (25600→5120, 専用 Q4_K matvec) → enc.output_norm
      → 下書き 5 層 K/V (K-norm + RoPE) → SWA-2048 固定リングバッファへ追記
                     │
                     ▼
[3] Draft Propose (@llm_dflash_propose, 1 ブロック = 8 tokens)
    [anchor, <mask:248070> × 7]
      ├─ 本体共有 token_embd.weight (8 × 5120)
      ├─ 下書き 5 層:
      │    attn_conv_proj → g_dfl2_conv_q8 → Q/K/V + SWA-2048 非因果注意
      │      → attn_output (専用 k4096 matvec) → post-attn conv → add+norm
      │    ffn_conv_proj  → g_dfl2_conv_q8 → fused SwiGLU (k5120) + down (k17408)
      │      → post-ffn conv → add+norm
      ├─ output_norm → 本体共有 output.weight (フル 248,320 語彙 Q6_K)
      └─ GPU 完結セレクタ:
           gate = h @ selector_hidden → g_dfl2_topk16 (2 段階厳密 top-16)
           → g_dfl2_selector_walk_q4_k (GPU 内逐次ウォーク) → 7 候補 d1..d7
```

---

## 2. 主要な設計ポイント

### 2.1 DFlash 2 仕様（`incoai/Qwen3.8-27B-DFlash2-GGUF`）
- 層数 `block_count = 5`, `hidden = 5120`, `ffn = 17408`, `heads = 32`, `kv_heads = 8`, `head_dim = 128`, `rope_theta = 1e7`, `rms_eps = 1e-6`, `causal = False`
- `block_size = 8`（`draft_depth = 7`）, `mask_token_id = 248070`, `sliding_window = 2048`（全 5 層）
- `target_layers = [6, 20, 34, 48, 62]`（層 `il` の入力＝層 `5, 19, 33, 47, 61` 出力）
- 動的畳み込み：`conv_kernel_size = 2`, `conv_group_size = 16`
- セレクタ：`selector_rank = 256`, `selector_top_k = 16`
- `token_embd.weight` / `output.weight` は本体モデルと完全共有（追加 VRAM 0 MiB）。27B パッケージに同梱される 82,196 語彙の削減版 `head_weights.loom` は日本語トークンの約 70% が欠落するため、必ずフル 248,320 語彙の本体 `output.weight` を共有する。

### 2.2 Q4_K_M 下書きが Q8_0 を全面上回る理由
- `Qwen3.8-27B-DFlash2-Q4_K_M.gguf` は **1.054 GiB**（Q8_0 の 1.905 GiB 比 **-913 MB**）。
- 層 0, 1, 3 が Q4_K、層 2, 4 の `attn_v` / `ffn_down` が Q6_K という混在構成であり、本体パッケージに既に存在する `g_mv_q4_k_k17408_t8_q8` / `g_mv_q6_k_k17408_t8_q8` を `ffn_down` へ直結できる。
- セレクタ重み `selector_{predecessor,successor}.weight`（`[256, 248320]`）は 1 行＝ちょうど 1 Q4_K スーパーブロック（144 B）に一致するため、`@g_q4_k_values` で直接展開して低ランク内積を計算できる。
- 結果として、受理長 $\tau$ は劣化せず（3.62 vs Q8_0 3.58）、速度は向上し、浮いた 913 MB で 24 GiB GPU 上の 170k コンテキスト（40 問 QA 全問正解）を完走可能になった。

### 2.3 GPU 完結 2 段階厳密 top-16 セレクタ
- `g_head_mv_t8_q8` が出力する 1,940 チャンクごとの最大値 `%partials` から上位 16 チャンクを選出し、その 2,048 語彙だけから厳密 top-16 を抽出する（鳩の巣原理により近似ゼロ）。
- 素朴な全 248,320 語彙走査（+3.0 ms/cycle）から **+0.2 ms/cycle** へ約 15 倍高速化。
- 後続の逐次ウォーク（$t = 1 \dots 7$）も 1 ワークグループ 128 スレッドで GPU 上で完結するため、ホスト同期および `control.loom` 改修は不要。

### 2.4 SWA-2048 固定リングバッファとメモリ最適化
- DFlash 2 の下書き全 5 層は `sliding_window = 2048` であるため、下書き KV を本体のページド KV プールに混載せず（混載すると 10 プレーン増で `pool_capacity` が -38% 低下）、`carry` 内の固定 **40 MiB/slot リングバッファ**（5 層 × 2 × 2048 × 1024 × f16）へ隔離した。本体 KV プール圧迫は **0%**。
- `prepare.loom` の `propose` コホート上限を `%span_capacity` から `min(%span_capacity, %rows)` へ修正し、`rows=1` 時に不要な巨大 `%logits` ワークスペース予約（3.56 GB）が発生する問題（32k+ での `503 RESOURCE_EXHAUSTED`）を根本解消した。
- 24 GiB 境界の長文運用では、弾性メモリスラブの切り上げロスを抑えるため `--weight_slab_bytes=128mib --state_slab_bytes=8mib`（または `16mib`）の指定が重要。

---

## 3. 単一 GPU 追加最適化（`src/opt_kernels.py`）の設計と試行錯誤

### 3.1 下書き融合カーネル群（`--opt-draft`）
1. **`g_mv_q4_k_k5120_swiglu_*`**：下書き FFN の `gate` + `up` + SiLU を 1 カーネルへ融合。
2. **`g_mv_q4_k_k4096_*` / `g_mv_q4_k_k25600_*`**：従来 WMMA GEMM に落ちていた `attn_output`（K=4096）と `warm` の `fc`（K=25600）を専用 Q4_K matvec 化。
3. **`g_dfl2_conv_q8`**：各層 pre-attn / pre-ffn の 2 タップ動的畳み込みと Q8 量子化を融合し、1 サイクルあたり 10 回のカーネル起動と Global R/W を削減。

### 3.2 長文 Verify 向け 4-wave LDS 共有 int8 KV アテンション（`--opt-verify-attn`）
`@llm_verify`（8 トークン並列検証）では、従来 8 トークン各自がターゲット int8 KV を HBM から独立に 8 回読み直していたため、32k〜110k の長文デコードで KV 帯域が支配的になっていた。

設計の反復から得た重要な知見：
- **v1（8 tok/WG・8×8 全展開）**：VGPR 使用量が ~180 に膨らみスピルが発生し、8k で逆に減速（59.6 → 47.5 tok/s）。却下。
- **v2（4 tok/WG・1 位置ずつ `scf.for`）**：スピルは消えたが、`shuffle<xor>` 回数が 4 倍・`acc` リスケール回数が 8 倍に増え、64k で減速（44.9 → 39.2 tok/s）。却下。
- **v3（4-wave 協調 LDS ロード ＋ 元カーネルの 8 位置転置リダクション GQA 本体を流用）**：64k +6.2%、110k **+13.4%** の大幅改善を達成したが、短文（`< 4096`）まで int8 Q 量子化経路を通したため短文の完全一致が崩れた。
- **v4（最終採用：`pos0 < 4095` と `pos0 >= 4095` の相互排他ディスパッチ）**：
  - `@g_attention_split_short`（`pos0 < 4095`）：既存 `@g_attention_split` と完全同一の f32 Q カーネルで短文最高速と 100% ビット完全一致を維持。
  - `@g_attention_split_t8`（`pos0 >= 4095`）：4 wave が 8 位置分の int8 KV を協調 LDS ステージングして HBM 読み出しを 1/4 に削減しつつ、既存と同一の 8 位置転置リダクションを実行。

> **数値精度に関する注記**：`@g_attention_split_t8` は 4 トークンで共通の 64 分割グリッド `ceil((max_pos + 1) / 64)` を共有するため、既存（各トークン個別の `ceil((pos + 1) / 64)`）と分割境界が最大 1 位置ずれ、f32 加算順の微小丸め差（$\sim 10^{-7}$）が長文の近接ロジット箇所で同義語分岐を生むことがある。長文でも 100% ビット一致を優先したい場合は `--opt-verify-attn` を外して `--opt-draft` のみを有効化できる。

---

## 4. 24 GiB VRAM 収支（RX 7900 XTX 単一 GPU）

| 内訳 | 先読みなし (`n192k`) | DFlash 2 Q8_0 (`df128k-p256`) | **DFlash 2 Q4_K_M (`df192k-p256`)** |
|---|---:|---:|---:|
| 本体 27B UD-Q4_K_XL 重み | 17.30 GB | 17.30 GB | 17.30 GB |
| 下書き DFlash 2 重み | 0 GB | 2.05 GB | **1.13 GB** *(-913 MB)* |
| 固定ストレージ (`alloc 0..10`) | 0.02 GB | 0.36 GB | 0.36 GB |
| ワークスペース | 1.22 GB (`p1024`) | 0.71 GB (`p256`) | 0.71 GB (`p256`) |
| KV キャッシュ用残枠 | ~7.2 GB | ~5.3 GB | **~6.25 GB** |
| **実測コンテキスト上限** | **~170k–192k** | **~110k–128k** | **~165k–175k** *(40 問 QA 161,441 tok 完走, 23.70 GiB)* |

---

## 5. 今後の課題（未実装事項）

1. **温度 > 0（非貪欲サンプリング）での厳密な棄却サンプリング**
   - 現在の `@g_spec_accept` は `temperature = 0`（貪欲一致）前提。非貪欲時に本体分布を厳密に保つには、`g_dfl2_selector_walk` からの候補確率 $q_t$ 出力と、`g_spec_accept` / `g_head_select` での $p_t/q_t$ 棄却サンプリング＋残差分布 $\text{norm}(\max(0, p - q))$ 再サンプル拡張が必要。
2. **SWA-2048 リングバッファの int8 化**
   - 現行 f16 リング（40 MiB/slot × 8 並列スロット分）を int8 化すれば追加で約 160 MiB 節約でき、24 GiB 単一 GPU での上限を 180k〜192k へさらに伸ばせる。
3. **`rows > 1` およびチェックポイント復帰時の結合検証**
   - 24 GiB 1 枚運用は `rows = 1` が基本だが、複数同時リクエスト時は `control.loom` のスロットコピーにおける `carry`（SWA リング領域）複製の結合検証が必要。
