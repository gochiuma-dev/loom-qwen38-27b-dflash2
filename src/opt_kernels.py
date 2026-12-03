"""Optimization kernels for single-GPU Loom Qwen3.8-27B + DFlash 2 Q4_K_M:
  1. build_q4_draft_opt_kernels():
     - g_mv_q4_k_k5120_swiglu_{q8_r4, t4_q8_r4, t8_q8, t16_q8_r32} (fused gate+up+SiLU)
     - g_mv_q4_k_k4096_{q8_r1, t4_q8_r1, t8_q8, t16_q8} (dedicated attn_output matvec)
     - g_mv_q4_k_k25600_{q8_r8, t4_q8_r8, t8_q8, t16_q8_r32} (dedicated warm fc matvec)
     - g_dfl2_conv_q8 (fused 2-tap dynamic conv + Q8 activation quantization)
  2. emit_attention_split_t8():
     - Mutually-exclusive dispatch on pos0 < 4095 vs pos0 >= 4095 for @llm_verify:
       * @g_attention_split_short (pos0 < 4095): exact clone of original @g_attention_split
         preserving bit-exact greedy parity and peak short-context throughput.
       * @g_attention_split_t8 (pos0 >= 4095): 4 waves (4 verify tokens) cooperatively
         stage 8 int8 KV positions in LDS (4x KV HBM traffic reduction) and run the
         exact 6-Q-head x 8-position transposed-reduction GQA body.
"""
from pathlib import Path


def _extract(txt: str, start: str, end: str) -> str:
    i = txt.index(start)
    j = txt.index(end, i)
    return txt[i:j]


def emit_conv_q8_kernel() -> str:
    """Fused 2-tap dynamic conv + Q8 activation quantization (saves 10 kernel launches + Global R/W per cycle)."""
    return """
// Fused DFlash 2 dynamic 2-tap conv + Q8 quantization (for pre-attn and pre-ffn when !%mm).
kernel.def export("g_dfl2_conv_q8") @g_dfl2_conv_q8(%tokens: index) {
  %c1 = index.constant 1 : index
  %c160 = index.constant 160 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c160, %c1, %c1) : index
} launch(%tokens_arg: index, %bsz_arg: index, %side_arg: index, %x: buffer, %dynamic: buffer, %base: buffer, %xq: buffer) {
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %bsz = index.assume %bsz_arg [range(%bsz_arg, 1, 16)] : index
  %side = index.assume %side_arg [range(%side_arg, 0, 1)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [range(%token_id, 0, 2147483646), lt(%token_id, %tokens)] : index
  %lane_id = kernel.workitem.id<x> : index
  %bl = index.assume %lane_id [range(%lane_id, 0, 159)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %zero_f = scalar.constant 0.0 : f32
  %c127 = scalar.constant 127.0 : f32
  %zero_i = scalar.constant 0 : i32
  %zero8i = vector.splati 0 : vector<8xi32>
  %ones8 = vector.splati 1 : vector<32xi8>
  %zero32 = vector.splatf 0.0 : vector<32xf32>
  %g0_raw = index.mul %bl, %c2 : index
  %g0 = index.assume %g0_raw [range(%g0_raw, 0, 318)] : index
  %g1_raw = index.add %g0, %c1 : index
  %g1 = index.assume %g1_raw [range(%g1_raw, 1, 319)] : index
  %pos_in_blk = index.rem %token, %bsz : index
  %has_prev = index.cmp ne, %pos_in_blk, %c0 : index
  %prev_step = scf.select %has_prev, %c1, %c0 : index
  %prev_tok_raw = index.sub %token, %prev_step : index
  %prev_tok = index.assume %prev_tok_raw [range(%prev_tok_raw, 0, 2147483646), lt(%prev_tok_raw, %tokens)] : index
  %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x160x32xf32>
  %d_view = buffer.view %dynamic[%zero] : buffer -> view<[%tokens]x2x2x320xf32>
  %b_view = buffer.view %base[%zero] : buffer -> view<2x2x160x32xf32>
  %d0_0 = view.load %d_view[%token, %side, %c0, %g0] : view<[%tokens]x2x2x320xf32> -> f32
  %d0_1 = view.load %d_view[%token, %side, %c0, %g1] : view<[%tokens]x2x2x320xf32> -> f32
  %d0_v0 = vector.splat %d0_0 : vector<16xf32>
  %d0_v1 = vector.splat %d0_1 : vector<16xf32>
  %d0 = vector.concat<0> %d0_v0, %d0_v1 : vector<16xf32>, vector<16xf32> -> vector<32xf32>
  %b0 = vector.load %b_view[%side, %c0, %bl, %c0] : view<2x2x160x32xf32> -> vector<32xf32>
  %w0 = vector.addf %b0, %d0 : vector<32xf32>
  %x0 = vector.load %x_view[%token, %bl, %c0] : view<[%tokens]x160x32xf32> -> vector<32xf32>
  %t0 = vector.mulf %w0, %x0 : vector<32xf32>
  %v = scf.if %has_prev -> (vector<32xf32>) {
    %d1_0 = view.load %d_view[%token, %side, %c1, %g0] : view<[%tokens]x2x2x320xf32> -> f32
    %d1_1 = view.load %d_view[%token, %side, %c1, %g1] : view<[%tokens]x2x2x320xf32> -> f32
    %d1_v0 = vector.splat %d1_0 : vector<16xf32>
    %d1_v1 = vector.splat %d1_1 : vector<16xf32>
    %d1 = vector.concat<0> %d1_v0, %d1_v1 : vector<16xf32>, vector<16xf32> -> vector<32xf32>
    %b1 = vector.load %b_view[%side, %c1, %bl, %c0] : view<2x2x160x32xf32> -> vector<32xf32>
    %w1 = vector.addf %b1, %d1 : vector<32xf32>
    %x1 = vector.load %x_view[%prev_tok, %bl, %c0] : view<[%tokens]x160x32xf32> -> vector<32xf32>
    %s1 = vector.fmaf %w1, %x1, %t0 : vector<32xf32>
    scf.yield %s1 : vector<32xf32>
  } else {
    scf.yield %t0 : vector<32xf32>
  }
  %q_view = buffer.view %xq[%zero] : buffer -> view<[%tokens]x160x8xi32>
  %m_bytes = index.constant 5120 : offset
  %m_off = index.scale %tokens, %m_bytes : index, offset -> offset
  %m_view = buffer.view %xq[%m_off] : buffer -> view<[%tokens]x160x2xf32>
  %a = vector.absf %v : vector<32xf32>
  %amax = vector.reduce<maxnumf> %a, %zero_f : vector<32xf32>, f32
  %d = scalar.divf %amax, %c127 : f32
  %nz = scalar.cmpf one, %amax, %zero_f : f32
  %dv = vector.splat %d : vector<32xf32>
  %sc = vector.divf %v, %dv : vector<32xf32>
  %rd = vector.roundf %sc : vector<32xf32>
  %nzv = vector.splat %nz : vector<32xi1>
  %rs = vector.select %nzv, %rd, %zero32 : vector<32xf32>
  %q = vector.fptosi %rs : vector<32xf32> to vector<32xi8>
  %qw = vector.bitcast %q : vector<32xi8> to vector<8xi32>
  vector.store %qw, %q_view[%token, %bl, %c0] : vector<8xi32>, view<[%tokens]x160x8xi32>
  %qs = vector.dot4i<s8s8> %q, %ones8, %zero8i : vector<32xi8>, vector<32xi8>, vector<8xi32>
  %qsi = vector.reduce<addi> %qs, %zero_i : vector<8xi32>, i32
  %qsf = scalar.sitofp %qsi : i32 to f32
  %dh = scalar.fptrunc %d : f32 to f16
  %da = scalar.extf %dh : f16 to f32
  %meta = vector.from_elements %da, %qsf : vector<2xf32>
  vector.store %meta, %m_view[%token, %bl, %c0] : vector<2xf32>, view<[%tokens]x160x2xf32>
  kernel.return
}
"""


def build_q4_draft_opt_kernels(base_llm_path: Path) -> str:
    txt = base_llm_path.read_text()

    # 1. Fused SwiGLU Q4_K K=5120 (derived from verified Q5_K SwiGLU kernels)
    swiglu = _extract(
        txt,
        'kernel.def export("g_mv_q5_k_k5120_swiglu_q8_r4")',
        'kernel.def export("g_mv_q5_k_k6144_q8_r1")',
    )
    swiglu = (
        swiglu
        .replace("g_mv_q5_k_k5120_swiglu", "g_mv_q4_k_k5120_swiglu")
        .replace("@g_q5_k_icodes", "@g_q4_k_icodes")
        .replace("%row_bytes = index.constant 3520 : offset", "%row_bytes = index.constant 2880 : offset")
        .replace("%block_bytes = index.constant 176 : offset", "%block_bytes = index.constant 144 : offset")
    )

    # 2. Dedicated Q4_K K=4096 matvec (r1, t4_r1, t8, t16) derived from K=5120
    k4096_a = _extract(
        txt,
        'kernel.def export("g_mv_q4_k_k5120_q8_r1")',
        'kernel.def export("g_mv_q4_k_k5120_q8_r2")',
    )
    k4096_b = _extract(
        txt,
        'kernel.def export("g_mv_q4_k_k5120_t8_q8")',
        'kernel.def export("g_mv_q4_k_k6144_q8_r1")',
    )
    k4096 = (
        (k4096_a + "\n" + k4096_b)
        .replace("g_mv_q4_k_k5120_", "g_mv_q4_k_k4096_")
        .replace("%lanes = index.constant 160 : index", "%lanes = index.constant 128 : index")
        .replace("%lanes_step = index.constant 160 : index", "%lanes_step = index.constant 128 : index")
        .replace("%groups = index.constant 160 : index", "%groups = index.constant 128 : index")
        .replace("%g_last = index.constant 159 : index", "%g_last = index.constant 127 : index")
        .replace("range(%workitem_id, 0, 159)", "range(%workitem_id, 0, 127)")
        .replace("range(%g_c, 0, 159)", "range(%g_c, 0, 127)")
        .replace("%cW = index.constant 5 : index", "%cW = index.constant 4 : index")
        .replace("range(%wave_id, 0, 4)", "range(%wave_id, 0, 3)")
        .replace("range(%ww, 0, 4)", "range(%ww, 0, 3)")
        .replace("%row_bytes = index.constant 2880 : offset", "%row_bytes = index.constant 2304 : offset")
        .replace("%xm_k = index.constant 5120 : offset", "%xm_k = index.constant 4096 : offset")
        .replace("x160x8xi32", "x128x8xi32")
        .replace("x160x2xf32", "x128x2xf32")
        .replace("view<1x5x", "view<1x4x")
        .replace("%part_bytes = index.constant 20 : offset", "%part_bytes = index.constant 16 : offset")
        .replace("%part_bytes = index.constant 80 : offset", "%part_bytes = index.constant 64 : offset")
        .replace("%part_bytes = index.constant 2560 : offset", "%part_bytes = index.constant 2048 : offset")
        .replace("%part_bytes = index.constant 5120 : offset", "%part_bytes = index.constant 4096 : offset")
    )

    # 3. Dedicated Q4_K K=25600 matvec (r8, t4_r8, t8, t16_r32) for warm fc, derived from K=17408
    k25600 = _extract(
        txt,
        'kernel.def export("g_mv_q4_k_k17408_q8_r8")',
        'kernel.def export("g_mv_q5_k_k5120_q8_r1")',
    )
    k25600 = (
        k25600
        .replace("g_mv_q4_k_k17408_", "g_mv_q4_k_k25600_")
        .replace("%lanes = index.constant 544 : index", "%lanes = index.constant 800 : index")
        .replace("%lanes_step = index.constant 544 : index", "%lanes_step = index.constant 800 : index")
        .replace("%groups = index.constant 544 : index", "%groups = index.constant 800 : index")
        .replace("%g_last = index.constant 543 : index", "%g_last = index.constant 799 : index")
        .replace("range(%workitem_id, 0, 543)", "range(%workitem_id, 0, 799)")
        .replace("range(%g_c, 0, 543)", "range(%g_c, 0, 799)")
        .replace("%cW = index.constant 17 : index", "%cW = index.constant 25 : index")
        .replace("range(%wave_id, 0, 16)", "range(%wave_id, 0, 24)")
        .replace("range(%ww, 0, 16)", "range(%ww, 0, 24)")
        .replace("%row_bytes = index.constant 9792 : offset", "%row_bytes = index.constant 14400 : offset")
        .replace("%xm_k = index.constant 17408 : offset", "%xm_k = index.constant 25600 : offset")
        .replace("x544x8xi32", "x800x8xi32")
        .replace("x544x2xf32", "x800x2xf32")
        .replace("view<1x17x", "view<1x25x")
        .replace("%part_bytes = index.constant 544 : offset", "%part_bytes = index.constant 800 : offset")
        .replace("%part_bytes = index.constant 2176 : offset", "%part_bytes = index.constant 3200 : offset")
        .replace("%part_bytes = index.constant 8704 : offset", "%part_bytes = index.constant 12800 : offset")
        .replace("%part_bytes = index.constant 34816 : offset", "%part_bytes = index.constant 51200 : offset")
    )

    return "\n// ---- DFlash 2 Q4_K fast draft matvec & SwiGLU kernels ----\n" + swiglu + "\n" + k4096 + "\n" + k25600 + "\n" + emit_conv_q8_kernel() + "\n"


def emit_attention_split_t8(base_llm_path: Path) -> str:
    """Emit @g_attention_split_short (vis0 < 4096 -> exact original @g_attention_split)
    and @g_attention_split_t8 (vis0 >= 4096 -> 4-wave cooperative LDS-shared transposed-reduction GQA).
    Both check the EXACT same condition on token 0's position (pos0 + 1 < 4096 vs >= 4096),
    so they are 100% mutually exclusive across every verify call, guaranteeing:
      - Short context (< 4096): 100% bit-exact match & zero slowdown vs original @g_attention_split
      - Long context (>= 4096): 4x-8x lower KV HBM traffic via 4-wave LDS sharing!
    """
    import re as _re
    src = base_llm_path.read_text()

    # 1. @g_attention_split_short: exact clone of @g_attention_split guarded by (pos0 + 1 < 4096)
    orig_split = _extract(
        src,
        'kernel.def export("g_attention_split")',
        'kernel.def export("g_attention_combine")',
    )
    short_split = orig_split.replace(
        'export("g_attention_split") @g_attention_split',
        'export("g_attention_split_short") @g_attention_split_short',
        1,
    )
    guard_anchor = '  %live_token = scalar.cmpi ne, %live32, %c0_i32 : i32\n  %live = scalar.andi %live_token, %needed : i1\n'
    guard_rep = (
        '  %p0_short_32 = view.load %info_view[%c0, 1] : view<[%tokens]x4xi32> -> i32\n'
        '  %p0_short_b = scalar.assume %p0_short_32 [range(%p0_short_32, 0, 262143)] : i32\n'
        '  %p0_short = index.cast %p0_short_b : i32 to index\n'
        '  %c4095_short = index.constant 4095 : index\n'
        '  %is_short_ctx = index.cmp ult, %p0_short, %c4095_short : index\n'
        '  %live_token = scalar.cmpi ne, %live32, %c0_i32 : i32\n'
        '  %live0_short = scalar.andi %live_token, %needed : i1\n'
        '  %live = scalar.andi %live0_short, %is_short_ctx : i1\n'
    )
    assert guard_anchor in short_split
    short_split = short_split.replace(guard_anchor, guard_rep, 1)

    # 2. @g_attention_split_t8: runs ONLY when (pos0 >= 4095, i.e., vis0 >= 4096 -> s_eff == 64 fixed!)
    q_start = src.index("    %q_view = buffer.view %q[%zero] : buffer -> view<[%tokens]x24x32x8xf32>\n")
    q_end   = src.index("    %lo_abs = index.add %window_low, %start : index\n", q_start)
    q_load_blk = src[q_start:q_end].replace("[%token, ", "[%my_tok_b, ")

    body_start = src.index("      %prod0_0_d = vector.dot4i<s8s8> %kh0_q, %qb0_q, %qb0_z2 : vector<8xi8>, vector<8xi8>, vector<2xi32>\n", q_end)
    body_end   = src.index("      scf.yield %mx7_0, %la7_0, %aa7_0,", body_start)
    compute_blk = src[body_start:body_end]
    compute_blk = _re.sub(
        r'      %p(\d)_(\d) = scalar\.expf<afn> (%d\1_\2) : f32',
        r'      %p\1_\2_raw = scalar.expf<afn> \3 : f32\n      %p\1_\2 = scf.select %ok\1, %p\1_\2_raw, %zero_f : f32',
        compute_blk,
    )

    L = [short_split, ""]
    L.append("""// 4-wave cooperative LDS-shared int8 KV split attention for long context (pos0 >= 4095).
kernel.def export("g_attention_split_t8") @g_attention_split_t8() {
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %ckvh = index.constant 4 : index
  %cS = index.constant 64 : index
  %clanes = index.constant 128 : index
  kernel.launch.config workgroups(%c2, %ckvh, %cS) workgroup_size(%clanes, %c1, %c1) : index
} launch(%tokens_arg: index, %layer_arg: index, %sliding: i32, %context_arg: index, %pool_arg: index, %q: buffer, %info: buffer, %origins: buffer, %arena: buffer, %part_acc: buffer, %part_ml: buffer) {
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8)] : index
  %layer = index.assume %layer_arg [range(%layer_arg, 0, 51)] : index
  %context = index.assume %context_arg [range(%context_arg, 16, 262144)] : index
  %pool = index.assume %pool_arg [range(%pool_arg, 16, 2147483584)] : index
  %tg_id = kernel.workgroup.id<x> : index
  %tg = index.assume %tg_id [range(%tg_id, 0, 1)] : index
  %kv_id = kernel.workgroup.id<y> : index
  %kv_head = index.assume %kv_id [range(%kv_id, 0, 3)] : index
  %split_id = kernel.workgroup.id<z> : index
  %split = index.assume %split_id [range(%split_id, 0, 63)] : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, 3)] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c4 = index.constant 4 : index
  %c15 = index.constant 15 : index
  %c16 = index.constant 16 : index
  %c0_i32 = scalar.constant 0 : i32
  %c0u = index.constant 0 : index
  %c1u = index.constant 1 : index
  %c2u = index.constant 2 : index
  %c3u = index.constant 3 : index
  %c4u = index.constant 4 : index
  %c5u = index.constant 5 : index
  %c6u = index.constant 6 : index
  %c7u = index.constant 7 : index
  %cUg = index.constant 8 : index
  %cg = index.constant 6 : index
  %zero_f = scalar.constant 0.0 : f32
  %neg_big = scalar.constant -3.0e38 : f32
  %zero2i = vector.splati 0 : vector<2xi32>
  %aw32 = scalar.constant 32 : i32
  %ad16 = scalar.constant 16 : i32
  %adi16 = index.constant 16 : index
  %aq16 = index.div %lane, %adi16 : index
  %ar16_2 = index.constant 2 : index
  %arm16 = index.rem %aq16, %ar16_2 : index
  %ab16 = index.cmp ne, %arm16, %c0 : index
  %ad8 = scalar.constant 8 : i32
  %adi8 = index.constant 8 : index
  %aq8 = index.div %lane, %adi8 : index
  %ar8_2 = index.constant 2 : index
  %arm8 = index.rem %aq8, %ar8_2 : index
  %ab8 = index.cmp ne, %arm8, %c0 : index
  %ad4 = scalar.constant 4 : i32
  %adi4 = index.constant 4 : index
  %aq4 = index.div %lane, %adi4 : index
  %ar4_2 = index.constant 2 : index
  %arm4 = index.rem %aq4, %ar4_2 : index
  %ab4 = index.cmp ne, %arm4, %c0 : index
  %ad2 = scalar.constant 2 : i32
  %adi2 = index.constant 2 : index
  %aq2 = index.div %lane, %adi2 : index
  %ar2_2 = index.constant 2 : index
  %arm2 = index.rem %aq2, %ar2_2 : index
  %ab2 = index.cmp ne, %arm2, %c0 : index
  %ad1 = scalar.constant 1 : i32
  %adi1 = index.constant 1 : index
  %aq1 = index.div %lane, %adi1 : index
  %ar1_2 = index.constant 2 : index
  %arm1 = index.rem %aq1, %ar1_2 : index
  %ab1 = index.cmp ne, %arm1, %c0 : index
  %t_base = index.mul %tg, %c4 : index
  %has_quad = index.cmp ult, %t_base, %tokens : index
  scf.if %has_quad {
  %first = index.cmp eq, %lane, %c0 : index
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %row0_32 = view.load %info_view[%c0, 0] : view<[%tokens]x4xi32> -> i32
  %pos0_32 = view.load %info_view[%c0, 1] : view<[%tokens]x4xi32> -> i32
  %live0_32 = view.load %info_view[%c0, 2] : view<[%tokens]x4xi32> -> i32
  %tok0_live = scalar.cmpi ne, %live0_32, %c0_i32 : i32
  %pos0_b = scalar.assume %pos0_32 [range(%pos0_32, 0, 262143)] : i32
  %pos0_global = index.cast %pos0_b : i32 to index
  %c4095_t8 = index.constant 4095 : index
  %is_long_ctx = index.cmp uge, %pos0_global, %c4095_t8 : index
  %run_long = scalar.andi %tok0_live, %is_long_ctx : i1
  scf.if %run_long {
    %row_b = scalar.assume %row0_32 [range(%row0_32, 0, 2147483646)] : i32
    %row = index.cast %row_b : i32 to index
    %t_last_raw = index.add %t_base, %c3u : index
    %t_m1 = index.sub %tokens, %c1 : index
    %t_last_c = index.min %t_last_raw, %t_m1 : index
    %t_last = index.assume %t_last_c [lt(%t_last_c, %tokens)] : index
    %posL_32 = view.load %info_view[%t_last, 1] : view<[%tokens]x4xi32> -> i32
    %posL_b = scalar.assume %posL_32 [range(%posL_32, 0, 262143)] : i32
    %posL = index.cast %posL_b : i32 to index
    %max_pos_raw = index.max %pos0_global, %posL : index
    %max_pos = index.assume %max_pos_raw [range(%max_pos_raw, 0, 262143)] : index
    %s_eff = index.constant 64 : index
    %my_tok_raw = index.add %t_base, %wave : index
    %my_inb = index.cmp ult, %my_tok_raw, %tokens : index
    %my_tok_c = scf.select %my_inb, %my_tok_raw, %c0 : index
    %my_tok_b = index.assume %my_tok_c [lt(%my_tok_c, %tokens)] : index
    %my_live32 = view.load %info_view[%my_tok_b, 2] : view<[%tokens]x4xi32> -> i32
    %my_lv = scalar.cmpi ne, %my_live32, %c0_i32 : i32
    %my_live = scalar.andi %my_inb, %my_lv : i1
    %my_pos32 = view.load %info_view[%my_tok_b, 1] : view<[%tokens]x4xi32> -> i32
    %my_pos_b = scalar.assume %my_pos32 [range(%my_pos32, 0, 262143)] : i32
    %my_pos = index.cast %my_pos_b : i32 to index
    %padded = index.add %context, %c15 : index
    %blocks = index.div %padded, %c16 : index
    %k_plane = index.mul %layer, %c2 : index
    %position_bytes_v = index.constant 1056 : offset
    %plane_stride = index.scale %pool, %position_bytes_v : index, offset -> offset
    %total_vis_v = index.add %max_pos, %c1 : index
    %total_vis = index.assume %total_vis_v [range(%total_vis_v, 1, 262144)] : index
    %s_less = index.constant 63 : index
    %per_pad = index.add %total_vis, %s_less : index
    %per = index.div %per_pad, %s_eff : index
    %lo_raw = index.mul %split, %per : index
    %lo_abs = index.min %lo_raw, %total_vis : index
    %hi_raw = index.add %lo_raw, %per : index
    %hi_abs = index.min %hi_raw, %total_vis : index
    %lds_bytes = index.constant 4160 : offset
    %lds = buffer.alloca<workgroup> align(16) %lds_bytes : buffer
    %o_vlds = index.constant 2048 : offset
    %o_kslds = index.constant 4096 : offset
    %o_vslds = index.constant 4128 : offset
    %k_lds = buffer.view %lds[%zero] : buffer -> view<8x32x2xi32>
    %v_lds = buffer.view %lds[%o_vlds] : buffer -> view<8x32x2xi32>
    %ks_lds = buffer.view %lds[%o_kslds] : buffer -> view<8xf32>
    %vs_lds = buffer.view %lds[%o_vslds] : buffer -> view<8xf32>
    %c1024_o = index.constant 1024 : offset
    %w_p4_raw = index.add %wave, %c4 : index
    %w_p4 = index.assume %w_p4_raw [range(%w_p4_raw, 4, 7)] : index""")
    L.append(q_load_blk.rstrip())
    L.append("""    %lo_q = index.div %lo_abs, %cUg : index
    %lo_al = index.mul %lo_q, %cUg : index
    %mf_0, %lf_0, %af_0, %mf_1, %lf_1, %af_1, %mf_2, %lf_2, %af_2, %mf_3, %lf_3, %af_3, %mf_4, %lf_4, %af_4, %mf_5, %lf_5, %af_5 = scf.for %j = [%lo_al to %hi_abs step %cUg](%m_0 = %neg_big : f32, %l_0 = %zero_f : f32, %acc_0 = %zero4 : vector<8xf32>, %m_1 = %neg_big : f32, %l_1 = %zero_f : f32, %acc_1 = %zero4 : vector<8xf32>, %m_2 = %neg_big : f32, %l_2 = %zero_f : f32, %acc_2 = %zero4 : vector<8xf32>, %m_3 = %neg_big : f32, %l_3 = %zero_f : f32, %acc_3 = %zero4 : vector<8xf32>, %m_4 = %neg_big : f32, %l_4 = %zero_f : f32, %acc_4 = %zero4 : vector<8xf32>, %m_5 = %neg_big : f32, %l_5 = %zero_f : f32, %acc_5 = %zero4 : vector<8xf32>) -> (f32, f32, vector<8xf32>, f32, f32, vector<8xf32>, f32, f32, vector<8xf32>, f32, f32, vector<8xf32>, f32, f32, vector<8xf32>, f32, f32, vector<8xf32>) {
      %kb_off = func.call @g_kv_offset(%origins, %row, %j, %blocks, %k_plane, %pool) : (buffer, index, index, index, index, index) -> (offset)
      %key_a = index.add %j, %wave : index
      %in_a = index.cmp ult, %key_a, %hi_abs : index
      scf.if %in_a {
        %kd_a = index.scale %wave, %position_bytes_v : index, offset -> offset
        %ko_a = index.add %kb_off, %kd_a : offset
        %kc_a = buffer.view %arena[%ko_a] : buffer -> view<4x32x8xi8>
        %kq_a = vector.load %kc_a[%kv_head, %lane, %c0] : view<4x32x8xi8> -> vector<8xi8>
        %kqi_a = vector.bitcast %kq_a : vector<8xi8> to vector<2xi32>
        vector.store %kqi_a, %k_lds[%wave, %lane, %c0] : vector<2xi32>, view<8x32x2xi32>
        %vo_a = index.add %ko_a, %plane_stride : offset
        %vc_a = buffer.view %arena[%vo_a] : buffer -> view<4x32x8xi8>
        %vq_a = vector.load %vc_a[%kv_head, %lane, %c0] : view<4x32x8xi8> -> vector<8xi8>
        %vqi_a = vector.bitcast %vq_a : vector<8xi8> to vector<2xi32>
        vector.store %vqi_a, %v_lds[%wave, %lane, %c0] : vector<2xi32>, view<8x32x2xi32>
        scf.if %first {
          %kso_a = index.add %ko_a, %c1024_o : offset
          %ksv_a = buffer.view %arena[%kso_a] : buffer -> view<4xf32>
          %ks_a = view.load %ksv_a[%kv_head] : view<4xf32> -> f32
          view.store %ks_a, %ks_lds[%wave] : f32, view<8xf32>
          %vso_a = index.add %vo_a, %c1024_o : offset
          %vsv_a = buffer.view %arena[%vso_a] : buffer -> view<4xf32>
          %vs_a = view.load %vsv_a[%kv_head] : view<4xf32> -> f32
          view.store %vs_a, %vs_lds[%wave] : f32, view<8xf32>
        }
      } else {
        vector.store %zero2i, %k_lds[%wave, %lane, %c0] : vector<2xi32>, view<8x32x2xi32>
        vector.store %zero2i, %v_lds[%wave, %lane, %c0] : vector<2xi32>, view<8x32x2xi32>
        scf.if %first {
          view.store %zero_f, %ks_lds[%wave] : f32, view<8xf32>
          view.store %zero_f, %vs_lds[%wave] : f32, view<8xf32>
        }
      }
      %key_b = index.add %j, %w_p4 : index
      %in_b = index.cmp ult, %key_b, %hi_abs : index
      scf.if %in_b {
        %kd_b = index.scale %w_p4, %position_bytes_v : index, offset -> offset
        %ko_b = index.add %kb_off, %kd_b : offset
        %kc_b = buffer.view %arena[%ko_b] : buffer -> view<4x32x8xi8>
        %kq_b = vector.load %kc_b[%kv_head, %lane, %c0] : view<4x32x8xi8> -> vector<8xi8>
        %kqi_b = vector.bitcast %kq_b : vector<8xi8> to vector<2xi32>
        vector.store %kqi_b, %k_lds[%w_p4, %lane, %c0] : vector<2xi32>, view<8x32x2xi32>
        %vo_b = index.add %ko_b, %plane_stride : offset
        %vc_b = buffer.view %arena[%vo_b] : buffer -> view<4x32x8xi8>
        %vq_b = vector.load %vc_b[%kv_head, %lane, %c0] : view<4x32x8xi8> -> vector<8xi8>
        %vqi_b = vector.bitcast %vq_b : vector<8xi8> to vector<2xi32>
        vector.store %vqi_b, %v_lds[%w_p4, %lane, %c0] : vector<2xi32>, view<8x32x2xi32>
        scf.if %first {
          %kso_b = index.add %ko_b, %c1024_o : offset
          %ksv_b = buffer.view %arena[%kso_b] : buffer -> view<4xf32>
          %ks_b = view.load %ksv_b[%kv_head] : view<4xf32> -> f32
          view.store %ks_b, %ks_lds[%w_p4] : f32, view<8xf32>
          %vso_b = index.add %vo_b, %c1024_o : offset
          %vsv_b = buffer.view %arena[%vso_b] : buffer -> view<4xf32>
          %vs_b = view.load %vsv_b[%kv_head] : view<4xf32> -> f32
          view.store %vs_b, %vs_lds[%w_p4] : f32, view<8xf32>
        }
      } else {
        vector.store %zero2i, %k_lds[%w_p4, %lane, %c0] : vector<2xi32>, view<8x32x2xi32>
        vector.store %zero2i, %v_lds[%w_p4, %lane, %c0] : vector<2xi32>, view<8x32x2xi32>
        scf.if %first {
          view.store %zero_f, %ks_lds[%w_p4] : f32, view<8xf32>
          view.store %zero_f, %vs_lds[%w_p4] : f32, view<8xf32>
        }
      }
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)""")

    for u in range(8):
        L.append(f"""      %key{u}_raw = index.add %j, %c{u}u : index
      %okl{u} = index.cmp uge, %key{u}_raw, %lo_abs : index
      %okh{u} = index.cmp ult, %key{u}_raw, %hi_abs : index
      %okc{u} = index.cmp ule, %key{u}_raw, %my_pos : index
      %ok0_{u} = scalar.andi %okl{u}, %okh{u} : i1
      %ok{u} = scalar.andi %ok0_{u}, %okc{u} : i1
      %kh{u}_qi = vector.load %k_lds[%c{u}u, %lane, %c0] : view<8x32x2xi32> -> vector<2xi32>
      %kh{u}_q = vector.bitcast %kh{u}_qi : vector<2xi32> to vector<8xi8>
      %kh{u}_s = view.load %ks_lds[%c{u}u] : view<8xf32> -> f32
      %vh{u}_qi = vector.load %v_lds[%c{u}u, %lane, %c0] : view<8x32x2xi32> -> vector<2xi32>
      %vh{u}_q = vector.bitcast %vh{u}_qi : vector<2xi32> to vector<8xi8>
      %vh{u}_s = view.load %vs_lds[%c{u}u] : view<8xf32> -> f32
      %v{u} = vector.sitofp %vh{u}_q : vector<8xi8> to vector<8xf32>""")

    L.append(compute_blk.rstrip())
    L.append("""      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      scf.yield %mx7_0, %la7_0, %aa7_0, %mx7_1, %la7_1, %aa7_1, %mx7_2, %la7_2, %aa7_2, %mx7_3, %la7_3, %aa7_3, %mx7_4, %la7_4, %aa7_4, %mx7_5, %la7_5, %aa7_5 : f32, f32, vector<8xf32>, f32, f32, vector<8xf32>, f32, f32, vector<8xf32>, f32, f32, vector<8xf32>, f32, f32, vector<8xf32>, f32, f32, vector<8xf32>
    }
    scf.if %my_live {
      %acc_view = buffer.view %part_acc[%zero] : buffer -> view<[%tokens]x24x64x32x8xf32>
      %ml_view = buffer.view %part_ml[%zero] : buffer -> view<[%tokens]x24x64x2xf32>""")
    for h in range(6):
        L.append(f"""      vector.store %af_{h}, %acc_view[%my_tok_b, %head{h}, %split, %lane, %c0] : vector<8xf32>, view<[%tokens]x24x64x32x8xf32>
      scf.if %first {{
        view.store %mf_{h}, %ml_view[%my_tok_b, %head{h}, %split, 0] : f32, view<[%tokens]x24x64x2xf32>
        view.store %lf_{h}, %ml_view[%my_tok_b, %head{h}, %split, 1] : f32, view<[%tokens]x24x64x2xf32>
      }}""")
    L.append("""    }
  }
  }
  kernel.return
}
""")
    return "\n".join(L)
