#!/usr/bin/env python3
"""
Build a Loom Qwen3.8-27B (KV int8) + DFlash 2 speculative decoding package.

Usage:
  python3 src/build_27b_dflash2.py <out_dir> \\
    --base-pkg /path/to/Qwen3.8-27B-UD-Q4_K_XL-loom-kvq8 \\
    --ref-35b /path/to/Qwen3.6-35B-A3B-loom \\
    --draft-gguf /path/to/Qwen3.8-27B-DFlash2-Q4_K_M.gguf \\
    --recommended
"""
import argparse, json, os, re, shutil, sys
from pathlib import Path
from opt_kernels import build_q4_draft_opt_kernels, emit_attention_split_t8

BASE_27B = Path(os.environ.get("LOOM_BASE_27B_PKG", ""))
REF_35B = Path(os.environ.get("LOOM_REF_35B_PKG", ""))
DFLASH2_GGUF = Path(os.environ.get("DFLASH2_GGUF", ""))
MAIN_GGUF = Path(os.environ.get("MAIN_GGUF", ""))


def extract_lines(path: Path, start_marker: str, end_marker: str) -> str:
    txt = path.read_text()
    i = txt.index(start_marker)
    j = txt.index(end_marker, i)
    return txt[i:j]


def build_dfl_kernels_from_35b(swa_ring: bool = False) -> str:
    # 1. Extract g_mv_q8_0_k4096_* (4 kernels) from 35B
    k4096 = extract_lines(
        REF_35B / "program" / "llm.loom",
        'kernel.def export("g_mv_q8_0_k4096_q8_r1")',
        'kernel.def export("g_mv_q8_0_k6144_q8_r1")',
    )

    # 2. Extract g_dfl_* kernels from 35B
    dfl = extract_lines(
        REF_35B / "program" / "llm.loom",
        'kernel.def export("g_dfl_rope_info")',
        'config.decl @llm.prep_blocks : i64',
    )

    # Adapt g_dfl_tap: hidden 2048 (64x32) -> 5120 (160x32), 8 taps -> 5 taps
    dfl = dfl.replace(
        "%slot = index.assume %slot_arg [range(%slot_arg, 0, 7)] : index",
        "%slot = index.assume %slot_arg [range(%slot_arg, 0, 4)] : index",
    )
    # Only replace inside g_dfl_tap and g_dfl_add_norm carefully
    idx_tap_start = dfl.index('kernel.def export("g_dfl_tap")')
    idx_tap_end   = dfl.index('func.def inline @g_dfl_kv_offset')
    tap = dfl[idx_tap_start:idx_tap_end]
    tap = tap.replace("%groups = index.constant 64 : index", "%groups = index.constant 160 : index")
    tap = tap.replace("[range(%lane, 0, 63)]", "[range(%lane, 0, 159)]")
    tap = tap.replace("view<[%tokens]x64x32xf32>", "view<[%tokens]x160x32xf32>")
    tap = tap.replace("view<[%tokens]x8x64x32xf32>", "view<[%tokens]x5x160x32xf32>")
    dfl = dfl[:idx_tap_start] + tap + dfl[idx_tap_end:]

    # Adapt g_dfl_kv_store & g_dfl_attention: 6 layers (0..5) -> 5 layers (0..4), window 4095 -> 2047
    dfl = dfl.replace(
        "%layer = index.assume %layer_arg [range(%layer_arg, 0, 5)] : index",
        "%layer = index.assume %layer_arg [range(%layer_arg, 0, 4)] : index",
    )
    dfl = dfl.replace(
        "%window_tail = index.constant 4095 : index",
        "%window_tail = index.constant 2047 : index",
    )

    # Adapt g_dfl_add_norm: hidden 2048 (64x32) -> 5120 (160x32)
    idx_an_start = dfl.index('kernel.def export("g_dfl_add_norm")')
    idx_an_end   = dfl.index('kernel.def export("g_dfl_prepare")')
    an = dfl[idx_an_start:idx_an_end]
    an = an.replace("%groups = index.constant 64 : index", "%groups = index.constant 160 : index")
    an = an.replace("%count = scalar.constant 2048.0 : f32", "%count = scalar.constant 5120.0 : f32")
    an = an.replace("[range(%lane, 0, 63)]", "[range(%lane, 0, 159)]")
    an = an.replace("view<[%tokens]x64x32xf32>", "view<[%tokens]x160x32xf32>")
    an = an.replace("view<64x32xf32>", "view<160x32xf32>")
    dfl = dfl[:idx_an_start] + an + dfl[idx_an_end:]

    # Adapt g_dfl_prepare: bs_full 16 -> 8, mask 248077 -> 248070
    idx_pr_start = dfl.index('kernel.def export("g_dfl_prepare")')
    pr = dfl[idx_pr_start:]
    pr = pr.replace("%bs_full = index.constant 16 : index", "%bs_full = index.constant 8 : index")
    pr = pr.replace("%mask = scalar.constant 248077 : i32", "%mask = scalar.constant 248070 : i32")
    dfl = dfl[:idx_pr_start] + pr

    if swa_ring:
        # Replace paged g_dfl_kv_offset with a fixed 2048-position ring buffer per row:
        # offset = row * 41943040 + plane * 4194304 + (position % 2048) * 2048
        idx_off_s = dfl.index("func.def inline @g_dfl_kv_offset(")
        idx_off_e = dfl.index('kernel.def export("g_dfl_kv_store")')
        ring_fn = """// SWA-2048 fixed ring buffer offset in carry (40 MiB/row: 10 planes x 2048 pos x 2048 B).
func.def inline @g_dfl_kv_offset(%origins: buffer, %row: index, %position: index, %blocks: index, %plane: index, %pool: index) -> (offset) {
  %c2048 = index.constant 2048 : index
  %row_stride = index.constant 41943040 : offset
  %plane_bytes = index.constant 4194304 : offset
  %pos_bytes = index.constant 2048 : offset
  %bounded_row = index.assume %row [range(%row, 0, 1024)] : index
  %bounded_plane = index.assume %plane [range(%plane, 0, 9)] : index
  %bounded_pos = index.assume %position [range(%position, 0, 262143)] : index
  %ring_pos = index.rem %bounded_pos, %c2048 : index
  %r_off = index.scale %bounded_row, %row_stride : index, offset -> offset
  %p_off = index.scale %bounded_plane, %plane_bytes : index, offset -> offset
  %s_off = index.scale %ring_pos, %pos_bytes : index, offset -> offset
  %rp = index.add %r_off, %p_off : offset
  %bytes = index.add %rp, %s_off : offset
  func.return %bytes : offset
}

"""
        dfl = dfl[:idx_off_s] + ring_fn + dfl[idx_off_e:]
        # In g_dfl_kv_store and g_dfl_attention, V plane is at k_off + 4194304 (1 ring plane)
        old_ps = "    %plane_stride = index.scale %pool, %pos_bytes : index, offset -> offset"
        new_ps = "    %plane_stride = index.constant 4194304 : offset"
        assert dfl.count(old_ps) == 2, f"expected 2 plane_stride occurrences, got {dfl.count(old_ps)}"
        dfl = dfl.replace(old_ps, new_ps)

    return k4096 + "\n" + dfl


DFLASH2_CUSTOM_KERNELS = r'''
// ---- DFlash 2 custom kernels ----

// 2-tap dynamic depthwise convolution (kernel_size=2, group_size=16, n_groups=320, hidden=5120).
// side = 0 (pre-Attn / pre-FFN) or 1 (post-Attn / post-FFN).
// dynamic layout: [tokens, side=2, tap=2, n_groups=320] f32
// base layout:    [side=2, tap=2, 160, 32] f32 (each of 160 lanes handles 2 groups of 16 channels)
// out[t, c] = (base[side,0,c] + dyn[t,side,0,c/16]) * x[t,c]
//           + (pos_in_blk > 0 ? (base[side,1,c] + dyn[t,side,1,c/16]) * x[t-1,c] : 0)
kernel.def export("g_dfl2_conv") @g_dfl2_conv(%tokens: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%tokens_arg: index, %bsz_arg: index, %side_arg: index, %x: buffer, %dynamic: buffer, %base: buffer, %out: buffer) {
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %bsz = index.assume %bsz_arg [range(%bsz_arg, 1, 16)] : index
  %side = index.assume %side_arg [range(%side_arg, 0, 1)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [range(%token_id, 0, 2147483646), lt(%token_id, %tokens)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %groups = index.constant 160 : index
  %active = index.cmp ult, %lane, %groups : index
  scf.if %active {
    %bl = index.assume %lane [range(%lane, 0, 159)] : index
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
    %o_view = buffer.view %out[%zero] : buffer -> view<[%tokens]x160x32xf32>
    %d_view = buffer.view %dynamic[%zero] : buffer -> view<[%tokens]x2x2x320xf32>
    %b_view = buffer.view %base[%zero] : buffer -> view<2x2x160x32xf32>
    %zero32 = vector.splatf 0.0 : vector<32xf32>
    %d0_0 = view.load %d_view[%token, %side, %c0, %g0] : view<[%tokens]x2x2x320xf32> -> f32
    %d0_1 = view.load %d_view[%token, %side, %c0, %g1] : view<[%tokens]x2x2x320xf32> -> f32
    %d0_v0 = vector.splat %d0_0 : vector<16xf32>
    %d0_v1 = vector.splat %d0_1 : vector<16xf32>
    %d0 = vector.concat<0> %d0_v0, %d0_v1 : vector<16xf32>, vector<16xf32> -> vector<32xf32>
    %b0 = vector.load %b_view[%side, %c0, %bl, %c0] : view<2x2x160x32xf32> -> vector<32xf32>
    %w0 = vector.addf %b0, %d0 : vector<32xf32>
    %x0 = vector.load %x_view[%token, %bl, %c0] : view<[%tokens]x160x32xf32> -> vector<32xf32>
    %t0 = vector.mulf %w0, %x0 : vector<32xf32>
    %res = scf.if %has_prev -> (vector<32xf32>) {
      %d1_0 = view.load %d_view[%token, %side, %c1, %g0] : view<[%tokens]x2x2x320xf32> -> f32
      %d1_1 = view.load %d_view[%token, %side, %c1, %g1] : view<[%tokens]x2x2x320xf32> -> f32
      %d1_v0 = vector.splat %d1_0 : vector<16xf32>
      %d1_v1 = vector.splat %d1_1 : vector<16xf32>
      %d1 = vector.concat<0> %d1_v0, %d1_v1 : vector<16xf32>, vector<16xf32> -> vector<32xf32>
      %b1 = vector.load %b_view[%side, %c1, %bl, %c0] : view<2x2x160x32xf32> -> vector<32xf32>
      %w1 = vector.addf %b1, %d1 : vector<32xf32>
      %x1 = vector.load %x_view[%prev_tok, %bl, %c0] : view<[%tokens]x160x32xf32> -> vector<32xf32>
      %t1 = vector.mulf %w1, %x1 : vector<32xf32>
      %sum = vector.addf %t0, %t1 : vector<32xf32>
      scf.yield %sum : vector<32xf32>
    } else {
      scf.yield %t0 : vector<32xf32>
    }
    vector.store %res, %o_view[%token, %bl, %c0] : vector<32xf32>, view<[%tokens]x160x32xf32>
  }
  kernel.return
}

// Exact Top-16 candidate extraction per draft row using the 1940 chunk maxima in %partials:
// Phase 1: pick top-16 chunks from 1940 chunk maxima (15 KB).
// Phase 2: load the 16*128 = 2048 logits of those chunks into LDS (8 KB) and extract exact top-16.
// Proof: any element outside the top-16 chunks is <= its chunk max <= all 16 top-chunk maxima,
// so at least 16 elements are >= it. Thus exact full-vocab top-16 is guaranteed to lie in these 2048 logits.
kernel.def export("g_dfl2_topk16") @g_dfl2_topk16(%spans: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%spans, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%spans_arg: index, %metadata: buffer, %partials: buffer, %logits: buffer, %cand_ids: buffer, %cand_vals: buffer) {
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %span_id = kernel.workgroup.id<x> : index
  %span = index.assume %span_id [lt(%span_id, %spans)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c16 = index.constant 16 : index
  %c128 = index.constant 128 : index
  %c256 = index.constant 256 : index
  %c2048 = index.constant 2048 : index
  %chunks = index.constant 1940 : index
  %c0_i32 = scalar.constant 0 : i32
  %neg_inf = scalar.constant -3.0e38 : f32
  %pos_inf = scalar.constant 3.0e38 : f32
  %big = scalar.constant 2147483647 : i32
  %header = buffer.view %metadata[%zero] : buffer -> view<4xi32>
  %count32 = view.load %header[0] : view<4xi32> -> i32
  %count_bound = scalar.assume %count32 [range(%count32, 0, 8192)] : i32
  %count = index.cast %count_bound : i32 to index
  %live_span = index.cmp ult, %span, %count : index
  // LDS: top_chunks[16] (64B) + vals[2048] (8192B) + ids[2048] (8192B) = 16448B
  %lds_bytes = index.constant 16448 : offset
  %lds = buffer.alloca<workgroup> align(16) %lds_bytes : buffer
  %tc_lds = buffer.view %lds[%zero] : buffer -> view<16xi32>
  %c64o = index.constant 64 : offset
  %val_lds = buffer.view %lds[%c64o] : buffer -> view<2048xf32>
  %c8256o = index.constant 8256 : offset
  %id_lds = buffer.view %lds[%c8256o] : buffer -> view<2048xi32>
  scf.if %live_span {
    %first = index.cmp eq, %lane, %c0 : index
    %partial_view = buffer.view %partials[%zero] : buffer -> view<[%spans]x1940x2xi32>
    // Phase 1: top-16 chunks from 1940 chunk maxima
    %pv1, %pi1 = scf.for %r = [%c0 to %c16 step %c1](%pv = %pos_inf : f32, %pi = %c0_i32 : i32) -> (f32, i32) {
      %minus_one = scalar.constant -1 : i32
      %first_round = index.cmp eq, %r, %c0 : index
      %floor_i = scf.select %first_round, %minus_one, %pi : i32
      %lv, %li = scf.for %c = [%lane to %chunks step %c256](%bv = %neg_inf : f32, %bi = %big : i32) -> (f32, i32) {
        %bc = index.assume %c [range(%c, 0, 1939)] : index
        %bits = view.load %partial_view[%span, %bc, %c0] : view<[%spans]x1940x2xi32> -> i32
        %x = scalar.bitcast %bits : i32 to f32
        %c32 = index.cast %bc : index to i32
        %below = scalar.cmpf olt, %x, %pv : f32
        %tie = scalar.cmpf oeq, %x, %pv : f32
        %after = scalar.cmpi sgt, %c32, %floor_i : i32
        %tie_after = scalar.andi %tie, %after : i1
        %eligible = scalar.ori %below, %tie_after : i1
        %greater = scalar.cmpf ogt, %x, %bv : f32
        %take = scalar.andi %eligible, %greater : i1
        %nv = scf.select %take, %x, %bv : f32
        %ni = scf.select %take, %c32, %bi : i32
        scf.yield %nv, %ni : f32, i32
      }
      %best = kernel.workgroup.reduce<maxnumf> %lv : f32
      %is_best = scalar.cmpf oeq, %lv, %best : f32
      %cand_c = scf.select %is_best, %li, %big : i32
      %winner = kernel.workgroup.reduce<minsi> %cand_c : i32
      scf.if %first {
        %rr = index.assume %r [range(%r, 0, 15)] : index
        view.store %winner, %tc_lds[%rr] : i32, view<16xi32>
      }
      scf.yield %best, %winner : f32, i32
    }
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    // Phase 2: load 16*128 = 2048 candidate logits into LDS once
    %logit_view = buffer.view %logits[%zero] : buffer -> view<[%spans]x248320xf32>
    scf.for %idx = [%lane to %c2048 step %c256] {
      %bidx = index.assume %idx [range(%idx, 0, 2047)] : index
      %ci_raw = index.div %bidx, %c128 : index
      %ci = index.assume %ci_raw [range(%ci_raw, 0, 15)] : index
      %off_raw = index.rem %bidx, %c128 : index
      %off = index.assume %off_raw [range(%off_raw, 0, 127)] : index
      %ch32 = view.load %tc_lds[%ci] : view<16xi32> -> i32
      %ch_b = scalar.assume %ch32 [range(%ch32, 0, 1939)] : i32
      %ch = index.cast %ch_b : i32 to index
      %v_raw = index.madd %ch, %c128, %off : index
      %v = index.assume %v_raw [range(%v_raw, 0, 248319)] : index
      %lv = view.load %logit_view[%span, %v] : view<[%spans]x248320xf32> -> f32
      %v32 = index.cast %v : index to i32
      view.store %lv, %val_lds[%bidx] : f32, view<2048xf32>
      view.store %v32, %id_lds[%bidx] : i32, view<2048xi32>
    }
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    // Phase 3: exact top-16 over the 2048 LDS elements
    %cid_view = buffer.view %cand_ids[%zero] : buffer -> view<[%spans]x16xi32>
    %cval_view = buffer.view %cand_vals[%zero] : buffer -> view<[%spans]x16xf32>
    %last_v, %last_i = scf.for %r = [%c0 to %c16 step %c1](%pv = %pos_inf : f32, %pi = %c0_i32 : i32) -> (f32, i32) {
      %minus_one = scalar.constant -1 : i32
      %first_round = index.cmp eq, %r, %c0 : index
      %floor_i = scf.select %first_round, %minus_one, %pi : i32
      %lv, %li = scf.for %p = [%lane to %c2048 step %c256](%bv = %neg_inf : f32, %bi = %big : i32) -> (f32, i32) {
        %bp = index.assume %p [range(%p, 0, 2047)] : index
        %x = view.load %val_lds[%bp] : view<2048xf32> -> f32
        %v32 = view.load %id_lds[%bp] : view<2048xi32> -> i32
        %below = scalar.cmpf olt, %x, %pv : f32
        %tie = scalar.cmpf oeq, %x, %pv : f32
        %after = scalar.cmpi sgt, %v32, %floor_i : i32
        %tie_after = scalar.andi %tie, %after : i1
        %eligible = scalar.ori %below, %tie_after : i1
        %greater = scalar.cmpf ogt, %x, %bv : f32
        %take = scalar.andi %eligible, %greater : i1
        %nv = scf.select %take, %x, %bv : f32
        %ni = scf.select %take, %v32, %bi : i32
        scf.yield %nv, %ni : f32, i32
      }
      %best = kernel.workgroup.reduce<maxnumf> %lv : f32
      %is_best = scalar.cmpf oeq, %lv, %best : f32
      %cand_id = scf.select %is_best, %li, %big : i32
      %winner = kernel.workgroup.reduce<minsi> %cand_id : i32
      scf.if %first {
        %rr = index.assume %r [range(%r, 0, 15)] : index
        view.store %winner, %cid_view[%span, %rr] : i32, view<[%spans]x16xi32>
        view.store %best, %cval_view[%span, %rr] : f32, view<[%spans]x16xf32>
      }
      scf.yield %best, %winner : f32, i32
    }
  }
  kernel.return
}

// DFlash 2 greedy selector walk on GPU: 1 workgroup (128 threads = 16 candidates x 8 Q8_0 blocks of 32 dims) per block.
// For step j = 0..depth-1 (block pos = j+1):
//   score[k] = U_{pos}(cand[k]) + sum_{d=0..255} A(prev)[d] * H(h_{pos})[d] * B(cand[k])[d]
//   prev = cand[argmax_k score[k]]
//   proposals[b * depth + j] = prev
kernel.def export("g_dfl2_selector_walk") @g_dfl2_selector_walk(%blocks: index) {
  %c1 = index.constant 1 : index
  %c128 = index.constant 128 : index
  kernel.launch.config workgroups(%blocks, %c1, %c1) workgroup_size(%c128, %c1, %c1) : index
} launch(%blocks_arg: index, %tokens_arg: index, %depth_arg: index, %bsz_arg: index, %draft_meta: buffer, %draft_ids: buffer, %gate: buffer, %cand_ids: buffer, %cand_vals: buffer, %w_prev: buffer, %w_next: buffer, %proposals: buffer) {
  %blocks = index.assume %blocks_arg [range(%blocks_arg, 1, 1024)] : index
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %depth = index.assume %depth_arg [range(%depth_arg, 1, 7)] : index
  %bsz = index.assume %bsz_arg [range(%bsz_arg, 2, 16)] : index
  %b_id = kernel.workgroup.id<x> : index
  %b = index.assume %b_id [range(%b_id, 0, 2147483646), lt(%b_id, %blocks)] : index
  %tid_id = kernel.workitem.id<x> : index
  %tid = index.assume %tid_id [range(%tid_id, 0, 127)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c8 = index.constant 8 : index
  %c16 = index.constant 16 : index
  %c0_i32 = scalar.constant 0 : i32
  %max_tok = scalar.constant 248319 : i32
  %zero_f = scalar.constant 0.0 : f32
  %neg_inf = scalar.constant -3.0e38 : f32
  %row_stride = index.constant 272 : offset
  %blk_stride = index.constant 34 : offset
  %cand_k_raw = index.div %tid, %c8 : index
  %cand_k = index.assume %cand_k_raw [range(%cand_k_raw, 0, 15)] : index
  %blk_raw = index.rem %tid, %c8 : index
  %blk = index.assume %blk_raw [range(%blk_raw, 0, 7)] : index
  %blk_off = index.scale %blk, %blk_stride : index, offset -> offset
  %is_head_lane = index.cmp eq, %blk, %c0 : index
  %is_t0 = index.cmp eq, %tid, %c0 : index
  %dh = buffer.view %draft_meta[%zero] : buffer -> view<4xi32>
  %count32 = view.load %dh[0] : view<4xi32> -> i32
  %eos = view.load %dh[1] : view<4xi32> -> i32
  %count_b = scalar.assume %count32 [range(%count32, 0, 1024)] : i32
  %count = index.cast %count_b : i32 to index
  %live = index.cmp ult, %b, %count : index
  // Workgroup scratch: 16 f32 scores + 1 i32 current prev token
  %lds_bytes = index.constant 128 : offset
  %lds = buffer.alloca<workgroup> align(16) %lds_bytes : buffer
  %scores_lds = buffer.view %lds[%zero] : buffer -> view<16xf32>
  %c64o = index.constant 64 : offset
  %prev_lds = buffer.view %lds[%c64o] : buffer -> view<1xi32>
  %row_cap = index.mul %blocks, %depth : index
  %dids = buffer.view %draft_ids[%zero] : buffer -> view<[%tokens]xi32>
  %gate_v = buffer.view %gate[%zero] : buffer -> view<[%tokens]x8x32xf32>
  %cid_v = buffer.view %cand_ids[%zero] : buffer -> view<[%row_cap]x16xi32>
  %cval_v = buffer.view %cand_vals[%zero] : buffer -> view<[%row_cap]x16xf32>
  %prop_v = buffer.view %proposals[%zero] : buffer -> view<[%row_cap]xi32>
  %base_tok = index.mul %b, %bsz : index
  scf.if %is_t0 {
    %anch_ok = index.cmp ult, %base_tok, %tokens : index
    %anch_c = scf.select %anch_ok, %base_tok, %c0 : index
    %anch_b = index.assume %anch_c [range(%anch_c, 0, 2147483646), lt(%anch_c, %tokens)] : index
    %anch = view.load %dids[%anch_b] : view<[%tokens]xi32> -> i32
    view.store %anch, %prev_lds[0] : i32, view<1xi32>
  }
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %bw32 = scalar.constant 32 : i32
  %d4 = scalar.constant 4 : i32
  %d2 = scalar.constant 2 : i32
  %d1 = scalar.constant 1 : i32
  scf.for %j = [%c0 to %depth step %c1] {
    %row_raw = index.madd %b, %depth, %j : index
    %row_ok = index.cmp ult, %row_raw, %row_cap : index
    %pos_raw = index.add %base_tok, %j : index
    %pos1_raw = index.add %pos_raw, %c1 : index
    %pos_ok = index.cmp ult, %pos1_raw, %tokens : index
    %step_live0 = scalar.andi %live, %row_ok : i1
    %step_live = scalar.andi %step_live0, %pos_ok : i1
    scf.if %step_live {
      %row = index.assume %row_raw [range(%row_raw, 0, 2147483646), lt(%row_raw, %row_cap)] : index
      %pos = index.assume %pos1_raw [range(%pos1_raw, 0, 2147483646), lt(%pos1_raw, %tokens)] : index
      %prev32_raw = view.load %prev_lds[0] : view<1xi32> -> i32
      %prev32_lo = scalar.maxsi %prev32_raw, %c0_i32 : i32
      %prev32_cl = scalar.minsi %prev32_lo, %max_tok : i32
      %prev32_b = scalar.assume %prev32_cl [range(%prev32_cl, 0, 248319)] : i32
      %prev_idx = index.cast %prev32_b : i32 to index
      %prev_ro = index.scale %prev_idx, %row_stride : index, offset -> offset
      %prev_o = index.add %prev_ro, %blk_off : offset
      %cand32_raw = view.load %cid_v[%row, %cand_k] : view<[%row_cap]x16xi32> -> i32
      %cand32_lo = scalar.maxsi %cand32_raw, %c0_i32 : i32
      %cand32_cl = scalar.minsi %cand32_lo, %max_tok : i32
      %cand32_b = scalar.assume %cand32_cl [range(%cand32_cl, 0, 248319)] : i32
      %cand_idx = index.cast %cand32_b : i32 to index
      %cand_ro = index.scale %cand_idx, %row_stride : index, offset -> offset
      %cand_o = index.add %cand_ro, %blk_off : offset
      %a_vec = func.call @g_q8_0_values(%w_prev, %prev_o, %c0) : (buffer, offset, index) -> (vector<32xf32>)
      %b_vec = func.call @g_q8_0_values(%w_next, %cand_o, %c0) : (buffer, offset, index) -> (vector<32xf32>)
      %g_vec = vector.load %gate_v[%pos, %blk, %c0] : view<[%tokens]x8x32xf32> -> vector<32xf32>
      %ag = vector.mulf %a_vec, %g_vec : vector<32xf32>
      %agb = vector.mulf %ag, %b_vec : vector<32xf32>
      %part = vector.reduce<addf> %agb, %zero_f : vector<32xf32>, f32
      %s4r, %s4u = kernel.subgroup.shuffle<xor> %part, %d4, %bw32 : f32, i32, i32
      %s4 = scalar.addf %part, %s4r : f32
      %s2r, %s2u = kernel.subgroup.shuffle<xor> %s4, %d2, %bw32 : f32, i32, i32
      %s2 = scalar.addf %s4, %s2r : f32
      %s1r, %s1u = kernel.subgroup.shuffle<xor> %s2, %d1, %bw32 : f32, i32, i32
      %dot = scalar.addf %s2, %s1r : f32
      scf.if %is_head_lane {
        %u_val = view.load %cval_v[%row, %cand_k] : view<[%row_cap]x16xf32> -> f32
        %tot = scalar.addf %u_val, %dot : f32
        view.store %tot, %scores_lds[%cand_k] : f32, view<16xf32>
      }
    }
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %do_pick = scalar.andi %step_live, %is_t0 : i1
    scf.if %do_pick {
      %row = index.assume %row_raw [range(%row_raw, 0, 2147483646), lt(%row_raw, %row_cap)] : index
      %best_v, %best_k = scf.for %k = [%c0 to %c16 step %c1](%bv = %neg_inf : f32, %bk = %c0 : index) -> (f32, index) {
        %kb = index.assume %k [range(%k, 0, 15)] : index
        %sv = view.load %scores_lds[%kb] : view<16xf32> -> f32
        %gt = scalar.cmpf ogt, %sv, %bv : f32
        %nv = scf.select %gt, %sv, %bv : f32
        %nk = scf.select %gt, %kb, %bk : index
        scf.yield %nv, %nk : f32, index
      }
      %bkb = index.assume %best_k [range(%best_k, 0, 15)] : index
      %picked = view.load %cid_v[%row, %bkb] : view<[%row_cap]x16xi32> -> i32
      view.store %picked, %prev_lds[0] : i32, view<1xi32>
      // Map extra EOS 248044 to service terminal EOS
      %eid0 = scalar.constant 248044 : i32
      %is_e = scalar.cmpi eq, %picked, %eid0 : i32
      %out_tok = scf.select %is_e, %eos, %picked : i32
      view.store %out_tok, %prop_v[%row] : i32, view<[%row_cap]xi32>
    }
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  }
  kernel.return
}
'''


def emit_gemm_templates(draft_quant: str = "q8_0") -> str:
    if draft_quant == "q8_0":
        specs = [
            ("df2_fc",   139264000, "q8_0"),
            ("df2_cprj", 6963200,   "q8_0"),
            ("df2_qo",   22282240,  "q8_0"),
            ("df2_kv",   5570560,   "q8_0"),
            ("df2_ffn",  94699520,  "q8_0"),
            ("df2_selh", 1392640,   "q8_0"),
        ]
    elif draft_quant == "q4_k_m":
        specs = [
            ("df2_fc",     73728000, "q4_k"),
            ("df2_cprj",   3686400,  "q4_k"),
            ("df2_qo",     11796480, "q4_k"),
            ("df2_kv",     2949120,  "q4_k"),
            ("df2_kv_q6",  4300800,  "q6_k"),
            ("df2_ffn",    50135040, "q4_k"),
            ("df2_ffn_q6", 73113600, "q6_k"),
            ("df2_selh",   737280,   "q4_k"),
        ]
    else:
        raise ValueError(f"unsupported draft_quant: {draft_quant}")
    out = []
    for tag, sz, qt in specs:
        for suf, kname in [("", f"g_gemm_{qt}_store"), ("_m128", f"g_gemm_{qt}_store_m128"), ("_m256", f"g_gemm_{qt}_store_m256")]:
            t = f"@sel_{tag}{suf}"
            out.append(
                f"template.decl {t}(%g0: index, %g1: index, %a0: index, %a1: index, %a2: index, %a3: buffer, %a4: buffer, %a5: view<{sz}xi8>, %a6: buffer)\n"
                f"template.def<{t}> target(@rdna3) {t}_rdna3(%g0: index, %g1: index, %a0: index, %a1: index, %a2: index, %a3: buffer, %a4: buffer, %a5: view<{sz}xi8>, %a6: buffer) {{\n"
                f"  kernel.launch @{kname}[%g0, %g1](%a0, %a1, %a2, %a3, %a4, %a5, %a6) : [index, index](index, index, index, buffer, buffer, view<{sz}xi8>, buffer)\n"
                f"  template.return\n}}\n"
                f"template.def<{t}> target(@rdna4) {t}_rdna4(%g0: index, %g1: index, %a0: index, %a1: index, %a2: index, %a3: buffer, %a4: buffer, %a5: view<{sz}xi8>, %a6: buffer) {{\n"
                f"  kernel.launch @{kname}_rdna4[%g0, %g1](%a0, %a1, %a2, %a3, %a4, %a5, %a6) : [index, index](index, index, index, buffer, buffer, view<{sz}xi8>, buffer)\n"
                f"  template.return\n}}\n"
            )
    return "\n".join(out)


def draft_tensor_spec(draft_quant: str, name: str, il: int = 0):
    """Return (bytes, qtype, gemm_tag) for a draft tensor."""
    if draft_quant == "q8_0":
        tbl = {
            "fc":       (139264000, "q8_0", "df2_fc"),
            "cprj":     (6963200,   "q8_0", "df2_cprj"),
            "qo":       (22282240,  "q8_0", "df2_qo"),
            "attn_k":   (5570560,   "q8_0", "df2_kv"),
            "attn_v":   (5570560,   "q8_0", "df2_kv"),
            "ffn_gu":   (94699520,  "q8_0", "df2_ffn"),
            "ffn_down": (94699520,  "q8_0", "df2_ffn"),
            "selh":     (1392640,   "q8_0", "df2_selh"),
            "sel_emb":  (67543040,  "q8_0", ""),
        }
        return tbl[name]
    elif draft_quant == "q4_k_m":
        if name == "attn_v" and il in (2, 4):
            return (4300800, "q6_k", "df2_kv_q6")
        if name == "ffn_down" and il in (2, 4):
            return (73113600, "q6_k", "df2_ffn_q6")
        tbl = {
            "fc":       (73728000, "q4_k", "df2_fc"),
            "cprj":     (3686400,  "q4_k", "df2_cprj"),
            "qo":       (11796480, "q4_k", "df2_qo"),
            "attn_k":   (2949120,  "q4_k", "df2_kv"),
            "attn_v":   (2949120,  "q4_k", "df2_kv"),
            "ffn_gu":   (50135040, "q4_k", "df2_ffn"),
            "ffn_down": (50135040, "q4_k", "df2_ffn"),
            "selh":     (737280,   "q4_k", "df2_selh"),
            "sel_emb":  (35758080, "q4_k", ""),
        }
        return tbl[name]
    raise ValueError(draft_quant)


def emit_gemm_call(tag: str, sz: int, n_var: str, k_var: str, x16: str, sc: str, w: str, y: str, indent="  ") -> str:
    return (
        f"{indent}scf.if %big {{\n"
        f"{indent}  scf.if %huge {{\n"
        f"{indent}    template.apply<@sel_{tag}_m256>(%tp, {n_var}, %tp, {k_var}, {n_var}, {x16}, {sc}, {w}, {y}) : (index, index, index, index, index, buffer, buffer, view<{sz}xi8>, buffer)\n"
        f"{indent}  }} else {{\n"
        f"{indent}    template.apply<@sel_{tag}_m128>(%tp, {n_var}, %tp, {k_var}, {n_var}, {x16}, {sc}, {w}, {y}) : (index, index, index, index, index, buffer, buffer, view<{sz}xi8>, buffer)\n"
        f"{indent}  }}\n"
        f"{indent}}} else {{\n"
        f"{indent}  template.apply<@sel_{tag}>(%tp, {n_var}, %tp, {k_var}, {n_var}, {x16}, {sc}, {w}, {y}) : (index, index, index, index, index, buffer, buffer, view<{sz}xi8>, buffer)\n"
        f"{indent}}}\n"
    )


def emit_mm_or_mv(uid: str, tag: str, sz: int, k_dim: int, k_var: str, n_var: str, x16: str, sc: str, xq: str, w: str, y: str, qtype: str = "q8_0") -> str:
    if k_dim in (17408, 25600):
        mv_r1  = f"g_mv_{qtype}_k{k_dim}_q8_r8"
        mv_t4  = f"g_mv_{qtype}_k{k_dim}_t4_q8_r8"
        mv_t8  = f"g_mv_{qtype}_k{k_dim}_t8_q8"
        mv_t16 = f"g_mv_{qtype}_k{k_dim}_t16_q8_r32"
    else:
        mv_r1  = f"g_mv_{qtype}_k{k_dim}_q8_r1"
        mv_t4  = f"g_mv_{qtype}_k{k_dim}_t4_q8_r1"
        mv_t8  = f"g_mv_{qtype}_k{k_dim}_t8_q8"
        mv_t16 = f"g_mv_{qtype}_k{k_dim}_t16_q8"
    gemm_blk = emit_gemm_call(tag, sz, n_var, k_var, x16, sc, w, y, indent="    ")
    return (
        f"  scf.if %mm {{\n"
        f"{gemm_blk}"
        f"  }} else {{\n"
        f"    scf.if %single {{\n"
        f"      kernel.launch @{mv_r1}[{n_var}, %t]({n_var}, %t, %zero_i32, {xq}, {w}, {y}) : [index, index](index, index, i32, buffer, view<{sz}xi8>, buffer)\n"
        f"    }} else {{\n"
        f"      %c4_{uid} = index.constant 4 : index\n"
        f"      %le4_{uid} = index.cmp ule, %t, %c4_{uid} : index\n"
        f"      %c8_{uid} = index.constant 8 : index\n"
        f"      %le8_{uid} = index.cmp ule, %t, %c8_{uid} : index\n"
        f"      scf.if %le4_{uid} {{\n"
        f"        kernel.launch @{mv_t4}[{n_var}, %t]({n_var}, %t, %zero_i32, {xq}, {w}, {y}) : [index, index](index, index, i32, buffer, view<{sz}xi8>, buffer)\n"
        f"      }} else {{\n"
        f"        scf.if %le8_{uid} {{\n"
        f"          kernel.launch @{mv_t8}[{n_var}, %t]({n_var}, %t, %zero_i32, {xq}, {w}, {y}) : [index, index](index, index, i32, buffer, view<{sz}xi8>, buffer)\n"
        f"        }} else {{\n"
        f"          kernel.launch @{mv_t16}[{n_var}, %t]({n_var}, %t, %zero_i32, {xq}, {w}, {y}) : [index, index](index, index, i32, buffer, view<{sz}xi8>, buffer)\n"
        f"        }}\n"
        f"      }}\n"
        f"    }}\n"
        f"  }}\n"
    )


def emit_dflash_warm(draft_quant: str = "q8_0", opt_draft: bool = False) -> str:
    fc_sz, fc_qt, fc_tag = draft_tensor_spec(draft_quant, "fc")
    use_fc_mv = opt_draft and (fc_qt == "q4_k")
    mm_thresh = 17 if use_fc_mv else 5
    lines = [
        f'// DFlash 2 catch-up ({draft_quant}, opt_draft={opt_draft}): fc (25600->5120) -> enc.output_norm -> 5 layers K/V -> g_dfl_kv_store.',
        'command.def public target(@device) @llm_dflash_warm() launch(%w_enc: buffer, %w_ctx: buffer, %features: buffer, %metadata: buffer, %origins: buffer, %arena: buffer, %tokens: buffer) {',
        '  %t = config.get @llm.tokens : index',
        f'  %c5_mm = index.constant {mm_thresh} : index',
        '  %c63_tp = index.constant 63 : index',
        '  %c64_tp = index.constant 64 : index',
        '  %tp_a = index.add %t, %c63_tp : index',
        '  %tp_b = index.div %tp_a, %c64_tp : index',
        '  %tp = index.mul %tp_b, %c64_tp : index',
        '  %mm = index.cmp uge, %t, %c5_mm : index',
        '  %spans = config.get @llm.spans : index',
        '  %context = config.get @llm.context : index',
        '  %pool = config.get @llm.pool : index',
        '  %c0 = index.constant 0 : index',
        '  %c1 = index.constant 1 : index',
        '  %c128 = index.constant 128 : index',
        '  %zero_i32 = scalar.constant 0 : i32',
        '  %single = index.cmp eq, %t, %c1 : index',
        '  %big = index.cmp uge, %tp, %c128 : index',
        '  %c256_rows = index.constant 256 : index',
        '  %t_rem256 = index.rem %tp, %c256_rows : index',
        '  %t_full256 = index.cmp eq, %t_rem256, %c0 : index',
        '  %t_ge256 = index.cmp uge, %tp, %c256_rows : index',
        '  %huge = scalar.andi %t_full256, %t_ge256 : i1',
        '  %nH = index.constant 5120 : index',
        '  %nDKV = index.constant 1024 : index',
        '  %nFEAT = index.constant 25600 : index',
        '  %scale_entry = index.constant 8 : offset',
        '  %scale_size = index.scale %tp, %scale_entry : index, offset -> offset',
        '  %feat16_bytes = index.constant 51200 : offset',
        '  %feat16_size = index.scale %tp, %feat16_bytes : index, offset -> offset',
        '  %features16 = buffer.alloca<global> align(256) %feat16_size : buffer',
        '  %features16q = buffer.alloca<global> align(256) %feat16_size : buffer',
        '  %s_features = buffer.alloca<global> align(256) %scale_size : buffer',
        '  %x_bytes = index.constant 20480 : offset',
        '  %x_size = index.scale %tp, %x_bytes : index, offset -> offset',
        '  %x = buffer.alloca<global> align(256) %x_size : buffer',
        '  %h = buffer.alloca<global> align(256) %x_size : buffer',
        '  %h16_bytes = index.constant 10240 : offset',
        '  %h16_size = index.scale %tp, %h16_bytes : index, offset -> offset',
        '  %h16 = buffer.alloca<global> align(256) %h16_size : buffer',
        '  %h16q = buffer.alloca<global> align(256) %h16_size : buffer',
        '  %s_h = buffer.alloca<global> align(256) %scale_size : buffer',
        '  %kv_bytes = index.constant 4096 : offset',
        '  %kv_size = index.scale %tp, %kv_bytes : index, offset -> offset',
        '  %k = buffer.alloca<global> align(256) %kv_size : buffer',
        '  %v = buffer.alloca<global> align(256) %kv_size : buffer',
        '  %info_bytes = index.constant 16 : offset',
        '  %info_size = index.scale %tp, %info_bytes : index, offset -> offset',
        '  %info = buffer.alloca<global> align(256) %info_size : buffer',
        '  %rinfo = buffer.alloca<global> align(256) %info_size : buffer',
        '  kernel.launch @g_token_info[%t](%t, %spans, %metadata, %info) : [index](index, index, buffer, buffer)',
        '  kernel.launch @g_dfl_rope_info[%t](%t, %spans, %c0, %metadata, %tokens, %info, %rinfo) : [index](index, index, index, buffer, buffer, buffer, buffer)',
        f'  %w_fc = command.parameter %w_enc, "fc.weight" : view<{fc_sz}xi8>',
        '  %w_encn = command.parameter %w_enc, "enc.output_norm.weight" : view<5120xf32>',
    ]
    if use_fc_mv:
        lines.extend([
            '  scf.if %mm {',
            '    kernel.launch @g_row_scale_f16[%t](%t, %nFEAT, %features, %s_features, %features16) : [index](index, index, buffer, buffer, buffer)',
            '  } else {',
            '    kernel.launch @g_quant_q8[%t, %nFEAT](%t, %nFEAT, %features, %features16q) : [index, index](index, index, buffer, buffer)',
            '  }',
        ])
        lines.append(emit_mm_or_mv("wfc", fc_tag, fc_sz, 25600, "%nFEAT", "%nH", "%features16", "%s_features", "%features16q", "%w_fc", "%x", qtype=fc_qt).rstrip())
    else:
        lines.append('  kernel.launch @g_row_scale_f16[%t](%t, %nFEAT, %features, %s_features, %features16) : [index](index, index, buffer, buffer, buffer)')
        lines.append(emit_gemm_call(fc_tag, fc_sz, "%nH", "%nFEAT", "%features16", "%s_features", "%w_fc", "%x", indent="  ").rstrip())
    lines.extend([
        '  kernel.launch @g_spec_rmsnorm[%t](%t, %x, %w_encn, %h) : [index](index, buffer, view<5120xf32>, buffer)',
        '  scf.if %mm {',
        '    kernel.launch @g_row_scale_f16[%t](%t, %nH, %h, %s_h, %h16) : [index](index, index, buffer, buffer, buffer)',
        '  } else {',
        '    kernel.launch @g_quant_q8[%t, %nH](%t, %nH, %h, %h16q) : [index, index](index, index, buffer, buffer)',
        '  }',
    ])
    for il in range(5):
        k_sz, k_qt, k_tag = draft_tensor_spec(draft_quant, "attn_k", il)
        v_sz, v_qt, v_tag = draft_tensor_spec(draft_quant, "attn_v", il)
        lines.extend([
            f'  %dk_{il} = command.parameter %w_ctx, "blk.{il}.attn_k.weight" : view<{k_sz}xi8>',
            f'  %dv_{il} = command.parameter %w_ctx, "blk.{il}.attn_v.weight" : view<{v_sz}xi8>',
            f'  %dkn_{il} = command.parameter %w_ctx, "blk.{il}.attn_k_norm.weight" : view<128xf32>',
        ])
        lines.append(emit_mm_or_mv(f"wk_{il}", k_tag, k_sz, 5120, "%nH", "%nDKV", "%h16", "%s_h", "%h16q", f"%dk_{il}", "%k", qtype=k_qt).rstrip())
        lines.append(emit_mm_or_mv(f"wv_{il}", v_tag, v_sz, 5120, "%nH", "%nDKV", "%h16", "%s_h", "%h16q", f"%dv_{il}", "%v", qtype=v_qt).rstrip())
        lines.extend([
            f'  %dl_{il} = index.constant {il} : index',
            f'  kernel.launch @g_dfl_kv_store[%t](%t, %dl_{il}, %context, %pool, %k, %v, %dkn_{il}, %info, %origins, %arena, %rinfo) : [index](index, index, index, index, buffer, buffer, view<128xf32>, buffer, buffer, buffer, buffer)',
        ])
    lines.extend([
        '  command.return',
        '}',
    ])
    return "\n".join(lines) + "\n"


def emit_dflash_propose(with_selector: bool, draft_quant: str = "q8_0", opt_draft: bool = False) -> str:
    cprj_sz, cprj_qt, cprj_tag = draft_tensor_spec(draft_quant, "cprj")
    qo_sz, qo_qt, qo_tag = draft_tensor_spec(draft_quant, "qo")
    fgu_sz, fgu_qt, fgu_tag = draft_tensor_spec(draft_quant, "ffn_gu")
    selh_sz, selh_qt, selh_tag = draft_tensor_spec(draft_quant, "selh")
    selemb_sz, _, _ = draft_tensor_spec(draft_quant, "sel_emb")
    lines = [
        f'// DFlash 2 proposals ({draft_quant}, with_selector={with_selector}): 5 layers + 2-tap dynamic conv + {"selector" if with_selector else "greedy top-1"}.',
        'command.def public target(@device) @llm_dflash_propose() launch(%w_embed: buffer, %w_draft: buffer, %w_ctx: buffer, %w_phead: buffer, %epoch: buffer, %target_tokens: buffer, %origins: buffer, %arena: buffer) {',
        '  %t = config.get @llm.tokens : index',
        '  %c5_mm = index.constant 17 : index',
        '  %c63_tp = index.constant 63 : index',
        '  %c64_tp = index.constant 64 : index',
        '  %tp_a = index.add %t, %c63_tp : index',
        '  %tp_b = index.div %tp_a, %c64_tp : index',
        '  %tp = index.mul %tp_b, %c64_tp : index',
        '  %mm = index.cmp uge, %t, %c5_mm : index',
        '  %spans = config.get @llm.spans : index',
        '  %context = config.get @llm.context : index',
        '  %pool = config.get @llm.pool : index',
        '  %c0 = index.constant 0 : index',
        '  %c1 = index.constant 1 : index',
        '  %c128 = index.constant 128 : index',
        '  %zero_i32 = scalar.constant 0 : i32',
        '  %one_i32 = scalar.constant 1 : i32',
        '  %single = index.cmp eq, %t, %c1 : index',
        '  %big = index.cmp uge, %tp, %c128 : index',
        '  %c256_rows = index.constant 256 : index',
        '  %t_rem256 = index.rem %tp, %c256_rows : index',
        '  %t_full256 = index.cmp eq, %t_rem256, %c0 : index',
        '  %t_ge256 = index.cmp uge, %tp, %c256_rows : index',
        '  %huge = scalar.andi %t_full256, %t_ge256 : i1',
        '  %nH = index.constant 5120 : index',
        '  %nDQ = index.constant 4096 : index',
        '  %nDKV = index.constant 1024 : index',
        '  %nDF = index.constant 17408 : index',
        '  %nCONV = index.constant 1280 : index',
        '  %nRANK = index.constant 256 : index',
        '  %scale_entry = index.constant 8 : offset',
        '  %scale_size = index.scale %tp, %scale_entry : index, offset -> offset',
        '  %epoch_spans = config.get @llm.epoch_spans : index',
        '  %epoch_tokens = config.get @llm.epoch_tokens : index',
        '  %width = config.get @llm.width : index',
        '  %depth = index.sub %width, %c1 : index',
        '  %bsz_full = index.constant 8 : index',
        '  %bsz = index.min %bsz_full, %width : index',
        '  %meta_bytes = index.constant 40976 : offset',
        '  %metadata = buffer.alloca<global> align(256) %meta_bytes : buffer',
        '  %rows_meta_bytes = index.constant 294928 : offset',
        '  %rows_meta = buffer.alloca<global> align(256) %rows_meta_bytes : buffer',
        '  %c4_o = index.constant 4 : offset',
        '  %word_size = index.scale %tp, %c4_o : index, offset -> offset',
        '  %tokens = buffer.alloca<global> align(256) %word_size : buffer',
        '  %slots = buffer.alloca<global> align(256) %word_size : buffer',
        '  %row_cap = index.mul %spans, %depth : index',
        '  %row_words = index.scale %row_cap, %c4_o : index, offset -> offset',
        '  %proposals = buffer.alloca<global> align(256) %row_words : buffer',
        '  %x_bytes = index.constant 20480 : offset',
        '  %x_size = index.scale %tp, %x_bytes : index, offset -> offset',
        '  %x = buffer.alloca<global> align(256) %x_size : buffer',
        '  %h = buffer.alloca<global> align(256) %x_size : buffer',
        '  %hc = buffer.alloca<global> align(256) %x_size : buffer',
        '  %y = buffer.alloca<global> align(256) %x_size : buffer',
        '  %yc = buffer.alloca<global> align(256) %x_size : buffer',
        '  %h16_bytes = index.constant 10240 : offset',
        '  %h16_size = index.scale %tp, %h16_bytes : index, offset -> offset',
        '  %h16 = buffer.alloca<global> align(256) %h16_size : buffer',
        '  %h16q = buffer.alloca<global> align(256) %h16_size : buffer',
        '  %s_h = buffer.alloca<global> align(256) %scale_size : buffer',
        '  %dyn_bytes = index.constant 5120 : offset',
        '  %dyn_size = index.scale %tp, %dyn_bytes : index, offset -> offset',
        '  %dyn = buffer.alloca<global> align(256) %dyn_size : buffer',
        '  %q_bytes = index.constant 16384 : offset',
        '  %q_size = index.scale %tp, %q_bytes : index, offset -> offset',
        '  %q = buffer.alloca<global> align(256) %q_size : buffer',
        '  %o = buffer.alloca<global> align(256) %q_size : buffer',
        '  %o16_bytes = index.constant 8192 : offset',
        '  %o16_size = index.scale %tp, %o16_bytes : index, offset -> offset',
        '  %o16 = buffer.alloca<global> align(256) %o16_size : buffer',
        '  %o16q = buffer.alloca<global> align(256) %o16_size : buffer',
        '  %s_o = buffer.alloca<global> align(256) %scale_size : buffer',
        '  %kv_bytes = index.constant 4096 : offset',
        '  %kv_size = index.scale %tp, %kv_bytes : index, offset -> offset',
        '  %k = buffer.alloca<global> align(256) %kv_size : buffer',
        '  %v = buffer.alloca<global> align(256) %kv_size : buffer',
        '  %f_bytes = index.constant 69632 : offset',
        '  %f_size = index.scale %tp, %f_bytes : index, offset -> offset',
        '  %f = buffer.alloca<global> align(256) %f_size : buffer',
        '  %fu = buffer.alloca<global> align(256) %f_size : buffer',
        '  %f16_bytes = index.constant 34816 : offset',
        '  %f16_size = index.scale %tp, %f16_bytes : index, offset -> offset',
        '  %f16 = buffer.alloca<global> align(256) %f16_size : buffer',
        '  %f16q = buffer.alloca<global> align(256) %f16_size : buffer',
        '  %s_f = buffer.alloca<global> align(256) %scale_size : buffer',
        '  %info_bytes = index.constant 16 : offset',
        '  %info_size = index.scale %tp, %info_bytes : index, offset -> offset',
        '  %info = buffer.alloca<global> align(256) %info_size : buffer',
        '  %rinfo = buffer.alloca<global> align(256) %info_size : buffer',
        '  %partial_bytes = index.constant 15520 : offset',
        '  %partial_size = index.scale %row_cap, %partial_bytes : index, offset -> offset',
        '  %partials = buffer.alloca<global> align(256) %partial_size : buffer',
        '  %logit_bytes = index.constant 993280 : offset',
        '  %logit_size = index.scale %row_cap, %logit_bytes : index, offset -> offset',
        '  %logits = buffer.alloca<global> align(256) %logit_size : buffer',
        '  %embedding = command.parameter %w_embed, "token_embd.weight" : view<715161600xi8>',
        '  %head = command.parameter %w_phead, "output.weight" : view<1042944000xi8>',
    ]
    # Declare %w_ctx parameters in the exact same order as @llm_dflash_warm so root placement matches
    for il in range(5):
        k_sz, _, _ = draft_tensor_spec(draft_quant, "attn_k", il)
        v_sz, _, _ = draft_tensor_spec(draft_quant, "attn_v", il)
        lines.extend([
            f'  %dk_{il} = command.parameter %w_ctx, "blk.{il}.attn_k.weight" : view<{k_sz}xi8>',
            f'  %dv_{il} = command.parameter %w_ctx, "blk.{il}.attn_v.weight" : view<{v_sz}xi8>',
            f'  %dkn_{il} = command.parameter %w_ctx, "blk.{il}.attn_k_norm.weight" : view<128xf32>',
        ])
    lines.extend([
        '  kernel.launch @g_dfl_prepare(%epoch_spans, %spans, %epoch_tokens, %depth, %epoch, %target_tokens, %metadata, %tokens, %slots, %rows_meta) : (index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer)',
        '  kernel.launch @g_token_info[%t](%t, %spans, %metadata, %info) : [index](index, index, buffer, buffer)',
        '  kernel.launch @g_dfl_rope_info[%t](%t, %spans, %spans, %metadata, %tokens, %info, %rinfo) : [index](index, index, index, buffer, buffer, buffer, buffer)',
        '  %first_norm = command.parameter %w_draft, "blk.0.attn_norm.weight" : view<5120xf32>',
        '  kernel.launch @g_embed[%t](%t, %tokens, %metadata, %info, %embedding, %first_norm, %x, %h) : [index](index, buffer, buffer, buffer, view<715161600xi8>, view<5120xf32>, buffer, buffer)',
    ])

    for il in range(5):
        k_sz, k_qt, k_tag = draft_tensor_spec(draft_quant, "attn_k", il)
        v_sz, v_qt, v_tag = draft_tensor_spec(draft_quant, "attn_v", il)
        fd_sz, fd_qt, fd_tag = draft_tensor_spec(draft_quant, "ffn_down", il)
        lines.extend([
            f'  // ---- DFlash2 draft layer {il}',
            f'  %dqn_{il} = command.parameter %w_draft, "blk.{il}.attn_q_norm.weight" : view<128xf32>',
            f'  %dq_{il} = command.parameter %w_draft, "blk.{il}.attn_q.weight" : view<{qo_sz}xi8>',
            f'  %do_{il} = command.parameter %w_draft, "blk.{il}.attn_output.weight" : view<{qo_sz}xi8>',
            f'  %dacb_{il} = command.parameter %w_draft, "blk.{il}.attn_conv_base" : view<20480xf32>',
            f'  %dacp_{il} = command.parameter %w_draft, "blk.{il}.attn_conv_proj.weight" : view<{cprj_sz}xi8>',
            f'  %dfn_{il} = command.parameter %w_draft, "blk.{il}.ffn_norm.weight" : view<5120xf32>',
            f'  %dfcb_{il} = command.parameter %w_draft, "blk.{il}.ffn_conv_base" : view<20480xf32>',
            f'  %dfcp_{il} = command.parameter %w_draft, "blk.{il}.ffn_conv_proj.weight" : view<{cprj_sz}xi8>',
            f'  %dg_{il} = command.parameter %w_draft, "blk.{il}.ffn_gate.weight" : view<{fgu_sz}xi8>',
            f'  %du_{il} = command.parameter %w_draft, "blk.{il}.ffn_up.weight" : view<{fgu_sz}xi8>',
            f'  %dd_{il} = command.parameter %w_draft, "blk.{il}.ffn_down.weight" : view<{fd_sz}xi8>',
            # 1. attn_conv_proj on h -> dyn
            '  scf.if %mm {',
            '    kernel.launch @g_row_scale_f16[%t](%t, %nH, %h, %s_h, %h16) : [index](index, index, buffer, buffer, buffer)',
            '  } else {',
            '    kernel.launch @g_quant_q8[%t, %nH](%t, %nH, %h, %h16q) : [index, index](index, index, buffer, buffer)',
            '  }',
        ])
        lines.append(emit_mm_or_mv(f"acp_{il}", cprj_tag, cprj_sz, 5120, "%nH", "%nCONV", "%h16", "%s_h", "%h16q", f"%dacp_{il}", "%dyn", qtype=cprj_qt).rstrip())
        lines.extend([
            # 2. pre-attn conv(h, dyn, base, side=0) -> hc (+ fused Q8 when opt_draft & !%mm)
            '  scf.if %mm {',
            f'    kernel.launch @g_dfl2_conv[%t](%t, %bsz, %c0, %h, %dyn, %dacb_{il}, %hc) : [index](index, index, index, buffer, buffer, view<20480xf32>, buffer)',
            '    kernel.launch @g_row_scale_f16[%t](%t, %nH, %hc, %s_h, %h16) : [index](index, index, buffer, buffer, buffer)',
            '  } else {',
            (f'    kernel.launch @g_dfl2_conv_q8[%t](%t, %bsz, %c0, %h, %dyn, %dacb_{il}, %h16q) : [index](index, index, index, buffer, buffer, view<20480xf32>, buffer)'
             if (opt_draft and draft_quant == "q4_k_m") else
             f'    kernel.launch @g_dfl2_conv[%t](%t, %bsz, %c0, %h, %dyn, %dacb_{il}, %hc) : [index](index, index, index, buffer, buffer, view<20480xf32>, buffer)\n    kernel.launch @g_quant_q8[%t, %nH](%t, %nH, %hc, %h16q) : [index, index](index, index, buffer, buffer)'),
            '  }',
        ])
        # 3. Q, K, V
        lines.append(emit_mm_or_mv(f"aq_{il}", qo_tag, qo_sz, 5120, "%nH", "%nDQ",  "%h16", "%s_h", "%h16q", f"%dq_{il}", "%q", qtype=qo_qt).rstrip())
        lines.append(emit_mm_or_mv(f"ak_{il}", k_tag,  k_sz,  5120, "%nH", "%nDKV", "%h16", "%s_h", "%h16q", f"%dk_{il}", "%k", qtype=k_qt).rstrip())
        lines.append(emit_mm_or_mv(f"av_{il}", v_tag,  v_sz,  5120, "%nH", "%nDKV", "%h16", "%s_h", "%h16q", f"%dv_{il}", "%v", qtype=v_qt).rstrip())
        lines.extend([
            f'  %dl_{il} = index.constant {il} : index',
            f'  kernel.launch @g_dfl_q_prep[%t](%t, %q, %dqn_{il}, %rinfo) : [index](index, buffer, view<128xf32>, buffer)',
            f'  kernel.launch @g_dfl_block_kv[%t](%t, %k, %dkn_{il}, %rinfo) : [index](index, buffer, view<128xf32>, buffer)',
            f'  kernel.launch @g_dfl_attention[%t](%t, %spans, %dl_{il}, %context, %pool, %metadata, %info, %q, %k, %v, %origins, %arena, %o) : [index](index, index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)',
        ])
        # 4. attn_output (K=4096) -> y, then post-attn conv(y, dyn, base, side=1) -> yc
        if qo_qt == "q8_0" or (opt_draft and qo_qt == "q4_k"):
            lines.extend([
                '  scf.if %mm {',
                '    kernel.launch @g_row_scale_f16[%t](%t, %nDQ, %o, %s_o, %o16) : [index](index, index, buffer, buffer, buffer)',
                '  } else {',
                '    kernel.launch @g_quant_q8[%t, %nDQ](%t, %nDQ, %o, %o16q) : [index, index](index, index, buffer, buffer)',
                '  }',
            ])
            lines.append(emit_mm_or_mv(f"ao_{il}", qo_tag, qo_sz, 4096, "%nDQ", "%nH", "%o16", "%s_o", "%o16q", f"%do_{il}", "%y", qtype=qo_qt).rstrip())
        else:
            # q4_k has no k4096 matvec in pkg-27b; use g_gemm_q4_k_store directly
            lines.append('  kernel.launch @g_row_scale_f16[%t](%t, %nDQ, %o, %s_o, %o16) : [index](index, index, buffer, buffer, buffer)')
            lines.append(emit_gemm_call(qo_tag, qo_sz, "%nH", "%nDQ", "%o16", "%s_o", f"%do_{il}", "%y", indent="  ").rstrip())
        lines.extend([
            f'  kernel.launch @g_dfl2_conv[%t](%t, %bsz, %c1, %y, %dyn, %dacb_{il}, %yc) : [index](index, index, index, buffer, buffer, view<20480xf32>, buffer)',
            f'  kernel.launch @g_dfl_add_norm[%t](%t, %one_i32, %yc, %x, %dfn_{il}, %h) : [index](index, i32, buffer, buffer, view<5120xf32>, buffer)',
            # 5. ffn_conv_proj on h -> dyn
            '  scf.if %mm {',
            '    kernel.launch @g_row_scale_f16[%t](%t, %nH, %h, %s_h, %h16) : [index](index, index, buffer, buffer, buffer)',
            '  } else {',
            '    kernel.launch @g_quant_q8[%t, %nH](%t, %nH, %h, %h16q) : [index, index](index, index, buffer, buffer)',
            '  }',
        ])
        lines.append(emit_mm_or_mv(f"fcp_{il}", cprj_tag, cprj_sz, 5120, "%nH", "%nCONV", "%h16", "%s_h", "%h16q", f"%dfcp_{il}", "%dyn", qtype=cprj_qt).rstrip())
        lines.extend([
            # 6. pre-ffn conv(h, dyn, base, side=0) -> hc (+ fused Q8 when opt_draft & !%mm)
            '  scf.if %mm {',
            f'    kernel.launch @g_dfl2_conv[%t](%t, %bsz, %c0, %h, %dyn, %dfcb_{il}, %hc) : [index](index, index, index, buffer, buffer, view<20480xf32>, buffer)',
            '    kernel.launch @g_row_scale_f16[%t](%t, %nH, %hc, %s_h, %h16) : [index](index, index, buffer, buffer, buffer)',
            '  } else {',
            (f'    kernel.launch @g_dfl2_conv_q8[%t](%t, %bsz, %c0, %h, %dyn, %dfcb_{il}, %h16q) : [index](index, index, index, buffer, buffer, view<20480xf32>, buffer)'
             if (opt_draft and draft_quant == "q4_k_m") else
             f'    kernel.launch @g_dfl2_conv[%t](%t, %bsz, %c0, %h, %dyn, %dfcb_{il}, %hc) : [index](index, index, index, buffer, buffer, view<20480xf32>, buffer)\n    kernel.launch @g_quant_q8[%t, %nH](%t, %nH, %hc, %h16q) : [index, index](index, index, buffer, buffer)'),
            '  }',
        ])
        # 7. FFN gate + up -> g_silu_mul -> down (K=17408) -> post-ffn conv
        if opt_draft and fgu_qt == "q4_k":
            gemm_fg = emit_gemm_call(fgu_tag, fgu_sz, "%nDF", "%nH", "%h16", "%s_h", f"%dg_{il}", "%f", indent="    ")
            gemm_fu = emit_gemm_call(fgu_tag, fgu_sz, "%nDF", "%nH", "%h16", "%s_h", f"%du_{il}", "%fu", indent="    ")
            lines.append(
                f"  scf.if %mm {{\n"
                f"{gemm_fg}"
                f"{gemm_fu}"
                f"    kernel.launch @g_silu_mul[%t](%t, %nDF, %f, %fu) : [index](index, index, buffer, buffer)\n"
                f"  }} else {{\n"
                f"    scf.if %single {{\n"
                f"      kernel.launch @g_mv_q4_k_k5120_swiglu_q8_r4[%nDF, %t](%nDF, %t, %zero_i32, %h16q, %dg_{il}, %du_{il}, %f) : [index, index](index, index, i32, buffer, view<{fgu_sz}xi8>, view<{fgu_sz}xi8>, buffer)\n"
                f"    }} else {{\n"
                f"      %c4_fgu_{il} = index.constant 4 : index\n"
                f"      %le4_fgu_{il} = index.cmp ule, %t, %c4_fgu_{il} : index\n"
                f"      %c8_fgu_{il} = index.constant 8 : index\n"
                f"      %le8_fgu_{il} = index.cmp ule, %t, %c8_fgu_{il} : index\n"
                f"      scf.if %le4_fgu_{il} {{\n"
                f"        kernel.launch @g_mv_q4_k_k5120_swiglu_t4_q8_r4[%nDF, %t](%nDF, %t, %zero_i32, %h16q, %dg_{il}, %du_{il}, %f) : [index, index](index, index, i32, buffer, view<{fgu_sz}xi8>, view<{fgu_sz}xi8>, buffer)\n"
                f"      }} else {{\n"
                f"        scf.if %le8_fgu_{il} {{\n"
                f"          kernel.launch @g_mv_q4_k_k5120_swiglu_t8_q8[%nDF, %t](%nDF, %t, %zero_i32, %h16q, %dg_{il}, %du_{il}, %f) : [index, index](index, index, i32, buffer, view<{fgu_sz}xi8>, view<{fgu_sz}xi8>, buffer)\n"
                f"        }} else {{\n"
                f"          kernel.launch @g_mv_q4_k_k5120_swiglu_t16_q8_r32[%nDF, %t](%nDF, %t, %zero_i32, %h16q, %dg_{il}, %du_{il}, %f) : [index, index](index, index, i32, buffer, view<{fgu_sz}xi8>, view<{fgu_sz}xi8>, buffer)\n"
                f"        }}\n"
                f"      }}\n"
                f"    }}\n"
                f"  }}"
            )
        else:
            lines.append(emit_mm_or_mv(f"fg_{il}", fgu_tag, fgu_sz, 5120, "%nH", "%nDF", "%h16", "%s_h", "%h16q", f"%dg_{il}", "%f", qtype=fgu_qt).rstrip())
            lines.append(emit_mm_or_mv(f"fu_{il}", fgu_tag, fgu_sz, 5120, "%nH", "%nDF", "%h16", "%s_h", "%h16q", f"%du_{il}", "%fu", qtype=fgu_qt).rstrip())
            lines.append('  kernel.launch @g_silu_mul[%t](%t, %nDF, %f, %fu) : [index](index, index, buffer, buffer)')
        if fd_qt == "q8_0":
            lines.append('  kernel.launch @g_row_scale_f16[%t](%t, %nDF, %f, %s_f, %f16) : [index](index, index, buffer, buffer, buffer)')
            lines.append(emit_gemm_call(fd_tag, fd_sz, "%nH", "%nDF", "%f16", "%s_f", f"%dd_{il}", "%y", indent="  ").rstrip())
        else:
            # q4_k and q6_k have dedicated fast k17408 matvec kernels in pkg-27b!
            lines.extend([
                '  scf.if %mm {',
                '    kernel.launch @g_row_scale_f16[%t](%t, %nDF, %f, %s_f, %f16) : [index](index, index, buffer, buffer, buffer)',
                '  } else {',
                '    kernel.launch @g_quant_q8[%t, %nDF](%t, %nDF, %f, %f16q) : [index, index](index, index, buffer, buffer)',
                '  }',
            ])
            lines.append(emit_mm_or_mv(f"fd_{il}", fd_tag, fd_sz, 17408, "%nDF", "%nH", "%f16", "%s_f", "%f16q", f"%dd_{il}", "%y", qtype=fd_qt).rstrip())
        lines.append(f'  kernel.launch @g_dfl2_conv[%t](%t, %bsz, %c1, %y, %dyn, %dfcb_{il}, %yc) : [index](index, index, index, buffer, buffer, view<20480xf32>, buffer)')
        if il < 4:
            lines.extend([
                f'  %dan_{il+1} = command.parameter %w_draft, "blk.{il+1}.attn_norm.weight" : view<5120xf32>',
                f'  kernel.launch @g_dfl_add_norm[%t](%t, %one_i32, %yc, %x, %dan_{il+1}, %h) : [index](index, i32, buffer, buffer, view<5120xf32>, buffer)',
            ])
        else:
            lines.extend([
                '  %dout_norm = command.parameter %w_draft, "output_norm.weight" : view<5120xf32>',
                '  kernel.launch @g_dfl_add_norm[%t](%t, %one_i32, %yc, %x, %dout_norm, %h) : [index](index, i32, buffer, buffer, view<5120xf32>, buffer)',
            ])

    # Shared LM head (target output.weight Q6_K, full 248320 vocab!)
    lines.extend([
        '  %hq3_b = index.constant 10240 : offset',
        '  %hq3_s = index.scale %t, %hq3_b : index, offset -> offset',
        '  %hq3 = buffer.alloca<global> align(256) %hq3_s : buffer',
        '  kernel.launch @g_quant_q8[%t, %nH](%t, %nH, %h, %hq3) : [index, index](index, index, buffer, buffer)',
        '  %one_row = index.cmp eq, %row_cap, %c1 : index',
        '  %hq3_c4 = index.constant 4 : index',
        '  %hq3_le4 = index.cmp ule, %row_cap, %hq3_c4 : index',
        '  scf.if %one_row {',
        '    kernel.launch @g_head_mv_q8[%row_cap](%row_cap, %t, %rows_meta, %hq3, %head, %partials, %logits) : [index](index, index, buffer, buffer, view<1042944000xi8>, buffer, buffer)',
        '  } else {',
        '    scf.if %hq3_le4 {',
        '      kernel.launch @g_head_mv_t4_q8[%row_cap](%row_cap, %t, %rows_meta, %hq3, %head, %partials, %logits) : [index](index, index, buffer, buffer, view<1042944000xi8>, buffer, buffer)',
        '    } else {',
        '      %hq3_c8 = index.constant 8 : index',
        '      %hq3_le8 = index.cmp ule, %row_cap, %hq3_c8 : index',
        '      scf.if %hq3_le8 {',
        '        kernel.launch @g_head_mv_t8_q8[%row_cap](%row_cap, %t, %rows_meta, %hq3, %head, %partials, %logits) : [index](index, index, buffer, buffer, view<1042944000xi8>, buffer, buffer)',
        '      } else {',
        '        kernel.launch @g_head_mv_t16_q8[%row_cap](%row_cap, %t, %rows_meta, %hq3, %head, %partials, %logits) : [index](index, index, buffer, buffer, view<1042944000xi8>, buffer, buffer)',
        '      }',
        '    }',
        '  }',
    ])

    if not with_selector:
        lines.append('  kernel.launch @g_head_select[%row_cap](%row_cap, %rows_meta, %partials, %logits, %proposals) : [index](index, buffer, buffer, buffer, buffer)')
    else:
        walk_kernel = "g_dfl2_selector_walk" if draft_quant == "q8_0" else "g_dfl2_selector_walk_q4_k"
        lines.extend([
            '  // DFlash 2 selector: gate = h @ selector_hidden -> topk16 -> greedy lattice walk',
            '  %gate_bytes = index.constant 1024 : offset',
            '  %gate_size = index.scale %tp, %gate_bytes : index, offset -> offset',
            '  %gate_buf = buffer.alloca<global> align(256) %gate_size : buffer',
            '  %cand_bytes = index.constant 64 : offset',
            '  %cand_size = index.scale %row_cap, %cand_bytes : index, offset -> offset',
            '  %cand_ids = buffer.alloca<global> align(256) %cand_size : buffer',
            '  %cand_vals = buffer.alloca<global> align(256) %cand_size : buffer',
            f'  %w_selh = command.parameter %w_draft, "selector_hidden.weight" : view<{selh_sz}xi8>',
            f'  %w_selp = command.parameter %w_draft, "selector_predecessor.weight" : view<{selemb_sz}xi8>',
            f'  %w_seln = command.parameter %w_draft, "selector_successor.weight" : view<{selemb_sz}xi8>',
            '  scf.if %mm {',
            '    kernel.launch @g_row_scale_f16[%t](%t, %nH, %h, %s_h, %h16) : [index](index, index, buffer, buffer, buffer)',
            '  }',
        ])
        # Note: %hq3 already has quant_q8(h, 5120) when not %mm!
        lines.append(emit_mm_or_mv("selh", selh_tag, selh_sz, 5120, "%nH", "%nRANK", "%h16", "%s_h", "%hq3", "%w_selh", "%gate_buf", qtype=selh_qt).rstrip())
        lines.extend([
            '  kernel.launch @g_dfl2_topk16[%row_cap](%row_cap, %rows_meta, %partials, %logits, %cand_ids, %cand_vals) : [index](index, buffer, buffer, buffer, buffer, buffer)',
            f'  kernel.launch @{walk_kernel}[%spans](%spans, %t, %depth, %bsz, %metadata, %tokens, %gate_buf, %cand_ids, %cand_vals, %w_selp, %w_seln, %proposals) : [index](index, index, index, index, buffer, buffer, buffer, buffer, buffer, view<{selemb_sz}xi8>, view<{selemb_sz}xi8>, buffer)',
        ])

    lines.extend([
        '  kernel.launch @g_dfl_publish(%spans, %epoch_tokens, %depth, %epoch, %metadata, %slots, %proposals, %target_tokens) : (index, index, index, buffer, buffer, buffer, buffer, buffer)',
        '  command.return',
        '}',
    ])
    return "\n".join(lines) + "\n"


def patch_llm_loom(src_text: str, with_selector: bool, swa_ring: bool = False, draft_quant: str = "q8_0", opt_draft: bool = False, opt_verify_attn: bool = False) -> str:
    # 1. Replace %h argument in @llm_advance and @llm_verify with %features, allocate local %h,
    #    and insert g_dfl_tap after post_add_norm of layers 6, 20, 34, 48, 62 (slots 0..4).
    txt = src_text
    for fn in ("@llm_advance", "@llm_verify"):
        pat = f"command.def public target(@device) {fn}() launch(%weights: buffer, %h: buffer,"
        rep = f"command.def public target(@device) {fn}() launch(%weights: buffer, %features: buffer,"
        assert txt.count(pat) == 1, f"missing {pat}"
        txt = txt.replace(pat, rep, 1)

    # Add local %h allocation right after %x = buffer.alloca<global> align(256) %x_size : buffer inside advance & verify
    # (Only in advance & verify; mtp_warm/propose will be replaced anyway)
    idx_adv = txt.index("command.def public target(@device) @llm_advance()")
    idx_ver = txt.index("command.def public target(@device) @llm_verify()")
    idx_mtp = txt.index("kernel.def export(\"g_mtp_copy\")")

    adv_part = txt[idx_adv:idx_ver]
    ver_part = txt[idx_ver:idx_mtp]

    alloc_marker = "  %x = buffer.alloca<global> align(256) %x_size : buffer\n"
    alloc_rep    = "  %x = buffer.alloca<global> align(256) %x_size : buffer\n  %h = buffer.alloca<global> align(256) %x_size : buffer\n"
    assert adv_part.count(alloc_marker) == 1
    assert ver_part.count(alloc_marker) == 1
    adv_part = adv_part.replace(alloc_marker, alloc_rep, 1)
    ver_part = ver_part.replace(alloc_marker, alloc_rep, 1)

    # Insert g_dfl_tap right before `%layer_{L} = index.constant` for target_layers = [6, 20, 34, 48, 62]
    target_layers = [6, 20, 34, 48, 62]
    for slot, layer in enumerate(target_layers):
        anchor = f"  %layer_{layer} = index.constant "
        tap_code = (
            f"  %tap_slot_{slot} = index.constant {slot} : index\n"
            f"  kernel.launch @g_dfl_tap[%t](%t, %tap_slot_{slot}, %x, %features) : [index](index, index, buffer, buffer)\n"
        )
        assert adv_part.count(anchor) == 1, f"adv missing {anchor}"
        assert ver_part.count(anchor) == 1, f"ver missing {anchor}"
        adv_part = adv_part.replace(anchor, tap_code + anchor, 1)
        ver_part = ver_part.replace(anchor, tap_code + anchor, 1)

    # Optional: wire @g_attention_split_t8 into @llm_verify for spans==1, 2<=t<=8
    if opt_verify_attn:
        gemm_marker = "  %gemm = index.cmp uge, %t, %c64 : index\n"
        gemm_rep = (
            gemm_marker
            + "  %c2_at = index.constant 2 : index\n"
            + "  %c8_at = index.constant 8 : index\n"
            + "  %t_ge2_at = index.cmp uge, %t, %c2_at : index\n"
            + "  %t_le8_at = index.cmp ule, %t, %c8_at : index\n"
            + "  %one_sp_at = index.cmp eq, %spans, %c1 : index\n"
            + "  %use_at0 = scalar.andi %t_ge2_at, %t_le8_at : i1\n"
            + "  %use_attn_t8 = scalar.andi %use_at0, %one_sp_at : i1\n"
        )
        assert ver_part.count(gemm_marker) == 1
        ver_part = ver_part.replace(gemm_marker, gemm_rep, 1)

        split_pat = re.compile(
            r'    kernel\.launch @g_attention_split\[%t\]\((%t, %layer_\d+, %sliding_\d+, %context, %pool, %q, %info, %origins, %arena, %pacc, %pml)\) : \[index\]\(index, index, i32, index, index, buffer, buffer, buffer, buffer, buffer, buffer\)'
        )
        def _rep_split(m):
            args = m.group(1)
            return (
                "    scf.if %use_attn_t8 {\n"
                f"      kernel.launch @g_attention_split_short[%t]({args}) : [index](index, index, i32, index, index, buffer, buffer, buffer, buffer, buffer, buffer)\n"
                f"      kernel.launch @g_attention_split_t8({args}) : (index, index, i32, index, index, buffer, buffer, buffer, buffer, buffer, buffer)\n"
                "    } else {\n"
                f"      kernel.launch @g_attention_split[%t]({args}) : [index](index, index, i32, index, index, buffer, buffer, buffer, buffer, buffer, buffer)\n"
                "    }"
            )
        ver_part, n_rep = split_pat.subn(_rep_split, ver_part)
        assert n_rep == 16, f"expected 16 g_attention_split calls in @llm_verify, got {n_rep}"

    # Replace everything from g_mtp_copy to g_row_scale_f16_live_lv (keeping g_row_scale_f16_live_lv..end!)
    idx_tail = txt.index('kernel.def export("g_row_scale_f16_live_lv")')
    head_part = txt[:idx_adv]
    tail_part = txt[idx_tail:]

    dfl_kernels = build_dfl_kernels_from_35b(swa_ring=swa_ring)
    gemm_tpls   = emit_gemm_templates(draft_quant=draft_quant)
    warm_cmd    = emit_dflash_warm(draft_quant=draft_quant, opt_draft=opt_draft)
    prop_cmd    = emit_dflash_propose(with_selector=with_selector, draft_quant=draft_quant, opt_draft=opt_draft)
    custom_k    = DFLASH2_CUSTOM_KERNELS
    if draft_quant == "q4_k_m":
        # Add Q4_K selector walk kernel (1 row = 1 Q4_K superblock = 144 B, 8 groups of 32 dims)
        walk_q4 = (
            custom_k[custom_k.index('kernel.def export("g_dfl2_selector_walk")'):]
            .replace('export("g_dfl2_selector_walk") @g_dfl2_selector_walk', 'export("g_dfl2_selector_walk_q4_k") @g_dfl2_selector_walk_q4_k')
            .replace('%row_stride = index.constant 272 : offset', '%row_stride = index.constant 144 : offset')
            .replace('@g_q8_0_values(%w_prev, %prev_o, %c0)', '@g_q4_k_values(%w_prev, %prev_ro, %blk)')
            .replace('@g_q8_0_values(%w_next, %cand_o, %c0)', '@g_q4_k_values(%w_next, %cand_ro, %blk)')
        )
        custom_k = custom_k + "\n" + walk_q4
    if opt_draft and draft_quant == "q4_k_m":
        custom_k = custom_k + "\n" + build_q4_draft_opt_kernels(BASE_27B / "program" / "llm.loom")
    if opt_verify_attn:
        custom_k = custom_k + "\n" + emit_attention_split_t8(BASE_27B / "program" / "llm.loom")

    return (
        head_part
        + "\n// ---- DFlash 2 templates & kernels ----\n"
        + gemm_tpls + "\n"
        + dfl_kernels + "\n"
        + custom_k + "\n"
        + adv_part
        + ver_part
        + warm_cmd + "\n"
        + prop_cmd + "\n"
        + tail_part
    )


def patch_prepare_loom(src_text: str) -> str:
    txt = src_text
    # Roots: llm_mtp_warm -> llm_dflash_warm, llm_mtp_propose -> llm_dflash_propose
    txt = txt.replace(
        'global.rodata.def @warm_root = bytes("6c6c6d5f6d74705f7761726d")',
        'global.rodata.def @warm_root = bytes("6c6c6d5f64666c6173685f7761726d")',
    )
    txt = txt.replace(
        'global.rodata.def @propose_root = bytes("6c6c6d5f6d74705f70726f706f7365")',
        'global.rodata.def @propose_root = bytes("6c6c6d5f64666c6173685f70726f706f7365")',
    )
    # Add draft_source right before scf.if %drafting
    old_hdr = '  %head_policy = global.load @head_policy_name : buffer\n  scf.if %drafting {'
    new_hdr = (
        '  %draft_scope = global.load @draft_scope : buffer\n'
        '  %draft_source = func.call @source_scope(%draft_scope) : (buffer) -> (i32)\n'
        '  %head_policy = global.load @head_policy_name : buffer\n'
        '  scf.if %drafting {'
    )
    assert old_hdr in txt
    txt = txt.replace(old_hdr, new_hdr, 1)

    # block_full: 1 -> 8
    assert '%block_full = scalar.constant 1 : i64' in txt
    txt = txt.replace('%block_full = scalar.constant 1 : i64', '%block_full = scalar.constant 8 : i64', 1)

    # propose parameter bindings (4 bindings: checkpoint, draft, draft, checkpoint with empty policy = shared Q6_K output.weight!)
    old_pb = (
        '      %pstage_b0 = scalar.constant 0 : i32\n'
        '      func.call @parameter(%pstage, %pstage_b0, %c0_source, %checkpoint, %policy) : (i32, i32, i32, i32, buffer)\n'
        '      %pstage_b1 = scalar.constant 1 : i32\n'
        '      func.call @parameter(%pstage, %pstage_b1, %c0_source, %checkpoint, %policy) : (i32, i32, i32, i32, buffer)\n'
        '      %pstage_b2 = scalar.constant 2 : i32\n'
        '      func.call @parameter(%pstage, %pstage_b2, %c0_source, %checkpoint, %head_policy) : (i32, i32, i32, i32, buffer)'
    )
    new_pb = (
        '      %pstage_b0 = scalar.constant 0 : i32\n'
        '      func.call @parameter(%pstage, %pstage_b0, %c0_source, %checkpoint, %policy) : (i32, i32, i32, i32, buffer)\n'
        '      %pstage_b1 = scalar.constant 1 : i32\n'
        '      func.call @parameter(%pstage, %pstage_b1, %c0_source, %draft_source, %policy) : (i32, i32, i32, i32, buffer)\n'
        '      %pstage_b2 = scalar.constant 2 : i32\n'
        '      func.call @parameter(%pstage, %pstage_b2, %c0_source, %draft_source, %policy) : (i32, i32, i32, i32, buffer)\n'
        '      %pstage_b3 = scalar.constant 3 : i32\n'
        '      func.call @parameter(%pstage, %pstage_b3, %c0_source, %checkpoint, %policy) : (i32, i32, i32, i32, buffer)'
    )
    assert old_pb in txt
    txt = txt.replace(old_pb, new_pb, 1)

    # warm parameter bindings (2 bindings: draft, draft)
    old_wb = "\n".join(
        f'      %wstage_b{k} = scalar.constant {k} : i32\n'
        f'      func.call @parameter(%wstage, %wstage_b{k}, %c0_source, %checkpoint, %policy) : (i32, i32, i32, i32, buffer)'
        for k in range(9)
    )
    new_wb = (
        '      %wstage_b0 = scalar.constant 0 : i32\n'
        '      func.call @parameter(%wstage, %wstage_b0, %c0_source, %draft_source, %policy) : (i32, i32, i32, i32, buffer)\n'
        '      %wstage_b1 = scalar.constant 1 : i32\n'
        '      func.call @parameter(%wstage, %wstage_b1, %c0_source, %draft_source, %policy) : (i32, i32, i32, i32, buffer)'
    )
    assert old_wb in txt
    txt = txt.replace(old_wb, new_wb, 1)

    # draft kind: 1 (MTP) -> 2 (DFlash)
    assert '%kind32 = scalar.constant 1 : i32' in txt
    txt = txt.replace('%kind32 = scalar.constant 1 : i32', '%kind32 = scalar.constant 2 : i32', 1)

    # Cap propose cohort levels by min(span_capacity, rows) so rows=1 doesn't compile
    # cap=512 propose stages whose multi-GiB %logits workspace bloats max workspace budget!
    assert '    %span32 = scalar.trunci %span_capacity : i64 to i32' in txt
    txt = txt.replace(
        '    %span32 = scalar.trunci %span_capacity : i64 to i32',
        '    %propose_span_cap = scalar.minui %span_capacity, %rows : i64\n'
        '    %span32 = scalar.trunci %propose_span_cap : i64 to i32',
        1,
    )

    # level_cap: 14 -> 10 (same as 35B)
    txt = txt.replace('%level_cap = scalar.constant 14 : i32', '%level_cap = scalar.constant 10 : i32', 1)
    return txt


def patch_storage_loom(src_text: str, swa_ring: bool = False) -> str:
    txt = src_text
    assert '%hidden_row = scalar.constant 20480 : i64' in txt
    assert '%carry_stride = scalar.constant 20480 : i64' in txt
    assert '%draft_planes = scalar.constant 2 : i64' in txt
    txt = txt.replace('%hidden_row = scalar.constant 20480 : i64', '%hidden_row = scalar.constant 102400 : i64', 1)
    if not swa_ring:
        txt = txt.replace('%carry_stride = scalar.constant 20480 : i64', '%carry_stride = scalar.constant 0 : i64', 1)
        txt = txt.replace('%draft_planes = scalar.constant 2 : i64', '%draft_planes = scalar.constant 10 : i64', 1)
    else:
        # Fixed 40 MiB/row SWA-2048 ring buffer in carry (allocation 6); no paged draft KV cache (allocation 9/10 = 0)
        txt = txt.replace('%carry_stride = scalar.constant 20480 : i64', '%carry_stride = scalar.constant 41943040 : i64', 1)
        txt = txt.replace('%draft_planes = scalar.constant 2 : i64', '%draft_planes = scalar.constant 0 : i64', 1)
        txt = txt.replace('%table_on = scf.select %on, %table_bytes, %c0_i64 : i64', '%table_on = scalar.constant 0 : i64', 1)
        # Keep geometry as single cache region (target KV only) so pool budget isn't penalized by draft KV
        txt = txt.replace(
            '%geometry_bytes = scf.select %on, %geometry_two, %geometry_one : offset',
            '%geometry_bytes = index.constant 104 : offset',
            1,
        )
        old_tail = """  %draft_origins = scf.if %on -> (buffer) {
    %region_at = index.constant 104 : offset
    %region = buffer.view %geometry[%region_at] : buffer -> view<5xi64>
    %c9_i64 = scalar.constant 9 : i64
    %draft_block_bytes = scalar.constant 32768 : i64
    view.store %c9_i64, %region[0] : i64, view<5xi64>
    view.store %c0_i64, %region[1] : i64, view<5xi64>
    view.store %draft_planes, %region[2] : i64, view<5xi64>
    view.store %draft_plane_bytes, %region[3] : i64, view<5xi64>
    view.store %draft_block_bytes, %region[4] : i64, view<5xi64>
    // the draft page table starts as a copy of the target's (page maps at the same offsets)
    %copy = buffer.alloca<private> align(8) %origin_bytes : buffer
    buffer.copy %origins[%origin], %copy[%origin], %origin_bytes
    scf.yield %copy : buffer
  } else {
    %none_bytes = index.constant 0 : offset
    %none = buffer.alloca<private> align(1) %none_bytes : buffer
    scf.yield %none : buffer
  }"""
        new_tail = """  %none_bytes = index.constant 0 : offset
  %draft_origins = buffer.alloca<private> align(1) %none_bytes : buffer"""
        assert old_tail in txt
        txt = txt.replace(old_tail, new_tail, 1)
    return txt


def patch_control_loom(src_text: str, swa_ring: bool = False) -> str:
    txt = src_text
    old_p = '    %proposal = func.call @execute_5(%pstage, %metadata, %tokens, %draft_origins, %draft_cache, %carry) : (i32, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer) -> (i64)'
    old_w = '    %warm = func.call @execute_6(%wstage, %residual, %accepted, %draft_origins, %draft_cache, %carry, %tokens) : (i32, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer) -> (i64)'
    if not swa_ring:
        new_p = '    %proposal = func.call @execute_4(%pstage, %metadata, %tokens, %draft_origins, %draft_cache) : (i32, hal.buffer, hal.buffer, hal.buffer, hal.buffer) -> (i64)'
        new_w = '    %warm = func.call @execute_5(%wstage, %residual, %accepted, %draft_origins, %draft_cache, %tokens) : (i32, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer) -> (i64)'
    else:
        # Pass %origins (dummy, unused by ring offset) and %carry (40 MiB/row ring buffer)
        new_p = '    %proposal = func.call @execute_4(%pstage, %metadata, %tokens, %origins, %carry) : (i32, hal.buffer, hal.buffer, hal.buffer, hal.buffer) -> (i64)'
        new_w = '    %warm = func.call @execute_5(%wstage, %residual, %accepted, %origins, %carry, %tokens) : (i32, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer) -> (i64)'
    assert old_p in txt and old_w in txt
    txt = txt.replace(old_p, new_p, 1).replace(old_w, new_w, 1)
    return txt


def patch_model_json(src_path: Path, dst_path: Path, draft_gguf_name: str = "Qwen3.8-27B-DFlash2-Q8_0.gguf"):
    doc = json.loads(src_path.read_text())
    params = doc["variants"]["gguf"]["services"]["chat"]["parameters"]
    params["draft"] = {
        "files": [
            {
                "path": f"parameter/{draft_gguf_name}",
                "format": "gguf",
            }
        ]
    }
    doc["presets"]["df32k"] = {
        "service": "chat",
        "variant": "gguf",
        "programs": "source",
        "execution": {
            "rows": 1,
            "context_capacity": 32768,
            "prefill_capacity": 1024,
            "max_tokens": 4096,
            "draft_depth": 7,
        },
    }
    doc["presets"]["df32k-d3"] = {
        "service": "chat",
        "variant": "gguf",
        "programs": "source",
        "execution": {
            "rows": 1,
            "context_capacity": 32768,
            "prefill_capacity": 1024,
            "max_tokens": 4096,
            "draft_depth": 3,
        },
    }
    doc["presets"]["df64k"] = {
        "service": "chat",
        "variant": "gguf",
        "programs": "source",
        "execution": {
            "rows": 1,
            "context_capacity": 65536,
            "prefill_capacity": 1024,
            "max_tokens": 4096,
            "draft_depth": 7,
        },
    }
    doc["presets"]["df128k"] = {
        "service": "chat",
        "variant": "gguf",
        "programs": "source",
        "execution": {
            "rows": 1,
            "context_capacity": 131072,
            "prefill_capacity": 1024,
            "max_tokens": 4096,
            "draft_depth": 7,
        },
    }
    doc["presets"]["df128k-p512"] = {
        "service": "chat",
        "variant": "gguf",
        "programs": "source",
        "execution": {
            "rows": 1,
            "context_capacity": 131072,
            "prefill_capacity": 512,
            "max_tokens": 4096,
            "draft_depth": 7,
        },
    }
    doc["presets"]["df128k-p256"] = {
        "service": "chat",
        "variant": "gguf",
        "programs": "source",
        "execution": {
            "rows": 1,
            "context_capacity": 131072,
            "prefill_capacity": 256,
            "max_tokens": 4096,
            "draft_depth": 7,
        },
    }
    doc["presets"]["df160k"] = {
        "service": "chat",
        "variant": "gguf",
        "programs": "source",
        "execution": {
            "rows": 1,
            "context_capacity": 163840,
            "prefill_capacity": 1024,
            "max_tokens": 4096,
            "draft_depth": 7,
        },
    }
    doc["presets"]["df192k"] = {
        "service": "chat",
        "variant": "gguf",
        "programs": "source",
        "execution": {
            "rows": 1,
            "context_capacity": 196608,
            "prefill_capacity": 1024,
            "max_tokens": 4096,
            "draft_depth": 7,
        },
    }
    doc["presets"]["df192k-p512"] = {
        "service": "chat",
        "variant": "gguf",
        "programs": "source",
        "execution": {
            "rows": 1,
            "context_capacity": 196608,
            "prefill_capacity": 512,
            "max_tokens": 4096,
            "draft_depth": 7,
        },
    }
    doc["presets"]["df192k-p256"] = {
        "service": "chat",
        "variant": "gguf",
        "programs": "source",
        "execution": {
            "rows": 1,
            "context_capacity": 196608,
            "prefill_capacity": 256,
            "max_tokens": 4096,
            "draft_depth": 7,
        },
    }
    dst_path.write_text(json.dumps(doc, indent=1))


def main():
    global BASE_27B, REF_35B, DFLASH2_GGUF, MAIN_GGUF
    ap = argparse.ArgumentParser(
        description="Build a Loom Qwen3.8-27B (KV int8) + DFlash 2 package."
    )
    ap.add_argument("out_dir", help="Output directory for the generated Loom package")
    ap.add_argument(
        "--base-pkg",
        default=os.environ.get("LOOM_BASE_27B_PKG"),
        help="Path to the base Qwen3.8-27B KV-int8 Loom package (or set LOOM_BASE_27B_PKG)",
    )
    ap.add_argument(
        "--ref-35b",
        default=os.environ.get("LOOM_REF_35B_PKG"),
        help="Path to the Qwen3.6-35B-A3B DFlash 1 reference Loom package (or set LOOM_REF_35B_PKG)",
    )
    ap.add_argument(
        "--draft-gguf",
        default=os.environ.get("DFLASH2_GGUF"),
        help="Path to Qwen3.8-27B-DFlash2-{Q4_K_M,Q8_0}.gguf (or set DFLASH2_GGUF)",
    )
    ap.add_argument(
        "--main-gguf",
        default=os.environ.get("MAIN_GGUF"),
        help="Optional override path to main target GGUF (default: <base-pkg>/parameter/Qwen3.8-27B-UD-Q4_K_XL.gguf)",
    )
    ap.add_argument(
        "--model-json",
        default=None,
        help="Base model JSON filename inside --base-pkg (default: auto-detect model-x24.json or model.json)",
    )
    ap.add_argument(
        "--recommended",
        action="store_true",
        help="Enable recommended single-GPU config (--with-selector --swa-ring --draft-quant q4_k_m --opt-draft --opt-verify-attn)",
    )
    ap.add_argument("--with-selector", action="store_true", help="Enable GPU-resident 2-stage top-16 + low-rank selector")
    ap.add_argument("--swa-ring", action="store_true", help="Store draft KV in a fixed 40 MiB/row SWA-2048 ring buffer")
    ap.add_argument("--draft-quant", choices=("q8_0", "q4_k_m"), default="q4_k_m", help="Draft GGUF quantization format (default: q4_k_m)")
    ap.add_argument("--opt-draft", action="store_true", help="Enable fused Q4_K draft kernels (SwiGLU, k4096, k25600, conv+Q8)")
    ap.add_argument("--opt-verify-attn", action="store_true", help="Enable 4-wave LDS shared-KV split attention for long contexts (pos >= 4095)")
    args = ap.parse_args()

    if args.recommended:
        args.with_selector = True
        args.swa_ring = True
        args.draft_quant = "q4_k_m"
        args.opt_draft = True
        args.opt_verify_attn = True

    if not args.base_pkg or not args.ref_35b or not args.draft_gguf:
        ap.error("--base-pkg, --ref-35b, and --draft-gguf are required (or set LOOM_BASE_27B_PKG, LOOM_REF_35B_PKG, DFLASH2_GGUF).")

    BASE_27B = Path(args.base_pkg).resolve()
    REF_35B = Path(args.ref_35b).resolve()
    draft_gguf = Path(args.draft_gguf).resolve()
    MAIN_GGUF = Path(args.main_gguf).resolve() if args.main_gguf else (BASE_27B / "parameter" / "Qwen3.8-27B-UD-Q4_K_XL.gguf").resolve()

    for label, p in (("base-pkg", BASE_27B), ("ref-35b", REF_35B), ("draft-gguf", draft_gguf), ("main-gguf", MAIN_GGUF)):
        if not p.exists():
            ap.error(f"{label} does not exist: {p}")

    model_json_name = args.model_json or ("model-x24.json" if (BASE_27B / "model-x24.json").exists() else "model.json")

    out = Path(args.out_dir)
    if out.exists():
        shutil.rmtree(out)
    (out / "program").mkdir(parents=True)
    (out / "parameter").mkdir(parents=True)

    # Copy top-level files
    for fname in ("weights.loom", "head_weights.loom", "llm_config.json", "tokenizer.json"):
        shutil.copy2(BASE_27B / fname, out / fname)
    # Copy unchanged program files
    for fname in ("llm_kernels_1.loom", "llm_kernels_2.loom", "service.loom"):
        shutil.copy2(BASE_27B / "program" / fname, out / "program" / fname)

    # Symlink heavy GGUFs
    os.symlink(MAIN_GGUF, out / "parameter" / MAIN_GGUF.name)
    os.symlink(draft_gguf, out / "parameter" / draft_gguf.name)

    # Patch model JSON, prepare.loom, storage.loom, control.loom, llm.loom
    patch_model_json(BASE_27B / model_json_name, out / model_json_name, draft_gguf_name=draft_gguf.name)
    (out / "program" / "prepare.loom").write_text(
        patch_prepare_loom((BASE_27B / "program" / "prepare.loom").read_text())
    )
    (out / "program" / "storage.loom").write_text(
        patch_storage_loom((BASE_27B / "program" / "storage.loom").read_text(), swa_ring=args.swa_ring)
    )
    (out / "program" / "control.loom").write_text(
        patch_control_loom((BASE_27B / "program" / "control.loom").read_text(), swa_ring=args.swa_ring)
    )
    (out / "program" / "llm.loom").write_text(
        patch_llm_loom(
            (BASE_27B / "program" / "llm.loom").read_text(),
            with_selector=args.with_selector,
            swa_ring=args.swa_ring,
            draft_quant=args.draft_quant,
            opt_draft=args.opt_draft,
            opt_verify_attn=args.opt_verify_attn,
        )
    )
    print(f"Built DFlash2 Loom package at {out} (quant={args.draft_quant}, sel={args.with_selector}, ring={args.swa_ring}, opt_draft={args.opt_draft}, opt_vattn={args.opt_verify_attn})")


if __name__ == "__main__":
    main()
