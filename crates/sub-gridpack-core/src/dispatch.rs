//! Zero-`unsafe` composable kernel dispatch hooks for cross-crate ISA multiversioning.
//!
//! `sub-gridpack-core` itself remains `#![forbid(unsafe_code)]` and `#![no_std]`
//! under default features. Downstream native crates (`sub-gridpack-simd`) specialize
//! ONLY the hot inner leaf kernels — an explicit AVX2 8-lane `vpshufb` [`RansDecoder`]
//! plus compact `#[target_feature]` [`StzKernels`] leaf wrappers — while sharing the
//! tile state-machine orchestration once in `sub-gridpack-core` with zero L1i bloat.

use alloc::vec::Vec;
use core::marker::PhantomData;

use crate::error::GridError;
use crate::rans::{
    decode_rans_dequant_f32_into_slice, decode_rans_into_slice, encode_rans_with_scratch,
    encode_rans_with_scratch_inline as rans_encode_inline,
};
use crate::stz::{
    decode_refine_iframe_from_coarse_deq, decode_refine_lossless,
    decode_tile_lossless_with_kernels as stz_decode_tile_lossless_with_kernels,
    decode_tile_lossy_with_kernels as stz_decode_tile_lossy_with_kernels, encode_refine_lossless,
    encode_refine_lossy_iframe, encode_refine_lossy_pframe_compact,
    encode_tile_lossless_with_kernels as stz_encode_tile_lossless_with_kernels,
    encode_tile_lossy_with_kernels as stz_encode_tile_lossy_with_kernels,
    reconstruct_pframe_from_delta,
};

pub use crate::codec::{
    decode_frame_into, decode_frame_scalar_into, decode_frame_scalar_with_ops,
    decode_frame_scalar_with_ops_into, decode_frame_with_ops, decode_frame_with_ops_into,
    decode_roi_into, decode_roi_scalar_into, decode_roi_scalar_with_ops,
    decode_roi_scalar_with_ops_into, decode_roi_with_ops, decode_roi_with_ops_into,
    encode_grid_scalar_with_ops, encode_grid_with_ops, encode_series_scalar_with_ops,
    encode_series_with_ops, DecodedGridMeta,
};
pub use crate::rans::{
    parse_rans_header, split_sym_offset, ParsedRansHeader, RansEncScratch, RansError, RansScratch,
    LANES, MAX_DECODE_LEN, MAX_SPLITS, PROB10_MAX_LEN, PROB_BITS, PROB_BITS_10, PROB_BITS_12,
    PROB_MASK_10, PROB_MASK_12, PROB_SCALE, PROB_SCALE_10, PROB_SCALE_12, RANS_L,
};
pub use crate::stz::{EncodedTileLevels, QuantAcc, TileReconState, TileScratch, XorAcc, XorDecRef};

/// Pluggable 8-lane rANS decoder backend (e.g. [`ScalarRansDecoder`] or a downstream
/// explicit AVX2 `vpshufb` decoder in `sub-gridpack-simd`).
pub trait RansDecoder: Sync {
    /// Decode a Recoil rANS byte stream directly into `out`.
    fn decode_u8_into_slice(
        encoded: &[u8],
        out: &mut [u8],
        scratch: &mut RansScratch,
    ) -> Result<(), RansError>;

    /// Fused rANS decode + `f32` dequantization directly into `out` via `deq_lut`.
    fn decode_dequant_f32_into_slice(
        encoded: &[u8],
        deq_lut: &[f32; 256],
        out: &mut [f32],
        scratch: &mut RansScratch,
    ) -> Result<(), RansError>;
}

/// Portable scalar [`RansDecoder`] backed by [`crate::rans`].
pub struct ScalarRansDecoder;

impl RansDecoder for ScalarRansDecoder {
    #[inline]
    fn decode_u8_into_slice(
        encoded: &[u8],
        out: &mut [u8],
        scratch: &mut RansScratch,
    ) -> Result<(), RansError> {
        decode_rans_into_slice(encoded, out, scratch)
    }

    #[inline]
    fn decode_dequant_f32_into_slice(
        encoded: &[u8],
        deq_lut: &[f32; 256],
        out: &mut [f32],
        scratch: &mut RansScratch,
    ) -> Result<(), RansError> {
        decode_rans_dequant_f32_into_slice(encoded, deq_lut, out, scratch)
    }
}

/// Focused leaf-kernel hooks for rANS + STZ encode/decode.
///
/// Downstream ISA crates implement each method as a single compact
/// `#[target_feature(...)] #[inline(never)]` leaf function calling the
/// corresponding `*_inline` helper below (or explicit SIMD intrinsics for rANS),
/// avoiding whole-pipeline inlining and L1i instruction bloat.
pub trait StzKernels: RansDecoder {
    /// Encode `symbols` into `out` using adaptive `PROB_BITS = 10/12` Recoil rANS.
    fn encode_rans_with_scratch(
        symbols: &[u8],
        num_splits: u16,
        scratch: &mut RansEncScratch,
        out: &mut Vec<u8>,
    ) -> Result<(), RansError> {
        encode_rans_with_scratch(symbols, num_splits, scratch, out)
    }

    /// Decode one STZ refinement level (`B`, `C`, `D`) from coarse grid + dequantized residuals.
    #[allow(clippy::too_many_arguments)]
    fn decode_refine_iframe_from_coarse_deq(
        coarse: &[f32],
        dst: &mut [f32],
        b_grid: &mut [f32],
        w: usize,
        h: usize,
        deq: &[f32],
        patches: &[(u32, f32)],
        patch_base: usize,
    ) {
        PortableStzKernels::decode_refine_iframe_from_coarse_deq(
            coarse, dst, b_grid, w, h, deq, patches, patch_base,
        );
    }

    /// Reconstruct a P-frame level from decoded deltas, previous frame, and exact outlier targets.
    #[allow(clippy::too_many_arguments)]
    fn reconstruct_pframe_from_delta(
        delta: &[f32],
        prev: &[f32],
        coarse_recon: &[f32],
        recon: &mut [f32],
        w: usize,
        h: usize,
        prev_w: usize,
        prev_stride: usize,
        target_patches: &[(u32, f32)],
    ) {
        PortableStzKernels::reconstruct_pframe_from_delta(
            delta,
            prev,
            coarse_recon,
            recon,
            w,
            h,
            prev_w,
            prev_stride,
            target_patches,
        );
    }

    /// Encode one I-frame lossy refinement level (`B`, `C`, `D`).
    #[allow(clippy::too_many_arguments)]
    fn encode_refine_lossy_iframe(
        coarse: &[f32],
        tile_filled: &[f32],
        tw: usize,
        tile_stride: usize,
        w: usize,
        h: usize,
        eb: f32,
        step: f32,
        write_dst: bool,
        dst: &mut [f32],
        b_grid: &mut [f32],
        c_grid: &mut [f32],
        q: &mut QuantAcc<'_>,
    ) {
        PortableStzKernels::encode_refine_lossy_iframe(
            coarse,
            tile_filled,
            tw,
            tile_stride,
            w,
            h,
            eb,
            step,
            write_dst,
            dst,
            b_grid,
            c_grid,
            q,
        );
    }

    /// Encode one P-frame lossy refinement level (`B`, `C`, `D`).
    #[allow(clippy::too_many_arguments)]
    fn encode_refine_lossy_pframe_compact(
        coarse_delta: &[f32],
        coarse_recon: &[f32],
        tile_filled: &[f32],
        tw: usize,
        t_stride: usize,
        prev: &[f32],
        prev_w: usize,
        p_stride: usize,
        w: usize,
        h: usize,
        eb: f32,
        step: f32,
        write_delta: bool,
        delta_dst: &mut [f32],
        write_recon: bool,
        recon_dst: &mut [f32],
        b_grid: &mut [f32],
        c_grid: &mut [f32],
        q: &mut QuantAcc<'_>,
    ) {
        PortableStzKernels::encode_refine_lossy_pframe_compact(
            coarse_delta,
            coarse_recon,
            tile_filled,
            tw,
            t_stride,
            prev,
            prev_w,
            p_stride,
            w,
            h,
            eb,
            step,
            write_delta,
            delta_dst,
            write_recon,
            recon_dst,
            b_grid,
            c_grid,
            q,
        );
    }

    /// Encode one lossless IEEE-754 XOR refinement level (`B`, `C`, `D`).
    #[allow(clippy::too_many_arguments)]
    fn encode_refine_lossless(
        delta: &mut [f32],
        w: usize,
        h: usize,
        tile_filled: &[f32],
        prev_filled: Option<&[f32]>,
        tw: usize,
        stride: usize,
        xor: &mut XorAcc<'_>,
    ) {
        PortableStzKernels::encode_refine_lossless(
            delta,
            w,
            h,
            tile_filled,
            prev_filled,
            tw,
            stride,
            xor,
        );
    }

    /// Decode one lossless IEEE-754 XOR refinement level (`B`, `C`, `D`).
    #[allow(clippy::too_many_arguments)]
    fn decode_refine_lossless(
        delta: &mut [f32],
        recon: &mut [f32],
        w: usize,
        h: usize,
        prev: Option<&[f32]>,
        prev_w: usize,
        prev_stride: usize,
        xor: &mut XorDecRef<'_>,
    ) {
        PortableStzKernels::decode_refine_lossless(
            delta,
            recon,
            w,
            h,
            prev,
            prev_w,
            prev_stride,
            xor,
        );
    }
}

/// Baseline portable [`StzKernels`] implementation compiled once with default target features.
pub struct PortableStzKernels;

impl RansDecoder for PortableStzKernels {
    #[inline]
    fn decode_u8_into_slice(
        encoded: &[u8],
        out: &mut [u8],
        scratch: &mut RansScratch,
    ) -> Result<(), RansError> {
        decode_rans_into_slice(encoded, out, scratch)
    }

    #[inline]
    fn decode_dequant_f32_into_slice(
        encoded: &[u8],
        deq_lut: &[f32; 256],
        out: &mut [f32],
        scratch: &mut RansScratch,
    ) -> Result<(), RansError> {
        decode_rans_dequant_f32_into_slice(encoded, deq_lut, out, scratch)
    }
}

impl StzKernels for PortableStzKernels {
    #[inline]
    fn encode_rans_with_scratch(
        symbols: &[u8],
        num_splits: u16,
        scratch: &mut RansEncScratch,
        out: &mut Vec<u8>,
    ) -> Result<(), RansError> {
        encode_rans_with_scratch(symbols, num_splits, scratch, out)
    }

    #[inline(never)]
    fn decode_refine_iframe_from_coarse_deq(
        coarse: &[f32],
        dst: &mut [f32],
        b_grid: &mut [f32],
        w: usize,
        h: usize,
        deq: &[f32],
        patches: &[(u32, f32)],
        patch_base: usize,
    ) {
        decode_refine_iframe_from_coarse_deq(coarse, dst, b_grid, w, h, deq, patches, patch_base);
    }

    #[inline(never)]
    fn reconstruct_pframe_from_delta(
        delta: &[f32],
        prev: &[f32],
        coarse_recon: &[f32],
        recon: &mut [f32],
        w: usize,
        h: usize,
        prev_w: usize,
        prev_stride: usize,
        target_patches: &[(u32, f32)],
    ) {
        reconstruct_pframe_from_delta(
            delta,
            prev,
            coarse_recon,
            recon,
            w,
            h,
            prev_w,
            prev_stride,
            target_patches,
        );
    }

    #[inline(never)]
    fn encode_refine_lossy_iframe(
        coarse: &[f32],
        tile_filled: &[f32],
        tw: usize,
        tile_stride: usize,
        w: usize,
        h: usize,
        eb: f32,
        step: f32,
        write_dst: bool,
        dst: &mut [f32],
        b_grid: &mut [f32],
        c_grid: &mut [f32],
        q: &mut QuantAcc<'_>,
    ) {
        encode_refine_lossy_iframe(
            coarse,
            tile_filled,
            tw,
            tile_stride,
            w,
            h,
            eb,
            step,
            write_dst,
            dst,
            b_grid,
            c_grid,
            q,
        );
    }

    #[inline(never)]
    fn encode_refine_lossy_pframe_compact(
        coarse_delta: &[f32],
        coarse_recon: &[f32],
        tile_filled: &[f32],
        tw: usize,
        t_stride: usize,
        prev: &[f32],
        prev_w: usize,
        p_stride: usize,
        w: usize,
        h: usize,
        eb: f32,
        step: f32,
        write_delta: bool,
        delta_dst: &mut [f32],
        write_recon: bool,
        recon_dst: &mut [f32],
        b_grid: &mut [f32],
        c_grid: &mut [f32],
        q: &mut QuantAcc<'_>,
    ) {
        encode_refine_lossy_pframe_compact(
            coarse_delta,
            coarse_recon,
            tile_filled,
            tw,
            t_stride,
            prev,
            prev_w,
            p_stride,
            w,
            h,
            eb,
            step,
            write_delta,
            delta_dst,
            write_recon,
            recon_dst,
            b_grid,
            c_grid,
            q,
        );
    }

    #[inline(never)]
    fn encode_refine_lossless(
        delta: &mut [f32],
        w: usize,
        h: usize,
        tile_filled: &[f32],
        prev_filled: Option<&[f32]>,
        tw: usize,
        stride: usize,
        xor: &mut XorAcc<'_>,
    ) {
        encode_refine_lossless(delta, w, h, tile_filled, prev_filled, tw, stride, xor);
    }

    #[inline(never)]
    fn decode_refine_lossless(
        delta: &mut [f32],
        recon: &mut [f32],
        w: usize,
        h: usize,
        prev: Option<&[f32]>,
        prev_w: usize,
        prev_stride: usize,
        xor: &mut XorDecRef<'_>,
    ) {
        decode_refine_lossless(delta, recon, w, h, prev, prev_w, prev_stride, xor);
    }
}

/// Always-inlined rANS encoder helper for a single `#[target_feature]` leaf wrapper.
#[inline(always)]
pub fn encode_rans_with_scratch_inline(
    symbols: &[u8],
    num_splits: u16,
    scratch: &mut RansEncScratch,
    out: &mut Vec<u8>,
) -> Result<(), RansError> {
    rans_encode_inline(symbols, num_splits, scratch, out)
}

/// Always-inlined STZ lossy decode refine (`B`/`C`/`D`) helper for a single `#[target_feature]` leaf wrapper.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn decode_refine_iframe_from_coarse_deq_inline(
    coarse: &[f32],
    dst: &mut [f32],
    b_grid: &mut [f32],
    w: usize,
    h: usize,
    deq: &[f32],
    patches: &[(u32, f32)],
    patch_base: usize,
) {
    decode_refine_iframe_from_coarse_deq(coarse, dst, b_grid, w, h, deq, patches, patch_base);
}

/// Always-inlined P-frame delta reconstruction helper for a single `#[target_feature]` leaf wrapper.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn reconstruct_pframe_from_delta_inline(
    delta: &[f32],
    prev: &[f32],
    coarse_recon: &[f32],
    recon: &mut [f32],
    w: usize,
    h: usize,
    prev_w: usize,
    prev_stride: usize,
    target_patches: &[(u32, f32)],
) {
    reconstruct_pframe_from_delta(
        delta,
        prev,
        coarse_recon,
        recon,
        w,
        h,
        prev_w,
        prev_stride,
        target_patches,
    );
}

/// Always-inlined I-frame lossy refine (`B`/`C`/`D`) encoder helper for a single `#[target_feature]` leaf wrapper.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn encode_refine_lossy_iframe_inline(
    coarse: &[f32],
    tile_filled: &[f32],
    tw: usize,
    tile_stride: usize,
    w: usize,
    h: usize,
    eb: f32,
    step: f32,
    write_dst: bool,
    dst: &mut [f32],
    b_grid: &mut [f32],
    c_grid: &mut [f32],
    q: &mut QuantAcc<'_>,
) {
    encode_refine_lossy_iframe(
        coarse,
        tile_filled,
        tw,
        tile_stride,
        w,
        h,
        eb,
        step,
        write_dst,
        dst,
        b_grid,
        c_grid,
        q,
    );
}

/// Always-inlined P-frame lossy refine (`B`/`C`/`D`) encoder helper for a single `#[target_feature]` leaf wrapper.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn encode_refine_lossy_pframe_compact_inline(
    coarse_delta: &[f32],
    coarse_recon: &[f32],
    tile_filled: &[f32],
    tw: usize,
    t_stride: usize,
    prev: &[f32],
    prev_w: usize,
    p_stride: usize,
    w: usize,
    h: usize,
    eb: f32,
    step: f32,
    write_delta: bool,
    delta_dst: &mut [f32],
    write_recon: bool,
    recon_dst: &mut [f32],
    b_grid: &mut [f32],
    c_grid: &mut [f32],
    q: &mut QuantAcc<'_>,
) {
    encode_refine_lossy_pframe_compact(
        coarse_delta,
        coarse_recon,
        tile_filled,
        tw,
        t_stride,
        prev,
        prev_w,
        p_stride,
        w,
        h,
        eb,
        step,
        write_delta,
        delta_dst,
        write_recon,
        recon_dst,
        b_grid,
        c_grid,
        q,
    );
}

/// Always-inlined lossless refine (`B`/`C`/`D`) encoder helper for a single `#[target_feature]` leaf wrapper.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn encode_refine_lossless_inline(
    delta: &mut [f32],
    w: usize,
    h: usize,
    tile_filled: &[f32],
    prev_filled: Option<&[f32]>,
    tw: usize,
    stride: usize,
    xor: &mut XorAcc<'_>,
) {
    encode_refine_lossless(delta, w, h, tile_filled, prev_filled, tw, stride, xor);
}

/// Always-inlined lossless refine (`B`/`C`/`D`) decoder helper for a single `#[target_feature]` leaf wrapper.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn decode_refine_lossless_inline(
    delta: &mut [f32],
    recon: &mut [f32],
    w: usize,
    h: usize,
    prev: Option<&[f32]>,
    prev_w: usize,
    prev_stride: usize,
    xor: &mut XorDecRef<'_>,
) {
    decode_refine_lossless(delta, recon, w, h, prev, prev_w, prev_stride, xor);
}

/// Adapter pairing a custom [`RansDecoder`] with portable STZ kernels.
struct RansOnlyKernels<R: RansDecoder>(PhantomData<R>);

impl<R: RansDecoder> RansDecoder for RansOnlyKernels<R> {
    #[inline]
    fn decode_u8_into_slice(
        encoded: &[u8],
        out: &mut [u8],
        scratch: &mut RansScratch,
    ) -> Result<(), RansError> {
        R::decode_u8_into_slice(encoded, out, scratch)
    }

    #[inline]
    fn decode_dequant_f32_into_slice(
        encoded: &[u8],
        deq_lut: &[f32; 256],
        out: &mut [f32],
        scratch: &mut RansScratch,
    ) -> Result<(), RansError> {
        R::decode_dequant_f32_into_slice(encoded, deq_lut, out, scratch)
    }
}

impl<R: RansDecoder> StzKernels for RansOnlyKernels<R> {}

/// Encode one lossy tile using pluggable [`StzKernels`] leaf functions.
#[allow(clippy::too_many_arguments)]
pub fn encode_tile_lossy_with_kernels<K: StzKernels>(
    prev_state: Option<&TileReconState>,
    has_mask: bool,
    tw: usize,
    th: usize,
    eb: f32,
    write_effective_eb: bool,
    need_recon_state: bool,
    scratch: &mut TileScratch,
) -> Result<(EncodedTileLevels, Option<TileReconState>), GridError> {
    stz_encode_tile_lossy_with_kernels::<K>(
        prev_state,
        has_mask,
        tw,
        th,
        eb,
        write_effective_eb,
        need_recon_state,
        scratch,
    )
}

/// Encode one lossless tile using pluggable [`StzKernels`] leaf functions.
pub fn encode_tile_lossless_with_kernels<K: StzKernels>(
    prev_state: Option<&TileReconState>,
    has_mask: bool,
    tw: usize,
    th: usize,
    need_recon_state: bool,
    scratch: &mut TileScratch,
) -> Result<(EncodedTileLevels, Option<TileReconState>), GridError> {
    stz_encode_tile_lossless_with_kernels::<K>(
        prev_state,
        has_mask,
        tw,
        th,
        need_recon_state,
        scratch,
    )
}

/// Decode one lossy tile using pluggable [`StzKernels`] leaf functions.
#[allow(clippy::too_many_arguments)]
pub fn decode_tile_lossy_with_kernels<K: StzKernels>(
    l1_slice: &[u8],
    l2_slice: &[u8],
    l3_slice: &[u8],
    has_prev: bool,
    tw: usize,
    th: usize,
    header_eb: f32,
    expect_effective_eb: bool,
    target_level: u8,
    scratch: &mut TileScratch,
) -> Result<bool, GridError> {
    stz_decode_tile_lossy_with_kernels::<K>(
        l1_slice,
        l2_slice,
        l3_slice,
        has_prev,
        tw,
        th,
        header_eb,
        expect_effective_eb,
        target_level,
        scratch,
    )
}

/// Decode one lossless tile using pluggable [`StzKernels`] leaf functions.
#[allow(clippy::too_many_arguments)]
pub fn decode_tile_lossless_with_kernels<K: StzKernels>(
    l1_slice: &[u8],
    l2_slice: &[u8],
    l3_slice: &[u8],
    has_prev: bool,
    tw: usize,
    th: usize,
    target_level: u8,
    scratch: &mut TileScratch,
) -> Result<bool, GridError> {
    stz_decode_tile_lossless_with_kernels::<K>(
        l1_slice,
        l2_slice,
        l3_slice,
        has_prev,
        tw,
        th,
        target_level,
        scratch,
    )
}

/// Decode one lossy tile using a custom [`RansDecoder`] and portable STZ kernels.
#[allow(clippy::too_many_arguments)]
pub fn decode_tile_lossy_with_rans<R: RansDecoder>(
    l1_slice: &[u8],
    l2_slice: &[u8],
    l3_slice: &[u8],
    has_prev: bool,
    tw: usize,
    th: usize,
    header_eb: f32,
    expect_effective_eb: bool,
    target_level: u8,
    scratch: &mut TileScratch,
) -> Result<bool, GridError> {
    decode_tile_lossy_with_kernels::<RansOnlyKernels<R>>(
        l1_slice,
        l2_slice,
        l3_slice,
        has_prev,
        tw,
        th,
        header_eb,
        expect_effective_eb,
        target_level,
        scratch,
    )
}

/// Decode one lossless tile using a custom [`RansDecoder`] and portable STZ kernels.
#[allow(clippy::too_many_arguments)]
pub fn decode_tile_lossless_with_rans<R: RansDecoder>(
    l1_slice: &[u8],
    l2_slice: &[u8],
    l3_slice: &[u8],
    has_prev: bool,
    tw: usize,
    th: usize,
    target_level: u8,
    scratch: &mut TileScratch,
) -> Result<bool, GridError> {
    decode_tile_lossless_with_kernels::<RansOnlyKernels<R>>(
        l1_slice,
        l2_slice,
        l3_slice,
        has_prev,
        tw,
        th,
        target_level,
        scratch,
    )
}

/// Per-tile encode/decode kernel hooks for zero-overhead static ISA dispatch.
///
/// Implementations are zero-sized marker types (such as [`PortableTileOps`],
/// [`KernelTileOps<K>`], or a downstream `Avx2TileOps`) passed as a generic
/// parameter to the `*_with_ops` codec entry points.
pub trait TileOps: Sync {
    /// Encode one lossy tile staged in `scratch` into L1/L2/L3 byte payloads.
    #[allow(clippy::too_many_arguments)]
    fn encode_tile_lossy(
        prev_state: Option<&TileReconState>,
        has_mask: bool,
        tw: usize,
        th: usize,
        eb: f32,
        write_effective_eb: bool,
        need_recon_state: bool,
        scratch: &mut TileScratch,
    ) -> Result<(EncodedTileLevels, Option<TileReconState>), GridError>;

    /// Encode one lossless tile staged in `scratch` into L1/L2/L3 byte payloads.
    fn encode_tile_lossless(
        prev_state: Option<&TileReconState>,
        has_mask: bool,
        tw: usize,
        th: usize,
        need_recon_state: bool,
        scratch: &mut TileScratch,
    ) -> Result<(EncodedTileLevels, Option<TileReconState>), GridError>;

    /// Decode one lossy tile up to `target_level` (`1`, `2`, or `3`) into `scratch`.
    #[allow(clippy::too_many_arguments)]
    fn decode_tile_lossy(
        l1_slice: &[u8],
        l2_slice: &[u8],
        l3_slice: &[u8],
        has_prev: bool,
        tw: usize,
        th: usize,
        header_eb: f32,
        expect_effective_eb: bool,
        target_level: u8,
        scratch: &mut TileScratch,
    ) -> Result<bool, GridError>;

    /// Decode one lossless tile up to `target_level` (`1`, `2`, or `3`) into `scratch`.
    #[allow(clippy::too_many_arguments)]
    fn decode_tile_lossless(
        l1_slice: &[u8],
        l2_slice: &[u8],
        l3_slice: &[u8],
        has_prev: bool,
        tw: usize,
        th: usize,
        target_level: u8,
        scratch: &mut TileScratch,
    ) -> Result<bool, GridError>;
}

/// Zero-sized [`TileOps`] adapter wired to any [`StzKernels`] implementation.
pub struct KernelTileOps<K: StzKernels>(PhantomData<K>);

impl<K: StzKernels> TileOps for KernelTileOps<K> {
    #[inline]
    fn encode_tile_lossy(
        prev_state: Option<&TileReconState>,
        has_mask: bool,
        tw: usize,
        th: usize,
        eb: f32,
        write_effective_eb: bool,
        need_recon_state: bool,
        scratch: &mut TileScratch,
    ) -> Result<(EncodedTileLevels, Option<TileReconState>), GridError> {
        encode_tile_lossy_with_kernels::<K>(
            prev_state,
            has_mask,
            tw,
            th,
            eb,
            write_effective_eb,
            need_recon_state,
            scratch,
        )
    }

    #[inline]
    fn encode_tile_lossless(
        prev_state: Option<&TileReconState>,
        has_mask: bool,
        tw: usize,
        th: usize,
        need_recon_state: bool,
        scratch: &mut TileScratch,
    ) -> Result<(EncodedTileLevels, Option<TileReconState>), GridError> {
        encode_tile_lossless_with_kernels::<K>(
            prev_state,
            has_mask,
            tw,
            th,
            need_recon_state,
            scratch,
        )
    }

    #[inline]
    fn decode_tile_lossy(
        l1_slice: &[u8],
        l2_slice: &[u8],
        l3_slice: &[u8],
        has_prev: bool,
        tw: usize,
        th: usize,
        header_eb: f32,
        expect_effective_eb: bool,
        target_level: u8,
        scratch: &mut TileScratch,
    ) -> Result<bool, GridError> {
        decode_tile_lossy_with_kernels::<K>(
            l1_slice,
            l2_slice,
            l3_slice,
            has_prev,
            tw,
            th,
            header_eb,
            expect_effective_eb,
            target_level,
            scratch,
        )
    }

    #[inline]
    fn decode_tile_lossless(
        l1_slice: &[u8],
        l2_slice: &[u8],
        l3_slice: &[u8],
        has_prev: bool,
        tw: usize,
        th: usize,
        target_level: u8,
        scratch: &mut TileScratch,
    ) -> Result<bool, GridError> {
        decode_tile_lossless_with_kernels::<K>(
            l1_slice,
            l2_slice,
            l3_slice,
            has_prev,
            tw,
            th,
            target_level,
            scratch,
        )
    }
}

/// Baseline portable [`TileOps`] implementation compiled with default target features.
pub type PortableTileOps = KernelTileOps<PortableStzKernels>;
