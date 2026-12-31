//! Runtime-dispatched SIMD kernels for SubGridPack (`SGP1`).
//!
//! Combines an explicit AVX2 8-lane `vpshufb` rANS decoder ([`Avx2RansDecoder`])
//! with compact `#[target_feature]` STZ leaf kernels, hardware CRC32C, and
//! SSE2, AArch64 NEON, and WASM SIMD128 STZ fallbacks.
//!
//! rANS decode uses AVX2 on AVX2 hosts, AArch64 NEON wide helpers, and the
//! portable scalar decoder on SSE4.1 x86-64 and WASM. Compiles cleanly on all
//! targets with portable fallback when the matching ISA is absent.

#![deny(unsafe_op_in_unsafe_fn)]
// SIMD intrinsics became safe inside `#[target_feature]` in Rust 1.89. Keep
// `unsafe` blocks so the crate still builds on MSRV 1.87.
#![allow(unused_unsafe)]
#![allow(clippy::incompatible_msrv)]

pub mod avx2_rans;
pub mod crc32c_hw;
pub mod rans_wide;
pub mod stz_simd;

pub use avx2_rans::Avx2RansDecoder;
pub use crc32c_hw::{crc32c, crc32c_update};
pub use rans_wide::WideRansDecoder;
pub use stz_simd::{cubic_interior, quantize_iframe_fast};

use sub_gridpack_core::dispatch::{
    decode_frame_scalar_with_ops, decode_frame_scalar_with_ops_into, decode_frame_with_ops,
    decode_frame_with_ops_into, decode_roi_scalar_with_ops, decode_roi_scalar_with_ops_into,
    decode_roi_with_ops, decode_roi_with_ops_into, encode_grid_scalar_with_ops,
    encode_grid_with_ops, encode_series_scalar_with_ops, encode_series_with_ops, DecodedGridMeta,
    KernelTileOps, PortableStzKernels, PortableTileOps, QuantAcc, RansDecoder, RansEncScratch,
    RansError, RansScratch, StzKernels, XorAcc, XorDecRef,
};
#[cfg(target_arch = "x86_64")]
use sub_gridpack_core::dispatch::{
    decode_refine_iframe_from_coarse_deq_inline, decode_refine_lossless_inline,
    encode_rans_with_scratch_inline, encode_refine_lossless_inline,
    encode_refine_lossy_iframe_inline, encode_refine_lossy_pframe_compact_inline,
    reconstruct_pframe_from_delta_inline,
};
use sub_gridpack_core::{
    decode_roi3d_into_with_rans, decode_volume_into_with_rans, DecodeLevel, DecodedGrid,
    DecodedVolume, DecodedVolumeMeta, ErrorBound, GridError, GridSpec, Roi, Roi3D,
};

/// Returns `true` when the running CPU supports `avx2`, `fma`, `bmi1`, and `bmi2`.
#[inline]
#[must_use]
pub fn has_avx2_fma_bmi2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("bmi1")
            && std::arch::is_x86_feature_detected!("bmi2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Human-readable label for the active runtime ISA dispatch path.
#[inline]
#[must_use]
pub fn active_isa_name() -> &'static str {
    if has_avx2_fma_bmi2() {
        "x86_64-avx2-fma-bmi2"
    } else {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("sse4.1") {
                return "x86_64-sse4.1";
            }
            if std::arch::is_x86_feature_detected!("sse2") {
                return "x86_64-sse2";
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            "aarch64-neon"
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            "wasm32-simd128"
        }
        #[cfg(not(any(
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        {
            "portable"
        }
    }
}

/// Compact runtime-gated AVX2+FMA+BMI1+BMI2 [`StzKernels`] leaf collection.
///
/// Each hot STZ / rANS leaf is compiled once with `#[inline(never)]` and
/// `#[target_feature(enable = "avx2,fma,bmi1,bmi2")]` (never `avx512f`), while
/// rANS decoding uses the explicit AVX2 8-lane `vpshufb` kernel in
/// [`Avx2RansDecoder`]. Safely falls back to [`PortableStzKernels`] on CPUs
/// without AVX2+FMA+BMI1+BMI2 or on non-`x86_64` targets.
pub struct Avx2StzKernels;

/// Runtime-gated AVX2+FMA+BMI1+BMI2 [`sub_gridpack_core::TileOps`] implementation
/// backed by [`Avx2StzKernels`] and [`Avx2RansDecoder`].
pub type Avx2TileOps = KernelTileOps<Avx2StzKernels>;

#[cfg(target_arch = "x86_64")]
impl Avx2StzKernels {
    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    #[inline(never)]
    unsafe fn encode_rans_avx2(
        symbols: &[u8],
        num_splits: u16,
        scratch: &mut RansEncScratch,
        out: &mut Vec<u8>,
    ) -> Result<(), RansError> {
        encode_rans_with_scratch_inline(symbols, num_splits, scratch, out)
    }

    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn decode_refine_iframe_avx2(
        coarse: &[f32],
        dst: &mut [f32],
        b_grid: &mut [f32],
        w: usize,
        h: usize,
        deq: &[f32],
        patches: &[(u32, f32)],
        patch_base: usize,
    ) {
        decode_refine_iframe_from_coarse_deq_inline(
            coarse, dst, b_grid, w, h, deq, patches, patch_base,
        );
    }

    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn reconstruct_pframe_avx2(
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
        reconstruct_pframe_from_delta_inline(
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

    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn encode_refine_lossy_iframe_avx2(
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
        encode_refine_lossy_iframe_inline(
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

    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn encode_refine_lossy_pframe_avx2(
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
        encode_refine_lossy_pframe_compact_inline(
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

    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn encode_refine_lossless_avx2(
        delta: &mut [f32],
        w: usize,
        h: usize,
        tile_filled: &[f32],
        prev_filled: Option<&[f32]>,
        tw: usize,
        stride: usize,
        xor: &mut XorAcc<'_>,
    ) {
        encode_refine_lossless_inline(delta, w, h, tile_filled, prev_filled, tw, stride, xor);
    }

    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn decode_refine_lossless_avx2(
        delta: &mut [f32],
        recon: &mut [f32],
        w: usize,
        h: usize,
        prev: Option<&[f32]>,
        prev_w: usize,
        prev_stride: usize,
        xor: &mut XorDecRef<'_>,
    ) {
        decode_refine_lossless_inline(delta, recon, w, h, prev, prev_w, prev_stride, xor);
    }
}

impl RansDecoder for Avx2StzKernels {
    #[inline]
    fn decode_u8_into_slice(
        encoded: &[u8],
        out: &mut [u8],
        scratch: &mut RansScratch,
    ) -> Result<(), RansError> {
        Avx2RansDecoder::decode_u8_into_slice(encoded, out, scratch)
    }

    #[inline]
    fn decode_dequant_f32_into_slice(
        encoded: &[u8],
        deq_lut: &[f32; 256],
        out: &mut [f32],
        scratch: &mut RansScratch,
    ) -> Result<(), RansError> {
        Avx2RansDecoder::decode_dequant_f32_into_slice(encoded, deq_lut, out, scratch)
    }
}

impl StzKernels for Avx2StzKernels {
    #[inline]
    fn encode_rans_with_scratch(
        symbols: &[u8],
        num_splits: u16,
        scratch: &mut RansEncScratch,
        out: &mut Vec<u8>,
    ) -> Result<(), RansError> {
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma_bmi2() {
            // SAFETY: `has_avx2_fma_bmi2()` verified runtime AVX2+FMA+BMI1+BMI2 support.
            return unsafe { Self::encode_rans_avx2(symbols, num_splits, scratch, out) };
        }
        PortableStzKernels::encode_rans_with_scratch(symbols, num_splits, scratch, out)
    }

    #[inline]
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
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma_bmi2() {
            // SAFETY: `has_avx2_fma_bmi2()` verified runtime AVX2+FMA+BMI1+BMI2 support.
            unsafe {
                Self::decode_refine_iframe_avx2(
                    coarse, dst, b_grid, w, h, deq, patches, patch_base,
                );
            }
            return;
        }
        PortableStzKernels::decode_refine_iframe_from_coarse_deq(
            coarse, dst, b_grid, w, h, deq, patches, patch_base,
        );
    }

    #[inline]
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
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma_bmi2() {
            // SAFETY: `has_avx2_fma_bmi2()` verified runtime AVX2+FMA+BMI1+BMI2 support.
            unsafe {
                Self::reconstruct_pframe_avx2(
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
            return;
        }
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

    #[inline]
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
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma_bmi2() {
            // SAFETY: `has_avx2_fma_bmi2()` verified runtime AVX2+FMA+BMI1+BMI2 support.
            unsafe {
                Self::encode_refine_lossy_iframe_avx2(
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
            return;
        }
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

    #[inline]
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
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma_bmi2() {
            // SAFETY: `has_avx2_fma_bmi2()` verified runtime AVX2+FMA+BMI1+BMI2 support.
            unsafe {
                Self::encode_refine_lossy_pframe_avx2(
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
            return;
        }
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

    #[inline]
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
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma_bmi2() {
            // SAFETY: `has_avx2_fma_bmi2()` verified runtime AVX2+FMA+BMI1+BMI2 support.
            unsafe {
                Self::encode_refine_lossless_avx2(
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
            return;
        }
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

    #[inline]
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
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma_bmi2() {
            // SAFETY: `has_avx2_fma_bmi2()` verified runtime AVX2+FMA+BMI1+BMI2 support.
            unsafe {
                Self::decode_refine_lossless_avx2(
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
            return;
        }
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

/// Runtime-dispatched parallel single-frame encoder.
pub fn encode_grid(
    spec: &GridSpec,
    values: &[f32],
    bound: ErrorBound,
    tile_size: u32,
) -> Result<Vec<u8>, GridError> {
    if has_avx2_fma_bmi2() {
        return encode_grid_with_ops::<Avx2TileOps>(spec, values, bound, tile_size);
    }
    encode_grid_with_ops::<PortableTileOps>(spec, values, bound, tile_size)
}

/// Runtime-dispatched single-threaded single-frame encoder.
pub fn encode_grid_scalar(
    spec: &GridSpec,
    values: &[f32],
    bound: ErrorBound,
    tile_size: u32,
) -> Result<Vec<u8>, GridError> {
    if has_avx2_fma_bmi2() {
        return encode_grid_scalar_with_ops::<Avx2TileOps>(spec, values, bound, tile_size);
    }
    encode_grid_scalar_with_ops::<PortableTileOps>(spec, values, bound, tile_size)
}

/// Runtime-dispatched parallel time-series encoder.
pub fn encode_series(
    spec: &GridSpec,
    frames: &[&[f32]],
    bound: ErrorBound,
    tile_size: u32,
    keyframe_interval: u32,
) -> Result<Vec<u8>, GridError> {
    if has_avx2_fma_bmi2() {
        return encode_series_with_ops::<Avx2TileOps>(
            spec,
            frames,
            bound,
            tile_size,
            keyframe_interval,
        );
    }
    encode_series_with_ops::<PortableTileOps>(spec, frames, bound, tile_size, keyframe_interval)
}

/// Runtime-dispatched single-threaded time-series encoder.
pub fn encode_series_scalar(
    spec: &GridSpec,
    frames: &[&[f32]],
    bound: ErrorBound,
    tile_size: u32,
    keyframe_interval: u32,
) -> Result<Vec<u8>, GridError> {
    if has_avx2_fma_bmi2() {
        return encode_series_scalar_with_ops::<Avx2TileOps>(
            spec,
            frames,
            bound,
            tile_size,
            keyframe_interval,
        );
    }
    encode_series_scalar_with_ops::<PortableTileOps>(
        spec,
        frames,
        bound,
        tile_size,
        keyframe_interval,
    )
}

/// Runtime-dispatched parallel full-frame decoder (allocates output buffer).
pub fn decode_frame(
    data: &[u8],
    frame_idx: u32,
    level: DecodeLevel,
) -> Result<DecodedGrid, GridError> {
    if has_avx2_fma_bmi2() {
        return decode_frame_with_ops::<Avx2TileOps>(data, frame_idx, level);
    }
    decode_frame_with_ops::<PortableTileOps>(data, frame_idx, level)
}

/// Runtime-dispatched single-threaded full-frame decoder (allocates output buffer).
pub fn decode_frame_scalar(
    data: &[u8],
    frame_idx: u32,
    level: DecodeLevel,
) -> Result<DecodedGrid, GridError> {
    if has_avx2_fma_bmi2() {
        return decode_frame_scalar_with_ops::<Avx2TileOps>(data, frame_idx, level);
    }
    decode_frame_scalar_with_ops::<PortableTileOps>(data, frame_idx, level)
}

/// Runtime-dispatched parallel full-frame decoder reusing caller buffer `out`.
pub fn decode_frame_into(
    data: &[u8],
    frame_idx: u32,
    level: DecodeLevel,
    out: &mut Vec<f32>,
) -> Result<DecodedGridMeta, GridError> {
    if has_avx2_fma_bmi2() {
        return decode_frame_with_ops_into::<Avx2TileOps>(data, frame_idx, level, out);
    }
    decode_frame_with_ops_into::<PortableTileOps>(data, frame_idx, level, out)
}

/// Runtime-dispatched single-threaded full-frame decoder reusing caller buffer `out`.
pub fn decode_frame_scalar_into(
    data: &[u8],
    frame_idx: u32,
    level: DecodeLevel,
    out: &mut Vec<f32>,
) -> Result<DecodedGridMeta, GridError> {
    if has_avx2_fma_bmi2() {
        return decode_frame_scalar_with_ops_into::<Avx2TileOps>(data, frame_idx, level, out);
    }
    decode_frame_scalar_with_ops_into::<PortableTileOps>(data, frame_idx, level, out)
}

/// Runtime-dispatched parallel ROI decoder (allocates output buffer).
pub fn decode_roi(
    data: &[u8],
    frame_idx: u32,
    roi: Roi,
    level: DecodeLevel,
) -> Result<DecodedGrid, GridError> {
    if has_avx2_fma_bmi2() {
        return decode_roi_with_ops::<Avx2TileOps>(data, frame_idx, roi, level);
    }
    decode_roi_with_ops::<PortableTileOps>(data, frame_idx, roi, level)
}

/// Runtime-dispatched single-threaded ROI decoder (allocates output buffer).
pub fn decode_roi_scalar(
    data: &[u8],
    frame_idx: u32,
    roi: Roi,
    level: DecodeLevel,
) -> Result<DecodedGrid, GridError> {
    if has_avx2_fma_bmi2() {
        return decode_roi_scalar_with_ops::<Avx2TileOps>(data, frame_idx, roi, level);
    }
    decode_roi_scalar_with_ops::<PortableTileOps>(data, frame_idx, roi, level)
}

/// Runtime-dispatched parallel ROI decoder reusing caller buffer `out`.
pub fn decode_roi_into(
    data: &[u8],
    frame_idx: u32,
    roi: Roi,
    level: DecodeLevel,
    out: &mut Vec<f32>,
) -> Result<DecodedGridMeta, GridError> {
    if has_avx2_fma_bmi2() {
        return decode_roi_with_ops_into::<Avx2TileOps>(data, frame_idx, roi, level, out);
    }
    decode_roi_with_ops_into::<PortableTileOps>(data, frame_idx, roi, level, out)
}

/// Runtime-dispatched single-threaded ROI decoder reusing caller buffer `out`.
pub fn decode_roi_scalar_into(
    data: &[u8],
    frame_idx: u32,
    roi: Roi,
    level: DecodeLevel,
    out: &mut Vec<f32>,
) -> Result<DecodedGridMeta, GridError> {
    if has_avx2_fma_bmi2() {
        return decode_roi_scalar_with_ops_into::<Avx2TileOps>(data, frame_idx, roi, level, out);
    }
    decode_roi_scalar_with_ops_into::<PortableTileOps>(data, frame_idx, roi, level, out)
}

/// Runtime-dispatched full 3D volume decoder using the active rANS backend.
pub fn decode_volume(
    data: &[u8],
    frame_idx: u32,
    level: DecodeLevel,
) -> Result<DecodedVolume, GridError> {
    let mut values = Vec::new();
    let meta = decode_volume_into(data, frame_idx, level, &mut values)?;
    Ok(meta.into_volume(values))
}

/// Runtime-dispatched full 3D volume decoder reusing caller buffer `out`.
pub fn decode_volume_into(
    data: &[u8],
    frame_idx: u32,
    level: DecodeLevel,
    out: &mut Vec<f32>,
) -> Result<DecodedVolumeMeta, GridError> {
    decode_volume_into_with_rans::<Avx2RansDecoder>(data, frame_idx, level, out)
}

/// Runtime-dispatched 3D ROI decoder using the active rANS backend.
pub fn decode_roi3d(
    data: &[u8],
    frame_idx: u32,
    roi: Roi3D,
    level: DecodeLevel,
) -> Result<DecodedVolume, GridError> {
    let mut values = Vec::new();
    let meta = decode_roi3d_into(data, frame_idx, roi, level, &mut values)?;
    Ok(meta.into_volume(values))
}

/// Runtime-dispatched 3D ROI decoder reusing caller buffer `out`.
pub fn decode_roi3d_into(
    data: &[u8],
    frame_idx: u32,
    roi: Roi3D,
    level: DecodeLevel,
    out: &mut Vec<f32>,
) -> Result<DecodedVolumeMeta, GridError> {
    decode_roi3d_into_with_rans::<Avx2RansDecoder>(data, frame_idx, roi, level, out)
}

/// Runtime-dispatched Recoil rANS decoder (`u8` output into caller slice).
pub fn decode_rans_into_slice(
    encoded: &[u8],
    out: &mut [u8],
    scratch: &mut RansScratch,
) -> Result<(), RansError> {
    Avx2RansDecoder::decode_u8_into_slice(encoded, out, scratch)
}

/// Runtime-dispatched fused Recoil rANS + `f32` dequantize decoder into caller slice.
pub fn decode_rans_dequant_f32_into_slice(
    encoded: &[u8],
    deq_lut: &[f32; 256],
    out: &mut [f32],
    scratch: &mut RansScratch,
) -> Result<(), RansError> {
    Avx2RansDecoder::decode_dequant_f32_into_slice(encoded, deq_lut, out, scratch)
}

/// Runtime-dispatched Recoil rANS decoder merging stored splits into `num_workers`.
pub fn decode_rans_with_workers_into(
    encoded: &[u8],
    expected_len: usize,
    num_workers: usize,
    scratch: &mut RansScratch,
    out: &mut Vec<u8>,
) -> Result<(), RansError> {
    Avx2RansDecoder::decode_with_workers_into(encoded, expected_len, num_workers, scratch, out)
}

/// Runtime-dispatched Recoil rANS decoder returning a freshly allocated `Vec<u8>`.
pub fn decode_rans(encoded: &[u8], expected_len: usize) -> Result<Vec<u8>, RansError> {
    let mut scratch = RansScratch::new();
    let mut out = Vec::new();
    decode_rans_with_workers_into(encoded, expected_len, 1, &mut scratch, &mut out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sub_gridpack_core::rans::{
        decode_rans as core_decode_rans, decode_rans_dequant_f32_into_slice as core_decode_f32,
        decode_rans_prob_bits, decode_rans_with_workers as core_decode_with_workers, encode_rans,
        PROB10_MAX_LEN, PROB_BITS_10, PROB_BITS_12,
    };
    use sub_gridpack_core::DEFAULT_NODATA_BITS;

    fn assert_f32_bits_eq(a: &[f32], b: &[f32], ctx: &str) {
        assert_eq!(a.len(), b.len(), "{ctx}: length mismatch");
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "{ctx}: bit mismatch at cell {i}: 0x{:08x} vs 0x{:08x}",
                x.to_bits(),
                y.to_bits()
            );
        }
    }

    fn skewed_payload(len: usize, seed: u64) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
        for _ in 0..len {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let r = (state >> 48) as u16;
            let sym: u8 = if r < 42_000 {
                128
            } else if r < 54_000 {
                127
            } else if r < 61_000 {
                129
            } else if r < 63_500 {
                126
            } else if r < 64_800 {
                130
            } else {
                (120u16 + (r % 17)) as u8
            };
            out.push(sym);
        }
        out
    }

    fn uniform_payload(len: usize, seed: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        let mut state = seed ^ 0x1234_5678;
        for _ in 0..len {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            out.push((state >> 24) as u8);
        }
        out
    }

    fn synthetic_dem(width: u32, height: u32, nodata_stripes: u32, nodata_bits: u32) -> Vec<f32> {
        let mut out = Vec::with_capacity((width * height) as usize);
        let nd = f32::from_bits(nodata_bits);
        for y in 0..height {
            let fy = y as f32 * 0.031;
            for x in 0..width {
                if nodata_stripes > 0 && ((x + y) % 53 == 0 || (y < 3 && x < 7)) {
                    out.push(nd);
                } else {
                    let fx = x as f32 * 0.027;
                    let elev = 450.0
                        + 180.0 * (fx * 0.7).sin() * (fy * 0.5).cos()
                        + 42.0 * (fx * 1.9 + fy * 1.3).sin()
                        + 0.15 * (x as f32);
                    out.push(elev);
                }
            }
        }
        out
    }

    fn synthetic_series(width: u32, height: u32, frames: u32) -> Vec<Vec<f32>> {
        let base = synthetic_dem(width, height, 0, DEFAULT_NODATA_BITS);
        (0..frames)
            .map(|t| {
                let phase = t as f32 * 0.35;
                base.iter()
                    .enumerate()
                    .map(|(i, &v)| {
                        let x = (i as u32 % width) as f32 * 0.04;
                        let y = (i as u32 / width) as f32 * 0.04;
                        v + 1.5 * (x + phase).sin() * (y - phase * 0.5).cos()
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn active_isa_label_matches_detection() {
        if has_avx2_fma_bmi2() {
            assert_eq!(active_isa_name(), "x86_64-avx2-fma-bmi2");
        } else {
            assert!(!active_isa_name().is_empty());
        }
    }

    #[test]
    fn avx2_rans_bit_exact_parity_prob10_and_prob12_u8_and_f32() {
        let mut deq_lut = [0.0f32; 256];
        for (i, slot) in deq_lut.iter_mut().enumerate() {
            *slot = ((i as i32) - 128) as f32 * 0.00192f32;
        }
        let mut scratch_simd = RansScratch::new();
        let mut scratch_core = RansScratch::new();

        // Empty + constant streams.
        let enc_empty = encode_rans(&[], 0).unwrap();
        assert_eq!(decode_rans(&enc_empty, 0).unwrap(), Vec::<u8>::new());
        let mut empty_f32: [f32; 0] = [];
        decode_rans_dequant_f32_into_slice(&enc_empty, &deq_lut, &mut empty_f32, &mut scratch_simd)
            .unwrap();

        for len in [1usize, 7, 8, 63, 513, 12_288, 32_769] {
            let constant = vec![0xA5u8; len];
            let enc = encode_rans(&constant, 8).unwrap();
            assert_eq!(decode_rans(&enc, len).unwrap(), constant);
            let mut out_f32 = vec![0.0f32; len];
            decode_rans_dequant_f32_into_slice(&enc, &deq_lut, &mut out_f32, &mut scratch_simd)
                .unwrap();
            let mut ref_f32 = vec![0.0f32; len];
            core_decode_f32(&enc, &deq_lut, &mut ref_f32, &mut scratch_core).unwrap();
            assert_f32_bits_eq(&out_f32, &ref_f32, &format!("constant len={len}"));
        }

        // Sweep edge lengths across PROB_BITS=10 (<= 16_384) and PROB_BITS=12 (> 16_384).
        let lengths = [
            1usize,
            2,
            7,
            8,
            9,
            15,
            16,
            17,
            63,
            64,
            65,
            255,
            1_024,
            12_288,
            PROB10_MAX_LEN,
            PROB10_MAX_LEN + 1,
            32_768,
            49_152,
            49_159,
        ];
        for &len in &lengths {
            for (kind, data) in [
                ("skewed", skewed_payload(len, len as u64)),
                ("uniform", uniform_payload(len, len as u32)),
            ] {
                let enc = encode_rans(&data, 0).unwrap();
                let pb = decode_rans_prob_bits(&enc).unwrap();
                if len > 1 && data.iter().any(|&b| b != data[0]) {
                    let expected_pb = if len <= PROB10_MAX_LEN {
                        PROB_BITS_10
                    } else {
                        PROB_BITS_12
                    };
                    assert_eq!(pb, expected_pb, "{kind} len={len}");
                }

                let ref_u8 = core_decode_rans(&enc, len).unwrap();
                assert_eq!(ref_u8, data);

                let mut simd_u8 = vec![0x5Au8; len];
                decode_rans_into_slice(&enc, &mut simd_u8, &mut scratch_simd).unwrap();
                assert_eq!(simd_u8, ref_u8, "u8 mismatch {kind} len={len} pb={pb}");

                let mut ref_f32 = vec![0.0f32; len];
                core_decode_f32(&enc, &deq_lut, &mut ref_f32, &mut scratch_core).unwrap();
                let mut simd_f32 = vec![f32::NAN; len];
                decode_rans_dequant_f32_into_slice(
                    &enc,
                    &deq_lut,
                    &mut simd_f32,
                    &mut scratch_simd,
                )
                .unwrap();
                assert_f32_bits_eq(
                    &simd_f32,
                    &ref_f32,
                    &format!("f32 {kind} len={len} pb={pb}"),
                );
            }
        }
    }

    #[test]
    fn avx2_rans_multi_split_recoil_1_to_16_parity() {
        let mut scratch = RansScratch::new();
        let mut out = Vec::new();
        for (name, data) in [
            ("prob10_skewed", skewed_payload(12_293, 11)),
            ("prob10_uniform", uniform_payload(16_384, 22)),
            ("prob12_skewed", skewed_payload(32_773, 33)),
            ("prob12_uniform", uniform_payload(49_157, 44)),
        ] {
            for splits in [1u16, 2, 4, 7, 8, 12, 16] {
                let enc = encode_rans(&data, splits).unwrap();
                for workers in [1usize, 2, 3, 4, 8, 12, 16] {
                    let ref_u8 = core_decode_with_workers(&enc, data.len(), workers).unwrap();
                    decode_rans_with_workers_into(
                        &enc,
                        data.len(),
                        workers,
                        &mut scratch,
                        &mut out,
                    )
                    .unwrap();
                    assert_eq!(out, ref_u8, "{name} splits={splits} workers={workers}");
                }
            }
        }
    }

    #[test]
    fn avx2_rans_corrupt_and_truncated_streams_match_scalar_errors() {
        let mut scratch_simd = RansScratch::new();
        let mut scratch_core = RansScratch::new();
        let deq_lut = [1.25f32; 256];

        for len in [256usize, 12_288, 24_576] {
            let data = skewed_payload(len, len as u64 ^ 7);
            let enc = encode_rans(&data, 8).unwrap();

            // Truncated at every boundary including inside the final 16-byte window.
            let cuts = [
                0usize,
                1,
                2,
                10,
                enc.len().saturating_sub(20),
                enc.len().saturating_sub(16),
                enc.len().saturating_sub(15),
                enc.len().saturating_sub(4),
                enc.len().saturating_sub(2),
                enc.len().saturating_sub(1),
            ];
            for cut in cuts {
                let mut u8_simd = vec![0u8; len];
                let mut u8_core = vec![0u8; len];
                let err_simd = decode_rans_into_slice(&enc[..cut], &mut u8_simd, &mut scratch_simd);
                let err_core = sub_gridpack_core::rans::decode_rans_into_slice(
                    &enc[..cut],
                    &mut u8_core,
                    &mut scratch_core,
                );
                assert_eq!(err_simd, err_core, "u8 cut={cut} len={len}");
                assert!(err_simd.is_err());

                let mut f32_simd = vec![0.0f32; len];
                let mut f32_core = vec![0.0f32; len];
                let ferr_simd = decode_rans_dequant_f32_into_slice(
                    &enc[..cut],
                    &deq_lut,
                    &mut f32_simd,
                    &mut scratch_simd,
                );
                let ferr_core =
                    core_decode_f32(&enc[..cut], &deq_lut, &mut f32_core, &mut scratch_core);
                assert_eq!(ferr_simd, ferr_core, "f32 cut={cut} len={len}");
                assert!(ferr_simd.is_err());
            }

            // Trailing bytes.
            let mut extra = enc.clone();
            extra.extend_from_slice(&[0u8, 0u8]);
            assert_eq!(
                decode_rans(&extra, len),
                core_decode_rans(&extra, len),
                "trailing bytes len={len}"
            );
            assert_eq!(decode_rans(&extra, len), Err(RansError::CorruptStream));

            // Bit flip in final payload word.
            let mut bad = enc.clone();
            let last = bad.len() - 1;
            bad[last] ^= 0x01;
            assert_eq!(
                decode_rans(&bad, len),
                core_decode_rans(&bad, len),
                "flipped payload len={len}"
            );
            assert!(decode_rans(&bad, len).is_err());

            // Wrong expected length.
            assert_eq!(decode_rans(&enc, 16), core_decode_rans(&enc, 16));
            assert_eq!(decode_rans(&enc, 0), core_decode_rans(&enc, 0));
        }
    }

    #[test]
    fn avx2_tile_ops_vs_portable_single_frame_bit_exact() {
        let width = 192u32;
        let height = 160u32;
        let dem_nodata = synthetic_dem(width, height, 2, DEFAULT_NODATA_BITS);
        let mut dem_finite = synthetic_dem(width, height, 0, DEFAULT_NODATA_BITS);
        // Inject -0.0, smallest subnormal, and extreme values that overflow cubic spline to NaN.
        dem_finite[(3 * width + 5) as usize] = -0.0f32;
        dem_finite[(4 * width + 7) as usize] = f32::from_bits(1);
        dem_finite[0] = f32::MAX;
        dem_finite[1] = 0.0;
        dem_finite[2] = -f32::MAX;
        dem_finite[3] = 0.0;
        dem_finite[4] = 0.0;

        let cases = [
            (
                dem_nodata.as_slice(),
                ErrorBound::Abs(1e-3),
                64u32,
                false,
                Some(DEFAULT_NODATA_BITS),
            ),
            (
                dem_nodata.as_slice(),
                ErrorBound::Rel(1e-4),
                128u32,
                true,
                Some(DEFAULT_NODATA_BITS),
            ),
            (
                dem_finite.as_slice(),
                ErrorBound::Abs(1e-3),
                256u32,
                false,
                None,
            ),
            (
                dem_finite.as_slice(),
                ErrorBound::Lossless,
                128u32,
                true,
                None,
            ),
        ];

        let mut reuse_buf = Vec::new();
        for (dem, bound, tile_size, bottom_left, nodata_bits) in cases {
            let spec = GridSpec {
                width,
                height,
                origin_x_m: 500_000.0,
                origin_y_m: 5_200_000.0,
                cell_size_x_m: 1.0,
                cell_size_y_m: 1.0,
                origin_bottom_left: bottom_left,
                nodata_bits,
            };

            let enc_port =
                encode_grid_with_ops::<PortableTileOps>(&spec, dem, bound, tile_size).unwrap();
            let enc_avx2 = encode_grid(&spec, dem, bound, tile_size).unwrap();
            let enc_avx2_scalar = encode_grid_scalar(&spec, dem, bound, tile_size).unwrap();
            assert_eq!(
                enc_avx2, enc_port,
                "encode parallel {bound:?} t={tile_size}"
            );
            assert_eq!(
                enc_avx2_scalar, enc_port,
                "encode scalar {bound:?} t={tile_size}"
            );

            for level in [
                DecodeLevel::L1Coarse,
                DecodeLevel::L2Mid,
                DecodeLevel::L3Full,
            ] {
                let dec_port =
                    decode_frame_with_ops::<PortableTileOps>(&enc_port, 0, level).unwrap();
                let dec_avx2 = decode_frame(&enc_port, 0, level).unwrap();
                let dec_avx2_scalar = decode_frame_scalar(&enc_port, 0, level).unwrap();
                assert_f32_bits_eq(
                    &dec_avx2.values,
                    &dec_port.values,
                    &format!("frame parallel {bound:?} {level:?} t={tile_size}"),
                );
                assert_f32_bits_eq(
                    &dec_avx2_scalar.values,
                    &dec_port.values,
                    &format!("frame scalar {bound:?} {level:?} t={tile_size}"),
                );

                // Also verify decode_frame_into & decode_frame_scalar_into.
                let meta_par = decode_frame_into(&enc_port, 0, level, &mut reuse_buf).unwrap();
                assert_eq!(
                    (meta_par.width, meta_par.height),
                    (dec_port.width, dec_port.height)
                );
                assert_f32_bits_eq(
                    &reuse_buf,
                    &dec_port.values,
                    &format!("frame_into parallel {bound:?} {level:?} t={tile_size}"),
                );
                let meta_sc =
                    decode_frame_scalar_into(&enc_port, 0, level, &mut reuse_buf).unwrap();
                assert_eq!(
                    (meta_sc.width, meta_sc.height),
                    (dec_port.width, dec_port.height)
                );
                assert_f32_bits_eq(
                    &reuse_buf,
                    &dec_port.values,
                    &format!("frame_into scalar {bound:?} {level:?} t={tile_size}"),
                );

                let roi = Roi {
                    x: (dec_port.width / 4).max(1),
                    y: (dec_port.height / 5).max(1),
                    width: (dec_port.width / 2).max(1),
                    height: (dec_port.height / 2).max(1),
                };
                let roi_port =
                    decode_roi_with_ops::<PortableTileOps>(&enc_port, 0, roi, level).unwrap();
                let roi_avx2 = decode_roi(&enc_port, 0, roi, level).unwrap();
                let roi_avx2_scalar = decode_roi_scalar(&enc_port, 0, roi, level).unwrap();
                assert_f32_bits_eq(
                    &roi_avx2.values,
                    &roi_port.values,
                    &format!("roi parallel {bound:?} {level:?} t={tile_size}"),
                );
                assert_f32_bits_eq(
                    &roi_avx2_scalar.values,
                    &roi_port.values,
                    &format!("roi scalar {bound:?} {level:?} t={tile_size}"),
                );

                let mut roi_buf = Vec::new();
                let rmeta = decode_roi_into(&enc_port, 0, roi, level, &mut roi_buf).unwrap();
                assert_eq!(
                    (rmeta.width, rmeta.height),
                    (roi_port.width, roi_port.height)
                );
                assert_f32_bits_eq(
                    &roi_buf,
                    &roi_port.values,
                    &format!("roi_into parallel {bound:?} {level:?} t={tile_size}"),
                );
                let rmeta_sc =
                    decode_roi_scalar_into(&enc_port, 0, roi, level, &mut roi_buf).unwrap();
                assert_eq!(
                    (rmeta_sc.width, rmeta_sc.height),
                    (roi_port.width, roi_port.height)
                );
                assert_f32_bits_eq(
                    &roi_buf,
                    &roi_port.values,
                    &format!("roi_into scalar {bound:?} {level:?} t={tile_size}"),
                );
            }
        }
    }

    #[test]
    fn avx2_tile_ops_vs_portable_time_series_bit_exact() {
        let width = 160u32;
        let height = 144u32;
        let frames = 5u32;
        let series = synthetic_series(width, height, frames);
        let refs: Vec<&[f32]> = series.iter().map(Vec::as_slice).collect();
        let spec = GridSpec {
            width,
            height,
            origin_x_m: 0.0,
            origin_y_m: 0.0,
            cell_size_x_m: 2.0,
            cell_size_y_m: 2.0,
            origin_bottom_left: false,
            nodata_bits: None,
        };

        for bound in [ErrorBound::Abs(1e-3), ErrorBound::Lossless] {
            let enc_port =
                encode_series_with_ops::<PortableTileOps>(&spec, &refs, bound, 64, frames).unwrap();
            let enc_avx2 = encode_series(&spec, &refs, bound, 64, frames).unwrap();
            let enc_avx2_scalar = encode_series_scalar(&spec, &refs, bound, 64, frames).unwrap();
            assert_eq!(enc_avx2, enc_port, "series encode parallel {bound:?}");
            assert_eq!(enc_avx2_scalar, enc_port, "series encode scalar {bound:?}");

            let mut reuse_buf = Vec::new();
            for frame_idx in [0u32, 2, frames - 1] {
                for level in [
                    DecodeLevel::L1Coarse,
                    DecodeLevel::L2Mid,
                    DecodeLevel::L3Full,
                ] {
                    let dec_port =
                        decode_frame_with_ops::<PortableTileOps>(&enc_port, frame_idx, level)
                            .unwrap();
                    let dec_avx2 = decode_frame(&enc_port, frame_idx, level).unwrap();
                    let dec_avx2_scalar = decode_frame_scalar(&enc_port, frame_idx, level).unwrap();
                    assert_f32_bits_eq(
                        &dec_avx2.values,
                        &dec_port.values,
                        &format!("series frame {frame_idx} parallel {bound:?} {level:?}"),
                    );
                    assert_f32_bits_eq(
                        &dec_avx2_scalar.values,
                        &dec_port.values,
                        &format!("series frame {frame_idx} scalar {bound:?} {level:?}"),
                    );
                    decode_frame_into(&enc_port, frame_idx, level, &mut reuse_buf).unwrap();
                    assert_f32_bits_eq(
                        &reuse_buf,
                        &dec_port.values,
                        &format!("series frame_into {frame_idx} {bound:?} {level:?}"),
                    );
                }
            }
        }
    }

    #[test]
    fn avx2_rans_bounded_chunk_growth_guards_truncated_huge_len_and_decodes_over_1mib() {
        let mut scratch = RansScratch::new();
        // Tiny valid multi-symbol stream claimed to expand to 64 MiB: must fail on the
        // first 1 MiB chunk without allocating 64 MiB.
        let tiny = skewed_payload(64, 99);
        let enc_tiny = encode_rans(&tiny, 1).unwrap();
        let mut out = Vec::new();
        let res =
            decode_rans_with_workers_into(&enc_tiny, 64 * 1024 * 1024, 1, &mut scratch, &mut out);
        assert_eq!(res, Err(RansError::TruncatedStream));
        assert!(
            out.capacity() <= 2 * 1024 * 1024,
            "unexpected upfront allocation: capacity={} bytes",
            out.capacity()
        );

        // Valid multi-split stream larger than DECODE_CHUNK_CAP (1 MiB + 137 bytes):
        // must decode bit-exact across 1 and 4 workers.
        let big_len = (1 << 20) + 137;
        let big = skewed_payload(big_len, 123);
        let enc_big = encode_rans(&big, 4).unwrap();
        let mut dec_big = Vec::new();
        for workers in [1usize, 4] {
            decode_rans_with_workers_into(&enc_big, big_len, workers, &mut scratch, &mut dec_big)
                .unwrap();
            assert_eq!(dec_big, big, "big_len={big_len} workers={workers}");
        }
    }

    #[test]
    fn avx2_fused_lossy_decode_rejects_escape_symbols_without_side_streams() {
        use sub_gridpack_core::dispatch::{decode_tile_lossy_with_kernels, TileScratch};

        // Case 1: 4x1 tile (SingleSymbol + Multi, PROB_BITS=10).
        let mut l1 = Vec::new();
        l1.push(0x10u8); // SUB_ALL_ZERO_Q
        l1.extend_from_slice(&10.0f32.to_le_bytes());

        let l2 = vec![0x10u8, 0x10u8]; // L1 fine refinement + L2: SUB_ALL_ZERO_Q

        for (label, syms) in [
            ("4x1_single_outlier_0", vec![0u8, 0u8]),
            ("4x1_single_extq_255", vec![255u8, 255u8]),
            ("4x1_multi_outlier_0", vec![128u8, 0u8]),
            ("4x1_multi_extq_255", vec![128u8, 255u8]),
        ] {
            let rans_bytes = encode_rans(&syms, 1).unwrap();
            let mut l3 = Vec::new();
            l3.push(0x00u8); // !all_zero, !has_ext_q, !has_outliers -> fused path
            l3.extend_from_slice(&(rans_bytes.len() as u32).to_le_bytes());
            l3.extend_from_slice(&rans_bytes);

            let mut sc_avx2 = TileScratch::new();
            let mut sc_port = TileScratch::new();
            let res_avx2 = decode_tile_lossy_with_kernels::<Avx2StzKernels>(
                &l1,
                &l2,
                &l3,
                false,
                4,
                1,
                1e-3,
                false,
                3,
                &mut sc_avx2,
            );
            let res_port = decode_tile_lossy_with_kernels::<PortableStzKernels>(
                &l1,
                &l2,
                &l3,
                false,
                4,
                1,
                1e-3,
                false,
                3,
                &mut sc_port,
            );
            assert!(
                matches!(res_avx2, Err(GridError::CorruptTilePayload(_))),
                "{label}: expected CorruptTilePayload, got {res_avx2:?}"
            );
            assert_eq!(
                res_avx2, res_port,
                "{label}: AVX2 vs portable error mismatch"
            );
        }

        // Case 2: Hot AVX2 loop sizes for BOTH PROB_BITS=10 (128x128 -> 12,288 L3 syms)
        // and PROB_BITS=12 (256x256 -> 49,152 L3 syms) with escape 0 or 255 injected.
        for (tw, th, expected_pb) in [(128usize, 128usize, PROB_BITS_10), (256, 256, PROB_BITS_12)]
        {
            let l3_count = tw * th - tw.div_ceil(2) * th.div_ceil(2);
            for escape in [0u8, 255u8] {
                let mut syms = skewed_payload(l3_count, (tw as u64) ^ u64::from(escape));
                syms[l3_count / 2] = escape;
                let rans_bytes = encode_rans(&syms, 1).unwrap();
                assert_eq!(decode_rans_prob_bits(&rans_bytes).unwrap(), expected_pb);

                let mut l3 = Vec::new();
                l3.push(0x00u8); // !all_zero, !has_ext_q, !has_outliers -> fused AVX2 path
                l3.extend_from_slice(&(rans_bytes.len() as u32).to_le_bytes());
                l3.extend_from_slice(&rans_bytes);

                let mut sc_avx2 = TileScratch::new();
                let mut sc_port = TileScratch::new();
                let res_avx2 = decode_tile_lossy_with_kernels::<Avx2StzKernels>(
                    &l1,
                    &l2,
                    &l3,
                    false,
                    tw,
                    th,
                    1e-3,
                    false,
                    3,
                    &mut sc_avx2,
                );
                let res_port = decode_tile_lossy_with_kernels::<PortableStzKernels>(
                    &l1,
                    &l2,
                    &l3,
                    false,
                    tw,
                    th,
                    1e-3,
                    false,
                    3,
                    &mut sc_port,
                );
                assert!(
                    matches!(res_avx2, Err(GridError::CorruptTilePayload(_))),
                    "{tw}x{th} escape={escape}: expected CorruptTilePayload, got {res_avx2:?}"
                );
                assert_eq!(
                    res_avx2, res_port,
                    "{tw}x{th} escape={escape}: AVX2 vs portable error mismatch"
                );
            }
        }
    }

    #[test]
    fn avx2_tile_ops_vs_portable_pframe_zero_eb_and_finite_nodata() {
        let width = 64u32;
        let height = 64u32;
        let f0 = vec![-0.0f32; (width * height) as usize];
        let mut f1 = vec![0.0f32; (width * height) as usize];
        f1[0] = -0.0f32;
        f1[17] = -9999.0f32;
        f1[33] = 123.5f32;
        let refs = [f0.as_slice(), f1.as_slice()];
        let spec = GridSpec {
            width,
            height,
            origin_x_m: 0.0,
            origin_y_m: 0.0,
            cell_size_x_m: 1.0,
            cell_size_y_m: 1.0,
            origin_bottom_left: false,
            nodata_bits: Some((-9999.0f32).to_bits()),
        };

        let enc_port =
            encode_series_with_ops::<PortableTileOps>(&spec, &refs, ErrorBound::Abs(0.0), 64, 4)
                .unwrap();
        let enc_avx2 = encode_series(&spec, &refs, ErrorBound::Abs(0.0), 64, 4).unwrap();
        assert_eq!(enc_avx2, enc_port);

        for frame_idx in 0..2 {
            let dec_port =
                decode_frame_with_ops::<PortableTileOps>(&enc_port, frame_idx, DecodeLevel::L3Full)
                    .unwrap();
            let dec_avx2 = decode_frame(&enc_port, frame_idx, DecodeLevel::L3Full).unwrap();
            assert_f32_bits_eq(
                &dec_avx2.values,
                &dec_port.values,
                &format!("pframe eb=0 frame={frame_idx}"),
            );
        }
    }
}
