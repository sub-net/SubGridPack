//! Zero-`unsafe` tile-kernel dispatch hooks for cross-crate ISA multiversioning.
//!
//! `sub-gridpack-core` itself remains `#![forbid(unsafe_code)]` and `#![no_std]`
//! under default features. Downstream native crates (`sub-gridpack-cli`,
//! `sub-gridpack-ffi`) can implement [`TileOps`] with `#[target_feature]`
//! wrappers that call the `#[inline(always)]` `*_tile_*_inline` kernels below,
//! causing LLVM to compile the entire hot rANS + STZ encode/decode loops with
//! target SIMD/BMI instructions while leaving [`PortableTileOps`] compiled for
//! the baseline target.

use crate::error::GridError;
use crate::stz::{
    decode_tile_lossless_into, decode_tile_lossy_into, encode_tile_lossless_with_scratch,
    encode_tile_lossy_with_scratch,
};

pub use crate::codec::{
    decode_frame_scalar_with_ops, decode_frame_with_ops, decode_roi_scalar_with_ops,
    decode_roi_with_ops, encode_grid_scalar_with_ops, encode_grid_with_ops,
    encode_series_scalar_with_ops, encode_series_with_ops,
};
pub use crate::stz::{EncodedTileLevels, TileReconState, TileScratch};

/// Per-tile encode/decode kernel hooks for zero-overhead static ISA dispatch.
///
/// Implementations are zero-sized marker types (such as [`PortableTileOps`] or a
/// downstream `Avx2TileOps`) passed as a generic parameter to the `*_with_ops`
/// codec entry points.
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

/// Always-inlined lossy tile encoder intended to be called inside a downstream
/// `#[target_feature]` [`TileOps`] wrapper.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn encode_tile_lossy_inline(
    prev_state: Option<&TileReconState>,
    has_mask: bool,
    tw: usize,
    th: usize,
    eb: f32,
    write_effective_eb: bool,
    need_recon_state: bool,
    scratch: &mut TileScratch,
) -> Result<(EncodedTileLevels, Option<TileReconState>), GridError> {
    encode_tile_lossy_with_scratch(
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

/// Always-inlined lossless tile encoder intended to be called inside a downstream
/// `#[target_feature]` [`TileOps`] wrapper.
#[inline(always)]
pub fn encode_tile_lossless_inline(
    prev_state: Option<&TileReconState>,
    has_mask: bool,
    tw: usize,
    th: usize,
    need_recon_state: bool,
    scratch: &mut TileScratch,
) -> Result<(EncodedTileLevels, Option<TileReconState>), GridError> {
    encode_tile_lossless_with_scratch(
        prev_state,
        has_mask,
        tw,
        th,
        need_recon_state,
        scratch,
    )
}

/// Always-inlined lossy tile decoder intended to be called inside a downstream
/// `#[target_feature]` [`TileOps`] wrapper.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn decode_tile_lossy_inline(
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
    decode_tile_lossy_into(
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

/// Always-inlined lossless tile decoder intended to be called inside a downstream
/// `#[target_feature]` [`TileOps`] wrapper.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn decode_tile_lossless_inline(
    l1_slice: &[u8],
    l2_slice: &[u8],
    l3_slice: &[u8],
    has_prev: bool,
    tw: usize,
    th: usize,
    target_level: u8,
    scratch: &mut TileScratch,
) -> Result<bool, GridError> {
    decode_tile_lossless_into(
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

/// Baseline portable [`TileOps`] implementation compiled with default target features.
pub struct PortableTileOps;

impl TileOps for PortableTileOps {
    #[inline(never)]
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
        encode_tile_lossy_inline(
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

    #[inline(never)]
    fn encode_tile_lossless(
        prev_state: Option<&TileReconState>,
        has_mask: bool,
        tw: usize,
        th: usize,
        need_recon_state: bool,
        scratch: &mut TileScratch,
    ) -> Result<(EncodedTileLevels, Option<TileReconState>), GridError> {
        encode_tile_lossless_inline(
            prev_state,
            has_mask,
            tw,
            th,
            need_recon_state,
            scratch,
        )
    }

    #[inline(never)]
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
        decode_tile_lossy_inline(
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

    #[inline(never)]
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
        decode_tile_lossless_inline(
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
