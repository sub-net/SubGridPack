//! Runtime `x86_64` AVX2+FMA+BMI1+BMI2 tile-kernel dispatch for `sub-gridpack-cli`.
//!
//! `sub-gridpack-core` stays `#![no_std]` and `#![forbid(unsafe_code)]`; this module
//! compiles a second monomorphization of the hot tile encode/decode kernels with
//! `#[target_feature(enable = "avx2,fma,bmi1,bmi2")]` (never `avx512f`) and selects
//! it at runtime via `is_x86_feature_detected!`, falling back to `PortableTileOps`
//! on older CPUs and non-`x86_64` targets.

#[cfg(target_arch = "x86_64")]
use sub_gridpack_core::dispatch::{
    decode_tile_lossless_inline, decode_tile_lossy_inline, encode_tile_lossless_inline,
    encode_tile_lossy_inline, EncodedTileLevels, TileOps, TileReconState, TileScratch,
};
use sub_gridpack_core::dispatch::{
    decode_frame_scalar_with_ops, decode_frame_with_ops, decode_roi_scalar_with_ops,
    decode_roi_with_ops, encode_grid_scalar_with_ops, encode_grid_with_ops,
    encode_series_scalar_with_ops, encode_series_with_ops, PortableTileOps,
};
use sub_gridpack_core::{DecodeLevel, DecodedGrid, ErrorBound, GridError, GridSpec, Roi};

/// Returns `true` when the running CPU supports `avx2`, `fma`, `bmi1`, and `bmi2`.
#[inline]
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
pub fn active_isa_dispatch() -> &'static str {
    if has_avx2_fma_bmi2() {
        "x86_64-avx2-fma-bmi2"
    } else {
        "portable"
    }
}

#[cfg(target_arch = "x86_64")]
struct Avx2TileOps;

#[cfg(target_arch = "x86_64")]
impl Avx2TileOps {
    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn encode_tile_lossy_avx2(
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

    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    #[inline(never)]
    unsafe fn encode_tile_lossless_avx2(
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

    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn decode_tile_lossy_avx2(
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

    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn decode_tile_lossless_avx2(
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

#[cfg(target_arch = "x86_64")]
impl TileOps for Avx2TileOps {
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
        if has_avx2_fma_bmi2() {
            // SAFETY: `has_avx2_fma_bmi2()` verified runtime CPU support for
            // `avx2`, `fma`, `bmi1`, and `bmi2`.
            unsafe {
                Self::encode_tile_lossy_avx2(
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
        } else {
            PortableTileOps::encode_tile_lossy(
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
        if has_avx2_fma_bmi2() {
            // SAFETY: `has_avx2_fma_bmi2()` verified runtime CPU support for
            // `avx2`, `fma`, `bmi1`, and `bmi2`.
            unsafe {
                Self::encode_tile_lossless_avx2(
                    prev_state,
                    has_mask,
                    tw,
                    th,
                    need_recon_state,
                    scratch,
                )
            }
        } else {
            PortableTileOps::encode_tile_lossless(
                prev_state,
                has_mask,
                tw,
                th,
                need_recon_state,
                scratch,
            )
        }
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
        if has_avx2_fma_bmi2() {
            // SAFETY: `has_avx2_fma_bmi2()` verified runtime CPU support for
            // `avx2`, `fma`, `bmi1`, and `bmi2`.
            unsafe {
                Self::decode_tile_lossy_avx2(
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
        } else {
            PortableTileOps::decode_tile_lossy(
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
        if has_avx2_fma_bmi2() {
            // SAFETY: `has_avx2_fma_bmi2()` verified runtime CPU support for
            // `avx2`, `fma`, `bmi1`, and `bmi2`.
            unsafe {
                Self::decode_tile_lossless_avx2(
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
        } else {
            PortableTileOps::decode_tile_lossless(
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
}

pub fn encode_grid(
    spec: &GridSpec,
    values: &[f32],
    bound: ErrorBound,
    tile_size: u32,
) -> Result<Vec<u8>, GridError> {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_bmi2() {
        return encode_grid_with_ops::<Avx2TileOps>(spec, values, bound, tile_size);
    }
    encode_grid_with_ops::<PortableTileOps>(spec, values, bound, tile_size)
}

pub fn encode_grid_scalar(
    spec: &GridSpec,
    values: &[f32],
    bound: ErrorBound,
    tile_size: u32,
) -> Result<Vec<u8>, GridError> {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_bmi2() {
        return encode_grid_scalar_with_ops::<Avx2TileOps>(spec, values, bound, tile_size);
    }
    encode_grid_scalar_with_ops::<PortableTileOps>(spec, values, bound, tile_size)
}

pub fn encode_series(
    spec: &GridSpec,
    frames: &[&[f32]],
    bound: ErrorBound,
    tile_size: u32,
    keyframe_interval: u32,
) -> Result<Vec<u8>, GridError> {
    #[cfg(target_arch = "x86_64")]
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

pub fn encode_series_scalar(
    spec: &GridSpec,
    frames: &[&[f32]],
    bound: ErrorBound,
    tile_size: u32,
    keyframe_interval: u32,
) -> Result<Vec<u8>, GridError> {
    #[cfg(target_arch = "x86_64")]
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

pub fn decode_frame(
    data: &[u8],
    frame_idx: u32,
    level: DecodeLevel,
) -> Result<DecodedGrid, GridError> {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_bmi2() {
        return decode_frame_with_ops::<Avx2TileOps>(data, frame_idx, level);
    }
    decode_frame_with_ops::<PortableTileOps>(data, frame_idx, level)
}

pub fn decode_frame_scalar(
    data: &[u8],
    frame_idx: u32,
    level: DecodeLevel,
) -> Result<DecodedGrid, GridError> {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_bmi2() {
        return decode_frame_scalar_with_ops::<Avx2TileOps>(data, frame_idx, level);
    }
    decode_frame_scalar_with_ops::<PortableTileOps>(data, frame_idx, level)
}

pub fn decode_roi(
    data: &[u8],
    frame_idx: u32,
    roi: Roi,
    level: DecodeLevel,
) -> Result<DecodedGrid, GridError> {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_bmi2() {
        return decode_roi_with_ops::<Avx2TileOps>(data, frame_idx, roi, level);
    }
    decode_roi_with_ops::<PortableTileOps>(data, frame_idx, roi, level)
}

pub fn decode_roi_scalar(
    data: &[u8],
    frame_idx: u32,
    roi: Roi,
    level: DecodeLevel,
) -> Result<DecodedGrid, GridError> {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_bmi2() {
        return decode_roi_scalar_with_ops::<Avx2TileOps>(data, frame_idx, roi, level);
    }
    decode_roi_scalar_with_ops::<PortableTileOps>(data, frame_idx, roi, level)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synthetic::{
        generate_synthetic_dem, generate_synthetic_flood_series, DEFAULT_NODATA_BITS,
    };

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

    #[test]
    fn active_dispatch_label_matches_detection() {
        if has_avx2_fma_bmi2() {
            assert_eq!(active_isa_dispatch(), "x86_64-avx2-fma-bmi2");
        } else {
            assert_eq!(active_isa_dispatch(), "portable");
        }
    }

    #[test]
    fn dispatched_vs_portable_single_frame_bit_exact() {
        let width = 192u32;
        let height = 160u32;
        let dem_nodata = generate_synthetic_dem(width, height, 2, DEFAULT_NODATA_BITS);
        let mut dem_finite = generate_synthetic_dem(width, height, 0, DEFAULT_NODATA_BITS);
        // Inject -0.0, smallest positive subnormal, and extreme-magnitude values that
        // overflow the lossless cubic-spline predictor to NaN (`+inf + -inf`).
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
            (dem_finite.as_slice(), ErrorBound::Lossless, 128u32, true, None),
        ];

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
            let enc_disp = encode_grid(&spec, dem, bound, tile_size).unwrap();
            let enc_disp_scalar = encode_grid_scalar(&spec, dem, bound, tile_size).unwrap();
            assert_eq!(
                enc_disp, enc_port,
                "dispatched parallel encode differs from portable ({bound:?}, t={tile_size})"
            );
            assert_eq!(
                enc_disp_scalar, enc_port,
                "dispatched scalar encode differs from portable ({bound:?}, t={tile_size})"
            );

            for level in [DecodeLevel::L1Coarse, DecodeLevel::L2Mid, DecodeLevel::L3Full] {
                let dec_port =
                    decode_frame_with_ops::<PortableTileOps>(&enc_port, 0, level).unwrap();
                let dec_disp = decode_frame(&enc_port, 0, level).unwrap();
                let dec_disp_scalar = decode_frame_scalar(&enc_port, 0, level).unwrap();
                assert_eq!((dec_disp.width, dec_disp.height), (dec_port.width, dec_port.height));
                assert_f32_bits_eq(
                    &dec_disp.values,
                    &dec_port.values,
                    &format!("frame parallel {bound:?} {level:?}"),
                );
                assert_f32_bits_eq(
                    &dec_disp_scalar.values,
                    &dec_port.values,
                    &format!("frame scalar {bound:?} {level:?}"),
                );

                let roi = Roi {
                    x: (dec_port.width / 4).max(1),
                    y: (dec_port.height / 5).max(1),
                    width: (dec_port.width / 2).max(1),
                    height: (dec_port.height / 2).max(1),
                };
                let roi_port =
                    decode_roi_with_ops::<PortableTileOps>(&enc_port, 0, roi, level).unwrap();
                let roi_disp = decode_roi(&enc_port, 0, roi, level).unwrap();
                let roi_disp_scalar = decode_roi_scalar(&enc_port, 0, roi, level).unwrap();
                assert_eq!((roi_disp.width, roi_disp.height), (roi_port.width, roi_port.height));
                assert_f32_bits_eq(
                    &roi_disp.values,
                    &roi_port.values,
                    &format!("roi parallel {bound:?} {level:?}"),
                );
                assert_f32_bits_eq(
                    &roi_disp_scalar.values,
                    &roi_port.values,
                    &format!("roi scalar {bound:?} {level:?}"),
                );
            }
        }
    }

    #[test]
    fn dispatched_vs_portable_time_series_bit_exact() {
        let width = 160u32;
        let height = 144u32;
        let frames = 5u32;
        let series = generate_synthetic_flood_series(width, height, frames);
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
                encode_series_with_ops::<PortableTileOps>(&spec, &refs, bound, 64, frames)
                    .unwrap();
            let enc_disp = encode_series(&spec, &refs, bound, 64, frames).unwrap();
            let enc_disp_scalar = encode_series_scalar(&spec, &refs, bound, 64, frames).unwrap();
            assert_eq!(enc_disp, enc_port, "series parallel encode differs ({bound:?})");
            assert_eq!(
                enc_disp_scalar, enc_port,
                "series scalar encode differs ({bound:?})"
            );

            for frame_idx in [0u32, 2, frames - 1] {
                for level in [DecodeLevel::L1Coarse, DecodeLevel::L2Mid, DecodeLevel::L3Full] {
                    let dec_port =
                        decode_frame_with_ops::<PortableTileOps>(&enc_port, frame_idx, level)
                            .unwrap();
                    let dec_disp = decode_frame(&enc_port, frame_idx, level).unwrap();
                    let dec_disp_scalar = decode_frame_scalar(&enc_port, frame_idx, level).unwrap();
                    assert_f32_bits_eq(
                        &dec_disp.values,
                        &dec_port.values,
                        &format!("series frame {frame_idx} parallel {bound:?} {level:?}"),
                    );
                    assert_f32_bits_eq(
                        &dec_disp_scalar.values,
                        &dec_port.values,
                        &format!("series frame {frame_idx} scalar {bound:?} {level:?}"),
                    );

                    let roi = Roi {
                        x: (dec_port.width / 4).max(1),
                        y: (dec_port.height / 5).max(1),
                        width: (dec_port.width / 2).max(1),
                        height: (dec_port.height / 2).max(1),
                    };
                    let roi_port =
                        decode_roi_with_ops::<PortableTileOps>(&enc_port, frame_idx, roi, level)
                            .unwrap();
                    let roi_disp = decode_roi(&enc_port, frame_idx, roi, level).unwrap();
                    let roi_disp_scalar =
                        decode_roi_scalar(&enc_port, frame_idx, roi, level).unwrap();
                    assert_f32_bits_eq(
                        &roi_disp.values,
                        &roi_port.values,
                        &format!("series roi frame {frame_idx} parallel {bound:?} {level:?}"),
                    );
                    assert_f32_bits_eq(
                        &roi_disp_scalar.values,
                        &roi_port.values,
                        &format!("series roi frame {frame_idx} scalar {bound:?} {level:?}"),
                    );
                }
            }
        }
    }
}
