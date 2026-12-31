//! Top-level `SGP1` encoding, progressive decoding, and random-access ROI extraction.

use alloc::vec::Vec;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::bitmask::{extract_nodata_mask_into, fill_nodata_scanline};
use crate::dispatch::{PortableTileOps, TileOps};
use crate::error::GridError;
use crate::format::{
    parse_frame_directory_with_header, parse_frame_tile_layout, tile_size_to_shift, FrameDirEntry,
    FrameTileLayout, SgpHeader, TileIndexEntry, DEFAULT_NODATA_BITS, ERROR_MODE_ABS,
    ERROR_MODE_LOSSLESS, ERROR_MODE_REL, FLAG_HAS_NODATA, FLAG_LOSSLESS, FLAG_ORIGIN_BOTTOM_LEFT,
    FLAG_TIME_SERIES, FRAME_DIR_ENTRY_LEN, FRAME_KIND_DELTA_PREV, FRAME_KIND_KEYFRAME, HEADER_LEN,
    MAX_CELLS, MAX_FRAMES, TILE_INDEX_ENTRY_LEN, VERSION,
};
use crate::stz::{encode_finite_nodata_bits, EncodedTileLevels, TileReconState, TileScratch};

struct ChainFrame<'a> {
    bytes: &'a [u8],
    layout: FrameTileLayout,
    l2_offsets: Vec<usize>,
    l3_offsets: Vec<usize>,
}

/// Spatial metadata and `NoData` convention for a 2D scientific raster.
///
/// Cells are indexed row-major as `values[y * width + x]`, where `x in 0..width`
/// increases East (`+X`) and `y in 0..height` increases North-to-South when
/// `origin_bottom_left == false` (`ORIGIN_TOP_LEFT`) or South-to-North when
/// `origin_bottom_left == true` (`ORIGIN_BOTTOM_LEFT`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GridSpec {
    pub width: u32,
    pub height: u32,
    pub origin_x_m: f64,
    pub origin_y_m: f64,
    pub cell_size_x_m: f32,
    pub cell_size_y_m: f32,
    pub origin_bottom_left: bool,
    pub nodata_bits: Option<u32>,
}

/// Compression error-bound mode.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ErrorBound {
    /// Strict per-sample absolute metric bound: `|x - x_hat| <= eb`.
    /// Passing `0.0` encodes as lossless IEEE-754 bit-exact mode.
    Abs(f32),
    /// Value-range relative bound per frame: `eb = rel * (max - min)`.
    /// Passing `0.0` encodes as lossless IEEE-754 bit-exact mode.
    Rel(f32),
    /// Exact IEEE-754 `f32::to_bits()` round-trip (including `-0.0` and subnormals).
    Lossless,
}

/// Progressive decoding resolution level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeLevel {
    /// Coarse stride-4 preview (`ceil(width / 4) x ceil(height / 4)`).
    L1Coarse,
    /// Mid stride-2 refinement (`ceil(width / 2) x ceil(height / 2)`).
    L2Mid,
    /// Full resolution (`width x height`).
    L3Full,
}

impl DecodeLevel {
    /// Linear subsampling stride (`4`, `2`, or `1`).
    #[inline]
    pub const fn stride(self) -> u32 {
        match self {
            Self::L1Coarse => 4,
            Self::L2Mid => 2,
            Self::L3Full => 1,
        }
    }

    #[inline]
    pub(crate) const fn level_num(self) -> u8 {
        match self {
            Self::L1Coarse => 1,
            Self::L2Mid => 2,
            Self::L3Full => 3,
        }
    }

    /// Convert a numeric level (`1`, `2`, `3`) to `DecodeLevel`.
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::L1Coarse),
            2 => Some(Self::L2Mid),
            3 => Some(Self::L3Full),
            _ => None,
        }
    }
}

/// Axis-aligned region of interest in target `DecodeLevel` coordinates.
///
/// For `DecodeLevel::L3Full`, coordinates are in `0..width`, `0..height`.
/// For `DecodeLevel::L2Mid` / `L1Coarse`, coordinates are in the level's
/// `ceil(width / stride) x ceil(height / stride)` coordinate space so
/// `decode_roi(sgp, f, roi, level)` is bit-identical to cropping
/// `decode_frame(sgp, f, level)` to `[roi.x..roi.x+roi.width, roi.y..roi.y+roi.height]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Roi {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// Metadata of a decoded 2D raster or ROI with adjusted metric spatial coordinates.
///
/// Returned by [`decode_frame_into`] and [`decode_roi_into`] when writing samples
/// into a caller-owned reusable `Vec<f32>`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecodedGridMeta {
    pub width: u32,
    pub height: u32,
    pub frame_idx: u32,
    pub level: DecodeLevel,
    pub origin_x_m: f64,
    pub origin_y_m: f64,
    pub cell_size_x_m: f32,
    pub cell_size_y_m: f32,
    pub origin_bottom_left: bool,
    pub nodata_bits: Option<u32>,
}

impl DecodedGridMeta {
    /// Pair this metadata with decoded `values` into an owned [`DecodedGrid`].
    #[inline]
    pub fn into_grid(self, values: Vec<f32>) -> DecodedGrid {
        DecodedGrid {
            width: self.width,
            height: self.height,
            frame_idx: self.frame_idx,
            level: self.level,
            origin_x_m: self.origin_x_m,
            origin_y_m: self.origin_y_m,
            cell_size_x_m: self.cell_size_x_m,
            cell_size_y_m: self.cell_size_y_m,
            origin_bottom_left: self.origin_bottom_left,
            nodata_bits: self.nodata_bits,
            values,
        }
    }
}

/// Decoded 2D raster or ROI with adjusted metric spatial metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedGrid {
    pub width: u32,
    pub height: u32,
    pub frame_idx: u32,
    pub level: DecodeLevel,
    pub origin_x_m: f64,
    pub origin_y_m: f64,
    pub cell_size_x_m: f32,
    pub cell_size_y_m: f32,
    pub origin_bottom_left: bool,
    pub nodata_bits: Option<u32>,
    pub values: Vec<f32>,
}

impl DecodedGrid {
    /// Extract the copyable metadata header without cloning `values`.
    #[inline]
    pub fn meta(&self) -> DecodedGridMeta {
        DecodedGridMeta {
            width: self.width,
            height: self.height,
            frame_idx: self.frame_idx,
            level: self.level,
            origin_x_m: self.origin_x_m,
            origin_y_m: self.origin_y_m,
            cell_size_x_m: self.cell_size_x_m,
            cell_size_y_m: self.cell_size_y_m,
            origin_bottom_left: self.origin_bottom_left,
            nodata_bits: self.nodata_bits,
        }
    }
}

/// Encode a single 2D `f32` grid into an `SGP1` container.
///
/// When the optional `parallel` feature is enabled and the grid spans multiple tiles,
/// tile encoding runs across worker threads while producing bit-identical output to
/// [`encode_grid_scalar`].
pub fn encode_grid(
    spec: &GridSpec,
    values: &[f32],
    bound: ErrorBound,
    tile_size: u32,
) -> Result<Vec<u8>, GridError> {
    encode_grid_with_ops::<PortableTileOps>(spec, values, bound, tile_size)
}

/// Encode a single 2D `f32` grid into an `SGP1` container using custom [`TileOps`].
pub fn encode_grid_with_ops<O: TileOps>(
    spec: &GridSpec,
    values: &[f32],
    bound: ErrorBound,
    tile_size: u32,
) -> Result<Vec<u8>, GridError> {
    encode_series_with_ops::<O>(spec, &[values], bound, tile_size, 1)
}

/// Encode a single 2D `f32` grid strictly on the calling thread (never spawns threads,
/// even when the `parallel` feature is enabled).
pub fn encode_grid_scalar(
    spec: &GridSpec,
    values: &[f32],
    bound: ErrorBound,
    tile_size: u32,
) -> Result<Vec<u8>, GridError> {
    encode_grid_scalar_with_ops::<PortableTileOps>(spec, values, bound, tile_size)
}

/// Encode a single 2D `f32` grid strictly on the calling thread using custom [`TileOps`].
pub fn encode_grid_scalar_with_ops<O: TileOps>(
    spec: &GridSpec,
    values: &[f32],
    bound: ErrorBound,
    tile_size: u32,
) -> Result<Vec<u8>, GridError> {
    encode_series_scalar_with_ops::<O>(spec, &[values], bound, tile_size, 1)
}

/// Encode a multi-frame 2D `f32` time-series into an `SGP1` container.
///
/// Frames at `idx == 0` or `keyframe_interval > 0 && idx % keyframe_interval == 0`
/// are encoded as independent I-frames (`KEYFRAME`); all other frames are encoded
/// as drift-free P-frames (`DELTA_PREV`) relative to the preceding reconstructed frame.
/// Passing `keyframe_interval == 0` encodes frame 0 as a keyframe and all remaining
/// frames as P-frames.
///
/// When the optional `parallel` feature is enabled, tile encoding runs in parallel
/// and produces bit-identical output to [`encode_series_scalar`].
pub fn encode_series(
    spec: &GridSpec,
    frames: &[&[f32]],
    bound: ErrorBound,
    tile_size: u32,
    keyframe_interval: u32,
) -> Result<Vec<u8>, GridError> {
    encode_series_with_ops::<PortableTileOps>(spec, frames, bound, tile_size, keyframe_interval)
}

/// Encode a multi-frame 2D `f32` time-series using custom [`TileOps`].
pub fn encode_series_with_ops<O: TileOps>(
    spec: &GridSpec,
    frames: &[&[f32]],
    bound: ErrorBound,
    tile_size: u32,
    keyframe_interval: u32,
) -> Result<Vec<u8>, GridError> {
    encode_series_impl::<O>(
        spec,
        frames,
        bound,
        tile_size,
        keyframe_interval,
        cfg!(feature = "parallel"),
    )
}

/// Encode a multi-frame 2D `f32` time-series strictly on the calling thread.
pub fn encode_series_scalar(
    spec: &GridSpec,
    frames: &[&[f32]],
    bound: ErrorBound,
    tile_size: u32,
    keyframe_interval: u32,
) -> Result<Vec<u8>, GridError> {
    encode_series_scalar_with_ops::<PortableTileOps>(
        spec,
        frames,
        bound,
        tile_size,
        keyframe_interval,
    )
}

/// Encode a multi-frame 2D `f32` time-series strictly on the calling thread using custom [`TileOps`].
pub fn encode_series_scalar_with_ops<O: TileOps>(
    spec: &GridSpec,
    frames: &[&[f32]],
    bound: ErrorBound,
    tile_size: u32,
    keyframe_interval: u32,
) -> Result<Vec<u8>, GridError> {
    encode_series_impl::<O>(spec, frames, bound, tile_size, keyframe_interval, false)
}

#[allow(clippy::too_many_arguments)]
fn encode_single_tile<O: TileOps>(
    frame: &[f32],
    prev_state: Option<&TileReconState>,
    nodata_bits: Option<u32>,
    w: usize,
    h: usize,
    ts: usize,
    tile_cols: usize,
    tile_idx: usize,
    is_lossless: bool,
    effective_eb: f32,
    write_effective_eb: bool,
    need_recon_state: bool,
    scratch: &mut TileScratch,
) -> Result<(EncodedTileLevels, Option<TileReconState>), GridError> {
    let ty = tile_idx / tile_cols;
    let tx = tile_idx % tile_cols;
    let y0 = ty * ts;
    let x0 = tx * ts;
    let th = (h - y0).min(ts);
    let tw = (w - x0).min(ts);

    // Gather tile into reusable contiguous scratch buffer.
    let tile_len = tw * th;
    if scratch.tile_buf.len() < tile_len {
        scratch.tile_buf.resize(tile_len, 0.0);
    }
    let tile_buf = &mut scratch.tile_buf[..tile_len];
    for row in 0..th {
        let src = (y0 + row) * w + x0;
        tile_buf[row * tw..(row + 1) * tw].copy_from_slice(&frame[src..src + tw]);
    }

    // Extract optional NoData mask and transiently fill holes for finite stencils.
    let has_mask = if let Some(nd_bits) = nodata_bits {
        let has_any = extract_nodata_mask_into(tile_buf, Some(nd_bits), &mut scratch.mask_buf);
        if has_any {
            fill_nodata_scanline(tile_buf, tw, th, &scratch.mask_buf);
            true
        } else {
            false
        }
    } else {
        false
    };
    scratch.finite_nd_bits = encode_finite_nodata_bits(nodata_bits);

    if is_lossless {
        O::encode_tile_lossless(prev_state, has_mask, tw, th, need_recon_state, scratch)
    } else {
        O::encode_tile_lossy(
            prev_state,
            has_mask,
            tw,
            th,
            effective_eb,
            write_effective_eb,
            need_recon_state,
            scratch,
        )
    }
}

fn encode_series_impl<O: TileOps>(
    spec: &GridSpec,
    frames: &[&[f32]],
    bound: ErrorBound,
    tile_size: u32,
    keyframe_interval: u32,
    use_parallel: bool,
) -> Result<Vec<u8>, GridError> {
    validate_spec(spec)?;
    let tile_shift = tile_size_to_shift(tile_size)?;

    if frames.is_empty() || frames.len() > MAX_FRAMES as usize {
        return Err(GridError::InvalidFrameCount(frames.len() as u32));
    }

    let (error_mode, header_error_bound, is_lossless) = match bound {
        ErrorBound::Abs(eb) => {
            if !eb.is_finite() || eb < 0.0 {
                return Err(GridError::InvalidErrorBound);
            }
            if eb == 0.0 {
                (ERROR_MODE_LOSSLESS, 0.0, true)
            } else {
                (ERROR_MODE_ABS, eb, false)
            }
        }
        ErrorBound::Rel(rel) => {
            if !rel.is_finite() || rel < 0.0 {
                return Err(GridError::InvalidErrorBound);
            }
            if rel == 0.0 {
                (ERROR_MODE_LOSSLESS, 0.0, true)
            } else {
                (ERROR_MODE_REL, rel, false)
            }
        }
        ErrorBound::Lossless => (ERROR_MODE_LOSSLESS, 0.0, true),
    };

    let cells = (spec.width as usize)
        .checked_mul(spec.height as usize)
        .ok_or(GridError::DimensionsOverflow)?;

    for frame in frames {
        if frame.len() != cells {
            return Err(GridError::InputLengthMismatch {
                expected: cells,
                actual: frame.len(),
            });
        }
        validate_frame_finiteness(frame, spec.nodata_bits, is_lossless)?;
    }

    let tile_cols = spec.width.div_ceil(tile_size);
    let tile_rows = spec.height.div_ceil(tile_size);
    let tile_count = (tile_cols as usize) * (tile_rows as usize);

    let mut flags = 0u8;
    if spec.nodata_bits.is_some() {
        flags |= FLAG_HAS_NODATA;
    }
    if spec.origin_bottom_left {
        flags |= FLAG_ORIGIN_BOTTOM_LEFT;
    }
    if frames.len() > 1 {
        flags |= FLAG_TIME_SERIES;
    }
    if is_lossless {
        flags |= FLAG_LOSSLESS;
    }

    let header = SgpHeader {
        version: VERSION,
        flags,
        error_mode,
        tile_shift,
        width: spec.width,
        height: spec.height,
        frame_count: frames.len() as u32,
        error_bound: header_error_bound,
        origin_x_m: spec.origin_x_m,
        origin_y_m: spec.origin_y_m,
        cell_size_x_m: spec.cell_size_x_m,
        cell_size_y_m: spec.cell_size_y_m,
        nodata_bits: spec.nodata_bits.unwrap_or(DEFAULT_NODATA_BITS),
        tile_cols,
        tile_rows,
        header_crc32: 0,
    };

    let w = spec.width as usize;
    let h = spec.height as usize;
    let ts = tile_size as usize;
    let tile_cols_usize = tile_cols as usize;

    let mut encoded_frames: Vec<(u8, Vec<u8>)> = Vec::with_capacity(frames.len());
    // Reconstructed filled per-tile states from previous frame for P-frame delta coding.
    let mut prev_tiles: Vec<TileReconState> = Vec::new();
    let mut scalar_scratch: Option<TileScratch> = None;

    for (frame_idx, frame) in frames.iter().enumerate() {
        let is_keyframe = frame_idx == 0
            || (keyframe_interval > 0 && (frame_idx as u32).rem_euclid(keyframe_interval) == 0);
        let next_is_keyframe = frame_idx + 1 < frames.len()
            && keyframe_interval > 0
            && ((frame_idx + 1) as u32).rem_euclid(keyframe_interval) == 0;
        let need_recon_state = frame_idx + 1 < frames.len() && !next_is_keyframe;

        let frame_kind = if is_keyframe {
            FRAME_KIND_KEYFRAME
        } else {
            FRAME_KIND_DELTA_PREV
        };

        let effective_eb = match error_mode {
            ERROR_MODE_ABS => header_error_bound,
            ERROR_MODE_REL => compute_rel_error_bound(frame, spec.nodata_bits, header_error_bound),
            _ => 0.0,
        };
        let write_effective_eb = error_mode == ERROR_MODE_REL;
        let prev_slice: Option<&[TileReconState]> = if is_keyframe {
            None
        } else {
            Some(prev_tiles.as_slice())
        };

        #[cfg(feature = "parallel")]
        let tile_results: Vec<(EncodedTileLevels, Option<TileReconState>)> =
            if use_parallel && tile_count >= 2 {
                (0..tile_count)
                    .into_par_iter()
                    .map_init(TileScratch::new, |scratch, tile_idx| {
                        encode_single_tile::<O>(
                            frame,
                            prev_slice.map(|p| &p[tile_idx]),
                            spec.nodata_bits,
                            w,
                            h,
                            ts,
                            tile_cols_usize,
                            tile_idx,
                            is_lossless,
                            effective_eb,
                            write_effective_eb,
                            need_recon_state,
                            scratch,
                        )
                    })
                    .collect::<Result<Vec<_>, GridError>>()?
            } else {
                let scratch = scalar_scratch.get_or_insert_with(TileScratch::new);
                let mut res = Vec::with_capacity(tile_count);
                for tile_idx in 0..tile_count {
                    res.push(encode_single_tile::<O>(
                        frame,
                        prev_slice.map(|p| &p[tile_idx]),
                        spec.nodata_bits,
                        w,
                        h,
                        ts,
                        tile_cols_usize,
                        tile_idx,
                        is_lossless,
                        effective_eb,
                        write_effective_eb,
                        need_recon_state,
                        scratch,
                    )?);
                }
                res
            };

        #[cfg(not(feature = "parallel"))]
        let tile_results: Vec<(EncodedTileLevels, Option<TileReconState>)> = {
            let _ = use_parallel;
            let scratch = scalar_scratch.get_or_insert_with(TileScratch::new);
            let mut res = Vec::with_capacity(tile_count);
            for tile_idx in 0..tile_count {
                res.push(encode_single_tile::<O>(
                    frame,
                    prev_slice.map(|p| &p[tile_idx]),
                    spec.nodata_bits,
                    w,
                    h,
                    ts,
                    tile_cols_usize,
                    tile_idx,
                    is_lossless,
                    effective_eb,
                    write_effective_eb,
                    need_recon_state,
                    scratch,
                )?);
            }
            res
        };

        // Assemble frame: Tile Index Table + [All L1] + [All L2] + [All L3]
        let table_bytes = tile_count * TILE_INDEX_ENTRY_LEN;
        let l1_total: usize = tile_results.iter().map(|(lv, _)| lv.l1.len()).sum();
        let l2_total: usize = tile_results.iter().map(|(lv, _)| lv.l2.len()).sum();
        let l3_total: usize = tile_results.iter().map(|(lv, _)| lv.l3.len()).sum();
        let frame_total = table_bytes
            .checked_add(l1_total)
            .and_then(|v| v.checked_add(l2_total))
            .and_then(|v| v.checked_add(l3_total))
            .ok_or(GridError::DimensionsOverflow)?;
        if frame_total > u32::MAX as usize {
            return Err(GridError::DimensionsOverflow);
        }

        let mut frame_buf = Vec::with_capacity(frame_total);
        let mut l1_cursor = table_bytes;
        for (lv, _) in &tile_results {
            let l1_len = lv.l1.len();
            let l2_len = lv.l2.len();
            let l3_len = lv.l3.len();
            TileIndexEntry {
                tile_offset: l1_cursor as u32,
                l1_len: l1_len as u32,
                l2_len: l2_len as u32,
                l3_len: l3_len as u32,
            }
            .write_to(&mut frame_buf);
            l1_cursor += l1_len;
        }
        for (lv, _) in &tile_results {
            frame_buf.extend_from_slice(&lv.l1);
        }
        for (lv, _) in &tile_results {
            frame_buf.extend_from_slice(&lv.l2);
        }
        for (lv, _) in &tile_results {
            frame_buf.extend_from_slice(&lv.l3);
        }

        if need_recon_state {
            prev_tiles.clear();
            prev_tiles.reserve(tile_count);
            for (_, state_opt) in tile_results {
                prev_tiles.push(state_opt.expect("recon state requested"));
            }
        } else {
            prev_tiles.clear();
        }

        encoded_frames.push((frame_kind, frame_buf));
    }

    // Assemble final container: Header (64 B) + Frame Directory + Frames
    let dir_bytes = frames.len() * FRAME_DIR_ENTRY_LEN;
    let payload_total: usize = encoded_frames.iter().map(|(_, b)| b.len()).sum();
    let mut out = Vec::with_capacity(HEADER_LEN + dir_bytes + payload_total);
    out.extend_from_slice(&header.to_bytes());

    let mut frame_offset = (HEADER_LEN + dir_bytes) as u64;
    for (frame_kind, frame_buf) in &encoded_frames {
        FrameDirEntry {
            frame_offset,
            frame_byte_len: frame_buf.len() as u32,
            frame_kind: *frame_kind,
        }
        .write_to(&mut out);
        frame_offset += frame_buf.len() as u64;
    }
    for (_, frame_buf) in &encoded_frames {
        out.extend_from_slice(frame_buf);
    }

    Ok(out)
}

/// Parse and verify the 64-byte `SGP1` header (including CRC32C).
pub fn read_header(sgp: &[u8]) -> Result<SgpHeader, GridError> {
    SgpHeader::parse(sgp)
}

/// Decode a full frame at the requested progressive `DecodeLevel`.
///
/// When the optional `parallel` feature is enabled and the frame spans multiple tiles,
/// tile decoding runs in parallel while producing bit-identical output to
/// [`decode_frame_scalar`].
pub fn decode_frame(
    sgp: &[u8],
    frame_idx: u32,
    level: DecodeLevel,
) -> Result<DecodedGrid, GridError> {
    decode_frame_with_ops::<PortableTileOps>(sgp, frame_idx, level)
}

/// Decode a full frame at the requested progressive `DecodeLevel` using custom [`TileOps`].
pub fn decode_frame_with_ops<O: TileOps>(
    sgp: &[u8],
    frame_idx: u32,
    level: DecodeLevel,
) -> Result<DecodedGrid, GridError> {
    decode_frame_impl::<O>(sgp, frame_idx, level, cfg!(feature = "parallel"))
}

/// Decode a full frame strictly on the calling thread.
pub fn decode_frame_scalar(
    sgp: &[u8],
    frame_idx: u32,
    level: DecodeLevel,
) -> Result<DecodedGrid, GridError> {
    decode_frame_scalar_with_ops::<PortableTileOps>(sgp, frame_idx, level)
}

/// Decode a full frame strictly on the calling thread using custom [`TileOps`].
pub fn decode_frame_scalar_with_ops<O: TileOps>(
    sgp: &[u8],
    frame_idx: u32,
    level: DecodeLevel,
) -> Result<DecodedGrid, GridError> {
    decode_frame_impl::<O>(sgp, frame_idx, level, false)
}

/// Decode a full frame at the requested progressive `DecodeLevel` into a reusable
/// caller-owned buffer `out`, avoiding fresh OS page faults on repeated decodes.
///
/// When `out.len() >= out_len`, `out` is truncated in-place without zero-filling;
/// otherwise `out` is grown once to `out_len`. On error, `out` is cleared.
pub fn decode_frame_into(
    sgp: &[u8],
    frame_idx: u32,
    level: DecodeLevel,
    out: &mut Vec<f32>,
) -> Result<DecodedGridMeta, GridError> {
    decode_frame_with_ops_into::<PortableTileOps>(sgp, frame_idx, level, out)
}

/// Decode a full frame into `out` using custom [`TileOps`].
pub fn decode_frame_with_ops_into<O: TileOps>(
    sgp: &[u8],
    frame_idx: u32,
    level: DecodeLevel,
    out: &mut Vec<f32>,
) -> Result<DecodedGridMeta, GridError> {
    decode_frame_impl_into::<O>(sgp, frame_idx, level, cfg!(feature = "parallel"), out)
}

/// Decode a full frame strictly on the calling thread into a reusable `out` buffer.
pub fn decode_frame_scalar_into(
    sgp: &[u8],
    frame_idx: u32,
    level: DecodeLevel,
    out: &mut Vec<f32>,
) -> Result<DecodedGridMeta, GridError> {
    decode_frame_scalar_with_ops_into::<PortableTileOps>(sgp, frame_idx, level, out)
}

/// Decode a full frame strictly on the calling thread into `out` using custom [`TileOps`].
pub fn decode_frame_scalar_with_ops_into<O: TileOps>(
    sgp: &[u8],
    frame_idx: u32,
    level: DecodeLevel,
    out: &mut Vec<f32>,
) -> Result<DecodedGridMeta, GridError> {
    decode_frame_impl_into::<O>(sgp, frame_idx, level, false, out)
}

fn decode_frame_impl_into<O: TileOps>(
    sgp: &[u8],
    frame_idx: u32,
    level: DecodeLevel,
    use_parallel: bool,
    out: &mut Vec<f32>,
) -> Result<DecodedGridMeta, GridError> {
    let header = match SgpHeader::parse(sgp) {
        Ok(h) => h,
        Err(err) => {
            out.clear();
            return Err(err);
        }
    };
    let (lw, lh) = header.level_dimensions(level);
    decode_roi_with_header_into::<O>(
        sgp,
        &header,
        frame_idx,
        Roi {
            x: 0,
            y: 0,
            width: lw,
            height: lh,
        },
        level,
        use_parallel,
        out,
    )
}

fn decode_frame_impl<O: TileOps>(
    sgp: &[u8],
    frame_idx: u32,
    level: DecodeLevel,
    use_parallel: bool,
) -> Result<DecodedGrid, GridError> {
    let mut values = Vec::new();
    let meta = decode_frame_impl_into::<O>(sgp, frame_idx, level, use_parallel, &mut values)?;
    Ok(meta.into_grid(values))
}

/// Decode only tiles intersecting `roi` for `frame_idx` at `level`.
///
/// Output values are bit-identical to cropping `decode_frame(sgp, frame_idx, level)` to `roi`
/// and bit-identical to [`decode_roi_scalar`].
pub fn decode_roi(
    sgp: &[u8],
    frame_idx: u32,
    roi: Roi,
    level: DecodeLevel,
) -> Result<DecodedGrid, GridError> {
    decode_roi_with_ops::<PortableTileOps>(sgp, frame_idx, roi, level)
}

/// Decode only tiles intersecting `roi` for `frame_idx` at `level` using custom [`TileOps`].
pub fn decode_roi_with_ops<O: TileOps>(
    sgp: &[u8],
    frame_idx: u32,
    roi: Roi,
    level: DecodeLevel,
) -> Result<DecodedGrid, GridError> {
    let mut values = Vec::new();
    let meta = decode_roi_with_ops_into::<O>(sgp, frame_idx, roi, level, &mut values)?;
    Ok(meta.into_grid(values))
}

/// Decode only tiles intersecting `roi` strictly on the calling thread.
pub fn decode_roi_scalar(
    sgp: &[u8],
    frame_idx: u32,
    roi: Roi,
    level: DecodeLevel,
) -> Result<DecodedGrid, GridError> {
    decode_roi_scalar_with_ops::<PortableTileOps>(sgp, frame_idx, roi, level)
}

/// Decode only tiles intersecting `roi` strictly on the calling thread using custom [`TileOps`].
pub fn decode_roi_scalar_with_ops<O: TileOps>(
    sgp: &[u8],
    frame_idx: u32,
    roi: Roi,
    level: DecodeLevel,
) -> Result<DecodedGrid, GridError> {
    let mut values = Vec::new();
    let meta = decode_roi_scalar_with_ops_into::<O>(sgp, frame_idx, roi, level, &mut values)?;
    Ok(meta.into_grid(values))
}

/// Decode only tiles intersecting `roi` for `frame_idx` at `level` into a reusable
/// caller-owned buffer `out`.
pub fn decode_roi_into(
    sgp: &[u8],
    frame_idx: u32,
    roi: Roi,
    level: DecodeLevel,
    out: &mut Vec<f32>,
) -> Result<DecodedGridMeta, GridError> {
    decode_roi_with_ops_into::<PortableTileOps>(sgp, frame_idx, roi, level, out)
}

/// Decode only tiles intersecting `roi` into `out` using custom [`TileOps`].
pub fn decode_roi_with_ops_into<O: TileOps>(
    sgp: &[u8],
    frame_idx: u32,
    roi: Roi,
    level: DecodeLevel,
    out: &mut Vec<f32>,
) -> Result<DecodedGridMeta, GridError> {
    decode_roi_impl_into::<O>(sgp, frame_idx, roi, level, cfg!(feature = "parallel"), out)
}

/// Decode only tiles intersecting `roi` strictly on the calling thread into `out`.
pub fn decode_roi_scalar_into(
    sgp: &[u8],
    frame_idx: u32,
    roi: Roi,
    level: DecodeLevel,
    out: &mut Vec<f32>,
) -> Result<DecodedGridMeta, GridError> {
    decode_roi_scalar_with_ops_into::<PortableTileOps>(sgp, frame_idx, roi, level, out)
}

/// Decode only tiles intersecting `roi` strictly on the calling thread into `out` using custom [`TileOps`].
pub fn decode_roi_scalar_with_ops_into<O: TileOps>(
    sgp: &[u8],
    frame_idx: u32,
    roi: Roi,
    level: DecodeLevel,
    out: &mut Vec<f32>,
) -> Result<DecodedGridMeta, GridError> {
    decode_roi_impl_into::<O>(sgp, frame_idx, roi, level, false, out)
}

fn decode_roi_impl_into<O: TileOps>(
    sgp: &[u8],
    frame_idx: u32,
    roi: Roi,
    level: DecodeLevel,
    use_parallel: bool,
    out: &mut Vec<f32>,
) -> Result<DecodedGridMeta, GridError> {
    let header = match SgpHeader::parse(sgp) {
        Ok(h) => h,
        Err(err) => {
            out.clear();
            return Err(err);
        }
    };
    decode_roi_with_header_into::<O>(sgp, &header, frame_idx, roi, level, use_parallel, out)
}

struct DecodeCtx<'a> {
    header: &'a SgpHeader,
    chain_frames: &'a [ChainFrame<'a>],
    roi: Roi,
    roi_x1: usize,
    stride: usize,
    level_num: u8,
    ts: usize,
    tile_level_size: usize,
    tx0: usize,
    tx1: usize,
    out_w: usize,
    is_lossless: bool,
    expect_effective_eb: bool,
    tile_cols: usize,
    full_w: usize,
    full_h: usize,
    nd_val: f32,
}

impl<'a> DecodeCtx<'a> {
    /// Decode one tile `(ty, tx)` across all chain frames into `scratch`, returning
    /// `(has_mask, tw, th, tile_lw, tile_lh)`. Decoded values reside in
    /// `scratch.decoded_values(level_num, tile_lw * tile_lh)`.
    fn decode_tile_chain<O: TileOps>(
        &self,
        ty: usize,
        tx: usize,
        scratch: &mut TileScratch,
    ) -> Result<(bool, usize, usize, usize, usize), GridError> {
        let full_y0 = ty * self.ts;
        let full_x0 = tx * self.ts;
        let th = (self.full_h - full_y0).min(self.ts);
        let tw = (self.full_w - full_x0).min(self.ts);
        let tile_lw = tw.div_ceil(self.stride);
        let tile_lh = th.div_ceil(self.stride);
        let tile_idx = ty * self.tile_cols + tx;

        let mut has_mask = false;
        let chain_len = self.chain_frames.len();
        for (step_idx, cf) in self.chain_frames.iter().enumerate() {
            let te = cf.layout.entries[tile_idx];
            let l1_start = te.tile_offset as usize;
            let l1_slice = &cf.bytes[l1_start..l1_start + te.l1_len as usize];
            let l2_start = cf.l2_offsets[tile_idx];
            let l2_slice = &cf.bytes[l2_start..l2_start + te.l2_len as usize];
            let l3_start = cf.l3_offsets[tile_idx];
            let l3_slice = &cf.bytes[l3_start..l3_start + te.l3_len as usize];

            let has_prev = step_idx > 0;
            has_mask = if self.is_lossless {
                O::decode_tile_lossless(
                    l1_slice,
                    l2_slice,
                    l3_slice,
                    has_prev,
                    tw,
                    th,
                    self.level_num,
                    scratch,
                )?
            } else {
                O::decode_tile_lossy(
                    l1_slice,
                    l2_slice,
                    l3_slice,
                    has_prev,
                    tw,
                    th,
                    self.header.error_bound,
                    self.expect_effective_eb,
                    self.level_num,
                    scratch,
                )?
            };

            if step_idx + 1 < chain_len {
                scratch.promote_decoded_to_prev(self.level_num, self.is_lossless);
            }
        }
        Ok((has_mask, tw, th, tile_lw, tile_lh))
    }

    #[allow(clippy::too_many_arguments)]
    fn copy_tile_into_band(
        &self,
        band: &mut [f32],
        tile_values: &[f32],
        tile_mask: Option<&[u8]>,
        tw: usize,
        tile_lw: usize,
        tx: usize,
        local_y0: usize,
        copy_h: usize,
    ) {
        let tile_lx0 = tx * self.tile_level_size;
        let copy_lx0 = tile_lx0.max(self.roi.x as usize);
        let copy_lx1 = (tile_lx0 + tile_lw).min(self.roi_x1);
        let local_x0 = copy_lx0 - tile_lx0;
        let copy_w = copy_lx1 - copy_lx0;
        let dst_x0 = copy_lx0 - self.roi.x as usize;

        if let Some(mask_bytes) = tile_mask {
            for dy in 0..copy_h {
                let ly = local_y0 + dy;
                let src_row = ly * tile_lw + local_x0;
                let dst_row = dy * self.out_w + dst_x0;
                let full_local_y = ly * self.stride;
                let dst_slice = &mut band[dst_row..dst_row + copy_w];
                let src_slice = &tile_values[src_row..src_row + copy_w];
                for dx in 0..copy_w {
                    let lx = local_x0 + dx;
                    let bit_idx = full_local_y * tw + lx * self.stride;
                    let valid = (mask_bytes[bit_idx >> 3] >> (bit_idx & 7)) & 1 != 0;
                    dst_slice[dx] = if valid { src_slice[dx] } else { self.nd_val };
                }
            }
        } else {
            for dy in 0..copy_h {
                let src_row = (local_y0 + dy) * tile_lw + local_x0;
                let dst_row = dy * self.out_w + dst_x0;
                band[dst_row..dst_row + copy_w]
                    .copy_from_slice(&tile_values[src_row..src_row + copy_w]);
            }
        }
    }

    #[cfg(feature = "parallel")]
    #[allow(clippy::too_many_arguments)]
    fn copy_tile_into_row_slices(
        &self,
        dst_rows: &mut [&mut [f32]],
        tile_values: &[f32],
        tile_mask: Option<&[u8]>,
        tw: usize,
        tile_lw: usize,
        tx: usize,
        local_y0: usize,
    ) {
        let tile_lx0 = tx * self.tile_level_size;
        let copy_lx0 = tile_lx0.max(self.roi.x as usize);
        let copy_lx1 = (tile_lx0 + tile_lw).min(self.roi_x1);
        let local_x0 = copy_lx0 - tile_lx0;
        let copy_w = copy_lx1 - copy_lx0;

        if let Some(mask_bytes) = tile_mask {
            for (dy, dst_slice) in dst_rows.iter_mut().enumerate() {
                let ly = local_y0 + dy;
                let src_row = ly * tile_lw + local_x0;
                let full_local_y = ly * self.stride;
                let src_slice = &tile_values[src_row..src_row + copy_w];
                for dx in 0..copy_w {
                    let lx = local_x0 + dx;
                    let bit_idx = full_local_y * tw + lx * self.stride;
                    let valid = (mask_bytes[bit_idx >> 3] >> (bit_idx & 7)) & 1 != 0;
                    dst_slice[dx] = if valid { src_slice[dx] } else { self.nd_val };
                }
            }
        } else {
            for (dy, dst_slice) in dst_rows.iter_mut().enumerate() {
                let src_row = (local_y0 + dy) * tile_lw + local_x0;
                dst_slice.copy_from_slice(&tile_values[src_row..src_row + copy_w]);
            }
        }
    }

    fn decode_tile_row_sequential<O: TileOps>(
        &self,
        ty: usize,
        local_y0: usize,
        copy_h: usize,
        band: &mut [f32],
        scratch: &mut TileScratch,
    ) -> Result<(), GridError> {
        for tx in self.tx0..=self.tx1 {
            let (has_mask, tw, _th, tile_lw, tile_lh) =
                self.decode_tile_chain::<O>(ty, tx, scratch)?;
            let tile_values = scratch.decoded_values(self.level_num, tile_lw * tile_lh);
            let tile_mask = if has_mask {
                Some(scratch.mask_buf.as_slice())
            } else {
                None
            };
            self.copy_tile_into_band(
                band,
                tile_values,
                tile_mask,
                tw,
                tile_lw,
                tx,
                local_y0,
                copy_h,
            );
        }
        Ok(())
    }
}

fn decode_roi_with_header_into<O: TileOps>(
    sgp: &[u8],
    header: &SgpHeader,
    frame_idx: u32,
    roi: Roi,
    level: DecodeLevel,
    use_parallel: bool,
    out: &mut Vec<f32>,
) -> Result<DecodedGridMeta, GridError> {
    let res = decode_roi_with_header_into_inner::<O>(
        sgp,
        header,
        frame_idx,
        roi,
        level,
        use_parallel,
        out,
    );
    if res.is_err() {
        out.clear();
    }
    res
}

fn decode_roi_with_header_into_inner<O: TileOps>(
    sgp: &[u8],
    header: &SgpHeader,
    frame_idx: u32,
    roi: Roi,
    level: DecodeLevel,
    use_parallel: bool,
    out: &mut Vec<f32>,
) -> Result<DecodedGridMeta, GridError> {
    if header.is_volumetric_3d() {
        return Err(GridError::InvalidFlags(header.flags));
    }
    if frame_idx >= header.frame_count {
        return Err(GridError::FrameOutOfBounds {
            frame_idx,
            frame_count: header.frame_count,
        });
    }

    let (level_w, level_h) = header.level_dimensions(level);
    if roi.width == 0 || roi.height == 0 {
        return Err(GridError::InvalidRoi);
    }
    let roi_x1 = roi.x.checked_add(roi.width).ok_or(GridError::InvalidRoi)?;
    let roi_y1 = roi.y.checked_add(roi.height).ok_or(GridError::InvalidRoi)?;
    if roi_x1 > level_w || roi_y1 > level_h {
        return Err(GridError::InvalidRoi);
    }

    let dir = parse_frame_directory_with_header(sgp, header)?;

    // Locate the nearest preceding keyframe for P-frame reconstruction.
    let mut chain_start = frame_idx as usize;
    while chain_start > 0 && dir[chain_start].frame_kind == FRAME_KIND_DELTA_PREV {
        chain_start -= 1;
    }
    if dir[chain_start].frame_kind != FRAME_KIND_KEYFRAME {
        return Err(GridError::InvalidFrameKind(dir[chain_start].frame_kind));
    }

    // Parse tile layouts for frames in [chain_start..=frame_idx].
    let mut chain_frames: Vec<ChainFrame<'_>> =
        Vec::with_capacity((frame_idx as usize) - chain_start + 1);
    for entry in &dir[chain_start..=frame_idx as usize] {
        let start = entry.frame_offset as usize;
        let end = start + entry.frame_byte_len as usize;
        let frame_bytes = &sgp[start..end];
        let layout = parse_frame_tile_layout(frame_bytes, header)?;
        let tile_count = layout.entries.len();
        let mut l2_offsets = Vec::with_capacity(tile_count);
        let mut l3_offsets = Vec::with_capacity(tile_count);
        let mut cur_l2 = layout.l2_region_start;
        let mut cur_l3 = layout.l3_region_start;
        for e in &layout.entries {
            l2_offsets.push(cur_l2);
            l3_offsets.push(cur_l3);
            cur_l2 += e.l2_len as usize;
            cur_l3 += e.l3_len as usize;
        }
        chain_frames.push(ChainFrame {
            bytes: frame_bytes,
            layout,
            l2_offsets,
            l3_offsets,
        });
    }

    let stride = level.stride() as usize;
    let level_num = level.level_num();
    let ts = header.tile_size() as usize;
    let tile_level_size = ts / stride;

    let tx0 = (roi.x as usize) / tile_level_size;
    let tx1 = ((roi_x1 as usize) - 1) / tile_level_size;
    let ty0 = (roi.y as usize) / tile_level_size;
    let ty1 = ((roi_y1 as usize) - 1) / tile_level_size;
    let num_tile_rows = ty1 - ty0 + 1;
    let num_tile_cols = tx1 - tx0 + 1;
    let total_tiles = num_tile_rows * num_tile_cols;

    let out_w = roi.width as usize;
    let out_h = roi.height as usize;
    let out_len = out_w
        .checked_mul(out_h)
        .ok_or(GridError::DimensionsOverflow)?;

    // Reuse caller buffer without redundant zero-fill / OS page faults when already sized;
    // when growing capacity, use `alloc::vec![0.0f32; out_len]` (`__rust_alloc_zeroed` /
    // lazy `calloc` pages) so parallel tile workers fault large frames across cores instead
    // of serializing single-thread `memset` page faults.
    if out.len() >= out_len {
        out.truncate(out_len);
    } else if out.capacity() >= out_len {
        out.resize(out_len, 0.0f32);
    } else {
        *out = alloc::vec![0.0f32; out_len];
    }

    let ctx = DecodeCtx {
        header,
        chain_frames: &chain_frames,
        roi,
        roi_x1: roi_x1 as usize,
        stride,
        level_num,
        ts,
        tile_level_size,
        tx0,
        tx1,
        out_w,
        is_lossless: header.is_lossless(),
        expect_effective_eb: header.error_mode == ERROR_MODE_REL,
        tile_cols: header.tile_cols as usize,
        full_w: header.width as usize,
        full_h: header.height as usize,
        nd_val: f32::from_bits(header.nodata_bits),
    };

    // Partition `out` into disjoint horizontal row-bands (one per tile row `ty`).
    let mut bands: Vec<(usize, usize, usize, &mut [f32])> = Vec::with_capacity(num_tile_rows);
    {
        let mut rem: &mut [f32] = out.as_mut_slice();
        for ty in ty0..=ty1 {
            let full_y0 = ty * ts;
            let th = (ctx.full_h - full_y0).min(ts);
            let tile_lh = th.div_ceil(stride);
            let tile_ly0 = ty * tile_level_size;
            let copy_ly0 = tile_ly0.max(roi.y as usize);
            let copy_ly1 = (tile_ly0 + tile_lh).min(roi_y1 as usize);
            let copy_h = copy_ly1 - copy_ly0;
            let (band, rest) = rem.split_at_mut(copy_h * out_w);
            rem = rest;
            bands.push((ty, copy_ly0 - tile_ly0, copy_h, band));
        }
        if !rem.is_empty() {
            return Err(GridError::CorruptTilePayload(
                "tile band partition mismatch",
            ));
        }
    }

    #[cfg(feature = "parallel")]
    if use_parallel && total_tiles >= 2 {
        let num_threads = rayon::current_num_threads();
        if num_tile_rows >= num_threads || num_tile_cols == 1 {
            // Enough tile rows to saturate all worker threads directly with zero per-tile allocs.
            bands.into_par_iter().try_for_each_init(
                TileScratch::new,
                |scratch, (ty, local_y0, copy_h, band)| {
                    ctx.decode_tile_row_sequential::<O>(ty, local_y0, copy_h, band, scratch)
                },
            )?;
        } else {
            // Fewer tile rows than worker threads (e.g. t=256 grids or wide ROIs):
            // partition each row-band into disjoint per-column row slices in parallel
            // and decode all (ty, tx) tiles directly into `out` with zero `.to_vec()` churn.
            let mut col_widths: Vec<usize> = Vec::with_capacity(num_tile_cols);
            for tx in tx0..=tx1 {
                let full_x0 = tx * ts;
                let tw = (ctx.full_w - full_x0).min(ts);
                let tile_lw = tw.div_ceil(stride);
                let tile_lx0 = tx * tile_level_size;
                let copy_lx0 = tile_lx0.max(roi.x as usize);
                let copy_lx1 = (tile_lx0 + tile_lw).min(roi_x1 as usize);
                col_widths.push(copy_lx1 - copy_lx0);
            }
            bands.into_par_iter().try_for_each(
                |(ty, local_y0, copy_h, band)| -> Result<(), GridError> {
                    let mut col_slices: Vec<Vec<&mut [f32]>> = (0..num_tile_cols)
                        .map(|_| Vec::with_capacity(copy_h))
                        .collect();
                    for row in band.chunks_exact_mut(out_w) {
                        let mut rem = row;
                        for (col_idx, &w) in col_widths.iter().enumerate() {
                            let (piece, rest) = rem.split_at_mut(w);
                            col_slices[col_idx].push(piece);
                            rem = rest;
                        }
                        if !rem.is_empty() {
                            return Err(GridError::CorruptTilePayload(
                                "tile column partition mismatch",
                            ));
                        }
                    }
                    col_slices.into_par_iter().enumerate().try_for_each_init(
                        TileScratch::new,
                        |scratch, (col_idx, mut dst_rows)| {
                            let tx = tx0 + col_idx;
                            let (has_mask, tw, _th, tile_lw, tile_lh) =
                                ctx.decode_tile_chain::<O>(ty, tx, scratch)?;
                            let tile_values = scratch.decoded_values(level_num, tile_lw * tile_lh);
                            let tile_mask = if has_mask {
                                Some(scratch.mask_buf.as_slice())
                            } else {
                                None
                            };
                            ctx.copy_tile_into_row_slices(
                                &mut dst_rows,
                                tile_values,
                                tile_mask,
                                tw,
                                tile_lw,
                                tx,
                                local_y0,
                            );
                            Ok(())
                        },
                    )
                },
            )?;
        }
    } else {
        let mut scratch = TileScratch::new();
        for (ty, local_y0, copy_h, band) in bands {
            ctx.decode_tile_row_sequential::<O>(ty, local_y0, copy_h, band, &mut scratch)?;
        }
    }

    #[cfg(not(feature = "parallel"))]
    {
        let _ = (use_parallel, total_tiles, num_tile_cols);
        let mut scratch = TileScratch::new();
        for (ty, local_y0, copy_h, band) in bands {
            ctx.decode_tile_row_sequential::<O>(ty, local_y0, copy_h, band, &mut scratch)?;
        }
    }

    let level_cell_x = header.cell_size_x_m * (stride as f32);
    let level_cell_y = header.cell_size_y_m * (stride as f32);
    let roi_origin_x_m = header.origin_x_m + f64::from(roi.x) * f64::from(level_cell_x);
    let roi_origin_y_m = if header.origin_bottom_left() {
        header.origin_y_m + f64::from(roi.y) * f64::from(level_cell_y)
    } else {
        header.origin_y_m - f64::from(roi.y) * f64::from(level_cell_y)
    };

    Ok(DecodedGridMeta {
        width: roi.width,
        height: roi.height,
        frame_idx,
        level,
        origin_x_m: roi_origin_x_m,
        origin_y_m: roi_origin_y_m,
        cell_size_x_m: level_cell_x,
        cell_size_y_m: level_cell_y,
        origin_bottom_left: header.origin_bottom_left(),
        nodata_bits: if header.has_nodata() {
            Some(header.nodata_bits)
        } else {
            None
        },
    })
}

fn validate_spec(spec: &GridSpec) -> Result<(), GridError> {
    if spec.width == 0 || spec.height == 0 {
        return Err(GridError::InvalidDimensions {
            width: spec.width,
            height: spec.height,
        });
    }
    let cells = u64::from(spec.width)
        .checked_mul(u64::from(spec.height))
        .ok_or(GridError::DimensionsOverflow)?;
    if cells > MAX_CELLS {
        return Err(GridError::DimensionsOverflow);
    }
    if !spec.origin_x_m.is_finite()
        || !spec.origin_y_m.is_finite()
        || !spec.cell_size_x_m.is_finite()
        || !spec.cell_size_y_m.is_finite()
        || spec.cell_size_x_m <= 0.0
        || spec.cell_size_y_m <= 0.0
    {
        return Err(GridError::InvalidCellSize);
    }
    Ok(())
}

fn validate_frame_finiteness(
    frame: &[f32],
    nodata_bits: Option<u32>,
    is_lossless: bool,
) -> Result<(), GridError> {
    match nodata_bits {
        None => {
            if frame.iter().any(|v| !v.is_finite()) {
                return Err(GridError::NonFiniteInput);
            }
        }
        Some(nd_bits) => {
            if is_lossless {
                // In lossless mode (including Abs(0.0)/Rel(0.0)), every non-finite sample
                // must match `nodata_bits` bit-for-bit so round-trip never canonicalizes NaN payloads.
                for &v in frame {
                    if !v.is_finite() && v.to_bits() != nd_bits {
                        return Err(GridError::NonFiniteInput);
                    }
                }
            } else {
                let nd_is_nan = f32::from_bits(nd_bits).is_nan();
                for &v in frame {
                    if !v.is_finite() {
                        let is_expected_nd = (nd_is_nan && v.is_nan()) || v.to_bits() == nd_bits;
                        if !is_expected_nd {
                            return Err(GridError::NonFiniteInput);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Compute the effective absolute error bound for `ErrorBound::Rel(rel)` on `frame`,
/// rounded downward to `f32` so `f64::from(eb) <= (f64::from(max) - f64::from(min)) * f64::from(rel)`.
///
/// Exported so verification tools and callers compute the exact same `Rel` tolerance as the encoder.
#[must_use]
pub fn compute_rel_error_bound(frame: &[f32], nodata_bits: Option<u32>, rel: f32) -> f32 {
    if !rel.is_finite() || rel <= 0.0 {
        return 0.0;
    }
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let nd_is_nan = nodata_bits.is_some_and(|b| f32::from_bits(b).is_nan());
    for &v in frame {
        if let Some(nd_bits) = nodata_bits {
            if (nd_is_nan && v.is_nan()) || v.to_bits() == nd_bits {
                continue;
            }
        }
        if !v.is_finite() {
            continue;
        }
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
    }
    if !min_v.is_finite() || !max_v.is_finite() {
        return 0.0;
    }
    let range = f64::from(max_v) - f64::from(min_v);
    let exact = range * f64::from(rel);
    if !exact.is_finite() || exact <= 0.0 {
        return 0.0;
    }
    let mut eb = exact as f32;
    if !eb.is_finite() {
        eb = f32::MAX;
    }
    if f64::from(eb) > exact && eb > 0.0 {
        eb = f32::from_bits(eb.to_bits() - 1);
    }
    eb
}
