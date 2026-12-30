//! Top-level `SGP1` encoding, progressive decoding, and random-access ROI extraction.

use alloc::vec;
use alloc::vec::Vec;

use crate::bitmask::{extract_nodata_mask, fill_nodata_scanline};
use crate::error::GridError;
use crate::format::{
    parse_frame_directory_with_header, parse_frame_tile_layout, tile_size_to_shift, FrameDirEntry,
    FrameTileLayout, SgpHeader, TileIndexEntry, DEFAULT_NODATA_BITS, ERROR_MODE_ABS,
    ERROR_MODE_LOSSLESS, ERROR_MODE_REL, FLAG_HAS_NODATA, FLAG_LOSSLESS, FLAG_ORIGIN_BOTTOM_LEFT,
    FLAG_TIME_SERIES, FRAME_DIR_ENTRY_LEN, FRAME_KIND_DELTA_PREV, FRAME_KIND_KEYFRAME, HEADER_LEN,
    MAX_CELLS, MAX_FRAMES, TILE_INDEX_ENTRY_LEN, VERSION,
};
use crate::stz::{
    decode_tile_lossless, decode_tile_lossy, encode_tile_lossless, encode_tile_lossy, DecodedTile,
    TileReconState,
};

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

/// Encode a single 2D `f32` grid into an `SGP1` container.
pub fn encode_grid(
    spec: &GridSpec,
    values: &[f32],
    bound: ErrorBound,
    tile_size: u32,
) -> Result<Vec<u8>, GridError> {
    encode_series(spec, &[values], bound, tile_size, 1)
}

/// Encode a multi-frame 2D `f32` time-series into an `SGP1` container.
///
/// Frames at `idx == 0` or `keyframe_interval > 0 && idx % keyframe_interval == 0`
/// are encoded as independent I-frames (`KEYFRAME`); all other frames are encoded
/// as drift-free P-frames (`DELTA_PREV`) relative to the preceding reconstructed frame.
/// Passing `keyframe_interval == 0` encodes frame 0 as a keyframe and all remaining
/// frames as P-frames.
pub fn encode_series(
    spec: &GridSpec,
    frames: &[&[f32]],
    bound: ErrorBound,
    tile_size: u32,
    keyframe_interval: u32,
) -> Result<Vec<u8>, GridError> {
    validate_spec(spec)?;
    let tile_shift = tile_size_to_shift(tile_size)?;

    if frames.is_empty() || frames.len() > MAX_FRAMES as usize {
        return Err(GridError::InvalidFrameCount(frames.len() as u32));
    }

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
        validate_frame_finiteness(frame, spec.nodata_bits)?;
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

    let mut encoded_frames: Vec<(u8, Vec<u8>)> = Vec::with_capacity(frames.len());
    // Reconstructed filled per-tile states from previous frame for P-frame delta coding.
    let mut prev_tiles: Vec<TileReconState> = Vec::new();
    let mut tile_buf: Vec<f32> = Vec::with_capacity(ts * ts);

    for (frame_idx, frame) in frames.iter().enumerate() {
        let is_keyframe = frame_idx == 0
            || (keyframe_interval > 0
                && (frame_idx as u32).rem_euclid(keyframe_interval) == 0);
        let frame_kind = if is_keyframe {
            FRAME_KIND_KEYFRAME
        } else {
            FRAME_KIND_DELTA_PREV
        };

        let effective_eb = match error_mode {
            ERROR_MODE_ABS => header_error_bound,
            ERROR_MODE_REL => compute_rel_eb(frame, spec.nodata_bits, header_error_bound),
            _ => 0.0,
        };
        let write_effective_eb = error_mode == ERROR_MODE_REL;

        let mut l1_blobs: Vec<Vec<u8>> = Vec::with_capacity(tile_count);
        let mut l2_blobs: Vec<Vec<u8>> = Vec::with_capacity(tile_count);
        let mut l3_blobs: Vec<Vec<u8>> = Vec::with_capacity(tile_count);
        let mut curr_tiles: Vec<TileReconState> = if frames.len() > 1 {
            Vec::with_capacity(tile_count)
        } else {
            Vec::new()
        };

        let mut tile_idx = 0usize;
        for ty in 0..tile_rows as usize {
            let y0 = ty * ts;
            let th = (h - y0).min(ts);
            for tx in 0..tile_cols as usize {
                let x0 = tx * ts;
                let tw = (w - x0).min(ts);

                // Gather tile into contiguous scratch buffer.
                tile_buf.clear();
                tile_buf.resize(tw * th, 0.0);
                for row in 0..th {
                    let src = (y0 + row) * w + x0;
                    tile_buf[row * tw..(row + 1) * tw].copy_from_slice(&frame[src..src + tw]);
                }

                // Extract optional NoData mask and transiently fill holes for finite stencils.
                let tile_mask = if let Some(nd_bits) = spec.nodata_bits {
                    let (mask_bytes, has_any) = extract_nodata_mask(&tile_buf, Some(nd_bits));
                    if has_any {
                        fill_nodata_scanline(&mut tile_buf, tw, th, &mask_bytes);
                        Some(mask_bytes)
                    } else {
                        None
                    }
                } else {
                    None
                };

                let prev_state = if is_keyframe {
                    None
                } else {
                    Some(&prev_tiles[tile_idx])
                };

                let (levels, recon_state) = if is_lossless {
                    let (lv, full) = encode_tile_lossless(
                        &tile_buf,
                        prev_state.map(|s| s.full.as_slice()),
                        tile_mask.as_deref(),
                        tw,
                        th,
                    )?;
                    (
                        lv,
                        TileReconState {
                            l1_coarse: Vec::new(),
                            full,
                        },
                    )
                } else {
                    encode_tile_lossy(
                        &tile_buf,
                        prev_state,
                        tile_mask.as_deref(),
                        tw,
                        th,
                        effective_eb,
                        write_effective_eb,
                    )?
                };

                l1_blobs.push(levels.l1);
                l2_blobs.push(levels.l2);
                l3_blobs.push(levels.l3);
                if frames.len() > 1 {
                    curr_tiles.push(recon_state);
                }
                tile_idx += 1;
            }
        }

        if frames.len() > 1 {
            prev_tiles = curr_tiles;
        }

        // Assemble frame: Tile Index Table + [All L1] + [All L2] + [All L3]
        let table_bytes = tile_count * TILE_INDEX_ENTRY_LEN;
        let l1_total: usize = l1_blobs.iter().map(Vec::len).sum();
        let l2_total: usize = l2_blobs.iter().map(Vec::len).sum();
        let l3_total: usize = l3_blobs.iter().map(Vec::len).sum();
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
        for t in 0..tile_count {
            let l1_len = l1_blobs[t].len();
            let l2_len = l2_blobs[t].len();
            let l3_len = l3_blobs[t].len();
            TileIndexEntry {
                tile_offset: l1_cursor as u32,
                l1_len: l1_len as u32,
                l2_len: l2_len as u32,
                l3_len: l3_len as u32,
            }
            .write_to(&mut frame_buf);
            l1_cursor += l1_len;
        }
        for blob in &l1_blobs {
            frame_buf.extend_from_slice(blob);
        }
        for blob in &l2_blobs {
            frame_buf.extend_from_slice(blob);
        }
        for blob in &l3_blobs {
            frame_buf.extend_from_slice(blob);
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
pub fn decode_frame(
    sgp: &[u8],
    frame_idx: u32,
    level: DecodeLevel,
) -> Result<DecodedGrid, GridError> {
    let header = SgpHeader::parse(sgp)?;
    let (lw, lh) = header.level_dimensions(level);
    decode_roi_with_header(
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
    )
}

/// Decode only tiles intersecting `roi` for `frame_idx` at `level`.
///
/// Output values are bit-identical to cropping `decode_frame(sgp, frame_idx, level)` to `roi`.
pub fn decode_roi(
    sgp: &[u8],
    frame_idx: u32,
    roi: Roi,
    level: DecodeLevel,
) -> Result<DecodedGrid, GridError> {
    let header = SgpHeader::parse(sgp)?;
    decode_roi_with_header(sgp, &header, frame_idx, roi, level)
}

fn decode_roi_with_header(
    sgp: &[u8],
    header: &SgpHeader,
    frame_idx: u32,
    roi: Roi,
    level: DecodeLevel,
) -> Result<DecodedGrid, GridError> {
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
        // Precompute L2 and L3 per-tile offsets inside frame_bytes.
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
    let tile_level_size = ts / stride; // exact: T in {64, 128, 256}, stride in {1, 2, 4}

    let tx0 = (roi.x as usize) / tile_level_size;
    let tx1 = ((roi_x1 as usize) - 1) / tile_level_size;
    let ty0 = (roi.y as usize) / tile_level_size;
    let ty1 = ((roi_y1 as usize) - 1) / tile_level_size;

    let out_w = roi.width as usize;
    let out_h = roi.height as usize;
    let out_len = out_w
        .checked_mul(out_h)
        .ok_or(GridError::DimensionsOverflow)?;
    let mut values = vec![0.0f32; out_len];

    let is_lossless = header.is_lossless();
    let expect_effective_eb = header.error_mode == ERROR_MODE_REL;
    let tile_cols = header.tile_cols as usize;
    let full_w = header.width as usize;
    let full_h = header.height as usize;
    let nd_val = f32::from_bits(header.nodata_bits);

    // Decode ONLY intersecting tiles across [chain_start..=frame_idx].
    for ty in ty0..=ty1 {
        let full_y0 = ty * ts;
        let th = (full_h - full_y0).min(ts);
        let tile_lh = th.div_ceil(stride);
        let tile_ly0 = ty * tile_level_size;

        for tx in tx0..=tx1 {
            let full_x0 = tx * ts;
            let tw = (full_w - full_x0).min(ts);
            let tile_lw = tw.div_ceil(stride);
            let tile_lx0 = tx * tile_level_size;
            let tile_idx = ty * tile_cols + tx;

            let mut prev_recon: Option<Vec<f32>> = None;
            let mut prev_l1_coarse: Option<Vec<f32>> = None;
            let mut final_tile: Option<DecodedTile> = None;

            for (step_idx, cf) in chain_frames.iter().enumerate() {
                let te = cf.layout.entries[tile_idx];
                let l1_start = te.tile_offset as usize;
                let l1_slice = &cf.bytes[l1_start..l1_start + te.l1_len as usize];
                let l2_start = cf.l2_offsets[tile_idx];
                let l2_slice = &cf.bytes[l2_start..l2_start + te.l2_len as usize];
                let l3_start = cf.l3_offsets[tile_idx];
                let l3_slice = &cf.bytes[l3_start..l3_start + te.l3_len as usize];

                let decoded = if is_lossless {
                    decode_tile_lossless(
                        l1_slice,
                        l2_slice,
                        l3_slice,
                        prev_recon.as_deref(),
                        tw,
                        th,
                        level_num,
                    )?
                } else {
                    decode_tile_lossy(
                        l1_slice,
                        l2_slice,
                        l3_slice,
                        prev_l1_coarse.as_deref(),
                        prev_recon.as_deref(),
                        tw,
                        th,
                        header.error_bound,
                        expect_effective_eb,
                        level_num,
                    )?
                };

                if step_idx + 1 == chain_frames.len() {
                    final_tile = Some(decoded);
                } else {
                    prev_recon = Some(decoded.values);
                    prev_l1_coarse = Some(decoded.l1_coarse);
                }
            }

            let decoded = final_tile.expect("chain_frames is non-empty");

            // Compute exact overlap between this tile's level box and the requested ROI.
            let copy_lx0 = tile_lx0.max(roi.x as usize);
            let copy_lx1 = (tile_lx0 + tile_lw).min(roi_x1 as usize);
            let copy_ly0 = tile_ly0.max(roi.y as usize);
            let copy_ly1 = (tile_ly0 + tile_lh).min(roi_y1 as usize);

            let local_x0 = copy_lx0 - tile_lx0;
            let local_y0 = copy_ly0 - tile_ly0;
            let copy_w = copy_lx1 - copy_lx0;
            let copy_h = copy_ly1 - copy_ly0;
            let dst_x0 = copy_lx0 - roi.x as usize;
            let dst_y0 = copy_ly0 - roi.y as usize;

            if let Some(mask_bytes) = decoded.mask.as_deref() {
                for dy in 0..copy_h {
                    let ly = local_y0 + dy;
                    let src_row = ly * tile_lw + local_x0;
                    let dst_row = (dst_y0 + dy) * out_w + dst_x0;
                    let full_local_y = ly * stride;
                    for dx in 0..copy_w {
                        let lx = local_x0 + dx;
                        let bit_idx = full_local_y * tw + lx * stride;
                        let valid = (mask_bytes[bit_idx >> 3] >> (bit_idx & 7)) & 1 != 0;
                        values[dst_row + dx] = if valid {
                            decoded.values[src_row + dx]
                        } else {
                            nd_val
                        };
                    }
                }
            } else {
                for dy in 0..copy_h {
                    let src_row = (local_y0 + dy) * tile_lw + local_x0;
                    let dst_row = (dst_y0 + dy) * out_w + dst_x0;
                    values[dst_row..dst_row + copy_w]
                        .copy_from_slice(&decoded.values[src_row..src_row + copy_w]);
                }
            }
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

    Ok(DecodedGrid {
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
        values,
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

fn validate_frame_finiteness(frame: &[f32], nodata_bits: Option<u32>) -> Result<(), GridError> {
    match nodata_bits {
        None => {
            if frame.iter().any(|v| !v.is_finite()) {
                return Err(GridError::NonFiniteInput);
            }
        }
        Some(nd_bits) => {
            let nd_is_nan = f32::from_bits(nd_bits).is_nan();
            for &v in frame {
                if !v.is_finite() {
                    let is_expected_nd =
                        (nd_is_nan && v.is_nan()) || v.to_bits() == nd_bits;
                    if !is_expected_nd {
                        return Err(GridError::NonFiniteInput);
                    }
                }
            }
        }
    }
    Ok(())
}

fn compute_rel_eb(frame: &[f32], nodata_bits: Option<u32>, rel: f32) -> f32 {
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let nd_is_nan = nodata_bits.is_some_and(|b| f32::from_bits(b).is_nan());
    for &v in frame {
        if let Some(nd_bits) = nodata_bits {
            if (nd_is_nan && v.is_nan()) || v.to_bits() == nd_bits {
                continue;
            }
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
    let eb = (range * f64::from(rel)) as f32;
    if eb.is_finite() && eb >= 0.0 {
        eb
    } else {
        0.0
    }
}
