//! `SGP1` container wire format definitions, header serialization, and directory inspection.
//!
//! All multi-byte wire integers and floating-point bit patterns are little-endian.

use alloc::vec::Vec;

use crate::codec::{DecodeLevel, GridSpec};
use crate::crc32c::crc32c;
use crate::error::GridError;

/// Four-byte file magic for SubGridPack (`SGP1`).
pub const MAGIC: [u8; 4] = *b"SGP1";
/// Supported 2D container version (`4` = adaptive `PROB_BITS` 10/12 8-way interleaved
/// Recoil rANS, canonical lossless XOR, exact P-frame outlier reconstruction).
pub const VERSION: u8 = 4;
/// Volumetric 3D extension container version (`5` = 64-byte base header + 32-byte
/// `Vol3DHeaderExt` when `FLAG_VOLUMETRIC_3D` is set; 2D writes continue emitting `VERSION = 4`).
pub const VERSION_VOLUMETRIC: u8 = 5;
/// Fixed header size in bytes.
pub const HEADER_LEN: usize = 64;
/// Fixed volumetric 3D extension header size in bytes (`SGP1` v5 with `FLAG_VOLUMETRIC_3D`).
pub const VOL3D_EXT_LEN: usize = 32;
/// Frame directory entry size in bytes.
pub const FRAME_DIR_ENTRY_LEN: usize = 16;
/// Tile index table entry size in bytes.
pub const TILE_INDEX_ENTRY_LEN: usize = 16;

/// Maximum permitted cells per frame (`16384 * 16384`) to prevent allocation bombs.
pub const MAX_CELLS: u64 = 268_435_456;
/// Maximum permitted frames per container to prevent directory allocation bombs.
pub const MAX_FRAMES: u32 = 65_536;
/// Default quiet NaN bit pattern for `NoData` when none is specified.
pub const DEFAULT_NODATA_BITS: u32 = 0x7FC0_0000;

/// Header flag: container carries a `NoData` bitmask and sentinel.
pub const FLAG_HAS_NODATA: u8 = 1 << 0;
/// Header flag: `y` increases South-to-North (bottom-left origin) instead of North-to-South.
pub const FLAG_ORIGIN_BOTTOM_LEFT: u8 = 1 << 1;
/// Header flag: container holds a multi-frame time series (`frame_count > 1`).
pub const FLAG_TIME_SERIES: u8 = 1 << 2;
/// Header flag: lossless exact IEEE-754 bit round-trip mode.
pub const FLAG_LOSSLESS: u8 = 1 << 3;
/// Header flag (`VERSION_VOLUMETRIC` only): container stores 3D volumetric bricks
/// with a 32-byte `Vol3DHeaderExt` immediately after the 64-byte base header.
pub const FLAG_VOLUMETRIC_3D: u8 = 1 << 4;
/// Bitmask of all defined v4 header flags.
pub const FLAGS_KNOWN_MASK: u8 =
    FLAG_HAS_NODATA | FLAG_ORIGIN_BOTTOM_LEFT | FLAG_TIME_SERIES | FLAG_LOSSLESS;
/// Bitmask of all defined v5 header flags.
pub const FLAGS_KNOWN_MASK_V5: u8 = FLAGS_KNOWN_MASK | FLAG_VOLUMETRIC_3D;

/// Absolute error bound (`|x - x_hat| <= eb`).
pub const ERROR_MODE_ABS: u8 = 0;
/// Value-range relative error bound (`eb = rel * (max - min)`).
pub const ERROR_MODE_REL: u8 = 1;
/// Lossless exact `f32::to_bits()` mode.
pub const ERROR_MODE_LOSSLESS: u8 = 2;

/// Independent intra-coded frame (I-frame).
pub const FRAME_KIND_KEYFRAME: u8 = 0;
/// Temporal delta frame relative to the preceding reconstructed frame (P-frame).
pub const FRAME_KIND_DELTA_PREV: u8 = 1;

/// Minimum allowed `tile_shift` for 2D containers (`1 << 6 == 64`).
pub const MIN_TILE_SHIFT: u8 = 6;
/// Maximum allowed `tile_shift` for 2D containers (`1 << 8 == 256`).
pub const MAX_TILE_SHIFT: u8 = 8;
/// Minimum allowed `tile_shift` / `brick_shift_z` for 3D volumetric bricks (`1 << 4 == 16`).
pub const MIN_BRICK_SHIFT: u8 = 4;
/// Maximum allowed `tile_shift` / `brick_shift_z` for 3D volumetric bricks (`1 << 6 == 64`).
pub const MAX_BRICK_SHIFT: u8 = 6;

/// Parsed 64-byte `SGP1` container header.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SgpHeader {
    pub version: u8,
    pub flags: u8,
    pub error_mode: u8,
    pub tile_shift: u8,
    pub width: u32,
    pub height: u32,
    pub frame_count: u32,
    pub error_bound: f32,
    pub origin_x_m: f64,
    pub origin_y_m: f64,
    pub cell_size_x_m: f32,
    pub cell_size_y_m: f32,
    pub nodata_bits: u32,
    pub tile_cols: u32,
    pub tile_rows: u32,
    pub header_crc32: u32,
}

impl SgpHeader {
    /// Tile edge length in cells (`64`, `128`, or `256`).
    #[inline]
    pub const fn tile_size(&self) -> u32 {
        1u32 << self.tile_shift
    }

    /// Returns `true` if `FLAG_HAS_NODATA` is set.
    #[inline]
    pub const fn has_nodata(&self) -> bool {
        (self.flags & FLAG_HAS_NODATA) != 0
    }

    /// Returns `true` if `y` increases South-to-North (`ORIGIN_BOTTOM_LEFT`).
    #[inline]
    pub const fn origin_bottom_left(&self) -> bool {
        (self.flags & FLAG_ORIGIN_BOTTOM_LEFT) != 0
    }

    /// Returns `true` if `FLAG_TIME_SERIES` is set.
    #[inline]
    pub const fn is_time_series(&self) -> bool {
        (self.flags & FLAG_TIME_SERIES) != 0
    }

    /// Returns `true` if container uses lossless IEEE-754 bit mode.
    #[inline]
    pub const fn is_lossless(&self) -> bool {
        (self.flags & FLAG_LOSSLESS) != 0 || self.error_mode == ERROR_MODE_LOSSLESS
    }

    /// Returns `true` if `FLAG_VOLUMETRIC_3D` is set (`SGP1` v5 volumetric volume).
    #[inline]
    pub const fn is_volumetric_3d(&self) -> bool {
        (self.flags & FLAG_VOLUMETRIC_3D) != 0
    }

    /// Total number of macro-tiles per frame (`tile_cols * tile_rows`).
    #[inline]
    pub fn tile_count(&self) -> usize {
        (self.tile_cols as usize) * (self.tile_rows as usize)
    }

    /// Output dimensions `(width, height)` for a progressive `DecodeLevel`.
    #[inline]
    pub const fn level_dimensions(&self, level: DecodeLevel) -> (u32, u32) {
        let s = level.stride();
        (self.width.div_ceil(s), self.height.div_ceil(s))
    }

    /// Convert header spatial metadata back to a `GridSpec`.
    #[inline]
    pub const fn to_grid_spec(&self) -> GridSpec {
        GridSpec {
            width: self.width,
            height: self.height,
            origin_x_m: self.origin_x_m,
            origin_y_m: self.origin_y_m,
            cell_size_x_m: self.cell_size_x_m,
            cell_size_y_m: self.cell_size_y_m,
            origin_bottom_left: self.origin_bottom_left(),
            nodata_bits: if self.has_nodata() {
                Some(self.nodata_bits)
            } else {
                None
            },
        }
    }

    /// Serialize this header into a 64-byte little-endian buffer with computed CRC32C.
    pub fn to_bytes(&self) -> [u8; HEADER_LEN] {
        let mut buf = [0u8; HEADER_LEN];
        buf[0..4].copy_from_slice(&MAGIC);
        buf[4] = self.version;
        buf[5] = self.flags;
        buf[6] = self.error_mode;
        buf[7] = self.tile_shift;
        buf[8..12].copy_from_slice(&self.width.to_le_bytes());
        buf[12..16].copy_from_slice(&self.height.to_le_bytes());
        buf[16..20].copy_from_slice(&self.frame_count.to_le_bytes());
        buf[20..24].copy_from_slice(&self.error_bound.to_le_bytes());
        buf[24..32].copy_from_slice(&self.origin_x_m.to_le_bytes());
        buf[32..40].copy_from_slice(&self.origin_y_m.to_le_bytes());
        buf[40..44].copy_from_slice(&self.cell_size_x_m.to_le_bytes());
        buf[44..48].copy_from_slice(&self.cell_size_y_m.to_le_bytes());
        buf[48..52].copy_from_slice(&self.nodata_bits.to_le_bytes());
        buf[52..56].copy_from_slice(&self.tile_cols.to_le_bytes());
        buf[56..60].copy_from_slice(&self.tile_rows.to_le_bytes());
        let crc = crc32c(&buf[0..60]);
        buf[60..64].copy_from_slice(&crc.to_le_bytes());
        buf
    }

    /// Parse and strictly validate a 64-byte `SGP1` header.
    pub fn parse(data: &[u8]) -> Result<Self, GridError> {
        if data.len() < HEADER_LEN {
            return Err(GridError::TruncatedInput);
        }
        if data[0..4] != MAGIC {
            return Err(GridError::InvalidMagic);
        }
        let version = data[4];
        if version != VERSION && version != VERSION_VOLUMETRIC {
            return Err(GridError::UnsupportedVersion(version));
        }

        let stored_crc = read_u32_le(data, 60);
        let computed_crc = crc32c(&data[0..60]);
        if stored_crc != computed_crc {
            return Err(GridError::HeaderCrcMismatch {
                expected: stored_crc,
                actual: computed_crc,
            });
        }

        let flags = data[5];
        let known_mask = if version == VERSION_VOLUMETRIC {
            FLAGS_KNOWN_MASK_V5
        } else {
            FLAGS_KNOWN_MASK
        };
        if (flags & !known_mask) != 0 {
            return Err(GridError::InvalidFlags(flags));
        }
        let is_vol3d = (flags & FLAG_VOLUMETRIC_3D) != 0;
        if is_vol3d != (version == VERSION_VOLUMETRIC) {
            return Err(GridError::InvalidFlags(flags));
        }

        let error_mode = data[6];
        if error_mode > ERROR_MODE_LOSSLESS {
            return Err(GridError::InvalidErrorMode(error_mode));
        }

        let tile_shift = data[7];
        let valid_shift = if is_vol3d {
            (MIN_BRICK_SHIFT..=MAX_BRICK_SHIFT).contains(&tile_shift)
        } else {
            (MIN_TILE_SHIFT..=MAX_TILE_SHIFT).contains(&tile_shift)
        };
        if !valid_shift {
            let bad = if tile_shift < 32 {
                1u32 << tile_shift
            } else {
                u32::MAX
            };
            return Err(GridError::InvalidTileSize(bad));
        }

        let width = read_u32_le(data, 8);
        let height = read_u32_le(data, 12);
        if width == 0 || height == 0 {
            return Err(GridError::InvalidDimensions { width, height });
        }
        let cells = u64::from(width)
            .checked_mul(u64::from(height))
            .ok_or(GridError::DimensionsOverflow)?;
        if cells > MAX_CELLS {
            return Err(GridError::DimensionsOverflow);
        }

        let frame_count = read_u32_le(data, 16);
        if frame_count == 0 || frame_count > MAX_FRAMES {
            return Err(GridError::InvalidFrameCount(frame_count));
        }

        let error_bound = f32::from_bits(read_u32_le(data, 20));
        match error_mode {
            ERROR_MODE_ABS | ERROR_MODE_REL => {
                if !error_bound.is_finite() || error_bound <= 0.0 {
                    return Err(GridError::InvalidErrorBound);
                }
                if (flags & FLAG_LOSSLESS) != 0 {
                    return Err(GridError::InvalidFlags(flags));
                }
            }
            ERROR_MODE_LOSSLESS => {
                if !error_bound.is_finite() || error_bound != 0.0 {
                    return Err(GridError::InvalidErrorBound);
                }
            }
            _ => return Err(GridError::InvalidErrorMode(error_mode)),
        }

        let origin_x_m = f64::from_bits(read_u64_le(data, 24));
        let origin_y_m = f64::from_bits(read_u64_le(data, 32));
        let cell_size_x_m = f32::from_bits(read_u32_le(data, 40));
        let cell_size_y_m = f32::from_bits(read_u32_le(data, 44));
        if !origin_x_m.is_finite()
            || !origin_y_m.is_finite()
            || !cell_size_x_m.is_finite()
            || !cell_size_y_m.is_finite()
            || cell_size_x_m <= 0.0
            || cell_size_y_m <= 0.0
        {
            return Err(GridError::InvalidCellSize);
        }

        let nodata_bits = read_u32_le(data, 48);
        let tile_cols = read_u32_le(data, 52);
        let tile_rows = read_u32_le(data, 56);
        let tile_size = 1u32 << tile_shift;
        let expected_cols = width.div_ceil(tile_size);
        let expected_rows = height.div_ceil(tile_size);
        if tile_cols != expected_cols || tile_rows != expected_rows {
            return Err(GridError::InvalidTileTable);
        }

        Ok(Self {
            version,
            flags,
            error_mode,
            tile_shift,
            width,
            height,
            frame_count,
            error_bound,
            origin_x_m,
            origin_y_m,
            cell_size_x_m,
            cell_size_y_m,
            nodata_bits,
            tile_cols,
            tile_rows,
            header_crc32: stored_crc,
        })
    }
}

/// Entry in the `SGP1` frame directory (`16` bytes on wire).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameDirEntry {
    pub frame_offset: u64,
    pub frame_byte_len: u32,
    pub frame_kind: u8,
}

impl FrameDirEntry {
    pub fn write_to(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.frame_offset.to_le_bytes());
        out.extend_from_slice(&self.frame_byte_len.to_le_bytes());
        out.push(self.frame_kind);
        out.extend_from_slice(&[0u8; 3]);
    }
}

/// Entry in a frame's tile index table (`16` bytes on wire).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileIndexEntry {
    pub tile_offset: u32,
    pub l1_len: u32,
    pub l2_len: u32,
    pub l3_len: u32,
}

impl TileIndexEntry {
    pub fn write_to(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.tile_offset.to_le_bytes());
        out.extend_from_slice(&self.l1_len.to_le_bytes());
        out.extend_from_slice(&self.l2_len.to_le_bytes());
        out.extend_from_slice(&self.l3_len.to_le_bytes());
    }
}

/// Byte-range breakdown of a single frame's progressive levels (`info` / `measure` helper).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameLevelSummary {
    pub frame_idx: u32,
    pub frame_kind: u8,
    pub frame_offset: u64,
    pub frame_byte_len: u32,
    /// File byte offset where this frame's contiguous L1 payload block starts.
    pub l1_region_offset: u64,
    /// File byte offset immediately after this frame's contiguous L1 payload block.
    /// For frame 0, `0..l1_prefix_end` is the exact single HTTP Range prefix needed for
    /// instant full-domain L1 coarse preview.
    pub l1_prefix_end: u64,
    pub tile_table_bytes: u64,
    pub l1_bytes: u64,
    pub l2_bytes: u64,
    pub l3_bytes: u64,
}

/// Parse and validate the frame directory of an `SGP1` byte stream.
pub fn read_frame_directory(sgp: &[u8]) -> Result<Vec<FrameDirEntry>, GridError> {
    let header = SgpHeader::parse(sgp)?;
    parse_frame_directory_with_header(sgp, &header)
}

pub(crate) fn parse_frame_directory_with_header(
    sgp: &[u8],
    header: &SgpHeader,
) -> Result<Vec<FrameDirEntry>, GridError> {
    let dir_start = if header.is_volumetric_3d() {
        HEADER_LEN + VOL3D_EXT_LEN
    } else {
        HEADER_LEN
    };
    parse_frame_directory_at(sgp, header, dir_start)
}

pub(crate) fn parse_frame_directory_at(
    sgp: &[u8],
    header: &SgpHeader,
    dir_start: usize,
) -> Result<Vec<FrameDirEntry>, GridError> {
    let dir_bytes = (header.frame_count as usize)
        .checked_mul(FRAME_DIR_ENTRY_LEN)
        .ok_or(GridError::InvalidFrameDirectory)?;
    let dir_end = dir_start
        .checked_add(dir_bytes)
        .ok_or(GridError::InvalidFrameDirectory)?;
    if sgp.len() < dir_end {
        return Err(GridError::TruncatedInput);
    }

    let mut entries = Vec::with_capacity(header.frame_count as usize);
    let mut prev_end = dir_end as u64;
    let file_len = sgp.len() as u64;
    for i in 0..header.frame_count as usize {
        let base = dir_start + i * FRAME_DIR_ENTRY_LEN;
        let frame_offset = read_u64_le(sgp, base);
        let frame_byte_len = read_u32_le(sgp, base + 8);
        let frame_kind = sgp[base + 12];
        if frame_kind != FRAME_KIND_KEYFRAME && frame_kind != FRAME_KIND_DELTA_PREV {
            return Err(GridError::InvalidFrameKind(frame_kind));
        }
        if i == 0 && frame_kind != FRAME_KIND_KEYFRAME {
            return Err(GridError::InvalidFrameKind(frame_kind));
        }
        if frame_offset < prev_end {
            return Err(GridError::InvalidFrameDirectory);
        }
        let frame_end = frame_offset
            .checked_add(u64::from(frame_byte_len))
            .ok_or(GridError::InvalidFrameDirectory)?;
        if frame_end > file_len {
            return Err(GridError::TruncatedInput);
        }
        prev_end = frame_end;
        entries.push(FrameDirEntry {
            frame_offset,
            frame_byte_len,
            frame_kind,
        });
    }
    Ok(entries)
}

/// Parsed and strictly bounds-checked tile index table for a single frame.
pub(crate) struct FrameTileLayout {
    pub entries: Vec<TileIndexEntry>,
    pub l1_region_start: usize,
    pub l2_region_start: usize,
    pub l3_region_start: usize,
    pub l1_total: usize,
    pub l2_total: usize,
    pub l3_total: usize,
}

pub(crate) fn parse_frame_tile_layout(
    frame_bytes: &[u8],
    header: &SgpHeader,
) -> Result<FrameTileLayout, GridError> {
    let tile_count = header.tile_count();
    let table_len = tile_count
        .checked_mul(TILE_INDEX_ENTRY_LEN)
        .ok_or(GridError::InvalidTileTable)?;
    if frame_bytes.len() < table_len {
        return Err(GridError::TruncatedInput);
    }

    let mut entries = Vec::with_capacity(tile_count);
    let mut l1_total: usize = 0;
    let mut l2_total: usize = 0;
    let mut l3_total: usize = 0;

    for t in 0..tile_count {
        let base = t * TILE_INDEX_ENTRY_LEN;
        let tile_offset = read_u32_le(frame_bytes, base);
        let l1_len = read_u32_le(frame_bytes, base + 4);
        let l2_len = read_u32_le(frame_bytes, base + 8);
        let l3_len = read_u32_le(frame_bytes, base + 12);

        let expected_offset = table_len
            .checked_add(l1_total)
            .ok_or(GridError::InvalidTileTable)?;
        if tile_offset as usize != expected_offset {
            return Err(GridError::InvalidTileTable);
        }

        l1_total = l1_total
            .checked_add(l1_len as usize)
            .ok_or(GridError::InvalidTileTable)?;
        l2_total = l2_total
            .checked_add(l2_len as usize)
            .ok_or(GridError::InvalidTileTable)?;
        l3_total = l3_total
            .checked_add(l3_len as usize)
            .ok_or(GridError::InvalidTileTable)?;

        entries.push(TileIndexEntry {
            tile_offset,
            l1_len,
            l2_len,
            l3_len,
        });
    }

    let l1_region_start = table_len;
    let l2_region_start = l1_region_start
        .checked_add(l1_total)
        .ok_or(GridError::InvalidTileTable)?;
    let l3_region_start = l2_region_start
        .checked_add(l2_total)
        .ok_or(GridError::InvalidTileTable)?;
    let frame_total = l3_region_start
        .checked_add(l3_total)
        .ok_or(GridError::InvalidTileTable)?;
    if frame_total > frame_bytes.len() {
        return Err(GridError::TruncatedInput);
    }

    Ok(FrameTileLayout {
        entries,
        l1_region_start,
        l2_region_start,
        l3_region_start,
        l1_total,
        l2_total,
        l3_total,
    })
}

/// Inspect byte-level progressive layout for a single 2D frame (for `info` and `measure`).
pub fn inspect_frame_levels(sgp: &[u8], frame_idx: u32) -> Result<FrameLevelSummary, GridError> {
    let header = SgpHeader::parse(sgp)?;
    if header.is_volumetric_3d() {
        return Err(GridError::InvalidFlags(header.flags));
    }
    if frame_idx >= header.frame_count {
        return Err(GridError::FrameOutOfBounds {
            frame_idx,
            frame_count: header.frame_count,
        });
    }
    let dir = parse_frame_directory_with_header(sgp, &header)?;
    let entry = dir[frame_idx as usize];
    let start = entry.frame_offset as usize;
    let end = start + entry.frame_byte_len as usize;
    let layout = parse_frame_tile_layout(&sgp[start..end], &header)?;

    let l1_region_offset = entry.frame_offset + layout.l1_region_start as u64;
    let l1_prefix_end = l1_region_offset + layout.l1_total as u64;
    Ok(FrameLevelSummary {
        frame_idx,
        frame_kind: entry.frame_kind,
        frame_offset: entry.frame_offset,
        frame_byte_len: entry.frame_byte_len,
        l1_region_offset,
        l1_prefix_end,
        tile_table_bytes: layout.l1_region_start as u64,
        l1_bytes: layout.l1_total as u64,
        l2_bytes: layout.l2_total as u64,
        l3_bytes: layout.l3_total as u64,
    })
}

/// Convert tile size (`64`, `128`, or `256`) to `tile_shift` (`6..=8`).
pub const fn tile_size_to_shift(tile_size: u32) -> Result<u8, GridError> {
    match tile_size {
        64 => Ok(6),
        128 => Ok(7),
        256 => Ok(8),
        _ => Err(GridError::InvalidTileSize(tile_size)),
    }
}

#[inline(always)]
pub(crate) fn read_u32_le(data: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        data[offset],
        data[offset + 1],
        data[offset + 2],
        data[offset + 3],
    ])
}

#[inline(always)]
pub(crate) fn read_u64_le(data: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes([
        data[offset],
        data[offset + 1],
        data[offset + 2],
        data[offset + 3],
        data[offset + 4],
        data[offset + 5],
        data[offset + 6],
        data[offset + 7],
    ])
}
