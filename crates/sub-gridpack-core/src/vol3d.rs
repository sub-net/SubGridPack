//! Additive `SGP1` v5 volumetric 3D block/brick spline codec (`#![no_std]` + `alloc`,
//! `#![forbid(unsafe_code)]`).
//!
//! Combines:
//! - 3-level 3D STZ hierarchical decomposition (`arxiv:2509.01626`):
//!   - `L1` (stride-4, `1/64` of brick voxels): 3D Lorenzo quantized at coarse preview bound.
//!   - `L2` (stride-2, `7/64`): refines `L1` to `0.5 * eb`, then encodes 7 sub-lattices at `0.75 * eb`.
//!   - `L3` (stride-1, `56/64` = `87.5%`): 7 sub-lattices predicted strictly from `L1 + L2` (zero intra-L3 deps).
//! - Optional HPEZ-style per-brick interpolation auto-tuning with dimension freezing (`arxiv:2311.12133`).
//! - Optional bias-neutral symmetric ties-to-even quantization protecting exact-zero bins (`arxiv:2407.01826` insight).
//! - Exact 3D `NoData` bitmask separation with deterministic scanline + slice hole filling.
//! - Drift-free 4D volumetric time-series `P`-frames (`r_t = x_t - x_{t-1,hat}`).
//! - Exact lossless IEEE-754 XOR 4-byte-plane fallback (`ErrorBound::Lossless`).
//! - 8-way interleaved Recoil rANS entropy backend (`PROB_BITS = 10` / `12`) and per-brick CRC-32C.
//!
//! 2D `SGP1` v4 streams are untouched and continue emitting `VERSION = 4`.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::bitmask::{
    decode_bitmask_into_with_rans, encode_bitmask_with_scratch, extract_nodata_mask_into,
};
use crate::codec::{compute_rel_error_bound, DecodeLevel, DecodedGrid, ErrorBound};
use crate::crc32c::{crc32c, crc32c_update};
use crate::dispatch::{RansDecoder, ScalarRansDecoder};
use crate::error::GridError;
use crate::format::{
    parse_frame_directory_at, read_u32_le, read_u64_le, FrameDirEntry, SgpHeader,
    DEFAULT_NODATA_BITS, ERROR_MODE_ABS, ERROR_MODE_LOSSLESS, ERROR_MODE_REL, FLAG_HAS_NODATA,
    FLAG_LOSSLESS, FLAG_ORIGIN_BOTTOM_LEFT, FLAG_TIME_SERIES, FLAG_VOLUMETRIC_3D,
    FRAME_DIR_ENTRY_LEN, FRAME_KIND_DELTA_PREV, FRAME_KIND_KEYFRAME, HEADER_LEN, MAX_BRICK_SHIFT,
    MAX_FRAMES, MIN_BRICK_SHIFT, VERSION_VOLUMETRIC, VOL3D_EXT_LEN,
};
use crate::rans::{encode_rans_with_scratch, RansEncScratch, RansScratch};
use crate::stz::{abs_f32, canonical_pred_bits, encode_finite_nodata_bits};

/// Fixed byte size of one 3D brick index entry (`brick_offset: u64`, 3x `u32` lens, `brick_crc32: u32`).
pub const BRICK_INDEX_ENTRY_LEN: usize = 24;
/// Maximum permitted voxels per 3D frame (`512 Mi` voxels = `2 GiB` raw `f32`).
pub const MAX_VOXELS: u64 = 536_870_912;
/// Maximum permitted bricks per 3D frame to prevent index allocation bombs.
pub const MAX_BRICKS_PER_FRAME: u64 = 1_048_576;
/// Default coarse `L1` preview error-bound multiplier matching 2D `SGP1`.
pub const DEFAULT_L1_COARSE_MULT: f32 = 120.0;

/// Extension header flag: enable HPEZ-style per-brick predictor auto-tuning + dimension freezing.
pub const VOL_FLAG_HPEZ_AUTOTUNE: u8 = 1 << 0;
/// Extension header flag: enable bias-neutral ties-to-even quantization preserving exact-zero bins.
pub const VOL_FLAG_BIAS_NEUTRAL_QUANT: u8 = 1 << 1;
/// Extension header flag: `z` increases in `-Z` direction (reversed slice order).
pub const VOL_FLAG_ORIGIN_Z_REVERSED: u8 = 1 << 2;
/// Extension header flag: treat grid boundaries as periodic along axes spanning a single brick.
pub const VOL_FLAG_PERIODIC_XYZ: u8 = 1 << 3;
/// Mask of all recognized `vol_flags` bits.
pub const VOL_FLAGS_KNOWN_MASK: u8 = VOL_FLAG_HPEZ_AUTOTUNE
    | VOL_FLAG_BIAS_NEUTRAL_QUANT
    | VOL_FLAG_ORIGIN_Z_REVERSED
    | VOL_FLAG_PERIODIC_XYZ;

/// Predictor IDs stored in bits `0..=1` of each sub-block `pred_meta` byte.
pub const PRED_3D_CUBIC_DIR: u8 = 0;
pub const PRED_3D_NATURAL_CUBIC: u8 = 1;
pub const PRED_3D_LINEAR_DIR: u8 = 2;
pub const PRED_3D_LORENZO: u8 = 3;

const SUB_HAS_NODATA: u8 = 1 << 0;
const SUB_HAS_EFFECTIVE_EB: u8 = 1 << 1;
const SUB_HAS_EXT_Q: u8 = 1 << 2;
const SUB_HAS_OUTLIERS: u8 = 1 << 3;
const SUB_ALL_ZERO_Q: u8 = 1 << 4;

const EXT_MODE_RAW: u8 = 0;
const EXT_MODE_RANS: u8 = 1;
const SYM_CENTER: i32 = 128;
const SYM_OUTLIER: u8 = 0;
const SYM_EXT_Q: u8 = 255;
const QUANT_RADIUS: i32 = 32_768;
const RECOIL_SPLIT_THRESHOLD: usize = 32_768;

const STEP_MULT_L1C: f32 = 1.998;
const STEP_MULT_L1F: f32 = 1.86;
const STEP_MULT_L2: f32 = 1.90;
const STEP_MULT_L3: f32 = 1.92;

/// Physical coordinate unit tag for 3D axes (`axis_unit_kind` byte).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum AxisUnitKind {
    /// Cartesian lengths in metres (`m`).
    Meters = 0,
    /// Reciprocal-space lattice units (`1/m`).
    ReciprocalMeter = 1,
    /// Dimensionless grid coordinates.
    Dimensionless = 2,
}

impl AxisUnitKind {
    /// Parse a wire `axis_unit_kind` byte.
    pub const fn from_u8(v: u8) -> Result<Self, GridError> {
        match v {
            0 => Ok(Self::Meters),
            1 => Ok(Self::ReciprocalMeter),
            2 => Ok(Self::Dimensionless),
            _ => Err(GridError::InvalidFlags(v)),
        }
    }
}

/// Spatial metadata for a 3D volumetric scalar field indexed as
/// `values[(z * height + y) * width + x]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VolumeSpec {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub origin_xyz: [f64; 3],
    pub cell_size_xyz: [f32; 3],
    pub origin_bottom_left: bool,
    pub origin_z_reversed: bool,
    pub axis_unit_kind: AxisUnitKind,
    pub nodata_bits: Option<u32>,
}

/// Macro-brick dimensions (`16`, `32`, or `64` per axis group).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BrickConfig3D {
    pub brick_xy: u32,
    pub brick_z: u32,
}

impl Default for BrickConfig3D {
    fn default() -> Self {
        Self {
            brick_xy: 32,
            brick_z: 32,
        }
    }
}

/// Encoder options for volumetric `SGP1` v5 containers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Vol3DOptions {
    pub bricks: BrickConfig3D,
    pub hpez_autotune: bool,
    pub bias_neutral_quant: bool,
    pub periodic_xyz: bool,
    pub l1_coarse_mult: f32,
    pub keyframe_interval: u32,
}

impl Default for Vol3DOptions {
    fn default() -> Self {
        Self {
            bricks: BrickConfig3D::default(),
            hpez_autotune: true,
            bias_neutral_quant: false,
            periodic_xyz: false,
            l1_coarse_mult: DEFAULT_L1_COARSE_MULT,
            keyframe_interval: 10,
        }
    }
}

/// Parsed 32-byte Volumetric Extension Header immediately following the 64-byte base header.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Vol3DHeaderExt {
    pub depth: u32,
    pub brick_shift_z: u8,
    pub vol_flags: u8,
    pub axis_unit_kind: AxisUnitKind,
    pub brick_cols_z: u32,
    pub origin_z_m: f64,
    pub cell_size_z_m: f32,
    pub l1_coarse_mult: f32,
    pub ext_crc32: u32,
}

impl Vol3DHeaderExt {
    /// Brick depth in voxels (`16`, `32`, or `64`).
    #[inline]
    pub const fn brick_z(&self) -> u32 {
        1u32 << self.brick_shift_z
    }

    #[inline]
    pub const fn hpez_autotune(&self) -> bool {
        (self.vol_flags & VOL_FLAG_HPEZ_AUTOTUNE) != 0
    }

    #[inline]
    pub const fn bias_neutral_quant(&self) -> bool {
        (self.vol_flags & VOL_FLAG_BIAS_NEUTRAL_QUANT) != 0
    }

    #[inline]
    pub const fn origin_z_reversed(&self) -> bool {
        (self.vol_flags & VOL_FLAG_ORIGIN_Z_REVERSED) != 0
    }

    #[inline]
    pub const fn periodic_xyz(&self) -> bool {
        (self.vol_flags & VOL_FLAG_PERIODIC_XYZ) != 0
    }

    /// Output dimensions `(width, height, depth)` for a progressive `DecodeLevel`.
    #[inline]
    pub const fn level_dimensions(
        &self,
        header: &SgpHeader,
        level: DecodeLevel,
    ) -> (u32, u32, u32) {
        let s = level.stride();
        (
            header.width.div_ceil(s),
            header.height.div_ceil(s),
            self.depth.div_ceil(s),
        )
    }

    /// Serialize this 32-byte extension header with computed CRC-32C at bytes `[28..32]`.
    pub fn to_bytes(&self) -> [u8; VOL3D_EXT_LEN] {
        let mut buf = [0u8; VOL3D_EXT_LEN];
        buf[0..4].copy_from_slice(&self.depth.to_le_bytes());
        buf[4] = self.brick_shift_z;
        buf[5] = self.vol_flags;
        buf[6] = self.axis_unit_kind as u8;
        buf[7] = 0;
        buf[8..12].copy_from_slice(&self.brick_cols_z.to_le_bytes());
        buf[12..20].copy_from_slice(&self.origin_z_m.to_le_bytes());
        buf[20..24].copy_from_slice(&self.cell_size_z_m.to_le_bytes());
        buf[24..28].copy_from_slice(&self.l1_coarse_mult.to_le_bytes());
        let crc = crc32c(&buf[0..28]);
        buf[28..32].copy_from_slice(&crc.to_le_bytes());
        buf
    }

    /// Parse and strictly validate the 32-byte extension header starting at offset `HEADER_LEN`.
    pub fn parse(sgp: &[u8], header: &SgpHeader) -> Result<Self, GridError> {
        if !header.is_volumetric_3d() || header.version != VERSION_VOLUMETRIC {
            return Err(GridError::InvalidFlags(header.flags));
        }
        let end = HEADER_LEN + VOL3D_EXT_LEN;
        if sgp.len() < end {
            return Err(GridError::TruncatedInput);
        }
        let data = &sgp[HEADER_LEN..end];
        let stored_crc = read_u32_le(data, 28);
        let computed_crc = crc32c(&data[0..28]);
        if stored_crc != computed_crc {
            return Err(GridError::HeaderCrcMismatch {
                expected: stored_crc,
                actual: computed_crc,
            });
        }
        let depth = read_u32_le(data, 0);
        if depth < 2 {
            return Err(GridError::InvalidDimensions {
                width: header.width,
                height: header.height,
            });
        }
        let brick_shift_z = data[4];
        if !(MIN_BRICK_SHIFT..=MAX_BRICK_SHIFT).contains(&brick_shift_z) {
            let bad = if brick_shift_z < 32 {
                1u32 << brick_shift_z
            } else {
                u32::MAX
            };
            return Err(GridError::InvalidTileSize(bad));
        }
        let vol_flags = data[5];
        if (vol_flags & !VOL_FLAGS_KNOWN_MASK) != 0 {
            return Err(GridError::InvalidFlags(vol_flags));
        }
        let axis_unit_kind = AxisUnitKind::from_u8(data[6])?;
        if data[7] != 0 {
            return Err(GridError::InvalidFlags(data[7]));
        }
        let brick_cols_z = read_u32_le(data, 8);
        let expected_bz = depth.div_ceil(1u32 << brick_shift_z);
        if brick_cols_z != expected_bz {
            return Err(GridError::InvalidTileTable);
        }
        let origin_z_m = f64::from_bits(read_u64_le(data, 12));
        let cell_size_z_m = f32::from_bits(read_u32_le(data, 20));
        if !origin_z_m.is_finite() || !cell_size_z_m.is_finite() || cell_size_z_m <= 0.0 {
            return Err(GridError::InvalidCellSize);
        }
        let l1_coarse_mult = f32::from_bits(read_u32_le(data, 24));
        if !l1_coarse_mult.is_finite() || l1_coarse_mult < 1.0 {
            return Err(GridError::InvalidErrorBound);
        }
        if header.error_mode == ERROR_MODE_ABS
            && !(header.error_bound * l1_coarse_mult * STEP_MULT_L1C).is_finite()
        {
            return Err(GridError::InvalidErrorBound);
        }
        check_volume_caps(
            header.width,
            header.height,
            depth,
            header.tile_cols,
            header.tile_rows,
            brick_cols_z,
        )?;

        Ok(Self {
            depth,
            brick_shift_z,
            vol_flags,
            axis_unit_kind,
            brick_cols_z,
            origin_z_m,
            cell_size_z_m,
            l1_coarse_mult,
            ext_crc32: stored_crc,
        })
    }
}

/// Entry in a 3D frame's brick index table (`24` bytes on wire, Z-major brick order).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BrickIndexEntry {
    pub brick_offset: u64,
    pub l1_len: u32,
    pub l2_len: u32,
    pub l3_len: u32,
    pub brick_crc32: u32,
}

impl BrickIndexEntry {
    pub fn write_to(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.brick_offset.to_le_bytes());
        out.extend_from_slice(&self.l1_len.to_le_bytes());
        out.extend_from_slice(&self.l2_len.to_le_bytes());
        out.extend_from_slice(&self.l3_len.to_le_bytes());
        out.extend_from_slice(&self.brick_crc32.to_le_bytes());
    }
}

/// Axis-aligned 3D region of interest in target `DecodeLevel` coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Roi3D {
    pub x: u32,
    pub y: u32,
    pub z: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

/// Orthogonal 2D slice selector in target `DecodeLevel` coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SliceAxis {
    /// Constant `z` plane (`width x height`).
    Xy { z: u32 },
    /// Constant `y` plane (`width x depth`, row-major `[z * width + x]`).
    Xz { y: u32 },
    /// Constant `x` plane (`height x depth`, row-major `[z * height + y]`).
    Yz { x: u32 },
}

/// Copyable metadata for a decoded 3D volume or 3D ROI.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecodedVolumeMeta {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub frame_idx: u32,
    pub level: DecodeLevel,
    pub origin_xyz: [f64; 3],
    pub cell_size_xyz: [f32; 3],
    pub origin_bottom_left: bool,
    pub origin_z_reversed: bool,
    pub axis_unit_kind: AxisUnitKind,
    pub nodata_bits: Option<u32>,
}

impl DecodedVolumeMeta {
    #[inline]
    pub fn into_volume(self, values: Vec<f32>) -> DecodedVolume {
        DecodedVolume {
            width: self.width,
            height: self.height,
            depth: self.depth,
            frame_idx: self.frame_idx,
            level: self.level,
            origin_xyz: self.origin_xyz,
            cell_size_xyz: self.cell_size_xyz,
            origin_bottom_left: self.origin_bottom_left,
            origin_z_reversed: self.origin_z_reversed,
            axis_unit_kind: self.axis_unit_kind,
            nodata_bits: self.nodata_bits,
            values,
        }
    }
}

/// Decoded 3D volume or ROI buffer with adjusted spatial metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedVolume {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub frame_idx: u32,
    pub level: DecodeLevel,
    pub origin_xyz: [f64; 3],
    pub cell_size_xyz: [f32; 3],
    pub origin_bottom_left: bool,
    pub origin_z_reversed: bool,
    pub axis_unit_kind: AxisUnitKind,
    pub nodata_bits: Option<u32>,
    pub values: Vec<f32>,
}

/// Byte-level breakdown for one frame of a 3D `SGP1` v5 container.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Vol3DFrameLevelSummary {
    pub frame_idx: u32,
    pub frame_kind: u8,
    pub frame_offset: u64,
    pub frame_byte_len: u32,
    pub l1_prefix_end: u64,
    pub brick_table_bytes: u64,
    pub l1_bytes: u64,
    pub l2_bytes: u64,
    pub l3_bytes: u64,
}

#[inline]
fn brick_size_to_shift(size: u32) -> Result<u8, GridError> {
    match size {
        16 => Ok(4),
        32 => Ok(5),
        64 => Ok(6),
        _ => Err(GridError::InvalidTileSize(size)),
    }
}

fn check_volume_caps(
    width: u32,
    height: u32,
    depth: u32,
    tile_cols: u32,
    tile_rows: u32,
    brick_cols_z: u32,
) -> Result<u64, GridError> {
    let voxels = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|v| v.checked_mul(u64::from(depth)))
        .ok_or(GridError::DimensionsOverflow)?;
    if voxels > MAX_VOXELS {
        return Err(GridError::DimensionsOverflow);
    }
    let bricks = u64::from(tile_cols)
        .checked_mul(u64::from(tile_rows))
        .and_then(|v| v.checked_mul(u64::from(brick_cols_z)))
        .ok_or(GridError::InvalidTileTable)?;
    if bricks == 0 || bricks > MAX_BRICKS_PER_FRAME {
        return Err(GridError::InvalidTileTable);
    }
    Ok(voxels)
}

fn validate_volume_spec(spec: &VolumeSpec) -> Result<usize, GridError> {
    if spec.width == 0 || spec.height == 0 || spec.depth < 2 {
        return Err(GridError::InvalidDimensions {
            width: spec.width,
            height: spec.height,
        });
    }
    let voxels = u64::from(spec.width)
        .checked_mul(u64::from(spec.height))
        .and_then(|v| v.checked_mul(u64::from(spec.depth)))
        .ok_or(GridError::DimensionsOverflow)?;
    if voxels > MAX_VOXELS {
        return Err(GridError::DimensionsOverflow);
    }
    for i in 0..3 {
        if !spec.origin_xyz[i].is_finite()
            || !spec.cell_size_xyz[i].is_finite()
            || spec.cell_size_xyz[i] <= 0.0
        {
            return Err(GridError::InvalidCellSize);
        }
    }
    usize::try_from(voxels).map_err(|_| GridError::DimensionsOverflow)
}

fn validate_volume_finiteness(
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
        Some(nd) => {
            if is_lossless {
                // In lossless mode (including Abs(0.0)/Rel(0.0)), every non-finite sample
                // must match `nodata_bits` bit-for-bit so round-trip never canonicalizes NaN payloads.
                if frame.iter().any(|v| !v.is_finite() && v.to_bits() != nd) {
                    return Err(GridError::NonFiniteInput);
                }
            } else {
                let nd_is_nan = f32::from_bits(nd).is_nan();
                for &v in frame {
                    if !v.is_finite() {
                        let is_expected_nd = (nd_is_nan && v.is_nan()) || v.to_bits() == nd;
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

#[inline(always)]
fn abs_f64(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & 0x7FFF_FFFF_FFFF_FFFF)
}

#[inline(always)]
fn round_half_away(x: f64) -> i32 {
    if x >= 0.0 {
        (x + 0.5) as i32
    } else {
        (x - 0.5) as i32
    }
}

/// Pure-`no_std` IEEE-754 round-to-nearest-ties-to-even for `|x| < 2^31`.
#[inline(always)]
fn round_ties_even_f64(x: f64) -> i32 {
    let f = if x >= 0.0 {
        x as i32
    } else {
        let t = x as i32;
        if f64::from(t) > x {
            t - 1
        } else {
            t
        }
    };
    let frac = x - f64::from(f);
    if frac > 0.5 {
        f + 1
    } else if frac < 0.5 {
        f
    } else if (f & 1) != 0 {
        f + 1
    } else {
        f
    }
}

#[inline(always)]
fn scale_eb_down(eb: f32, factor: f64) -> f32 {
    let exact = f64::from(eb) * factor;
    if !exact.is_finite() || exact <= 0.0 {
        return 0.0;
    }
    let mut out = exact as f32;
    if !out.is_finite() {
        out = f32::MAX;
    }
    if f64::from(out) > exact && out > 0.0 {
        out = f32::from_bits(out.to_bits() - 1);
    }
    out
}

#[inline(always)]
fn within_exact_error_bound(target: f32, x_hat: f32, eb: f32) -> bool {
    if !x_hat.is_finite() {
        return false;
    }
    let a = f64::from(target);
    let b = -f64::from(x_hat);
    let s = a + b;
    let v = s - a;
    let e = (a - (s - v)) + (b - v);
    let abs_s = abs_f64(s);
    let eb_f64 = f64::from(eb);
    if abs_s < eb_f64 {
        true
    } else if abs_s > eb_f64 {
        false
    } else if s > 0.0 {
        e <= 0.0
    } else if s < 0.0 {
        e >= 0.0
    } else {
        e == 0.0
    }
}

#[inline(always)]
fn split_count_for(len: usize) -> u16 {
    if len >= RECOIL_SPLIT_THRESHOLD {
        4
    } else {
        0
    }
}

/// Deterministic 3D `NoData` hole fill: fills each Z-slice along X/Y, then fills any
/// all-invalid Z-slices from the nearest valid Z-slice (ties break toward smaller `z`).
fn fill_nodata_3d(values: &mut [f32], w: usize, h: usize, d: usize, mask: &[u8]) {
    let slice_len = w * h;
    let mut slice_valid = vec![false; d];
    let mut any_valid = false;

    for (z, flag) in slice_valid.iter_mut().enumerate() {
        let base = z * slice_len;
        let mut row_valid = vec![false; h];
        let mut z_has_any = false;
        for (y, rflag) in row_valid.iter_mut().enumerate() {
            let rb = base + y * w;
            let mut first = None;
            for x in 0..w {
                let idx = rb + x;
                if (mask[idx >> 3] & (1u8 << (idx & 7))) != 0 {
                    first = Some(x);
                    break;
                }
            }
            let Some(xf) = first else {
                continue;
            };
            *rflag = true;
            z_has_any = true;
            let fv = values[rb + xf];
            values[rb..rb + xf].fill(fv);
            let mut prev = xf;
            for x in (xf + 1)..w {
                let idx = rb + x;
                if (mask[idx >> 3] & (1u8 << (idx & 7))) != 0 {
                    if x > prev + 1 {
                        let mid = prev + (x - prev) / 2;
                        let lv = values[rb + prev];
                        let rv = values[rb + x];
                        values[rb + prev + 1..=rb + mid].fill(lv);
                        values[rb + mid + 1..rb + x].fill(rv);
                    }
                    prev = x;
                }
            }
            let lv = values[rb + prev];
            values[rb + prev + 1..rb + w].fill(lv);
        }
        if !z_has_any {
            continue;
        }
        *flag = true;
        any_valid = true;
        let yf = row_valid.iter().position(|&v| v).unwrap();
        for y in 0..yf {
            values.copy_within(base + yf * w..base + (yf + 1) * w, base + y * w);
        }
        let mut prev_r = yf;
        for (y, &ok) in row_valid.iter().enumerate().skip(yf + 1) {
            if ok {
                if y > prev_r + 1 {
                    let mid = prev_r + (y - prev_r) / 2;
                    for dy in (prev_r + 1)..=mid {
                        values
                            .copy_within(base + prev_r * w..base + (prev_r + 1) * w, base + dy * w);
                    }
                    for dy in (mid + 1)..y {
                        values.copy_within(base + y * w..base + (y + 1) * w, base + dy * w);
                    }
                }
                prev_r = y;
            }
        }
        for y in (prev_r + 1)..h {
            values.copy_within(base + prev_r * w..base + (prev_r + 1) * w, base + y * w);
        }
    }

    if !any_valid {
        values[..slice_len * d].fill(0.0);
        return;
    }

    let zf = slice_valid.iter().position(|&v| v).unwrap();
    for z in 0..zf {
        values.copy_within(zf * slice_len..(zf + 1) * slice_len, z * slice_len);
    }
    let mut prev_z = zf;
    for (z, &ok) in slice_valid.iter().enumerate().skip(zf + 1) {
        if ok {
            if z > prev_z + 1 {
                let mid = prev_z + (z - prev_z) / 2;
                for dz in (prev_z + 1)..=mid {
                    values
                        .copy_within(prev_z * slice_len..(prev_z + 1) * slice_len, dz * slice_len);
                }
                for dz in (mid + 1)..z {
                    values.copy_within(z * slice_len..(z + 1) * slice_len, dz * slice_len);
                }
            }
            prev_z = z;
        }
    }
    for z in (prev_z + 1)..d {
        values.copy_within(prev_z * slice_len..(prev_z + 1) * slice_len, z * slice_len);
    }
}

#[inline(always)]
fn idx3(x: usize, y: usize, z: usize, w: usize, h: usize) -> usize {
    (z * h + y) * w + x
}

#[inline(always)]
fn compute_freeze_mask(w: usize, h: usize, d: usize) -> u8 {
    (u8::from(w < 8)) | (u8::from(h < 8) << 1) | (u8::from(d < 8) << 2)
}

#[inline(always)]
fn pred_lorenzo_3d(buf: &[f32], x: usize, y: usize, z: usize, w: usize, h: usize) -> f32 {
    match (x > 0, y > 0, z > 0) {
        (false, false, false) => 0.0,
        (true, false, false) => buf[idx3(x - 1, y, z, w, h)],
        (false, true, false) => buf[idx3(x, y - 1, z, w, h)],
        (false, false, true) => buf[idx3(x, y, z - 1, w, h)],
        (true, true, false) => {
            buf[idx3(x - 1, y, z, w, h)] + buf[idx3(x, y - 1, z, w, h)]
                - buf[idx3(x - 1, y - 1, z, w, h)]
        }
        (true, false, true) => {
            buf[idx3(x - 1, y, z, w, h)] + buf[idx3(x, y, z - 1, w, h)]
                - buf[idx3(x - 1, y, z - 1, w, h)]
        }
        (false, true, true) => {
            buf[idx3(x, y - 1, z, w, h)] + buf[idx3(x, y, z - 1, w, h)]
                - buf[idx3(x, y - 1, z - 1, w, h)]
        }
        (true, true, true) => {
            buf[idx3(x - 1, y, z, w, h)]
                + buf[idx3(x, y - 1, z, w, h)]
                + buf[idx3(x, y, z - 1, w, h)]
                - buf[idx3(x - 1, y - 1, z, w, h)]
                - buf[idx3(x - 1, y, z - 1, w, h)]
                - buf[idx3(x, y - 1, z - 1, w, h)]
                + buf[idx3(x - 1, y - 1, z - 1, w, h)]
        }
    }
}

/// 1D interpolation between already-reconstructed even knots `(coord - 1)` and `(coord + 1)`
/// along one axis (index `coord` is odd), respecting `pred_id`, `frozen`, and `periodic`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn interp_1d_axis(
    v0: f32,
    v1_opt: Option<f32>,
    vm_opt: Option<f32>,
    vp_opt: Option<f32>,
    pred_id: u8,
    frozen: bool,
) -> (f32, f32) {
    let Some(v1) = v1_opt else {
        return (v0, f32::MAX);
    };
    let grad = abs_f32(v1 - v0);
    if frozen || pred_id == PRED_3D_LINEAR_DIR {
        return ((v0 + v1) * 0.5, grad);
    }
    match (vm_opt, vp_opt) {
        (Some(vm), Some(vp)) => {
            let p = if pred_id == PRED_3D_NATURAL_CUBIC {
                (-3.0 * vm + 23.0 * v0 + 23.0 * v1 - 3.0 * vp) * 0.025
            } else {
                (-vm + 9.0 * v0 + 9.0 * v1 - vp) * 0.0625
            };
            (p, grad)
        }
        (None, Some(vp)) => {
            let p = if pred_id == PRED_3D_NATURAL_CUBIC {
                (13.0 * v0 + 22.0 * v1 - 3.0 * vp) * 0.03125
            } else {
                (3.0 * v0 + 6.0 * v1 - vp) * 0.125
            };
            (p, grad)
        }
        (Some(vm), None) => {
            let p = if pred_id == PRED_3D_NATURAL_CUBIC {
                (13.0 * v1 + 22.0 * v0 - 3.0 * vm) * 0.03125
            } else {
                (3.0 * v1 + 6.0 * v0 - vm) * 0.125
            };
            (p, grad)
        }
        (None, None) => ((v0 + v1) * 0.5, grad),
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn sample_axis_knots(
    grid: &[f32],
    x: usize,
    y: usize,
    z: usize,
    w: usize,
    h: usize,
    d: usize,
    axis: u8,
    periodic: bool,
) -> (f32, Option<f32>, Option<f32>, Option<f32>) {
    let (coord, len, step, base) = match axis {
        0 => (x, w, 1usize, (z * h + y) * w),
        1 => (y, h, w, z * h * w + x),
        _ => (z, d, w * h, y * w + x),
    };
    let get_even = |c: isize| -> Option<f32> {
        if c >= 0 && (c as usize) < len {
            Some(grid[base + (c as usize) * step])
        } else if periodic && len >= 4 && (len & 1) == 0 {
            let wc = c.rem_euclid(len as isize) as usize;
            if (wc & 1) == 0 {
                Some(grid[base + wc * step])
            } else {
                None
            }
        } else {
            None
        }
    };
    let c = coord as isize;
    let v0 = grid[base + (coord - 1) * step];
    let v1 = get_even(c + 1);
    let vm = get_even(c - 3);
    let vp = get_even(c + 3);
    (v0, v1, vm, vp)
}

/// Predict one refinement point `(x, y, z)` strictly from already-reconstructed even-parity
/// neighbors (so all 7 parity classes of `L3` depend ONLY on `L1 + L2`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn predict_refine_point(
    grid: &[f32],
    x: usize,
    y: usize,
    z: usize,
    w: usize,
    h: usize,
    d: usize,
    pred_id: u8,
    freeze_mask: u8,
    periodic: bool,
) -> f32 {
    let ox = (x & 1) != 0;
    let oy = (y & 1) != 0;
    let oz = (z & 1) != 0;

    if pred_id == PRED_3D_LORENZO {
        let mut sum = 0.0f32;
        let mut cnt = 0.0f32;
        for (ax, odd, coord, len) in [(0u8, ox, x, w), (1, oy, y, h), (2, oz, z, d)] {
            if !odd {
                continue;
            }
            let (nx, ny, nz) = match ax {
                0 => (coord - 1, y, z),
                1 => (x, coord - 1, z),
                _ => (x, y, coord - 1),
            };
            sum += grid[idx3(nx, ny, nz, w, h)];
            cnt += 1.0;
            if coord + 1 < len {
                let (px, py, pz) = match ax {
                    0 => (coord + 1, y, z),
                    1 => (x, coord + 1, z),
                    _ => (x, y, coord + 1),
                };
                sum += grid[idx3(px, py, pz, w, h)];
                cnt += 1.0;
            }
        }
        return if cnt > 0.0 { sum / cnt } else { 0.0 };
    }

    // For a single odd axis (edge), interpolate directly along that axis.
    let parity_count = u8::from(ox) + u8::from(oy) + u8::from(oz);
    if parity_count == 1 {
        let ax = if ox {
            0
        } else if oy {
            1
        } else {
            2
        };
        let (v0, v1, vm, vp) = sample_axis_knots(grid, x, y, z, w, h, d, ax, periodic);
        return interp_1d_axis(v0, v1, vm, vp, pred_id, (freeze_mask & (1 << ax)) != 0).0;
    }

    // For face centers (2 odd) and body centers (3 odd), sample strictly from the
    // available lower-parity neighbors:
    // - Face (ox, oy): read from the 4 surrounding even corners (x±1, y±1, z)
    //   so there are ZERO dependencies among L3 sub-lattices.
    if ox && oy && !oz {
        // 4 corners in XY plane (guaranteed even, already reconstructed in L1+L2!)
        let c00 = grid[idx3(x - 1, y - 1, z, w, h)];
        let c10 = if x + 1 < w {
            Some(grid[idx3(x + 1, y - 1, z, w, h)])
        } else {
            None
        };
        let c01 = if y + 1 < h {
            Some(grid[idx3(x - 1, y + 1, z, w, h)])
        } else {
            None
        };
        let c11 = if x + 1 < w && y + 1 < h {
            Some(grid[idx3(x + 1, y + 1, z, w, h)])
        } else {
            None
        };
        if let (Some(a10), Some(a01), Some(a11)) = (c10, c01, c11) {
            let g_d1 = abs_f32(a11 - c00);
            let g_d2 = abs_f32(a10 - a01);
            let mut best_pred = if g_d1 < g_d2 {
                (c00 + a11) * 0.5
            } else {
                (a10 + a01) * 0.5
            };
            if (freeze_mask & 1) == 0 && (freeze_mask & 2) == 0 && pred_id != PRED_3D_LINEAR_DIR {
                let sep = 0.25 * (c00 + a10 + a01 + a11);
                if abs_f32(g_d1 - g_d2) < 0.25 * g_d1.min(g_d2).max(1e-6) {
                    best_pred = sep;
                }
            }
            return best_pred;
        }
        return match (c10, c01) {
            (Some(a), None) => (c00 + a) * 0.5,
            (None, Some(b)) => (c00 + b) * 0.5,
            _ => c00,
        };
    }

    if ox && !oy && oz {
        let c00 = grid[idx3(x - 1, y, z - 1, w, h)];
        let c10 = if x + 1 < w {
            Some(grid[idx3(x + 1, y, z - 1, w, h)])
        } else {
            None
        };
        let c01 = if z + 1 < d {
            Some(grid[idx3(x - 1, y, z + 1, w, h)])
        } else {
            None
        };
        let c11 = if x + 1 < w && z + 1 < d {
            Some(grid[idx3(x + 1, y, z + 1, w, h)])
        } else {
            None
        };
        if let (Some(a10), Some(a01), Some(a11)) = (c10, c01, c11) {
            let g_d1 = abs_f32(a11 - c00);
            let g_d2 = abs_f32(a10 - a01);
            let mut best_pred = if g_d1 < g_d2 {
                (c00 + a11) * 0.5
            } else {
                (a10 + a01) * 0.5
            };
            if (freeze_mask & 1) == 0
                && (freeze_mask & 4) == 0
                && pred_id != PRED_3D_LINEAR_DIR
                && abs_f32(g_d1 - g_d2) < 0.25 * g_d1.min(g_d2).max(1e-6)
            {
                best_pred = 0.25 * (c00 + a10 + a01 + a11);
            }
            return best_pred;
        }
        return match (c10, c01) {
            (Some(a), None) => (c00 + a) * 0.5,
            (None, Some(b)) => (c00 + b) * 0.5,
            _ => c00,
        };
    }

    if !ox && oy && oz {
        let c00 = grid[idx3(x, y - 1, z - 1, w, h)];
        let c10 = if y + 1 < h {
            Some(grid[idx3(x, y + 1, z - 1, w, h)])
        } else {
            None
        };
        let c01 = if z + 1 < d {
            Some(grid[idx3(x, y - 1, z + 1, w, h)])
        } else {
            None
        };
        let c11 = if y + 1 < h && z + 1 < d {
            Some(grid[idx3(x, y + 1, z + 1, w, h)])
        } else {
            None
        };
        if let (Some(a10), Some(a01), Some(a11)) = (c10, c01, c11) {
            let g_d1 = abs_f32(a11 - c00);
            let g_d2 = abs_f32(a10 - a01);
            let mut best_pred = if g_d1 < g_d2 {
                (c00 + a11) * 0.5
            } else {
                (a10 + a01) * 0.5
            };
            if (freeze_mask & 2) == 0
                && (freeze_mask & 4) == 0
                && pred_id != PRED_3D_LINEAR_DIR
                && abs_f32(g_d1 - g_d2) < 0.25 * g_d1.min(g_d2).max(1e-6)
            {
                best_pred = 0.25 * (c00 + a10 + a01 + a11);
            }
            return best_pred;
        }
        return match (c10, c01) {
            (Some(a), None) => (c00 + a) * 0.5,
            (None, Some(b)) => (c00 + b) * 0.5,
            _ => c00,
        };
    }

    // Body center (ox && oy && oz): average over available 8 even cube corners.
    let mut sum = 0.0f32;
    let mut cnt = 0.0f32;
    let x_hi = usize::from(x + 1 < w);
    let y_hi = usize::from(y + 1 < h);
    let z_hi = usize::from(z + 1 < d);
    for dz in 0..=z_hi {
        for dy in 0..=y_hi {
            for dx in 0..=x_hi {
                let cx = if dx == 0 { x - 1 } else { x + 1 };
                let cy = if dy == 0 { y - 1 } else { y + 1 };
                let cz = if dz == 0 { z - 1 } else { z + 1 };
                sum += grid[idx3(cx, cy, cz, w, h)];
                cnt += 1.0;
            }
        }
    }
    if cnt > 0.0 {
        sum / cnt
    } else {
        0.0
    }
}

/// Evaluate the 4 predictors on a deterministic sample subset of the brick to pick the
/// lowest-MAE predictor when `VOL_FLAG_HPEZ_AUTOTUNE` is set.
fn autotune_predictor(
    brick: &[f32],
    w: usize,
    h: usize,
    d: usize,
    freeze_mask: u8,
    periodic: bool,
) -> u8 {
    let mut mae = [0.0f64; 4];
    let step_z = (d / 4).max(1);
    let step_y = (h / 4).max(1);
    let step_x = (w / 4).max(1);
    let mut z = 1usize;
    while z < d {
        let mut y = 0usize;
        while y < h {
            let mut x = 1usize;
            while x < w {
                if (x & 1) != 0 && (y & 1) == 0 && (z & 1) == 0 {
                    let actual = f64::from(brick[idx3(x, y, z, w, h)]);
                    for pid in 0..4u8 {
                        let p = predict_refine_point(
                            brick,
                            x,
                            y,
                            z,
                            w,
                            h,
                            d,
                            pid,
                            freeze_mask,
                            periodic,
                        );
                        mae[pid as usize] += abs_f64(actual - f64::from(p));
                    }
                }
                x += step_x * 2;
            }
            y += step_y * 2;
        }
        z += step_z * 2;
    }
    let mut best = PRED_3D_CUBIC_DIR;
    let mut best_err = mae[0];
    for pid in 1..4u8 {
        if mae[pid as usize] < best_err {
            best_err = mae[pid as usize];
            best = pid;
        }
    }
    best
}

struct Quant3D {
    syms: Vec<u8>,
    ext_q: Vec<i16>,
    outliers: Vec<u32>,
    non_zero: i32,
    finite_nd_bits: u32,
    bias_neutral: bool,
}

impl Quant3D {
    fn new(cap: usize, finite_nd_bits: u32, bias_neutral: bool) -> Self {
        Self {
            syms: Vec::with_capacity(cap),
            ext_q: Vec::new(),
            outliers: Vec::new(),
            non_zero: 0,
            finite_nd_bits,
            bias_neutral,
        }
    }

    #[inline(always)]
    fn push(&mut self, target: f32, base: f32, pred_delta: f32, eb: f32, step: f32) -> (f32, f32) {
        let total_pred = base + pred_delta;
        let target_is_nd = target.to_bits() == self.finite_nd_bits;
        if eb > 0.0 && total_pred.is_finite() {
            let diff = f64::from(target) - f64::from(total_pred);
            let qf = diff / f64::from(step);
            if abs_f64(qf) < (QUANT_RADIUS as f64) - 0.5 {
                // Protect exact-zero bin under bias-neutral mode when target lies within eb of zero prediction.
                if self.bias_neutral
                    && pred_delta == 0.0
                    && base == 0.0
                    && within_exact_error_bound(target, 0.0, eb)
                    && (0.0f32.to_bits() != self.finite_nd_bits || target_is_nd)
                {
                    self.syms.push(SYM_CENTER as u8);
                    return (0.0, 0.0);
                }
                let q = if self.bias_neutral {
                    round_ties_even_f64(qf)
                } else {
                    round_half_away(qf)
                };
                for cand in [
                    q,
                    if f64::from(base + pred_delta + (q as f32) * step) > f64::from(target) {
                        q - 1
                    } else {
                        q + 1
                    },
                ] {
                    if cand > -QUANT_RADIUS && cand < QUANT_RADIUS {
                        let dh = pred_delta + (cand as f32) * step;
                        let xh = base + dh;
                        if within_exact_error_bound(target, xh, eb)
                            && (xh.to_bits() != self.finite_nd_bits || target_is_nd)
                        {
                            self.non_zero |= cand;
                            if (-127..=126).contains(&cand) {
                                self.syms.push((cand + SYM_CENTER) as u8);
                            } else {
                                self.syms.push(SYM_EXT_Q);
                                self.ext_q.push(cand as i16);
                            }
                            return (dh, xh);
                        }
                    }
                }
            }
        }
        self.non_zero = 1;
        self.syms.push(SYM_OUTLIER);
        self.outliers.push(target.to_bits());
        (target - base, target)
    }

    fn write_to(
        &self,
        out: &mut Vec<u8>,
        extra_flags: u8,
        pred_meta: u8,
        prefix: &[u8],
        rans_enc: &mut RansEncScratch,
    ) -> Result<(), GridError> {
        let all_zero = self.non_zero == 0 && self.ext_q.is_empty() && self.outliers.is_empty();
        let mut flags = extra_flags;
        if !self.ext_q.is_empty() {
            flags |= SUB_HAS_EXT_Q;
        }
        if !self.outliers.is_empty() {
            flags |= SUB_HAS_OUTLIERS;
        }
        if all_zero {
            flags |= SUB_ALL_ZERO_Q;
        }
        out.push(flags);
        out.push(pred_meta);
        out.extend_from_slice(prefix);

        let mut tmp = Vec::new();
        if !all_zero && !self.syms.is_empty() {
            encode_rans_with_scratch(
                &self.syms,
                split_count_for(self.syms.len()),
                rans_enc,
                &mut tmp,
            )?;
            out.extend_from_slice(&(tmp.len() as u32).to_le_bytes());
            out.extend_from_slice(&tmp);
        }

        if !self.ext_q.is_empty() {
            out.extend_from_slice(&(self.ext_q.len() as u32).to_le_bytes());
            let raw_bytes = self.ext_q.len() * 2;
            if self.ext_q.len() >= 8 {
                let mut lo = Vec::with_capacity(self.ext_q.len());
                let mut hi = Vec::with_capacity(self.ext_q.len());
                for &q in &self.ext_q {
                    let zz = ((q << 1) ^ (q >> 15)) as u16;
                    lo.push(zz as u8);
                    hi.push((zz >> 8) as u8);
                }
                let mut lo_enc = Vec::new();
                let mut hi_enc = Vec::new();
                encode_rans_with_scratch(&lo, 0, rans_enc, &mut lo_enc)?;
                encode_rans_with_scratch(&hi, 0, rans_enc, &mut hi_enc)?;
                if lo_enc.len() + hi_enc.len() + 8 < raw_bytes {
                    out.push(EXT_MODE_RANS);
                    out.extend_from_slice(&(lo_enc.len() as u32).to_le_bytes());
                    out.extend_from_slice(&lo_enc);
                    out.extend_from_slice(&(hi_enc.len() as u32).to_le_bytes());
                    out.extend_from_slice(&hi_enc);
                } else {
                    out.push(EXT_MODE_RAW);
                    for &q in &self.ext_q {
                        out.extend_from_slice(&q.to_le_bytes());
                    }
                }
            } else {
                out.push(EXT_MODE_RAW);
                for &q in &self.ext_q {
                    out.extend_from_slice(&q.to_le_bytes());
                }
            }
        }

        if !self.outliers.is_empty() {
            out.extend_from_slice(&(self.outliers.len() as u32).to_le_bytes());
            for &bits in &self.outliers {
                out.extend_from_slice(&bits.to_le_bytes());
            }
        }
        Ok(())
    }
}

struct DecodedQuant3D {
    syms: Vec<u8>,
    ext_q: Vec<i16>,
    outliers: Vec<u32>,
    sym_idx: usize,
    ext_idx: usize,
    out_idx: usize,
    all_zero: bool,
}

impl DecodedQuant3D {
    fn parse<R: RansDecoder>(
        data: &[u8],
        cursor: &mut usize,
        flags: u8,
        expected_syms: usize,
        exact: bool,
        rans_dec: &mut RansScratch,
    ) -> Result<Self, GridError> {
        let all_zero = (flags & SUB_ALL_ZERO_Q) != 0;
        let mut syms = Vec::new();
        let mut ext_q = Vec::new();
        let mut outliers = Vec::new();

        if !all_zero && expected_syms > 0 {
            let sym_len = read_u32_checked(data, cursor)? as usize;
            let sym_slice = read_slice_checked(data, cursor, sym_len)?;
            syms.resize(expected_syms, 0);
            R::decode_u8_into_slice(sym_slice, &mut syms, rans_dec)?;
        }

        if (flags & SUB_HAS_EXT_Q) != 0 {
            let cnt = read_u32_checked(data, cursor)? as usize;
            if cnt > expected_syms {
                return Err(GridError::CorruptTilePayload(
                    "3D ext_q count exceeds symbols",
                ));
            }
            let mode = read_u8_checked(data, cursor)?;
            match mode {
                EXT_MODE_RAW => {
                    let bytes = read_slice_checked(data, cursor, cnt * 2)?;
                    ext_q.reserve(cnt);
                    for c in bytes.chunks_exact(2) {
                        ext_q.push(i16::from_le_bytes([c[0], c[1]]));
                    }
                }
                EXT_MODE_RANS => {
                    let lo_len = read_u32_checked(data, cursor)? as usize;
                    let lo_slice = read_slice_checked(data, cursor, lo_len)?;
                    let hi_len = read_u32_checked(data, cursor)? as usize;
                    let hi_slice = read_slice_checked(data, cursor, hi_len)?;
                    let mut lo = vec![0u8; cnt];
                    let mut hi = vec![0u8; cnt];
                    R::decode_u8_into_slice(lo_slice, &mut lo, rans_dec)?;
                    R::decode_u8_into_slice(hi_slice, &mut hi, rans_dec)?;
                    ext_q.reserve(cnt);
                    for i in 0..cnt {
                        let zz = u16::from_le_bytes([lo[i], hi[i]]);
                        ext_q.push(((zz >> 1) as i16) ^ -((zz & 1) as i16));
                    }
                }
                _ => return Err(GridError::CorruptTilePayload("invalid 3D ext_q mode")),
            }
        }

        if (flags & SUB_HAS_OUTLIERS) != 0 {
            let cnt = read_u32_checked(data, cursor)? as usize;
            if cnt > expected_syms {
                return Err(GridError::CorruptTilePayload(
                    "3D outlier count exceeds symbols",
                ));
            }
            let bytes = read_slice_checked(data, cursor, cnt * 4)?;
            outliers.reserve(cnt);
            for c in bytes.chunks_exact(4) {
                outliers.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
        }

        if exact && *cursor != data.len() {
            return Err(GridError::CorruptTilePayload(
                "trailing bytes in 3D brick level",
            ));
        }
        Ok(Self {
            syms,
            ext_q,
            outliers,
            sym_idx: 0,
            ext_idx: 0,
            out_idx: 0,
            all_zero,
        })
    }

    #[inline(always)]
    fn next(&mut self, base: f32, pred_delta: f32, step: f32) -> Result<(f32, f32), GridError> {
        if self.all_zero {
            return Ok((pred_delta, base + pred_delta));
        }
        if self.sym_idx >= self.syms.len() {
            return Err(GridError::CorruptTilePayload("3D symbol underflow"));
        }
        let s = self.syms[self.sym_idx];
        self.sym_idx += 1;
        if s == SYM_OUTLIER {
            if self.out_idx >= self.outliers.len() {
                return Err(GridError::CorruptTilePayload("3D outlier underflow"));
            }
            let val = f32::from_bits(self.outliers[self.out_idx]);
            self.out_idx += 1;
            Ok((val - base, val))
        } else if s == SYM_EXT_Q {
            if self.ext_idx >= self.ext_q.len() {
                return Err(GridError::CorruptTilePayload("3D ext_q underflow"));
            }
            let q = i32::from(self.ext_q[self.ext_idx]);
            self.ext_idx += 1;
            let dh = pred_delta + (q as f32) * step;
            Ok((dh, base + dh))
        } else {
            let q = i32::from(s) - SYM_CENTER;
            let dh = pred_delta + (q as f32) * step;
            Ok((dh, base + dh))
        }
    }

    fn finish(self) -> Result<(), GridError> {
        if !self.all_zero && self.sym_idx != self.syms.len() {
            return Err(GridError::CorruptTilePayload("unconsumed 3D symbols"));
        }
        if self.ext_idx != self.ext_q.len() || self.out_idx != self.outliers.len() {
            return Err(GridError::CorruptTilePayload(
                "unconsumed 3D side-stream entries",
            ));
        }
        Ok(())
    }
}

fn encode_xor_planes(
    xors: &[u32],
    out: &mut Vec<u8>,
    rans_enc: &mut RansEncScratch,
) -> Result<(), GridError> {
    let n = xors.len();
    let mut planes = [
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
    ];
    for &x in xors {
        let b = x.to_le_bytes();
        planes[0].push(b[0]);
        planes[1].push(b[1]);
        planes[2].push(b[2]);
        planes[3].push(b[3]);
    }
    let splits = split_count_for(n);
    let mut tmp = Vec::new();
    for p in &planes {
        tmp.clear();
        encode_rans_with_scratch(p, splits, rans_enc, &mut tmp)?;
        out.extend_from_slice(&(tmp.len() as u32).to_le_bytes());
        out.extend_from_slice(&tmp);
    }
    Ok(())
}

fn decode_xor_planes<R: RansDecoder>(
    data: &[u8],
    cursor: &mut usize,
    count: usize,
    rans_dec: &mut RansScratch,
) -> Result<Vec<u32>, GridError> {
    let mut p0 = vec![0u8; count];
    let mut p1 = vec![0u8; count];
    let mut p2 = vec![0u8; count];
    let mut p3 = vec![0u8; count];
    for dst in [&mut p0, &mut p1, &mut p2, &mut p3] {
        let len = read_u32_checked(data, cursor)? as usize;
        let slice = read_slice_checked(data, cursor, len)?;
        if count > 0 {
            R::decode_u8_into_slice(slice, dst, rans_dec)?;
        }
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        out.push(u32::from_le_bytes([p0[i], p1[i], p2[i], p3[i]]));
    }
    Ok(out)
}

struct EncodedBrickLevels {
    l1: Vec<u8>,
    l2: Vec<u8>,
    l3: Vec<u8>,
}

struct BrickReconState {
    l1_coarse: Vec<f32>,
    full: Vec<f32>,
}

#[derive(Clone, Copy)]
struct BrickLevelDims {
    bw: usize,
    bh: usize,
    bd: usize,
    l2_w: usize,
    l2_h: usize,
    l2_d: usize,
    l1_w: usize,
    l1_h: usize,
    l1_d: usize,
}

impl BrickLevelDims {
    const fn new(bw: usize, bh: usize, bd: usize) -> Self {
        let l2_w = bw.div_ceil(2);
        let l2_h = bh.div_ceil(2);
        let l2_d = bd.div_ceil(2);
        let l1_w = l2_w.div_ceil(2);
        let l1_h = l2_h.div_ceil(2);
        let l1_d = l2_d.div_ceil(2);
        Self {
            bw,
            bh,
            bd,
            l2_w,
            l2_h,
            l2_d,
            l1_w,
            l1_h,
            l1_d,
        }
    }
}

/// Canonical visiting order for the 7 non-even parity sub-lattices inside a 2x-refined grid.
const PARITY_ORDER: [(usize, usize, usize); 7] = [
    (1, 0, 0),
    (0, 1, 0),
    (0, 0, 1),
    (1, 1, 0),
    (1, 0, 1),
    (0, 1, 1),
    (1, 1, 1),
];

#[allow(clippy::too_many_arguments)]
fn encode_brick(
    brick_in: &[f32],
    prev_state: Option<&BrickReconState>,
    nodata_bits: Option<u32>,
    dims: BrickLevelDims,
    is_lossless: bool,
    effective_eb: f32,
    write_effective_eb: bool,
    ext_vol_flags: u8,
    l1_coarse_mult: f32,
    need_recon_state: bool,
) -> Result<(EncodedBrickLevels, Option<BrickReconState>), GridError> {
    let total = dims.bw * dims.bh * dims.bd;
    let mut filled = brick_in[..total].to_vec();
    let mut mask_buf = Vec::new();
    let has_mask = if let Some(nd_bits) = nodata_bits {
        let any = extract_nodata_mask_into(&filled, Some(nd_bits), &mut mask_buf);
        if any {
            fill_nodata_3d(&mut filled, dims.bw, dims.bh, dims.bd, &mask_buf);
            true
        } else {
            false
        }
    } else {
        false
    };
    let finite_nd_bits = encode_finite_nodata_bits(nodata_bits);
    let periodic = (ext_vol_flags & VOL_FLAG_PERIODIC_XYZ) != 0;
    let bias_neutral = (ext_vol_flags & VOL_FLAG_BIAS_NEUTRAL_QUANT) != 0;
    let freeze_mask = compute_freeze_mask(dims.bw, dims.bh, dims.bd);
    let pred_id = if !is_lossless && (ext_vol_flags & VOL_FLAG_HPEZ_AUTOTUNE) != 0 {
        autotune_predictor(&filled, dims.bw, dims.bh, dims.bd, freeze_mask, periodic)
    } else {
        PRED_3D_CUBIC_DIR
    };
    let pred_meta = (pred_id & 0x03) | ((freeze_mask & 0x07) << 2);

    let mut rans_enc = RansEncScratch::new();
    let mut l1_prefix = Vec::new();
    let mut l1_extra_flags = 0u8;
    if has_mask {
        l1_extra_flags |= SUB_HAS_NODATA;
        let mut enc_mask = Vec::new();
        encode_bitmask_with_scratch(&mask_buf, total, &mut rans_enc, &mut enc_mask)?;
        l1_prefix.extend_from_slice(&(enc_mask.len() as u32).to_le_bytes());
        l1_prefix.extend_from_slice(&enc_mask);
    }
    if !is_lossless && write_effective_eb {
        l1_extra_flags |= SUB_HAS_EFFECTIVE_EB;
        l1_prefix.extend_from_slice(&effective_eb.to_le_bytes());
    }

    let l1_len = dims.l1_w * dims.l1_h * dims.l1_d;
    let l2_len = dims.l2_w * dims.l2_h * dims.l2_d;

    if is_lossless {
        let mut l1_xors = Vec::with_capacity(l1_len);
        let mut l1_delta = vec![0.0f32; l1_len];
        for z in 0..dims.l1_d {
            for y in 0..dims.l1_h {
                for x in 0..dims.l1_w {
                    let target = filled[idx3(x * 4, y * 4, z * 4, dims.bw, dims.bh)];
                    let base = prev_state
                        .map(|p| p.full[idx3(x * 4, y * 4, z * 4, dims.bw, dims.bh)])
                        .unwrap_or(0.0);
                    let p_delta = pred_lorenzo_3d(&l1_delta, x, y, z, dims.l1_w, dims.l1_h);
                    let pred = if prev_state.is_some() {
                        base + p_delta
                    } else {
                        p_delta
                    };
                    let actual_d = target - base;
                    l1_delta[idx3(x, y, z, dims.l1_w, dims.l1_h)] = actual_d;
                    l1_xors.push(target.to_bits() ^ canonical_pred_bits(pred));
                }
            }
        }
        let mut l1 = Vec::new();
        l1.push(l1_extra_flags);
        l1.push(pred_meta);
        l1.extend_from_slice(&l1_prefix);
        encode_xor_planes(&l1_xors, &mut l1, &mut rans_enc)?;

        // L2 lossless: copy refined A points (already exact!) into L2 delta grid, code 7 sub-lattices
        let mut l2_grid = vec![0.0f32; l2_len];
        for z in 0..dims.l1_d {
            for y in 0..dims.l1_h {
                for x in 0..dims.l1_w {
                    l2_grid[idx3(x * 2, y * 2, z * 2, dims.l2_w, dims.l2_h)] = filled
                        [idx3(x * 4, y * 4, z * 4, dims.bw, dims.bh)]
                        - prev_state
                            .map(|p| p.full[idx3(x * 4, y * 4, z * 4, dims.bw, dims.bh)])
                            .unwrap_or(0.0);
                }
            }
        }
        let mut l2_xors = Vec::with_capacity(l2_len - l1_len);
        for &(px, py, pz) in &PARITY_ORDER {
            let mut z = pz;
            while z < dims.l2_d {
                let mut y = py;
                while y < dims.l2_h {
                    let mut x = px;
                    while x < dims.l2_w {
                        let target = filled[idx3(x * 2, y * 2, z * 2, dims.bw, dims.bh)];
                        let base = prev_state
                            .map(|p| p.full[idx3(x * 2, y * 2, z * 2, dims.bw, dims.bh)])
                            .unwrap_or(0.0);
                        let p_delta = predict_refine_point(
                            &l2_grid,
                            x,
                            y,
                            z,
                            dims.l2_w,
                            dims.l2_h,
                            dims.l2_d,
                            pred_id,
                            freeze_mask,
                            periodic,
                        );
                        let pred = if prev_state.is_some() {
                            base + p_delta
                        } else {
                            p_delta
                        };
                        l2_grid[idx3(x, y, z, dims.l2_w, dims.l2_h)] = target - base;
                        l2_xors.push(target.to_bits() ^ canonical_pred_bits(pred));
                        x += 2;
                    }
                    y += 2;
                }
                z += 2;
            }
        }
        let mut l2 = vec![0u8, pred_meta];
        encode_xor_planes(&l2_xors, &mut l2, &mut rans_enc)?;

        // L3 lossless: 7 stride-1 sub-lattices depending strictly on L1 + L2
        let mut l3_grid = vec![0.0f32; total];
        for z in 0..dims.l2_d {
            for y in 0..dims.l2_h {
                for x in 0..dims.l2_w {
                    l3_grid[idx3(x * 2, y * 2, z * 2, dims.bw, dims.bh)] =
                        l2_grid[idx3(x, y, z, dims.l2_w, dims.l2_h)];
                }
            }
        }
        let mut l3_xors = Vec::with_capacity(total - l2_len);
        for &(px, py, pz) in &PARITY_ORDER {
            let mut z = pz;
            while z < dims.bd {
                let mut y = py;
                while y < dims.bh {
                    let mut x = px;
                    while x < dims.bw {
                        let target = filled[idx3(x, y, z, dims.bw, dims.bh)];
                        let base = prev_state
                            .map(|p| p.full[idx3(x, y, z, dims.bw, dims.bh)])
                            .unwrap_or(0.0);
                        let p_delta = predict_refine_point(
                            &l3_grid,
                            x,
                            y,
                            z,
                            dims.bw,
                            dims.bh,
                            dims.bd,
                            pred_id,
                            freeze_mask,
                            periodic,
                        );
                        let pred = if prev_state.is_some() {
                            base + p_delta
                        } else {
                            p_delta
                        };
                        l3_xors.push(target.to_bits() ^ canonical_pred_bits(pred));
                        x += 2;
                    }
                    y += 2;
                }
                z += 2;
            }
        }
        let mut l3 = vec![0u8, pred_meta];
        encode_xor_planes(&l3_xors, &mut l3, &mut rans_enc)?;

        let state = need_recon_state.then_some(BrickReconState {
            l1_coarse: Vec::new(),
            full: filled,
        });
        return Ok((EncodedBrickLevels { l1, l2, l3 }, state));
    }

    // Lossy 3-level 3D STZ
    let eb_l1c = effective_eb * l1_coarse_mult;
    let eb_l1f = scale_eb_down(effective_eb, 0.5);
    let eb_l2 = scale_eb_down(effective_eb, 0.75);
    let eb_l3 = effective_eb;
    let step_l1c = eb_l1c * STEP_MULT_L1C;
    if !eb_l1c.is_finite() || !step_l1c.is_finite() {
        return Err(GridError::InvalidErrorBound);
    }
    let step_l1f = eb_l1f * STEP_MULT_L1F;
    let step_l2 = eb_l2 * STEP_MULT_L2;
    let step_l3 = eb_l3 * STEP_MULT_L3;

    // Level 1: coarse A lattice
    let mut l1c_delta = vec![0.0f32; l1_len];
    let mut l1c_recon = vec![0.0f32; l1_len];
    let mut q1 = Quant3D::new(l1_len, finite_nd_bits, bias_neutral);
    for z in 0..dims.l1_d {
        for y in 0..dims.l1_h {
            for x in 0..dims.l1_w {
                let target = filled[idx3(x * 4, y * 4, z * 4, dims.bw, dims.bh)];
                let base = prev_state
                    .map(|p| p.l1_coarse[idx3(x, y, z, dims.l1_w, dims.l1_h)])
                    .unwrap_or(0.0);
                let pred_d = pred_lorenzo_3d(&l1c_delta, x, y, z, dims.l1_w, dims.l1_h);
                let (dh, xh) = q1.push(target, base, pred_d, eb_l1c, step_l1c);
                let li = idx3(x, y, z, dims.l1_w, dims.l1_h);
                l1c_delta[li] = dh;
                l1c_recon[li] = xh;
            }
        }
    }
    let mut l1 = Vec::new();
    q1.write_to(
        &mut l1,
        l1_extra_flags,
        pred_meta,
        &l1_prefix,
        &mut rans_enc,
    )?;

    // Level 2: refine A points from coarse preview to 0.5*eb, then encode 7 stride-2 sub-lattices
    let mut l2_delta = vec![0.0f32; l2_len];
    let mut l2_recon = vec![0.0f32; l2_len];
    let mut q2 = Quant3D::new(l2_len, finite_nd_bits, bias_neutral);
    for z in 0..dims.l1_d {
        for y in 0..dims.l1_h {
            for x in 0..dims.l1_w {
                let li = idx3(x, y, z, dims.l1_w, dims.l1_h);
                let target = filled[idx3(x * 4, y * 4, z * 4, dims.bw, dims.bh)];
                let (base, pred_d) = match prev_state {
                    Some(p) => (
                        p.full[idx3(x * 4, y * 4, z * 4, dims.bw, dims.bh)],
                        l1c_recon[li] - p.full[idx3(x * 4, y * 4, z * 4, dims.bw, dims.bh)],
                    ),
                    None => (0.0, l1c_recon[li]),
                };
                let (dh, xh) = q2.push(target, base, pred_d, eb_l1f, step_l1f);
                let l2i = idx3(x * 2, y * 2, z * 2, dims.l2_w, dims.l2_h);
                l2_delta[l2i] = dh;
                l2_recon[l2i] = xh;
            }
        }
    }
    for &(px, py, pz) in &PARITY_ORDER {
        let mut z = pz;
        while z < dims.l2_d {
            let mut y = py;
            while y < dims.l2_h {
                let mut x = px;
                while x < dims.l2_w {
                    let target = filled[idx3(x * 2, y * 2, z * 2, dims.bw, dims.bh)];
                    let base = prev_state
                        .map(|p| p.full[idx3(x * 2, y * 2, z * 2, dims.bw, dims.bh)])
                        .unwrap_or(0.0);
                    let pred_d = predict_refine_point(
                        &l2_delta,
                        x,
                        y,
                        z,
                        dims.l2_w,
                        dims.l2_h,
                        dims.l2_d,
                        pred_id,
                        freeze_mask,
                        periodic,
                    );
                    let (dh, xh) = q2.push(target, base, pred_d, eb_l2, step_l2);
                    let l2i = idx3(x, y, z, dims.l2_w, dims.l2_h);
                    l2_delta[l2i] = dh;
                    l2_recon[l2i] = xh;
                    x += 2;
                }
                y += 2;
            }
            z += 2;
        }
    }
    let mut l2 = Vec::new();
    q2.write_to(&mut l2, 0, pred_meta, &[], &mut rans_enc)?;

    // Level 3: scatter reconstructed L2 into even slots, predict 7 stride-1 sub-lattices strictly from L1+L2
    let mut l3_delta = vec![0.0f32; total];
    let mut l3_recon = if need_recon_state {
        vec![0.0f32; total]
    } else {
        Vec::new()
    };
    for z in 0..dims.l2_d {
        for y in 0..dims.l2_h {
            for x in 0..dims.l2_w {
                let l2i = idx3(x, y, z, dims.l2_w, dims.l2_h);
                let l3i = idx3(x * 2, y * 2, z * 2, dims.bw, dims.bh);
                l3_delta[l3i] = l2_delta[l2i];
                if need_recon_state {
                    l3_recon[l3i] = l2_recon[l2i];
                }
            }
        }
    }
    let mut q3 = Quant3D::new(total - l2_len, finite_nd_bits, bias_neutral);
    for &(px, py, pz) in &PARITY_ORDER {
        let mut z = pz;
        while z < dims.bd {
            let mut y = py;
            while y < dims.bh {
                let mut x = px;
                while x < dims.bw {
                    let target = filled[idx3(x, y, z, dims.bw, dims.bh)];
                    let base = prev_state
                        .map(|p| p.full[idx3(x, y, z, dims.bw, dims.bh)])
                        .unwrap_or(0.0);
                    let pred_d = predict_refine_point(
                        &l3_delta,
                        x,
                        y,
                        z,
                        dims.bw,
                        dims.bh,
                        dims.bd,
                        pred_id,
                        freeze_mask,
                        periodic,
                    );
                    let (_dh, xh) = q3.push(target, base, pred_d, eb_l3, step_l3);
                    if need_recon_state {
                        l3_recon[idx3(x, y, z, dims.bw, dims.bh)] = xh;
                    }
                    x += 2;
                }
                y += 2;
            }
            z += 2;
        }
    }
    let mut l3 = Vec::new();
    q3.write_to(&mut l3, 0, pred_meta, &[], &mut rans_enc)?;

    let state = need_recon_state.then_some(BrickReconState {
        l1_coarse: l1c_recon,
        full: l3_recon,
    });
    Ok((EncodedBrickLevels { l1, l2, l3 }, state))
}

struct DecodedBrickLevel {
    vals: Vec<f32>,
    mask: Option<Vec<u8>>,
    l1_coarse: Vec<f32>,
}

struct DecodedBrickItem {
    coord: (usize, usize, usize),
    dims: BrickLevelDims,
    vals: Vec<f32>,
    mask: Option<Vec<u8>>,
}

#[allow(clippy::too_many_arguments)]
fn decode_brick_level<R: RansDecoder>(
    l1_slice: &[u8],
    l2_slice: &[u8],
    l3_slice: &[u8],
    prev_state: Option<&BrickReconState>,
    dims: BrickLevelDims,
    is_lossless: bool,
    header_eb: f32,
    expect_effective_eb: bool,
    l1_coarse_mult: f32,
    periodic: bool,
    target_level: u8,
    rans_dec: &mut RansScratch,
) -> Result<DecodedBrickLevel, GridError> {
    let total = dims.bw * dims.bh * dims.bd;
    let l1_len = dims.l1_w * dims.l1_h * dims.l1_d;
    let l2_len = dims.l2_w * dims.l2_h * dims.l2_d;

    let mut cur1 = 0usize;
    let f1 = read_u8_checked(l1_slice, &mut cur1)?;
    let _pm1 = read_u8_checked(l1_slice, &mut cur1)?;
    let mask_opt = if (f1 & SUB_HAS_NODATA) != 0 {
        let mlen = read_u32_checked(l1_slice, &mut cur1)? as usize;
        let mslice = read_slice_checked(l1_slice, &mut cur1, mlen)?;
        let mut mask = Vec::new();
        decode_bitmask_into_with_rans::<R>(mslice, total, rans_dec, &mut mask)?;
        Some(mask)
    } else {
        None
    };

    let effective_eb = if !is_lossless && (f1 & SUB_HAS_EFFECTIVE_EB) != 0 {
        let bytes = read_slice_checked(l1_slice, &mut cur1, 4)?;
        let eb = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        if !eb.is_finite() || eb < 0.0 {
            return Err(GridError::InvalidErrorBound);
        }
        eb
    } else if !is_lossless && expect_effective_eb {
        return Err(GridError::CorruptTilePayload("missing 3D REL effective_eb"));
    } else {
        header_eb
    };

    if is_lossless {
        let l1_xors = decode_xor_planes::<R>(l1_slice, &mut cur1, l1_len, rans_dec)?;
        if cur1 != l1_slice.len() {
            return Err(GridError::CorruptTilePayload(
                "trailing bytes in lossless 3D L1",
            ));
        }
        let mut l1_delta = vec![0.0f32; l1_len];
        let mut l1_recon = vec![0.0f32; l1_len];
        let mut xi = 0usize;
        for z in 0..dims.l1_d {
            for y in 0..dims.l1_h {
                for x in 0..dims.l1_w {
                    let base = prev_state
                        .map(|p| p.full[idx3(x * 4, y * 4, z * 4, dims.bw, dims.bh)])
                        .unwrap_or(0.0);
                    let p_delta = pred_lorenzo_3d(&l1_delta, x, y, z, dims.l1_w, dims.l1_h);
                    let pred = if prev_state.is_some() {
                        base + p_delta
                    } else {
                        p_delta
                    };
                    let val = f32::from_bits(canonical_pred_bits(pred) ^ l1_xors[xi]);
                    xi += 1;
                    let li = idx3(x, y, z, dims.l1_w, dims.l1_h);
                    l1_delta[li] = val - base;
                    l1_recon[li] = val;
                }
            }
        }
        if target_level == 1 {
            return Ok(DecodedBrickLevel {
                vals: l1_recon,
                mask: mask_opt,
                l1_coarse: Vec::new(),
            });
        }

        let mut cur2 = 0usize;
        let _f2 = read_u8_checked(l2_slice, &mut cur2)?;
        let pm2 = read_u8_checked(l2_slice, &mut cur2)?;
        let pred_id2 = pm2 & 0x03;
        let freeze2 = (pm2 >> 2) & 0x07;
        let l2_xors = decode_xor_planes::<R>(l2_slice, &mut cur2, l2_len - l1_len, rans_dec)?;
        if cur2 != l2_slice.len() {
            return Err(GridError::CorruptTilePayload(
                "trailing bytes in lossless 3D L2",
            ));
        }
        let mut l2_delta = vec![0.0f32; l2_len];
        let mut l2_recon = vec![0.0f32; l2_len];
        for z in 0..dims.l1_d {
            for y in 0..dims.l1_h {
                for x in 0..dims.l1_w {
                    let li = idx3(x, y, z, dims.l1_w, dims.l1_h);
                    let l2i = idx3(x * 2, y * 2, z * 2, dims.l2_w, dims.l2_h);
                    l2_delta[l2i] = l1_delta[li];
                    l2_recon[l2i] = l1_recon[li];
                }
            }
        }
        xi = 0;
        for &(px, py, pz) in &PARITY_ORDER {
            let mut z = pz;
            while z < dims.l2_d {
                let mut y = py;
                while y < dims.l2_h {
                    let mut x = px;
                    while x < dims.l2_w {
                        let base = prev_state
                            .map(|p| p.full[idx3(x * 2, y * 2, z * 2, dims.bw, dims.bh)])
                            .unwrap_or(0.0);
                        let p_delta = predict_refine_point(
                            &l2_delta, x, y, z, dims.l2_w, dims.l2_h, dims.l2_d, pred_id2, freeze2,
                            periodic,
                        );
                        let pred = if prev_state.is_some() {
                            base + p_delta
                        } else {
                            p_delta
                        };
                        let val = f32::from_bits(canonical_pred_bits(pred) ^ l2_xors[xi]);
                        xi += 1;
                        let l2i = idx3(x, y, z, dims.l2_w, dims.l2_h);
                        l2_delta[l2i] = val - base;
                        l2_recon[l2i] = val;
                        x += 2;
                    }
                    y += 2;
                }
                z += 2;
            }
        }
        if target_level == 2 {
            return Ok(DecodedBrickLevel {
                vals: l2_recon,
                mask: mask_opt,
                l1_coarse: Vec::new(),
            });
        }

        let mut cur3 = 0usize;
        let _f3 = read_u8_checked(l3_slice, &mut cur3)?;
        let pm3 = read_u8_checked(l3_slice, &mut cur3)?;
        let pred_id3 = pm3 & 0x03;
        let freeze3 = (pm3 >> 2) & 0x07;
        let l3_xors = decode_xor_planes::<R>(l3_slice, &mut cur3, total - l2_len, rans_dec)?;
        if cur3 != l3_slice.len() {
            return Err(GridError::CorruptTilePayload(
                "trailing bytes in lossless 3D L3",
            ));
        }
        let mut l3_delta = vec![0.0f32; total];
        let mut l3_recon = vec![0.0f32; total];
        for z in 0..dims.l2_d {
            for y in 0..dims.l2_h {
                for x in 0..dims.l2_w {
                    let l2i = idx3(x, y, z, dims.l2_w, dims.l2_h);
                    let l3i = idx3(x * 2, y * 2, z * 2, dims.bw, dims.bh);
                    l3_delta[l3i] = l2_delta[l2i];
                    l3_recon[l3i] = l2_recon[l2i];
                }
            }
        }
        xi = 0;
        for &(px, py, pz) in &PARITY_ORDER {
            let mut z = pz;
            while z < dims.bd {
                let mut y = py;
                while y < dims.bh {
                    let mut x = px;
                    while x < dims.bw {
                        let base = prev_state
                            .map(|p| p.full[idx3(x, y, z, dims.bw, dims.bh)])
                            .unwrap_or(0.0);
                        let p_delta = predict_refine_point(
                            &l3_delta, x, y, z, dims.bw, dims.bh, dims.bd, pred_id3, freeze3,
                            periodic,
                        );
                        let pred = if prev_state.is_some() {
                            base + p_delta
                        } else {
                            p_delta
                        };
                        let val = f32::from_bits(canonical_pred_bits(pred) ^ l3_xors[xi]);
                        xi += 1;
                        l3_recon[idx3(x, y, z, dims.bw, dims.bh)] = val;
                        x += 2;
                    }
                    y += 2;
                }
                z += 2;
            }
        }
        return Ok(DecodedBrickLevel {
            vals: l3_recon,
            mask: mask_opt,
            l1_coarse: Vec::new(),
        });
    }

    // Lossy decode
    let step_l1c = effective_eb * l1_coarse_mult * STEP_MULT_L1C;
    if !step_l1c.is_finite() {
        return Err(GridError::InvalidErrorBound);
    }
    let step_l1f = scale_eb_down(effective_eb, 0.5) * STEP_MULT_L1F;
    let step_l2 = scale_eb_down(effective_eb, 0.75) * STEP_MULT_L2;
    let step_l3 = effective_eb * STEP_MULT_L3;

    let mut q1 = DecodedQuant3D::parse::<R>(l1_slice, &mut cur1, f1, l1_len, true, rans_dec)?;
    let mut l1c_delta = vec![0.0f32; l1_len];
    let mut l1c_recon = vec![0.0f32; l1_len];
    for z in 0..dims.l1_d {
        for y in 0..dims.l1_h {
            for x in 0..dims.l1_w {
                let li = idx3(x, y, z, dims.l1_w, dims.l1_h);
                let base = prev_state.map(|p| p.l1_coarse[li]).unwrap_or(0.0);
                let pred_d = pred_lorenzo_3d(&l1c_delta, x, y, z, dims.l1_w, dims.l1_h);
                let (dh, xh) = q1.next(base, pred_d, step_l1c)?;
                l1c_delta[li] = dh;
                l1c_recon[li] = xh;
            }
        }
    }
    q1.finish()?;
    if target_level == 1 {
        return Ok(DecodedBrickLevel {
            vals: l1c_recon,
            mask: mask_opt,
            l1_coarse: Vec::new(),
        });
    }

    let mut cur2 = 0usize;
    let f2 = read_u8_checked(l2_slice, &mut cur2)?;
    let pm2 = read_u8_checked(l2_slice, &mut cur2)?;
    let pred_id2 = pm2 & 0x03;
    let freeze2 = (pm2 >> 2) & 0x07;
    let mut q2 = DecodedQuant3D::parse::<R>(l2_slice, &mut cur2, f2, l2_len, true, rans_dec)?;
    let mut l2_delta = vec![0.0f32; l2_len];
    let mut l2_recon = vec![0.0f32; l2_len];
    for z in 0..dims.l1_d {
        for y in 0..dims.l1_h {
            for x in 0..dims.l1_w {
                let li = idx3(x, y, z, dims.l1_w, dims.l1_h);
                let (base, pred_d) = match prev_state {
                    Some(p) => (
                        p.full[idx3(x * 4, y * 4, z * 4, dims.bw, dims.bh)],
                        l1c_recon[li] - p.full[idx3(x * 4, y * 4, z * 4, dims.bw, dims.bh)],
                    ),
                    None => (0.0, l1c_recon[li]),
                };
                let (dh, xh) = q2.next(base, pred_d, step_l1f)?;
                let l2i = idx3(x * 2, y * 2, z * 2, dims.l2_w, dims.l2_h);
                l2_delta[l2i] = dh;
                l2_recon[l2i] = xh;
            }
        }
    }
    for &(px, py, pz) in &PARITY_ORDER {
        let mut z = pz;
        while z < dims.l2_d {
            let mut y = py;
            while y < dims.l2_h {
                let mut x = px;
                while x < dims.l2_w {
                    let base = prev_state
                        .map(|p| p.full[idx3(x * 2, y * 2, z * 2, dims.bw, dims.bh)])
                        .unwrap_or(0.0);
                    let pred_d = predict_refine_point(
                        &l2_delta, x, y, z, dims.l2_w, dims.l2_h, dims.l2_d, pred_id2, freeze2,
                        periodic,
                    );
                    let (dh, xh) = q2.next(base, pred_d, step_l2)?;
                    let l2i = idx3(x, y, z, dims.l2_w, dims.l2_h);
                    l2_delta[l2i] = dh;
                    l2_recon[l2i] = xh;
                    x += 2;
                }
                y += 2;
            }
            z += 2;
        }
    }
    q2.finish()?;
    if target_level == 2 {
        return Ok(DecodedBrickLevel {
            vals: l2_recon,
            mask: mask_opt,
            l1_coarse: l1c_recon,
        });
    }

    let mut cur3 = 0usize;
    let f3 = read_u8_checked(l3_slice, &mut cur3)?;
    let pm3 = read_u8_checked(l3_slice, &mut cur3)?;
    let pred_id3 = pm3 & 0x03;
    let freeze3 = (pm3 >> 2) & 0x07;
    let mut q3 =
        DecodedQuant3D::parse::<R>(l3_slice, &mut cur3, f3, total - l2_len, true, rans_dec)?;
    let mut l3_delta = vec![0.0f32; total];
    let mut l3_recon = vec![0.0f32; total];
    for z in 0..dims.l2_d {
        for y in 0..dims.l2_h {
            for x in 0..dims.l2_w {
                let l2i = idx3(x, y, z, dims.l2_w, dims.l2_h);
                let l3i = idx3(x * 2, y * 2, z * 2, dims.bw, dims.bh);
                l3_delta[l3i] = l2_delta[l2i];
                l3_recon[l3i] = l2_recon[l2i];
            }
        }
    }
    for &(px, py, pz) in &PARITY_ORDER {
        let mut z = pz;
        while z < dims.bd {
            let mut y = py;
            while y < dims.bh {
                let mut x = px;
                while x < dims.bw {
                    let base = prev_state
                        .map(|p| p.full[idx3(x, y, z, dims.bw, dims.bh)])
                        .unwrap_or(0.0);
                    let pred_d = predict_refine_point(
                        &l3_delta, x, y, z, dims.bw, dims.bh, dims.bd, pred_id3, freeze3, periodic,
                    );
                    let (_dh, xh) = q3.next(base, pred_d, step_l3)?;
                    l3_recon[idx3(x, y, z, dims.bw, dims.bh)] = xh;
                    x += 2;
                }
                y += 2;
            }
            z += 2;
        }
    }
    q3.finish()?;
    Ok(DecodedBrickLevel {
        vals: l3_recon,
        mask: mask_opt,
        l1_coarse: l1c_recon,
    })
}

#[inline(always)]
fn read_u8_checked(data: &[u8], cursor: &mut usize) -> Result<u8, GridError> {
    let b = *data.get(*cursor).ok_or(GridError::TruncatedInput)?;
    *cursor += 1;
    Ok(b)
}

#[inline(always)]
fn read_u32_checked(data: &[u8], cursor: &mut usize) -> Result<u32, GridError> {
    let s = read_slice_checked(data, cursor, 4)?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

#[inline(always)]
fn read_slice_checked<'a>(
    data: &'a [u8],
    cursor: &mut usize,
    len: usize,
) -> Result<&'a [u8], GridError> {
    let end = cursor.checked_add(len).ok_or(GridError::TruncatedInput)?;
    let slice = data.get(*cursor..end).ok_or(GridError::TruncatedInput)?;
    *cursor = end;
    Ok(slice)
}

/// Encode a single 3D `f32` volume into an `SGP1` v5 container.
pub fn encode_volume(
    spec: &VolumeSpec,
    values: &[f32],
    bound: ErrorBound,
    opts: &Vol3DOptions,
) -> Result<Vec<u8>, GridError> {
    encode_volume_series(spec, &[values], bound, opts)
}

/// Encode a single 3D `f32` volume strictly on the calling thread.
pub fn encode_volume_scalar(
    spec: &VolumeSpec,
    values: &[f32],
    bound: ErrorBound,
    opts: &Vol3DOptions,
) -> Result<Vec<u8>, GridError> {
    encode_volume_series_impl(spec, &[values], bound, opts, false)
}

/// Encode a multi-frame 4D volumetric `f32` time-series into an `SGP1` v5 container.
pub fn encode_volume_series(
    spec: &VolumeSpec,
    frames: &[&[f32]],
    bound: ErrorBound,
    opts: &Vol3DOptions,
) -> Result<Vec<u8>, GridError> {
    encode_volume_series_impl(spec, frames, bound, opts, cfg!(feature = "parallel"))
}

/// Encode a multi-frame 4D volumetric `f32` time-series strictly on the calling thread.
pub fn encode_volume_series_scalar(
    spec: &VolumeSpec,
    frames: &[&[f32]],
    bound: ErrorBound,
    opts: &Vol3DOptions,
) -> Result<Vec<u8>, GridError> {
    encode_volume_series_impl(spec, frames, bound, opts, false)
}

fn encode_volume_series_impl(
    spec: &VolumeSpec,
    frames: &[&[f32]],
    bound: ErrorBound,
    opts: &Vol3DOptions,
    use_parallel: bool,
) -> Result<Vec<u8>, GridError> {
    let voxel_count = validate_volume_spec(spec)?;
    let tile_shift = brick_size_to_shift(opts.bricks.brick_xy)?;
    let brick_shift_z = brick_size_to_shift(opts.bricks.brick_z)?;
    if !opts.l1_coarse_mult.is_finite() || opts.l1_coarse_mult < 1.0 {
        return Err(GridError::InvalidErrorBound);
    }
    if frames.is_empty() || frames.len() > MAX_FRAMES as usize {
        return Err(GridError::InvalidFrameCount(frames.len() as u32));
    }

    let (error_mode, header_eb, is_lossless) = match bound {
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

    for frame in frames {
        if frame.len() != voxel_count {
            return Err(GridError::InputLengthMismatch {
                expected: voxel_count,
                actual: frame.len(),
            });
        }
        validate_volume_finiteness(frame, spec.nodata_bits, is_lossless)?;
    }

    let bxy = opts.bricks.brick_xy;
    let bz_sz = opts.bricks.brick_z;
    let tile_cols = spec.width.div_ceil(bxy);
    let tile_rows = spec.height.div_ceil(bxy);
    let brick_cols_z = spec.depth.div_ceil(bz_sz);
    check_volume_caps(
        spec.width,
        spec.height,
        spec.depth,
        tile_cols,
        tile_rows,
        brick_cols_z,
    )?;
    let brick_count = (tile_cols as usize) * (tile_rows as usize) * (brick_cols_z as usize);

    let mut flags = FLAG_VOLUMETRIC_3D;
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

    let mut vol_flags = 0u8;
    if opts.hpez_autotune {
        vol_flags |= VOL_FLAG_HPEZ_AUTOTUNE;
    }
    if opts.bias_neutral_quant {
        vol_flags |= VOL_FLAG_BIAS_NEUTRAL_QUANT;
    }
    if spec.origin_z_reversed {
        vol_flags |= VOL_FLAG_ORIGIN_Z_REVERSED;
    }
    if opts.periodic_xyz {
        vol_flags |= VOL_FLAG_PERIODIC_XYZ;
    }

    let header = SgpHeader {
        version: VERSION_VOLUMETRIC,
        flags,
        error_mode,
        tile_shift,
        width: spec.width,
        height: spec.height,
        frame_count: frames.len() as u32,
        error_bound: header_eb,
        origin_x_m: spec.origin_xyz[0],
        origin_y_m: spec.origin_xyz[1],
        cell_size_x_m: spec.cell_size_xyz[0],
        cell_size_y_m: spec.cell_size_xyz[1],
        nodata_bits: spec.nodata_bits.unwrap_or(DEFAULT_NODATA_BITS),
        tile_cols,
        tile_rows,
        header_crc32: 0,
    };
    let ext = Vol3DHeaderExt {
        depth: spec.depth,
        brick_shift_z,
        vol_flags,
        axis_unit_kind: spec.axis_unit_kind,
        brick_cols_z,
        origin_z_m: spec.origin_xyz[2],
        cell_size_z_m: spec.cell_size_xyz[2],
        l1_coarse_mult: opts.l1_coarse_mult,
        ext_crc32: 0,
    };

    let w = spec.width as usize;
    let h = spec.height as usize;
    let d = spec.depth as usize;
    let bxy_u = bxy as usize;
    let bz_u = bz_sz as usize;
    let tc_u = tile_cols as usize;
    let tr_u = tile_rows as usize;

    let mut encoded_frames: Vec<(u8, Vec<u8>)> = Vec::with_capacity(frames.len());
    let mut prev_bricks: Vec<BrickReconState> = Vec::new();

    for (frame_idx, frame) in frames.iter().enumerate() {
        let is_keyframe = frame_idx == 0
            || (opts.keyframe_interval > 0
                && (frame_idx as u32).rem_euclid(opts.keyframe_interval) == 0);
        let next_is_keyframe = frame_idx + 1 < frames.len()
            && opts.keyframe_interval > 0
            && ((frame_idx + 1) as u32).rem_euclid(opts.keyframe_interval) == 0;
        let need_recon = frame_idx + 1 < frames.len() && !next_is_keyframe;
        let frame_kind = if is_keyframe {
            FRAME_KIND_KEYFRAME
        } else {
            FRAME_KIND_DELTA_PREV
        };
        let effective_eb = match error_mode {
            ERROR_MODE_ABS => header_eb,
            ERROR_MODE_REL => compute_rel_error_bound(frame, spec.nodata_bits, header_eb),
            _ => 0.0,
        };
        let write_eb = error_mode == ERROR_MODE_REL;
        let prev_slice: Option<&[BrickReconState]> = if is_keyframe {
            None
        } else {
            Some(prev_bricks.as_slice())
        };

        let encode_one =
            |bi: usize| -> Result<(EncodedBrickLevels, Option<BrickReconState>), GridError> {
                let bz = bi / (tc_u * tr_u);
                let rem = bi % (tc_u * tr_u);
                let by = rem / tc_u;
                let bx = rem % tc_u;
                let x0 = bx * bxy_u;
                let y0 = by * bxy_u;
                let z0 = bz * bz_u;
                let bw = (w - x0).min(bxy_u);
                let bh = (h - y0).min(bxy_u);
                let bd = (d - z0).min(bz_u);
                let mut gather = Vec::with_capacity(bw * bh * bd);
                for dz in 0..bd {
                    for dy in 0..bh {
                        let src = ((z0 + dz) * h + (y0 + dy)) * w + x0;
                        gather.extend_from_slice(&frame[src..src + bw]);
                    }
                }
                encode_brick(
                    &gather,
                    prev_slice.map(|p| &p[bi]),
                    spec.nodata_bits,
                    BrickLevelDims::new(bw, bh, bd),
                    is_lossless,
                    effective_eb,
                    write_eb,
                    vol_flags,
                    opts.l1_coarse_mult,
                    need_recon,
                )
            };

        #[cfg(feature = "parallel")]
        let results: Vec<(EncodedBrickLevels, Option<BrickReconState>)> =
            if use_parallel && brick_count >= 2 {
                (0..brick_count)
                    .into_par_iter()
                    .map(encode_one)
                    .collect::<Result<Vec<_>, GridError>>()?
            } else {
                (0..brick_count)
                    .map(encode_one)
                    .collect::<Result<Vec<_>, GridError>>()?
            };
        #[cfg(not(feature = "parallel"))]
        let results: Vec<(EncodedBrickLevels, Option<BrickReconState>)> = {
            let _ = use_parallel;
            (0..brick_count)
                .map(encode_one)
                .collect::<Result<Vec<_>, GridError>>()?
        };

        let table_bytes = brick_count
            .checked_mul(BRICK_INDEX_ENTRY_LEN)
            .ok_or(GridError::DimensionsOverflow)?;
        let l1_total: usize = results.iter().map(|(lv, _)| lv.l1.len()).sum();
        let l2_total: usize = results.iter().map(|(lv, _)| lv.l2.len()).sum();
        let l3_total: usize = results.iter().map(|(lv, _)| lv.l3.len()).sum();
        let frame_total = table_bytes
            .checked_add(l1_total)
            .and_then(|v| v.checked_add(l2_total))
            .and_then(|v| v.checked_add(l3_total))
            .ok_or(GridError::DimensionsOverflow)?;
        if frame_total > u32::MAX as usize {
            return Err(GridError::DimensionsOverflow);
        }

        let mut frame_buf = Vec::with_capacity(frame_total);
        let mut l1_cursor = table_bytes as u64;
        for (lv, _) in &results {
            let mut crc = 0xFFFF_FFFFu32;
            crc = crc32c_update(crc, &lv.l1);
            crc = crc32c_update(crc, &lv.l2);
            crc = crc32c_update(crc, &lv.l3);
            let brick_crc32 = !crc;
            BrickIndexEntry {
                brick_offset: l1_cursor,
                l1_len: lv.l1.len() as u32,
                l2_len: lv.l2.len() as u32,
                l3_len: lv.l3.len() as u32,
                brick_crc32,
            }
            .write_to(&mut frame_buf);
            l1_cursor += lv.l1.len() as u64;
        }
        for (lv, _) in &results {
            frame_buf.extend_from_slice(&lv.l1);
        }
        for (lv, _) in &results {
            frame_buf.extend_from_slice(&lv.l2);
        }
        for (lv, _) in &results {
            frame_buf.extend_from_slice(&lv.l3);
        }

        if need_recon {
            prev_bricks = results.into_iter().map(|(_, s)| s.unwrap()).collect();
        } else {
            prev_bricks.clear();
        }
        encoded_frames.push((frame_kind, frame_buf));
    }

    let dir_bytes = frames.len() * FRAME_DIR_ENTRY_LEN;
    let payload_total: usize = encoded_frames.iter().map(|(_, b)| b.len()).sum();
    let mut out = Vec::with_capacity(HEADER_LEN + VOL3D_EXT_LEN + dir_bytes + payload_total);
    out.extend_from_slice(&header.to_bytes());
    out.extend_from_slice(&ext.to_bytes());

    let mut frame_offset = (HEADER_LEN + VOL3D_EXT_LEN + dir_bytes) as u64;
    for (frame_kind, buf) in &encoded_frames {
        FrameDirEntry {
            frame_offset,
            frame_byte_len: buf.len() as u32,
            frame_kind: *frame_kind,
        }
        .write_to(&mut out);
        frame_offset += buf.len() as u64;
    }
    for (_, buf) in &encoded_frames {
        out.extend_from_slice(buf);
    }
    Ok(out)
}

/// Parse and strictly validate the 64-byte base header and 32-byte 3D volumetric extension header.
pub fn read_volume_header(sgp: &[u8]) -> Result<(SgpHeader, Vol3DHeaderExt), GridError> {
    let header = SgpHeader::parse(sgp)?;
    let ext = Vol3DHeaderExt::parse(sgp, &header)?;
    Ok((header, ext))
}

struct FrameBrickLayout {
    entries: Vec<BrickIndexEntry>,
    l1_region_start: usize,
    l1_total: usize,
    l2_total: usize,
    l3_total: usize,
    l2_offsets: Vec<usize>,
    l3_offsets: Vec<usize>,
}

fn parse_frame_brick_layout(
    frame_bytes: &[u8],
    brick_count: usize,
) -> Result<FrameBrickLayout, GridError> {
    let table_len = brick_count
        .checked_mul(BRICK_INDEX_ENTRY_LEN)
        .ok_or(GridError::InvalidTileTable)?;
    if frame_bytes.len() < table_len {
        return Err(GridError::TruncatedInput);
    }
    let mut entries = Vec::with_capacity(brick_count);
    let mut l1_total = 0usize;
    let mut l2_total = 0usize;
    let mut l3_total = 0usize;
    for b in 0..brick_count {
        let base = b * BRICK_INDEX_ENTRY_LEN;
        let brick_offset = read_u64_le(frame_bytes, base);
        let l1_len = read_u32_le(frame_bytes, base + 8);
        let l2_len = read_u32_le(frame_bytes, base + 12);
        let l3_len = read_u32_le(frame_bytes, base + 16);
        let brick_crc32 = read_u32_le(frame_bytes, base + 20);
        let expected_off = (table_len as u64)
            .checked_add(l1_total as u64)
            .ok_or(GridError::InvalidTileTable)?;
        if brick_offset != expected_off {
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
        entries.push(BrickIndexEntry {
            brick_offset,
            l1_len,
            l2_len,
            l3_len,
            brick_crc32,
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

    let mut l2_offsets = Vec::with_capacity(brick_count);
    let mut l3_offsets = Vec::with_capacity(brick_count);
    let mut c2 = l2_region_start;
    let mut c3 = l3_region_start;
    for e in &entries {
        l2_offsets.push(c2);
        l3_offsets.push(c3);
        c2 += e.l2_len as usize;
        c3 += e.l3_len as usize;
    }
    Ok(FrameBrickLayout {
        entries,
        l1_region_start,
        l1_total,
        l2_total,
        l3_total,
        l2_offsets,
        l3_offsets,
    })
}

/// Inspect byte-level progressive layout for a single 3D frame.
pub fn inspect_volume_frame_levels(
    sgp: &[u8],
    frame_idx: u32,
) -> Result<Vol3DFrameLevelSummary, GridError> {
    let (header, ext) = read_volume_header(sgp)?;
    if frame_idx >= header.frame_count {
        return Err(GridError::FrameOutOfBounds {
            frame_idx,
            frame_count: header.frame_count,
        });
    }
    let dir = parse_frame_directory_at(sgp, &header, HEADER_LEN + VOL3D_EXT_LEN)?;
    let entry = dir[frame_idx as usize];
    let start = entry.frame_offset as usize;
    let end = start + entry.frame_byte_len as usize;
    let brick_count = header.tile_count() * (ext.brick_cols_z as usize);
    let layout = parse_frame_brick_layout(&sgp[start..end], brick_count)?;
    Ok(Vol3DFrameLevelSummary {
        frame_idx,
        frame_kind: entry.frame_kind,
        frame_offset: entry.frame_offset,
        frame_byte_len: entry.frame_byte_len,
        l1_prefix_end: entry.frame_offset + (layout.l1_region_start + layout.l1_total) as u64,
        brick_table_bytes: layout.l1_region_start as u64,
        l1_bytes: layout.l1_total as u64,
        l2_bytes: layout.l2_total as u64,
        l3_bytes: layout.l3_total as u64,
    })
}

/// Decode a full 3D volume at the requested progressive `DecodeLevel`.
pub fn decode_volume(
    sgp: &[u8],
    frame_idx: u32,
    level: DecodeLevel,
) -> Result<DecodedVolume, GridError> {
    let mut values = Vec::new();
    let meta = decode_volume_into(sgp, frame_idx, level, &mut values)?;
    Ok(meta.into_volume(values))
}

/// Decode a full 3D volume strictly on the calling thread.
pub fn decode_volume_scalar(
    sgp: &[u8],
    frame_idx: u32,
    level: DecodeLevel,
) -> Result<DecodedVolume, GridError> {
    let mut values = Vec::new();
    let meta = decode_volume_scalar_into(sgp, frame_idx, level, &mut values)?;
    Ok(meta.into_volume(values))
}

/// Decode a full 3D volume into a caller-owned reusable `Vec<f32>`.
pub fn decode_volume_into(
    sgp: &[u8],
    frame_idx: u32,
    level: DecodeLevel,
    out: &mut Vec<f32>,
) -> Result<DecodedVolumeMeta, GridError> {
    let (header, ext) = match read_volume_header(sgp) {
        Ok(pair) => pair,
        Err(e) => {
            out.clear();
            return Err(e);
        }
    };
    let (lw, lh, ld) = ext.level_dimensions(&header, level);
    decode_roi3d_impl_into::<ScalarRansDecoder>(
        sgp,
        &header,
        &ext,
        frame_idx,
        Roi3D {
            x: 0,
            y: 0,
            z: 0,
            width: lw,
            height: lh,
            depth: ld,
        },
        level,
        cfg!(feature = "parallel"),
        out,
    )
}

/// Decode a full 3D volume strictly on the calling thread into `out`.
pub fn decode_volume_scalar_into(
    sgp: &[u8],
    frame_idx: u32,
    level: DecodeLevel,
    out: &mut Vec<f32>,
) -> Result<DecodedVolumeMeta, GridError> {
    let (header, ext) = match read_volume_header(sgp) {
        Ok(pair) => pair,
        Err(e) => {
            out.clear();
            return Err(e);
        }
    };
    let (lw, lh, ld) = ext.level_dimensions(&header, level);
    decode_roi3d_impl_into::<ScalarRansDecoder>(
        sgp,
        &header,
        &ext,
        frame_idx,
        Roi3D {
            x: 0,
            y: 0,
            z: 0,
            width: lw,
            height: lh,
            depth: ld,
        },
        level,
        false,
        out,
    )
}

/// Decode only the 3D bricks intersecting `roi`.
pub fn decode_roi3d(
    sgp: &[u8],
    frame_idx: u32,
    roi: Roi3D,
    level: DecodeLevel,
) -> Result<DecodedVolume, GridError> {
    let mut values = Vec::new();
    let meta = decode_roi3d_into(sgp, frame_idx, roi, level, &mut values)?;
    Ok(meta.into_volume(values))
}

/// Decode only the 3D bricks intersecting `roi` strictly on the calling thread.
pub fn decode_roi3d_scalar(
    sgp: &[u8],
    frame_idx: u32,
    roi: Roi3D,
    level: DecodeLevel,
) -> Result<DecodedVolume, GridError> {
    let mut values = Vec::new();
    let meta = decode_roi3d_scalar_into(sgp, frame_idx, roi, level, &mut values)?;
    Ok(meta.into_volume(values))
}

/// Decode only the 3D bricks intersecting `roi` into a reusable caller buffer `out`.
pub fn decode_roi3d_into(
    sgp: &[u8],
    frame_idx: u32,
    roi: Roi3D,
    level: DecodeLevel,
    out: &mut Vec<f32>,
) -> Result<DecodedVolumeMeta, GridError> {
    let (header, ext) = match read_volume_header(sgp) {
        Ok(pair) => pair,
        Err(e) => {
            out.clear();
            return Err(e);
        }
    };
    decode_roi3d_impl_into::<ScalarRansDecoder>(
        sgp,
        &header,
        &ext,
        frame_idx,
        roi,
        level,
        cfg!(feature = "parallel"),
        out,
    )
}

/// Decode only the 3D bricks intersecting `roi` strictly on the calling thread into `out`.
pub fn decode_roi3d_scalar_into(
    sgp: &[u8],
    frame_idx: u32,
    roi: Roi3D,
    level: DecodeLevel,
    out: &mut Vec<f32>,
) -> Result<DecodedVolumeMeta, GridError> {
    let (header, ext) = match read_volume_header(sgp) {
        Ok(pair) => pair,
        Err(e) => {
            out.clear();
            return Err(e);
        }
    };
    decode_roi3d_impl_into::<ScalarRansDecoder>(
        sgp, &header, &ext, frame_idx, roi, level, false, out,
    )
}

/// Decode a full 3D volume with a custom [`RansDecoder`] backend.
pub fn decode_volume_into_with_rans<R: RansDecoder>(
    sgp: &[u8],
    frame_idx: u32,
    level: DecodeLevel,
    out: &mut Vec<f32>,
) -> Result<DecodedVolumeMeta, GridError> {
    let (header, ext) = match read_volume_header(sgp) {
        Ok(pair) => pair,
        Err(e) => {
            out.clear();
            return Err(e);
        }
    };
    let (lw, lh, ld) = ext.level_dimensions(&header, level);
    decode_roi3d_impl_into::<R>(
        sgp,
        &header,
        &ext,
        frame_idx,
        Roi3D {
            x: 0,
            y: 0,
            z: 0,
            width: lw,
            height: lh,
            depth: ld,
        },
        level,
        cfg!(feature = "parallel"),
        out,
    )
}

/// Decode a 3D ROI with a custom [`RansDecoder`] backend.
pub fn decode_roi3d_into_with_rans<R: RansDecoder>(
    sgp: &[u8],
    frame_idx: u32,
    roi: Roi3D,
    level: DecodeLevel,
    out: &mut Vec<f32>,
) -> Result<DecodedVolumeMeta, GridError> {
    let (header, ext) = match read_volume_header(sgp) {
        Ok(pair) => pair,
        Err(e) => {
            out.clear();
            return Err(e);
        }
    };
    decode_roi3d_impl_into::<R>(
        sgp,
        &header,
        &ext,
        frame_idx,
        roi,
        level,
        cfg!(feature = "parallel"),
        out,
    )
}

/// Decode a single 2D orthogonal slice (`XY`, `XZ`, or `YZ`) touching only intersecting bricks.
pub fn decode_slice(
    sgp: &[u8],
    frame_idx: u32,
    slice: SliceAxis,
    level: DecodeLevel,
) -> Result<DecodedGrid, GridError> {
    let (header, ext) = read_volume_header(sgp)?;
    let (lw, lh, ld) = ext.level_dimensions(&header, level);
    let stride = f32::from(level.stride() as u16);
    let (roi, out_w, out_h, ox, oy, cx, cy) = match slice {
        SliceAxis::Xy { z } => {
            if z >= ld {
                return Err(GridError::InvalidRoi);
            }
            (
                Roi3D {
                    x: 0,
                    y: 0,
                    z,
                    width: lw,
                    height: lh,
                    depth: 1,
                },
                lw,
                lh,
                header.origin_x_m,
                header.origin_y_m,
                header.cell_size_x_m * stride,
                header.cell_size_y_m * stride,
            )
        }
        SliceAxis::Xz { y } => {
            if y >= lh {
                return Err(GridError::InvalidRoi);
            }
            (
                Roi3D {
                    x: 0,
                    y,
                    z: 0,
                    width: lw,
                    height: 1,
                    depth: ld,
                },
                lw,
                ld,
                header.origin_x_m,
                ext.origin_z_m,
                header.cell_size_x_m * stride,
                ext.cell_size_z_m * stride,
            )
        }
        SliceAxis::Yz { x } => {
            if x >= lw {
                return Err(GridError::InvalidRoi);
            }
            (
                Roi3D {
                    x,
                    y: 0,
                    z: 0,
                    width: 1,
                    height: lh,
                    depth: ld,
                },
                lh,
                ld,
                header.origin_y_m,
                ext.origin_z_m,
                header.cell_size_y_m * stride,
                ext.cell_size_z_m * stride,
            )
        }
    };
    let mut values = Vec::new();
    let _meta = decode_roi3d_impl_into::<ScalarRansDecoder>(
        sgp,
        &header,
        &ext,
        frame_idx,
        roi,
        level,
        cfg!(feature = "parallel"),
        &mut values,
    )?;
    Ok(DecodedGrid {
        width: out_w,
        height: out_h,
        frame_idx,
        level,
        origin_x_m: ox,
        origin_y_m: oy,
        cell_size_x_m: cx,
        cell_size_y_m: cy,
        origin_bottom_left: header.origin_bottom_left(),
        nodata_bits: header.has_nodata().then_some(header.nodata_bits),
        values,
    })
}

#[allow(clippy::too_many_arguments)]
fn decode_roi3d_impl_into<R: RansDecoder>(
    sgp: &[u8],
    header: &SgpHeader,
    ext: &Vol3DHeaderExt,
    frame_idx: u32,
    roi: Roi3D,
    level: DecodeLevel,
    use_parallel: bool,
    out: &mut Vec<f32>,
) -> Result<DecodedVolumeMeta, GridError> {
    let res = decode_roi3d_inner::<R>(sgp, header, ext, frame_idx, roi, level, use_parallel, out);
    if res.is_err() {
        out.clear();
    }
    res
}

#[allow(clippy::too_many_arguments)]
fn decode_roi3d_inner<R: RansDecoder>(
    sgp: &[u8],
    header: &SgpHeader,
    ext: &Vol3DHeaderExt,
    frame_idx: u32,
    roi: Roi3D,
    level: DecodeLevel,
    use_parallel: bool,
    out: &mut Vec<f32>,
) -> Result<DecodedVolumeMeta, GridError> {
    if frame_idx >= header.frame_count {
        return Err(GridError::FrameOutOfBounds {
            frame_idx,
            frame_count: header.frame_count,
        });
    }
    let (lw, lh, ld) = ext.level_dimensions(header, level);
    if roi.width == 0 || roi.height == 0 || roi.depth == 0 {
        return Err(GridError::InvalidRoi);
    }
    let rx1 = roi.x.checked_add(roi.width).ok_or(GridError::InvalidRoi)?;
    let ry1 = roi.y.checked_add(roi.height).ok_or(GridError::InvalidRoi)?;
    let rz1 = roi.z.checked_add(roi.depth).ok_or(GridError::InvalidRoi)?;
    if rx1 > lw || ry1 > lh || rz1 > ld {
        return Err(GridError::InvalidRoi);
    }

    let dir = parse_frame_directory_at(sgp, header, HEADER_LEN + VOL3D_EXT_LEN)?;
    let mut chain_start = frame_idx as usize;
    while chain_start > 0 && dir[chain_start].frame_kind == FRAME_KIND_DELTA_PREV {
        chain_start -= 1;
    }
    if dir[chain_start].frame_kind != FRAME_KIND_KEYFRAME {
        return Err(GridError::InvalidFrameKind(dir[chain_start].frame_kind));
    }
    let tc = header.tile_cols as usize;
    let tr = header.tile_rows as usize;
    let tz = ext.brick_cols_z as usize;
    let brick_count = tc * tr * tz;

    let mut chain: Vec<(&[u8], FrameBrickLayout)> =
        Vec::with_capacity(frame_idx as usize - chain_start + 1);
    for entry in &dir[chain_start..=frame_idx as usize] {
        let s = entry.frame_offset as usize;
        let e = s + entry.frame_byte_len as usize;
        let bytes = &sgp[s..e];
        let layout = parse_frame_brick_layout(bytes, brick_count)?;
        chain.push((bytes, layout));
    }

    let stride = level.stride() as usize;
    let level_num = level.level_num();
    let bxy = header.tile_size() as usize;
    let bz_sz = ext.brick_z() as usize;
    let bxy_lv = bxy / stride;
    let bz_lv = bz_sz / stride;

    let bx0 = (roi.x as usize) / bxy_lv;
    let bx1 = ((rx1 as usize) - 1) / bxy_lv;
    let by0 = (roi.y as usize) / bxy_lv;
    let by1 = ((ry1 as usize) - 1) / bxy_lv;
    let bz0 = (roi.z as usize) / bz_lv;
    let bz1 = ((rz1 as usize) - 1) / bz_lv;

    let is_lossless = header.is_lossless();
    let expect_eb = header.error_mode == ERROR_MODE_REL;
    let periodic = ext.periodic_xyz();
    let nd_val = f32::from_bits(header.nodata_bits);
    let w = header.width as usize;
    let h = header.height as usize;
    let d = ext.depth as usize;

    let mut coords = Vec::new();
    for bz in bz0..=bz1 {
        for by in by0..=by1 {
            for bx in bx0..=bx1 {
                coords.push((bx, by, bz));
            }
        }
    }

    let decode_one =
        |&(bx, by, bz): &(usize, usize, usize)| -> Result<DecodedBrickItem, GridError> {
            let bw = (w - bx * bxy).min(bxy);
            let bh = (h - by * bxy).min(bxy);
            let bd = (d - bz * bz_sz).min(bz_sz);
            let dims = BrickLevelDims::new(bw, bh, bd);
            let bi = (bz * tr + by) * tc + bx;

            let mut prev_state: Option<BrickReconState> = None;
            let mut last_vals = Vec::new();
            let mut last_mask = None;
            let last_step = chain.len() - 1;
            let mut rans_dec = RansScratch::new();
            for (step, (bytes, layout)) in chain.iter().enumerate() {
                let e = layout.entries[bi];
                let l1_s = e.brick_offset as usize;
                let l1_slice = &bytes[l1_s..l1_s + e.l1_len as usize];
                let l2_s = layout.l2_offsets[bi];
                let l2_slice = &bytes[l2_s..l2_s + e.l2_len as usize];
                let l3_s = layout.l3_offsets[bi];
                let l3_slice = &bytes[l3_s..l3_s + e.l3_len as usize];

                // Validate per-brick CRC-32C across concatenated L1 || L2 || L3.
                let mut crc = 0xFFFF_FFFFu32;
                crc = crc32c_update(crc, l1_slice);
                crc = crc32c_update(crc, l2_slice);
                crc = crc32c_update(crc, l3_slice);
                if !crc != e.brick_crc32 {
                    return Err(GridError::CorruptTilePayload("3D brick CRC-32C mismatch"));
                }

                let dec = decode_brick_level::<R>(
                    l1_slice,
                    l2_slice,
                    l3_slice,
                    prev_state.as_ref(),
                    dims,
                    is_lossless,
                    header.error_bound,
                    expect_eb,
                    ext.l1_coarse_mult,
                    periodic,
                    if step < last_step { 3 } else { level_num },
                    &mut rans_dec,
                )?;
                if step < last_step {
                    prev_state = Some(BrickReconState {
                        l1_coarse: dec.l1_coarse,
                        full: dec.vals,
                    });
                } else {
                    last_vals = dec.vals;
                    last_mask = dec.mask;
                }
            }
            Ok(DecodedBrickItem {
                coord: (bx, by, bz),
                dims,
                vals: last_vals,
                mask: last_mask,
            })
        };

    #[cfg(feature = "parallel")]
    let decoded_bricks = if use_parallel && coords.len() >= 2 {
        coords
            .par_iter()
            .map(decode_one)
            .collect::<Result<Vec<_>, GridError>>()?
    } else {
        coords
            .iter()
            .map(decode_one)
            .collect::<Result<Vec<_>, GridError>>()?
    };
    #[cfg(not(feature = "parallel"))]
    let decoded_bricks = {
        let _ = use_parallel;
        coords
            .iter()
            .map(decode_one)
            .collect::<Result<Vec<_>, GridError>>()?
    };

    let out_w = roi.width as usize;
    let out_h = roi.height as usize;
    let out_d = roi.depth as usize;
    let out_len = out_w
        .checked_mul(out_h)
        .and_then(|v| v.checked_mul(out_d))
        .ok_or(GridError::DimensionsOverflow)?;
    if out.len() >= out_len {
        out.truncate(out_len);
    } else {
        out.clear();
        out.resize(out_len, 0.0);
    }

    for item in decoded_bricks {
        let ((bx, by, bz), dims, vals, mask_opt) = (item.coord, item.dims, item.vals, item.mask);
        let (blw, blh, bld) = match level_num {
            1 => (dims.l1_w, dims.l1_h, dims.l1_d),
            2 => (dims.l2_w, dims.l2_h, dims.l2_d),
            _ => (dims.bw, dims.bh, dims.bd),
        };
        let gx0 = bx * bxy_lv;
        let gy0 = by * bxy_lv;
        let gz0 = bz * bz_lv;

        let cx0 = gx0.max(roi.x as usize);
        let cx1 = (gx0 + blw).min(rx1 as usize);
        let cy0 = gy0.max(roi.y as usize);
        let cy1 = (gy0 + blh).min(ry1 as usize);
        let cz0 = gz0.max(roi.z as usize);
        let cz1 = (gz0 + bld).min(rz1 as usize);

        for gz in cz0..cz1 {
            let lz = gz - gz0;
            let dz = gz - roi.z as usize;
            for gy in cy0..cy1 {
                let ly = gy - gy0;
                let dy = gy - roi.y as usize;
                let dst_row = (dz * out_h + dy) * out_w + (cx0 - roi.x as usize);
                let src_row = (lz * blh + ly) * blw + (cx0 - gx0);
                let copy_w = cx1 - cx0;
                if let Some(mask) = mask_opt.as_deref() {
                    let fz = lz * stride;
                    let fy = ly * stride;
                    for dx in 0..copy_w {
                        let lx = (cx0 - gx0) + dx;
                        let bit_idx = idx3(lx * stride, fy, fz, dims.bw, dims.bh);
                        let valid = (mask[bit_idx >> 3] & (1u8 << (bit_idx & 7))) != 0;
                        out[dst_row + dx] = if valid { vals[src_row + dx] } else { nd_val };
                    }
                } else {
                    out[dst_row..dst_row + copy_w]
                        .copy_from_slice(&vals[src_row..src_row + copy_w]);
                }
            }
        }
    }

    let s_f64 = f64::from(stride as u32);
    let s_f32 = f32::from(stride as u16);
    Ok(DecodedVolumeMeta {
        width: roi.width,
        height: roi.height,
        depth: roi.depth,
        frame_idx,
        level,
        origin_xyz: [
            header.origin_x_m + f64::from(roi.x) * f64::from(header.cell_size_x_m) * s_f64,
            header.origin_y_m + f64::from(roi.y) * f64::from(header.cell_size_y_m) * s_f64,
            ext.origin_z_m + f64::from(roi.z) * f64::from(ext.cell_size_z_m) * s_f64,
        ],
        cell_size_xyz: [
            header.cell_size_x_m * s_f32,
            header.cell_size_y_m * s_f32,
            ext.cell_size_z_m * s_f32,
        ],
        origin_bottom_left: header.origin_bottom_left(),
        origin_z_reversed: ext.origin_z_reversed(),
        axis_unit_kind: ext.axis_unit_kind,
        nodata_bits: header.has_nodata().then_some(header.nodata_bits),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_field_3d(w: u32, h: u32, d: u32) -> Vec<f32> {
        let mut out = Vec::with_capacity((w * h * d) as usize);
        for z in 0..d {
            let zf = z as f32 / d as f32;
            for y in 0..h {
                let yf = y as f32 / h as f32;
                for x in 0..w {
                    let xf = x as f32 / w as f32;
                    let v = 100.0
                        + 40.0 * (xf * 5.0 + 0.2).sin() * (zf * 4.0 + 0.1).cos()
                        + 25.0 * (yf * 4.0 + 0.7).cos()
                        + 12.0 * (zf * 6.0).sin()
                        + 5.0 * xf * yf * zf;
                    out.push(v);
                }
            }
        }
        out
    }

    #[test]
    fn vol3d_lossy_lod_roi_slice_and_orientation_roundtrip() {
        let (w, h, d) = (40u32, 36u32, 24u32);
        let mut data = synthetic_field_3d(w, h, d);
        let nd = f32::NAN.to_bits();
        data[0] = f32::from_bits(nd);
        data[idx3(19, 17, 11, w as usize, h as usize)] = f32::from_bits(nd);
        // Four asymmetric landmarks
        let lms = [
            (3usize, 5, 2, 199.5f32),
            (37, 4, 21, -12.25),
            (6, 33, 19, 255.75),
            (29, 27, 7, 42.125),
        ];
        for &(x, y, z, val) in &lms {
            data[idx3(x, y, z, w as usize, h as usize)] = val;
        }
        let spec = VolumeSpec {
            width: w,
            height: h,
            depth: d,
            origin_xyz: [10.0, 20.0, 30.0],
            cell_size_xyz: [1.0, 1.0, 0.5],
            origin_bottom_left: true,
            origin_z_reversed: true,
            axis_unit_kind: AxisUnitKind::Meters,
            nodata_bits: Some(nd),
        };
        let opts = Vol3DOptions {
            bricks: BrickConfig3D {
                brick_xy: 32,
                brick_z: 16,
            },
            hpez_autotune: true,
            bias_neutral_quant: true,
            periodic_xyz: false,
            l1_coarse_mult: DEFAULT_L1_COARSE_MULT,
            keyframe_interval: 10,
        };
        let eb = 1e-3_f32;
        let sgp = encode_volume(&spec, &data, ErrorBound::Abs(eb), &opts).unwrap();
        let sgp_scalar = encode_volume_scalar(&spec, &data, ErrorBound::Abs(eb), &opts).unwrap();
        assert_eq!(sgp, sgp_scalar);

        let (hdr, ext) = read_volume_header(&sgp).unwrap();
        assert_eq!(hdr.version, VERSION_VOLUMETRIC);
        assert!(hdr.is_volumetric_3d());
        assert_eq!(ext.depth, d);
        assert!(ext.hpez_autotune());
        assert!(ext.bias_neutral_quant());
        assert!(ext.origin_z_reversed());

        // 2D decoder must reject v5 volumetric containers cleanly.
        assert!(crate::codec::decode_frame(&sgp, 0, DecodeLevel::L3Full).is_err());

        for lv in [
            DecodeLevel::L1Coarse,
            DecodeLevel::L2Mid,
            DecodeLevel::L3Full,
        ] {
            let full = decode_volume(&sgp, 0, lv).unwrap();
            let full_sc = decode_volume_scalar(&sgp, 0, lv).unwrap();
            assert_eq!(full.values.len(), full_sc.values.len());
            for (a, b) in full.values.iter().zip(full_sc.values.iter()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
            if lv == DecodeLevel::L3Full {
                let mut max_err = 0.0f32;
                for (&orig, &hat) in data.iter().zip(full.values.iter()) {
                    if orig.to_bits() == nd {
                        assert_eq!(hat.to_bits(), nd);
                    } else {
                        let e = (orig - hat).abs();
                        if e > max_err {
                            max_err = e;
                        }
                    }
                }
                assert!(max_err <= eb, "max_err {max_err} > eb {eb}");
                for &(x, y, z, val) in &lms {
                    assert!((full.values[idx3(x, y, z, w as usize, h as usize)] - val).abs() <= eb);
                }
            }
        }

        let full = decode_volume(&sgp, 0, DecodeLevel::L3Full).unwrap();
        let roi = Roi3D {
            x: 12,
            y: 14,
            z: 8,
            width: 24,
            height: 18,
            depth: 12,
        };
        let sub = decode_roi3d(&sgp, 0, roi, DecodeLevel::L3Full).unwrap();
        for dz in 0..roi.depth {
            for dy in 0..roi.height {
                for dx in 0..roi.width {
                    let fv = full.values[idx3(
                        (roi.x + dx) as usize,
                        (roi.y + dy) as usize,
                        (roi.z + dz) as usize,
                        w as usize,
                        h as usize,
                    )];
                    let rv = sub.values[idx3(
                        dx as usize,
                        dy as usize,
                        dz as usize,
                        roi.width as usize,
                        roi.height as usize,
                    )];
                    assert_eq!(fv.to_bits(), rv.to_bits());
                }
            }
        }
        // Check XY, XZ, YZ orthoslices match full decode bit-for-bit.
        let s_xy = decode_slice(&sgp, 0, SliceAxis::Xy { z: 19 }, DecodeLevel::L3Full).unwrap();
        for y in 0..h as usize {
            for x in 0..w as usize {
                assert_eq!(
                    s_xy.values[y * w as usize + x].to_bits(),
                    full.values[idx3(x, y, 19, w as usize, h as usize)].to_bits()
                );
            }
        }
        let s_xz = decode_slice(&sgp, 0, SliceAxis::Xz { y: 17 }, DecodeLevel::L3Full).unwrap();
        for z in 0..d as usize {
            for x in 0..w as usize {
                assert_eq!(
                    s_xz.values[z * w as usize + x].to_bits(),
                    full.values[idx3(x, 17, z, w as usize, h as usize)].to_bits()
                );
            }
        }
        let s_yz = decode_slice(&sgp, 0, SliceAxis::Yz { x: 29 }, DecodeLevel::L3Full).unwrap();
        for z in 0..d as usize {
            for y in 0..h as usize {
                assert_eq!(
                    s_yz.values[z * h as usize + y].to_bits(),
                    full.values[idx3(29, y, z, w as usize, h as usize)].to_bits()
                );
            }
        }
    }

    #[test]
    fn vol3d_lossless_and_series_pframes() {
        let (w, h, d) = (20u32, 18u32, 16u32);
        let mut f0 = synthetic_field_3d(w, h, d);
        f0[0] = -0.0;
        f0[1] = f32::from_bits(1); // subnormal
        let f1: Vec<f32> = f0.iter().map(|&v| v + 0.05).collect();
        let f2: Vec<f32> = f0.iter().map(|&v| v + 0.12).collect();
        let spec = VolumeSpec {
            width: w,
            height: h,
            depth: d,
            origin_xyz: [0.0; 3],
            cell_size_xyz: [1.0; 3],
            origin_bottom_left: false,
            origin_z_reversed: false,
            axis_unit_kind: AxisUnitKind::ReciprocalMeter,
            nodata_bits: None,
        };
        let opts = Vol3DOptions {
            bricks: BrickConfig3D {
                brick_xy: 16,
                brick_z: 16,
            },
            hpez_autotune: false,
            bias_neutral_quant: false,
            periodic_xyz: true,
            l1_coarse_mult: 1.0,
            keyframe_interval: 10,
        };
        let lossless =
            encode_volume_series(&spec, &[&f0, &f1, &f2], ErrorBound::Lossless, &opts).unwrap();
        for (idx, expected) in [&f0, &f1, &f2].iter().enumerate() {
            let dec = decode_volume(&lossless, idx as u32, DecodeLevel::L3Full).unwrap();
            for (&a, &b) in expected.iter().zip(dec.values.iter()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
        let lossy =
            encode_volume_series(&spec, &[&f0, &f1, &f2], ErrorBound::Abs(1e-3), &opts).unwrap();
        for (idx, expected) in [&f0, &f1, &f2].iter().enumerate() {
            let dec = decode_volume(&lossy, idx as u32, DecodeLevel::L3Full).unwrap();
            for (&a, &b) in expected.iter().zip(dec.values.iter()) {
                assert!((a - b).abs() <= 1e-3);
            }
        }
    }

    #[test]
    fn vol3d_bias_neutral_zero_mean_field() {
        let (w, h, d) = (32u32, 32u32, 16u32);
        let mut data = Vec::with_capacity((w * h * d) as usize);
        for z in 0..d {
            for y in 0..h {
                for x in 0..w {
                    let v = 0.25 * (x as f32 * 0.31).sin() * (y as f32 * 0.27).cos()
                        + 0.15 * (z as f32 * 0.43).sin();
                    data.push(v);
                }
            }
        }
        let spec = VolumeSpec {
            width: w,
            height: h,
            depth: d,
            origin_xyz: [0.0; 3],
            cell_size_xyz: [1.0; 3],
            origin_bottom_left: false,
            origin_z_reversed: false,
            axis_unit_kind: AxisUnitKind::Dimensionless,
            nodata_bits: None,
        };
        let opts = Vol3DOptions {
            bias_neutral_quant: true,
            ..Vol3DOptions::default()
        };
        let eb = 1e-3_f32;
        let sgp = encode_volume(&spec, &data, ErrorBound::Abs(eb), &opts).unwrap();
        let dec = decode_volume(&sgp, 0, DecodeLevel::L3Full).unwrap();
        let mean_err: f64 = data
            .iter()
            .zip(dec.values.iter())
            .map(|(&a, &b)| f64::from(a) - f64::from(b))
            .sum::<f64>()
            / (data.len() as f64);
        assert!(
            mean_err.abs() <= 0.05 * f64::from(eb),
            "mean_err={mean_err}"
        );
    }

    #[test]
    fn vol3d_adversarial_rejection() {
        let spec = VolumeSpec {
            width: 16,
            height: 16,
            depth: 16,
            origin_xyz: [0.0; 3],
            cell_size_xyz: [1.0; 3],
            origin_bottom_left: false,
            origin_z_reversed: false,
            axis_unit_kind: AxisUnitKind::Meters,
            nodata_bits: None,
        };
        let data = synthetic_field_3d(16, 16, 16);
        let opts = Vol3DOptions {
            bricks: BrickConfig3D {
                brick_xy: 16,
                brick_z: 16,
            },
            ..Vol3DOptions::default()
        };
        let valid = encode_volume(&spec, &data, ErrorBound::Abs(1e-3), &opts).unwrap();

        // Truncated ext header
        assert!(read_volume_header(&valid[..70]).is_err());
        // Corrupt ext CRC
        let mut bad_crc = valid.clone();
        bad_crc[92] ^= 0xFF;
        assert!(read_volume_header(&bad_crc).is_err());
        // Corrupt brick CRC
        let mut bad_bcrc = valid.clone();
        let dir_end = HEADER_LEN + VOL3D_EXT_LEN + FRAME_DIR_ENTRY_LEN;
        bad_bcrc[dir_end + 20] ^= 0x01;
        assert!(decode_volume(&bad_bcrc, 0, DecodeLevel::L3Full).is_err());
        // depth < 2 with recomputed ext CRC
        let mut bad_depth = valid.clone();
        bad_depth[64..68].copy_from_slice(&1u32.to_le_bytes());
        let ec = crc32c(&bad_depth[64..92]);
        bad_depth[92..96].copy_from_slice(&ec.to_le_bytes());
        assert!(read_volume_header(&bad_depth).is_err());
        // Non-finite input without NoData
        let mut nf = data;
        nf[5] = f32::NAN;
        assert_eq!(
            encode_volume(&spec, &nf, ErrorBound::Abs(1e-3), &opts),
            Err(GridError::NonFiniteInput)
        );
    }

    #[test]
    fn v4_2d_encode_untouched_by_vol3d() {
        let spec = crate::codec::GridSpec {
            width: 64,
            height: 64,
            origin_x_m: 0.0,
            origin_y_m: 0.0,
            cell_size_x_m: 1.0,
            cell_size_y_m: 1.0,
            origin_bottom_left: false,
            nodata_bits: None,
        };
        let vals = vec![10.0f32; 64 * 64];
        let sgp2d = crate::codec::encode_grid(&spec, &vals, ErrorBound::Abs(1e-3), 64).unwrap();
        assert_eq!(sgp2d[4], crate::format::VERSION);
        assert_eq!(sgp2d[5] & FLAG_VOLUMETRIC_3D, 0);
        assert!(read_volume_header(&sgp2d).is_err());
    }
}
