//! 3-level STZ hierarchical decomposition (`arxiv:2509.01626`) with uniform
//! error-bounded quantization, lossless IEEE-754 XOR mode, and Recoil rANS entropy coding.
//!
//! Tile hierarchy (for a tile of valid dimensions `tw x th`, `1 <= tw, th <= 256`):
//! - **L1 (stride-4):** `(4*i, 4*j)` on `l1_w x l1_h` grid (`ceil(tw/4) x ceil(th/4)`),
//!   predicted with 1D cubic edge / 2D 2nd-order mixed Lorenzo interior, `eb_l1 = eb * 0.5`.
//! - **L2 (stride-2):** refines `l1_w x l1_h` into `l2_w x l2_h` (`ceil(tw/2) x ceil(th/2)`),
//!   sub-lattices `B`, `C`, `D` via directional 1D cubic spline (`[-1, 9, 9, -1]/16` interior,
//!   quadratic boundary), `eb_l2 = eb * 0.75`.
//! - **L3 (stride-1):** refines `l2_w x l2_h` into `tw x th`, sub-lattices `b`, `c`, `d` via
//!   the same directional 1D cubic spline kernel, `eb_l3 = eb`.

use alloc::vec;
use alloc::vec::Vec;

use crate::bitmask::{decode_bitmask, encode_bitmask};
use crate::error::GridError;
use crate::format::read_u32_le;
use crate::rans::{decode_rans, encode_rans};

/// Quantizer center symbol in primary 8-bit stream (`sym = q + 128`, `q in -127..=126`).
const SYM_CENTER: i32 = 128;
/// Escape symbol for unpredictable IEEE-754 `f32` outliers.
const SYM_OUTLIER: u8 = 0;
/// Escape symbol for extended 16-bit quantization bins (`|q| < 32768` outside `-127..=126`).
const SYM_EXT_Q: u8 = 255;
/// Quantizer radius `R = 2^15 = 32768` (`q in -32767..=32767`).
const QUANT_RADIUS: i32 = 32_768;

/// Sub-block flag bits.
const SUB_HAS_NODATA: u8 = 1 << 0;
const SUB_HAS_EFFECTIVE_EB: u8 = 1 << 1;
const SUB_HAS_EXT_Q: u8 = 1 << 2;
const SUB_HAS_OUTLIERS: u8 = 1 << 3;
const SUB_ALL_ZERO_Q: u8 = 1 << 4;

/// Extended quantization stream encoding modes.
const EXT_MODE_RAW: u8 = 0;
const EXT_MODE_RANS: u8 = 1;

/// Minimum symbol count before enabling multi-split Recoil tables on a per-tile stream.
const RECOIL_SPLIT_THRESHOLD: usize = 32_768;

/// Coarse multiplier for L1 preview quantization; L2 refines L1 points down to `eb * 0.5`
/// before predicting stride-2 sub-lattices so L1 preview prefix stays compact (`<= 10%`)
/// while L2/L3 achieve full precision with zero error amplification.
const L1_COARSE_MULT: f32 = 120.0;

/// Encoded payloads for one tile's three progressive levels.
pub(crate) struct EncodedTileLevels {
    pub l1: Vec<u8>,
    pub l2: Vec<u8>,
    pub l3: Vec<u8>,
}

/// Reconstructed tile buffers carried across P-frames on encode.
pub(crate) struct TileReconState {
    pub l1_coarse: Vec<f32>,
    pub full: Vec<f32>,
}

/// Decoded per-tile output for a requested `DecodeLevel`.
pub(crate) struct DecodedTile {
    /// Decoded level values (`level_w * level_h`, row-major, finite/filled before mask apply).
    pub values: Vec<f32>,
    /// Coarse L1 reconstruction (`l1_w * l1_h`), carried across P-frames for L1 consistency.
    pub l1_coarse: Vec<f32>,
    /// Optional tile-local full-resolution NoData bitmask (`tw * th` bits, LSB-first).
    pub mask: Option<Vec<u8>>,
}

#[inline(always)]
pub(crate) fn abs_f32(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7FFF_FFFF)
}

#[inline(always)]
fn abs_f64(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & 0x7FFF_FFFF_FFFF_FFFF)
}

#[inline(always)]
fn round_f64_to_i32(x: f64) -> i32 {
    if x >= 0.0 {
        (x + 0.5) as i32
    } else {
        (x - 0.5) as i32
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

/// Accumulator for quantized residuals in one level of a tile.
struct QuantStream {
    syms: Vec<u8>,
    ext_q: Vec<i16>,
    outliers: Vec<u32>,
    all_zero: bool,
}

impl QuantStream {
    fn with_capacity(n: usize) -> Self {
        Self {
            syms: Vec::with_capacity(n),
            ext_q: Vec::new(),
            outliers: Vec::new(),
            all_zero: true,
        }
    }

    /// Quantize `target` against predictor `pred` (with optional temporal `base` added on P-frames).
    ///
    /// Returns reconstructed `delta_hat` (or `x_hat` when `base == 0.0`) that strictly satisfies
    /// `|target - (base + delta_hat)| <= eb` in both `f32` and `f64`.
    #[inline(always)]
    fn push_quant(&mut self, target: f32, base: f32, pred_delta: f32, eb: f32, step: f32) -> f32 {
        let total_pred = base + pred_delta;
        if eb > 0.0 && total_pred.is_finite() {
            let diff = f64::from(target) - f64::from(total_pred);
            let inv_step_f64 = 1.0 / (2.0 * f64::from(eb));
            let qf = diff * inv_step_f64;
            if abs_f64(qf) < (QUANT_RADIUS as f64) - 0.5 {
                let q = round_f64_to_i32(qf);
                if q > -QUANT_RADIUS && q < QUANT_RADIUS {
                    let delta_hat = pred_delta + (q as f32) * step;
                    let x_hat = base + delta_hat;
                    let err_f32 = abs_f32(target - x_hat);
                    let err_f64 = abs_f64(f64::from(target) - f64::from(x_hat));
                    if x_hat.is_finite() && err_f32 <= eb && err_f64 <= f64::from(eb) {
                        self.emit_q(q);
                        return delta_hat;
                    }
                }
            }
        } else if eb == 0.0 && total_pred.is_finite() && abs_f32(target - total_pred) == 0.0 {
            self.emit_q(0);
            return pred_delta;
        }

        // Exact IEEE-754 fallback guarantees strict error bound under any FP rounding edge case.
        self.all_zero = false;
        self.syms.push(SYM_OUTLIER);
        self.outliers.push(target.to_bits());
        target - base
    }

    #[inline(always)]
    fn emit_q(&mut self, q: i32) {
        if q != 0 {
            self.all_zero = false;
        }
        if (-127..=126).contains(&q) {
            self.syms.push((q + SYM_CENTER) as u8);
        } else {
            self.syms.push(SYM_EXT_Q);
            self.ext_q.push(q as i16);
        }
    }

    fn write_payload(&self, out: &mut Vec<u8>, extra_flags: u8, prefix: &[u8]) -> Result<(), GridError> {
        let mut flags = extra_flags;
        if !self.ext_q.is_empty() {
            flags |= SUB_HAS_EXT_Q;
        }
        if !self.outliers.is_empty() {
            flags |= SUB_HAS_OUTLIERS;
        }
        if self.all_zero {
            flags |= SUB_ALL_ZERO_Q;
        }
        out.push(flags);
        out.extend_from_slice(prefix);

        if !self.all_zero && !self.syms.is_empty() {
            let encoded = encode_rans(&self.syms, split_count_for(self.syms.len()))?;
            out.extend_from_slice(&(encoded.len() as u32).to_le_bytes());
            out.extend_from_slice(&encoded);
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
                let lo_enc = encode_rans(&lo, 0)?;
                let hi_enc = encode_rans(&hi, 0)?;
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

/// Decoded quantization side-streams for one level of a tile.
struct QuantDecoder {
    all_zero: bool,
    syms: Vec<u8>,
    ext_q: Vec<i16>,
    outliers: Vec<u32>,
    sym_idx: usize,
    ext_idx: usize,
    out_idx: usize,
}

impl QuantDecoder {
    fn parse(
        data: &[u8],
        cursor: &mut usize,
        flags: u8,
        expected_syms: usize,
    ) -> Result<Self, GridError> {
        let all_zero = (flags & SUB_ALL_ZERO_Q) != 0;
        let syms = if !all_zero && expected_syms > 0 {
            let sym_len = read_u32_checked(data, cursor)? as usize;
            let sym_slice = read_slice_checked(data, cursor, sym_len)?;
            decode_rans(sym_slice, expected_syms)?
        } else {
            Vec::new()
        };

        let ext_q = if (flags & SUB_HAS_EXT_Q) != 0 {
            let ext_count = read_u32_checked(data, cursor)? as usize;
            if ext_count > expected_syms {
                return Err(GridError::CorruptTilePayload("ext_q count exceeds symbols"));
            }
            let mode = read_u8_checked(data, cursor)?;
            match mode {
                EXT_MODE_RAW => {
                    let bytes = read_slice_checked(data, cursor, ext_count * 2)?;
                    let mut out = Vec::with_capacity(ext_count);
                    for chunk in bytes.chunks_exact(2) {
                        out.push(i16::from_le_bytes([chunk[0], chunk[1]]));
                    }
                    out
                }
                EXT_MODE_RANS => {
                    let lo_len = read_u32_checked(data, cursor)? as usize;
                    let lo_slice = read_slice_checked(data, cursor, lo_len)?;
                    let hi_len = read_u32_checked(data, cursor)? as usize;
                    let hi_slice = read_slice_checked(data, cursor, hi_len)?;
                    let lo = decode_rans(lo_slice, ext_count)?;
                    let hi = decode_rans(hi_slice, ext_count)?;
                    let mut out = Vec::with_capacity(ext_count);
                    for i in 0..ext_count {
                        let zz = u16::from_le_bytes([lo[i], hi[i]]);
                        let q = ((zz >> 1) as i16) ^ -((zz & 1) as i16);
                        out.push(q);
                    }
                    out
                }
                _ => return Err(GridError::CorruptTilePayload("invalid ext_q mode")),
            }
        } else {
            Vec::new()
        };

        let outliers = if (flags & SUB_HAS_OUTLIERS) != 0 {
            let out_count = read_u32_checked(data, cursor)? as usize;
            if out_count > expected_syms {
                return Err(GridError::CorruptTilePayload("outlier count exceeds symbols"));
            }
            let bytes = read_slice_checked(data, cursor, out_count * 4)?;
            let mut out = Vec::with_capacity(out_count);
            for chunk in bytes.chunks_exact(4) {
                out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            out
        } else {
            Vec::new()
        };

        if *cursor > data.len() {
            return Err(GridError::TruncatedInput);
        }

        Ok(Self {
            all_zero,
            syms,
            ext_q,
            outliers,
            sym_idx: 0,
            ext_idx: 0,
            out_idx: 0,
        })
    }

    fn parse_exact(
        data: &[u8],
        cursor: &mut usize,
        flags: u8,
        expected_syms: usize,
    ) -> Result<Self, GridError> {
        let dec = Self::parse(data, cursor, flags, expected_syms)?;
        if *cursor != data.len() {
            return Err(GridError::CorruptTilePayload("trailing bytes in tile level"));
        }
        Ok(dec)
    }

    #[inline(always)]
    fn next_delta(&mut self, base: f32, pred_delta: f32, step: f32) -> Result<f32, GridError> {
        if self.all_zero {
            return Ok(pred_delta);
        }
        let s = self.syms[self.sym_idx];
        self.sym_idx += 1;
        if s != SYM_OUTLIER && s != SYM_EXT_Q {
            return Ok(pred_delta + ((i32::from(s) - SYM_CENTER) as f32) * step);
        }
        if s == SYM_EXT_Q {
            if self.ext_idx >= self.ext_q.len() {
                return Err(GridError::CorruptTilePayload("ext_q stream underflow"));
            }
            let q = i32::from(self.ext_q[self.ext_idx]);
            self.ext_idx += 1;
            return Ok(pred_delta + (q as f32) * step);
        }
        if self.out_idx >= self.outliers.len() {
            return Err(GridError::CorruptTilePayload("outlier stream underflow"));
        }
        let target = f32::from_bits(self.outliers[self.out_idx]);
        self.out_idx += 1;
        Ok(target - base)
    }

    fn finish(self) -> Result<(), GridError> {
        if !self.all_zero && self.sym_idx != self.syms.len() {
            return Err(GridError::CorruptTilePayload("unused symbols"));
        }
        if self.ext_idx != self.ext_q.len() || self.out_idx != self.outliers.len() {
            return Err(GridError::CorruptTilePayload("unused side-stream entries"));
        }
        Ok(())
    }
}

/// 4-plane XOR residual encoder for exact lossless IEEE-754 `f32` mode.
struct XorPlanes {
    b0: Vec<u8>,
    b1: Vec<u8>,
    b2: Vec<u8>,
    b3: Vec<u8>,
}

impl XorPlanes {
    fn with_capacity(n: usize) -> Self {
        Self {
            b0: Vec::with_capacity(n),
            b1: Vec::with_capacity(n),
            b2: Vec::with_capacity(n),
            b3: Vec::with_capacity(n),
        }
    }

    #[inline(always)]
    fn push(&mut self, target: f32, pred: f32) {
        let xor = target.to_bits() ^ pred.to_bits();
        self.b0.push(xor as u8);
        self.b1.push((xor >> 8) as u8);
        self.b2.push((xor >> 16) as u8);
        self.b3.push((xor >> 24) as u8);
    }

    fn write_to(&self, out: &mut Vec<u8>) -> Result<(), GridError> {
        let splits = split_count_for(self.b0.len());
        for plane in [&self.b0, &self.b1, &self.b2, &self.b3] {
            let enc = encode_rans(plane, splits)?;
            out.extend_from_slice(&(enc.len() as u32).to_le_bytes());
            out.extend_from_slice(&enc);
        }
        Ok(())
    }
}

struct XorDecoder {
    b0: Vec<u8>,
    b1: Vec<u8>,
    b2: Vec<u8>,
    b3: Vec<u8>,
    idx: usize,
}

impl XorDecoder {
    fn parse(data: &[u8], cursor: &mut usize, count: usize) -> Result<Self, GridError> {
        if count == 0 {
            if *cursor != data.len() {
                return Err(GridError::CorruptTilePayload("trailing lossless bytes"));
            }
            return Ok(Self {
                b0: Vec::new(),
                b1: Vec::new(),
                b2: Vec::new(),
                b3: Vec::new(),
                idx: 0,
            });
        }
        let mut planes = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for plane in &mut planes {
            let len = read_u32_checked(data, cursor)? as usize;
            let slice = read_slice_checked(data, cursor, len)?;
            *plane = decode_rans(slice, count)?;
        }
        if *cursor != data.len() {
            return Err(GridError::CorruptTilePayload("trailing lossless bytes"));
        }
        let [b0, b1, b2, b3] = planes;
        Ok(Self {
            b0,
            b1,
            b2,
            b3,
            idx: 0,
        })
    }

    #[inline(always)]
    fn next_f32(&mut self, pred: f32) -> f32 {
        let i = self.idx;
        self.idx += 1;
        let xor = u32::from_le_bytes([self.b0[i], self.b1[i], self.b2[i], self.b3[i]]);
        f32::from_bits(pred.to_bits() ^ xor)
    }
}

// ---------------------------------------------------------------------------
// STZ 1D cubic / quadratic prediction stencils
// ---------------------------------------------------------------------------

/// Predict an L1 base cell `(i, j)` from already-reconstructed neighbors on an `l1_w x l1_h` grid.
#[inline(always)]
fn predict_l1(grid: &[f32], l1_w: usize, i: usize, j: usize) -> f32 {
    if j == 0 {
        if i == 1 {
            grid[0]
        } else {
            2.0 * grid[i - 1] - grid[i - 2]
        }
    } else if i == 0 {
        if j == 1 {
            grid[0]
        } else {
            2.0 * grid[(j - 1) * l1_w] - grid[(j - 2) * l1_w]
        }
    } else {
        let row = j * l1_w;
        let prev = (j - 1) * l1_w;
        grid[row + i - 1] + grid[prev + i] - grid[prev + i - 1]
    }
}

/// 1D cubic/quadratic stencil along a row for odd index `x` (even indices `0, 2, ...` are known).
#[inline(always)]
fn predict_1d_row_odd(row: &[f32], x: usize, w: usize) -> f32 {
    if x + 1 < w {
        // Interpolating between x-1 and x+1
        let has_left = x >= 3;
        let has_right = x + 3 < w;
        if has_left && has_right {
            (-row[x - 3] + 9.0 * row[x - 1] + 9.0 * row[x + 1] - row[x + 3]) * 0.0625
        } else if has_right {
            (3.0 * row[x - 1] + 6.0 * row[x + 1] - row[x + 3]) * 0.125
        } else if has_left {
            (-row[x - 3] + 6.0 * row[x - 1] + 3.0 * row[x + 1]) * 0.125
        } else {
            0.5 * (row[x - 1] + row[x + 1])
        }
    } else {
        // Trailing odd boundary x == w - 1 (w is even): extrapolate from x-1, x-3, x-5
        if x >= 5 {
            (3.0 * row[x - 5] - 10.0 * row[x - 3] + 15.0 * row[x - 1]) * 0.125
        } else if x >= 3 {
            1.5 * row[x - 1] - 0.5 * row[x - 3]
        } else {
            row[x - 1]
        }
    }
}

/// 1D cubic/quadratic stencil along column `x` for odd row `y` (even rows `0, 2, ...` are known).
#[inline(always)]
fn predict_1d_col_odd(grid: &[f32], w: usize, h: usize, x: usize, y: usize) -> f32 {
    if y + 1 < h {
        let has_up = y >= 3;
        let has_down = y + 3 < h;
        if has_up && has_down {
            (-grid[(y - 3) * w + x]
                + 9.0 * grid[(y - 1) * w + x]
                + 9.0 * grid[(y + 1) * w + x]
                - grid[(y + 3) * w + x])
                * 0.0625
        } else if has_down {
            (3.0 * grid[(y - 1) * w + x]
                + 6.0 * grid[(y + 1) * w + x]
                - grid[(y + 3) * w + x])
                * 0.125
        } else if has_up {
            (-grid[(y - 3) * w + x]
                + 6.0 * grid[(y - 1) * w + x]
                + 3.0 * grid[(y + 1) * w + x])
                * 0.125
        } else {
            0.5 * (grid[(y - 1) * w + x] + grid[(y + 1) * w + x])
        }
    } else if y >= 5 {
        (3.0 * grid[(y - 5) * w + x]
            - 10.0 * grid[(y - 3) * w + x]
            + 15.0 * grid[(y - 1) * w + x])
            * 0.125
    } else if y >= 3 {
        1.5 * grid[(y - 1) * w + x] - 0.5 * grid[(y - 3) * w + x]
    } else {
        grid[(y - 1) * w + x]
    }
}

/// Directional 1D cubic/quadratic stencil for `(odd x, odd y)` using `C` (row) and `B` (col).
#[inline(always)]
fn predict_d_point(grid: &[f32], w: usize, h: usize, x: usize, y: usize) -> f32 {
    let row = &grid[y * w..(y + 1) * w];
    let x_interp = x + 1 < w;
    let y_interp = y + 1 < h;
    if x_interp && y_interp {
        let gx = abs_f32(row[x + 1] - row[x - 1]);
        let gy = abs_f32(grid[(y + 1) * w + x] - grid[(y - 1) * w + x]);
        if gx <= gy {
            predict_1d_row_odd(row, x, w)
        } else {
            predict_1d_col_odd(grid, w, h, x, y)
        }
    } else if x_interp {
        predict_1d_row_odd(row, x, w)
    } else if y_interp {
        predict_1d_col_odd(grid, w, h, x, y)
    } else {
        // Bottom-right corner when both w and h are even
        let px = predict_1d_row_odd(row, x, w);
        let py = predict_1d_col_odd(grid, w, h, x, y);
        0.5 * (px + py)
    }
}

// ---------------------------------------------------------------------------
// Lossy tile encoder & progressive decoder
// ---------------------------------------------------------------------------

#[inline(always)]
fn coarse_l1_eb(eb: f32) -> f32 {
    let scaled = eb * L1_COARSE_MULT;
    if scaled.is_finite() && (2.0 * scaled).is_finite() {
        scaled
    } else {
        eb
    }
}

/// Encode one lossy tile (`tw x th`) into L1, L2, L3 byte payloads and return the
/// reconstructed tile state (used as `prev` for subsequent P-frames).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_tile_lossy(
    tile_filled: &[f32],
    prev_state: Option<&TileReconState>,
    tile_mask: Option<&[u8]>,
    tw: usize,
    th: usize,
    eb: f32,
    write_effective_eb: bool,
) -> Result<(EncodedTileLevels, TileReconState), GridError> {
    let l1_w = tw.div_ceil(4);
    let l1_h = th.div_ceil(4);
    let l2_w = tw.div_ceil(2);
    let l2_h = th.div_ceil(2);

    let eb_l1_coarse = coarse_l1_eb(eb);
    let eb_l1_fine = eb * 0.5;
    let eb_l2 = eb * 0.75;
    let eb_l3 = eb;
    let step_l1_coarse = 2.0 * eb_l1_coarse;
    let step_l1_fine = 2.0 * eb_l1_fine;
    let step_l2 = 2.0 * eb_l2;
    let step_l3 = 2.0 * eb_l3;

    let prev_l1_coarse = prev_state.map(|s| s.l1_coarse.as_slice());
    let prev_full = prev_state.map(|s| s.full.as_slice());

    // --- Level 1 (stride-4 coarse preview) ---
    let mut l1_coarse_delta = vec![0.0f32; l1_w * l1_h];
    let mut l1_coarse_recon = vec![0.0f32; l1_w * l1_h];
    let anchor = tile_filled[0];

    let l1_sym_count = l1_w * l1_h - 1;
    let mut q_l1 = QuantStream::with_capacity(l1_sym_count);
    encode_l1_hierarchy_lossy(
        tile_filled,
        prev_l1_coarse,
        tw,
        l1_w,
        l1_h,
        eb_l1_coarse,
        step_l1_coarse,
        &mut l1_coarse_delta,
        &mut l1_coarse_recon,
        &mut q_l1,
    );

    let mut l1_prefix = Vec::new();
    let mut l1_extra_flags = 0u8;
    if write_effective_eb {
        l1_extra_flags |= SUB_HAS_EFFECTIVE_EB;
        l1_prefix.extend_from_slice(&eb.to_le_bytes());
    }
    l1_prefix.extend_from_slice(&anchor.to_le_bytes());
    if let Some(mask_bytes) = tile_mask {
        l1_extra_flags |= SUB_HAS_NODATA;
        let enc_mask = encode_bitmask(mask_bytes, tw * th)?;
        l1_prefix.extend_from_slice(&(enc_mask.len() as u32).to_le_bytes());
        l1_prefix.extend_from_slice(&enc_mask);
    }
    let mut l1_out = Vec::new();
    q_l1.write_payload(&mut l1_out, l1_extra_flags, &l1_prefix)?;

    // --- Level 2: first refine L1 coarse -> L1 fine (eb * 0.5), then predict B, C, D ---
    let mut l1_fine_recon = vec![0.0f32; l1_w * l1_h];
    let mut l1_fine_delta = vec![0.0f32; l1_w * l1_h];
    l1_fine_recon[0] = anchor;
    l1_fine_delta[0] = anchor - prev_full.map_or(0.0, |p| p[0]);

    let mut q_l1_ref = QuantStream::with_capacity(l1_sym_count);
    for j in 0..l1_h {
        let fy = j * 4;
        for i in 0..l1_w {
            if i == 0 && j == 0 {
                continue;
            }
            let idx = j * l1_w + i;
            let fidx = fy * tw + i * 4;
            let target = tile_filled[fidx];
            let coarse = l1_coarse_recon[idx];
            let ref_delta = q_l1_ref.push_quant(target, coarse, 0.0, eb_l1_fine, step_l1_fine);
            let fine = coarse + ref_delta;
            l1_fine_recon[idx] = fine;
            let prev_v = prev_full.map_or(0.0, |p| p[fidx]);
            l1_fine_delta[idx] = fine - prev_v;
        }
    }

    let mut l2_delta = vec![0.0f32; l2_w * l2_h];
    let mut l2_recon = vec![0.0f32; l2_w * l2_h];
    for j in 0..l1_h {
        for i in 0..l1_w {
            l2_delta[(j * 2) * l2_w + (i * 2)] = l1_fine_delta[j * l1_w + i];
            l2_recon[(j * 2) * l2_w + (i * 2)] = l1_fine_recon[j * l1_w + i];
        }
    }

    let l2_count = l2_w * l2_h - l1_w * l1_h;
    let mut l2_out = Vec::new();
    if l1_sym_count > 0 || l2_count > 0 {
        q_l1_ref.write_payload(&mut l2_out, 0, &[])?;
        if l2_count > 0 {
            let mut q_l2 = QuantStream::with_capacity(l2_count);
            encode_refine_lossy(
                &mut l2_delta,
                &mut l2_recon,
                l2_w,
                l2_h,
                |x, y| {
                    let fidx = (y * 2) * tw + (x * 2);
                    (tile_filled[fidx], prev_full.map_or(0.0, |p| p[fidx]))
                },
                eb_l2,
                step_l2,
                &mut q_l2,
            );
            q_l2.write_payload(&mut l2_out, 0, &[])?;
        }
    }

    // --- Level 3 (stride-1) ---
    let mut l3_delta = vec![0.0f32; tw * th];
    let mut l3_recon = vec![0.0f32; tw * th];
    for j in 0..l2_h {
        for i in 0..l2_w {
            l3_delta[(j * 2) * tw + (i * 2)] = l2_delta[j * l2_w + i];
            l3_recon[(j * 2) * tw + (i * 2)] = l2_recon[j * l2_w + i];
        }
    }

    let l3_count = tw * th - l2_w * l2_h;
    let mut l3_out = Vec::new();
    if l3_count > 0 {
        let mut q_l3 = QuantStream::with_capacity(l3_count);
        encode_refine_lossy(
            &mut l3_delta,
            &mut l3_recon,
            tw,
            th,
            |x, y| {
                let fidx = y * tw + x;
                (tile_filled[fidx], prev_full.map_or(0.0, |p| p[fidx]))
            },
            eb_l3,
            step_l3,
            &mut q_l3,
        );
        q_l3.write_payload(&mut l3_out, 0, &[])?;
    }

    Ok((
        EncodedTileLevels {
            l1: l1_out,
            l2: l2_out,
            l3: l3_out,
        },
        TileReconState {
            l1_coarse: l1_coarse_recon,
            full: l3_recon,
        },
    ))
}

#[allow(clippy::too_many_arguments)]
fn encode_l1_hierarchy_lossy(
    tile_filled: &[f32],
    prev_l1_coarse: Option<&[f32]>,
    tw: usize,
    l1_w: usize,
    l1_h: usize,
    eb_l1: f32,
    step_l1: f32,
    l1_delta: &mut [f32],
    l1_recon: &mut [f32],
    q_l1: &mut QuantStream,
) {
    let base_00 = prev_l1_coarse.map_or(0.0, |p| p[0]);
    let anchor = tile_filled[0];

    if l1_w <= 4 && l1_h <= 4 {
        l1_recon[0] = anchor;
        l1_delta[0] = anchor - base_00;
        for j in 0..l1_h {
            let fy = j * 4;
            for i in 0..l1_w {
                if i == 0 && j == 0 {
                    continue;
                }
                let fidx = fy * tw + i * 4;
                let target = tile_filled[fidx];
                let base = prev_l1_coarse.map_or(0.0, |p| p[j * l1_w + i]);
                let pred = predict_l1(l1_delta, l1_w, i, j);
                let d_hat = q_l1.push_quant(target, base, pred, eb_l1, step_l1);
                l1_delta[j * l1_w + i] = d_hat;
                l1_recon[j * l1_w + i] = base + d_hat;
            }
        }
        return;
    }

    // Internal 3-stage hierarchy inside L1: L1a (stride-16) -> L1b (stride-8) -> L1c (stride-4)
    let m_w = l1_w.div_ceil(2);
    let m_h = l1_h.div_ceil(2);
    let b_w = m_w.div_ceil(2);
    let b_h = m_h.div_ceil(2);

    let mut a_delta = vec![0.0f32; b_w * b_h];
    let mut a_recon = vec![0.0f32; b_w * b_h];
    a_recon[0] = anchor;
    a_delta[0] = anchor - base_00;

    for j in 0..b_h {
        let fy = j * 16;
        for i in 0..b_w {
            if i == 0 && j == 0 {
                continue;
            }
            let fidx = fy * tw + i * 16;
            let target = tile_filled[fidx];
            let base = prev_l1_coarse.map_or(0.0, |p| p[(j * 4) * l1_w + (i * 4)]);
            let pred = predict_l1(&a_delta, b_w, i, j);
            let d_hat = q_l1.push_quant(target, base, pred, eb_l1, step_l1);
            a_delta[j * b_w + i] = d_hat;
            a_recon[j * b_w + i] = base + d_hat;
        }
    }

    let mut b_delta = vec![0.0f32; m_w * m_h];
    let mut b_recon = vec![0.0f32; m_w * m_h];
    for j in 0..b_h {
        for i in 0..b_w {
            b_delta[(j * 2) * m_w + (i * 2)] = a_delta[j * b_w + i];
            b_recon[(j * 2) * m_w + (i * 2)] = a_recon[j * b_w + i];
        }
    }
    encode_refine_lossy(
        &mut b_delta,
        &mut b_recon,
        m_w,
        m_h,
        |x, y| {
            let fidx = (y * 8) * tw + (x * 8);
            (
                tile_filled[fidx],
                prev_l1_coarse.map_or(0.0, |p| p[(y * 2) * l1_w + (x * 2)]),
            )
        },
        eb_l1,
        step_l1,
        q_l1,
    );

    for j in 0..m_h {
        for i in 0..m_w {
            l1_delta[(j * 2) * l1_w + (i * 2)] = b_delta[j * m_w + i];
            l1_recon[(j * 2) * l1_w + (i * 2)] = b_recon[j * m_w + i];
        }
    }
    encode_refine_lossy(
        l1_delta,
        l1_recon,
        l1_w,
        l1_h,
        |x, y| {
            let fidx = (y * 4) * tw + (x * 4);
            (
                tile_filled[fidx],
                prev_l1_coarse.map_or(0.0, |p| p[y * l1_w + x]),
            )
        },
        eb_l1,
        step_l1,
        q_l1,
    );
}

#[allow(clippy::too_many_arguments)]
fn decode_l1_hierarchy_lossy(
    anchor: f32,
    prev_l1_coarse: Option<&[f32]>,
    l1_w: usize,
    l1_h: usize,
    step_l1: f32,
    l1_delta: &mut [f32],
    l1_recon: &mut [f32],
    q_l1: &mut QuantDecoder,
) -> Result<(), GridError> {
    let base_00 = prev_l1_coarse.map_or(0.0, |p| p[0]);

    if l1_w <= 4 && l1_h <= 4 {
        l1_recon[0] = anchor;
        l1_delta[0] = anchor - base_00;
        for j in 0..l1_h {
            for i in 0..l1_w {
                if i == 0 && j == 0 {
                    continue;
                }
                let base = prev_l1_coarse.map_or(0.0, |p| p[j * l1_w + i]);
                let pred = predict_l1(l1_delta, l1_w, i, j);
                let d_hat = q_l1.next_delta(base, pred, step_l1)?;
                l1_delta[j * l1_w + i] = d_hat;
                l1_recon[j * l1_w + i] = base + d_hat;
            }
        }
        return Ok(());
    }

    let m_w = l1_w.div_ceil(2);
    let m_h = l1_h.div_ceil(2);
    let b_w = m_w.div_ceil(2);
    let b_h = m_h.div_ceil(2);

    let mut a_delta = vec![0.0f32; b_w * b_h];
    let mut a_recon = vec![0.0f32; b_w * b_h];
    a_recon[0] = anchor;
    a_delta[0] = anchor - base_00;

    for j in 0..b_h {
        for i in 0..b_w {
            if i == 0 && j == 0 {
                continue;
            }
            let base = prev_l1_coarse.map_or(0.0, |p| p[(j * 4) * l1_w + (i * 4)]);
            let pred = predict_l1(&a_delta, b_w, i, j);
            let d_hat = q_l1.next_delta(base, pred, step_l1)?;
            a_delta[j * b_w + i] = d_hat;
            a_recon[j * b_w + i] = base + d_hat;
        }
    }

    let mut b_delta = vec![0.0f32; m_w * m_h];
    let mut b_recon = vec![0.0f32; m_w * m_h];
    for j in 0..b_h {
        for i in 0..b_w {
            b_delta[(j * 2) * m_w + (i * 2)] = a_delta[j * b_w + i];
            b_recon[(j * 2) * m_w + (i * 2)] = a_recon[j * b_w + i];
        }
    }
    decode_refine_lossy(
        &mut b_delta,
        &mut b_recon,
        m_w,
        m_h,
        prev_l1_coarse,
        l1_w,
        2,
        step_l1,
        q_l1,
    )?;

    for j in 0..m_h {
        for i in 0..m_w {
            l1_delta[(j * 2) * l1_w + (i * 2)] = b_delta[j * m_w + i];
            l1_recon[(j * 2) * l1_w + (i * 2)] = b_recon[j * m_w + i];
        }
    }
    decode_refine_lossy(
        l1_delta,
        l1_recon,
        l1_w,
        l1_h,
        prev_l1_coarse,
        l1_w,
        1,
        step_l1,
        q_l1,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_refine_lossy<F>(
    delta: &mut [f32],
    recon: &mut [f32],
    w: usize,
    h: usize,
    sample: F,
    eb: f32,
    step: f32,
    q: &mut QuantStream,
) where
    F: Fn(usize, usize) -> (f32, f32),
{
    // Pass 1: B = (odd x, even y)
    let mut y = 0;
    while y < h {
        let row_off = y * w;
        let mut x = 1;
        while x < w {
            let pred = predict_1d_row_odd(&delta[row_off..row_off + w], x, w);
            let (target, base) = sample(x, y);
            let d_hat = q.push_quant(target, base, pred, eb, step);
            delta[row_off + x] = d_hat;
            recon[row_off + x] = base + d_hat;
            x += 2;
        }
        y += 2;
    }

    // Pass 2: C = (even x, odd y) — outer y, inner x for cache locality
    let mut y = 1;
    while y < h {
        let row_off = y * w;
        let mut x = 0;
        while x < w {
            let pred = predict_1d_col_odd(delta, w, h, x, y);
            let (target, base) = sample(x, y);
            let d_hat = q.push_quant(target, base, pred, eb, step);
            delta[row_off + x] = d_hat;
            recon[row_off + x] = base + d_hat;
            x += 2;
        }
        y += 2;
    }

    // Pass 3: D = (odd x, odd y) — directional cubic spline
    let mut y = 1;
    while y < h {
        let row_off = y * w;
        let mut x = 1;
        while x < w {
            let pred = predict_d_point(delta, w, h, x, y);
            let (target, base) = sample(x, y);
            let d_hat = q.push_quant(target, base, pred, eb, step);
            delta[row_off + x] = d_hat;
            recon[row_off + x] = base + d_hat;
            x += 2;
        }
        y += 2;
    }
}

/// Decode one lossy tile up to `target_level` (`1`, `2`, or `3`).
///
/// `prev_l1_coarse` (for P-frames) has size `l1_w * l1_h`; `prev_level_recon` has the
/// dimensions of `target_level` (`l1_w*l1_h`, `l2_w*l2_h`, or `tw*th`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_tile_lossy(
    l1_slice: &[u8],
    l2_slice: &[u8],
    l3_slice: &[u8],
    prev_l1_coarse: Option<&[f32]>,
    prev_level_recon: Option<&[f32]>,
    tw: usize,
    th: usize,
    header_eb: f32,
    expect_effective_eb: bool,
    target_level: u8,
) -> Result<DecodedTile, GridError> {
    let l1_w = tw.div_ceil(4);
    let l1_h = th.div_ceil(4);
    let l2_w = tw.div_ceil(2);
    let l2_h = th.div_ceil(2);

    // --- Parse & decode L1 (coarse preview) ---
    let mut cursor = 0usize;
    let l1_flags = read_u8_checked(l1_slice, &mut cursor)?;
    let has_eff_eb = (l1_flags & SUB_HAS_EFFECTIVE_EB) != 0;
    if has_eff_eb != expect_effective_eb {
        return Err(GridError::CorruptTilePayload("unexpected effective_eb flag"));
    }
    let eb = if has_eff_eb {
        let bits = read_u32_checked(l1_slice, &mut cursor)?;
        let v = f32::from_bits(bits);
        if !v.is_finite() || v < 0.0 {
            return Err(GridError::CorruptTilePayload("invalid effective_eb"));
        }
        v
    } else {
        header_eb
    };
    let anchor = f32::from_bits(read_u32_checked(l1_slice, &mut cursor)?);
    if !anchor.is_finite() {
        return Err(GridError::CorruptTilePayload("non-finite tile anchor"));
    }
    let mask = if (l1_flags & SUB_HAS_NODATA) != 0 {
        let mask_len = read_u32_checked(l1_slice, &mut cursor)? as usize;
        let mask_slice = read_slice_checked(l1_slice, &mut cursor, mask_len)?;
        Some(decode_bitmask(mask_slice, tw * th)?)
    } else {
        None
    };

    let l1_sym_count = l1_w * l1_h - 1;
    let mut q_l1 = QuantDecoder::parse_exact(l1_slice, &mut cursor, l1_flags, l1_sym_count)?;

    let step_l1_coarse = 2.0 * coarse_l1_eb(eb);
    let step_l1_fine = 2.0 * (eb * 0.5);
    let step_l2 = 2.0 * (eb * 0.75);
    let step_l3 = 2.0 * eb;

    let mut l1_coarse_delta = vec![0.0f32; l1_w * l1_h];
    let mut l1_coarse_recon = vec![0.0f32; l1_w * l1_h];
    decode_l1_hierarchy_lossy(
        anchor,
        prev_l1_coarse,
        l1_w,
        l1_h,
        step_l1_coarse,
        &mut l1_coarse_delta,
        &mut l1_coarse_recon,
        &mut q_l1,
    )?;
    q_l1.finish()?;

    if target_level == 1 {
        return Ok(DecodedTile {
            values: l1_coarse_recon.clone(),
            l1_coarse: l1_coarse_recon,
            mask,
        });
    }

    // --- Decode L2: first refine L1 coarse -> L1 fine, then B, C, D ---
    let prev_w = if target_level == 2 { l2_w } else { tw };
    let l1_in_prev_stride = if target_level == 2 { 2usize } else { 4usize };
    let l2_in_prev_stride = if target_level == 2 { 1usize } else { 2usize };

    let l2_count = l2_w * l2_h - l1_w * l1_h;
    let mut l1_fine_recon = vec![0.0f32; l1_w * l1_h];
    let mut l1_fine_delta = vec![0.0f32; l1_w * l1_h];
    l1_fine_recon[0] = anchor;
    l1_fine_delta[0] = anchor - prev_level_recon.map_or(0.0, |p| p[0]);

    let mut l2_delta = vec![0.0f32; l2_w * l2_h];
    let mut l2_recon = vec![0.0f32; l2_w * l2_h];

    if l1_sym_count == 0 && l2_count == 0 {
        if !l2_slice.is_empty() {
            return Err(GridError::CorruptTilePayload("unexpected L2 payload"));
        }
        l2_delta[0] = l1_fine_delta[0];
        l2_recon[0] = l1_fine_recon[0];
    } else {
        let mut c2 = 0usize;
        let ref_flags = read_u8_checked(l2_slice, &mut c2)?;
        let mut q_l1_ref = QuantDecoder::parse(l2_slice, &mut c2, ref_flags, l1_sym_count)?;

        for j in 0..l1_h {
            let py = j * l1_in_prev_stride;
            for i in 0..l1_w {
                if i == 0 && j == 0 {
                    continue;
                }
                let idx = j * l1_w + i;
                let coarse = l1_coarse_recon[idx];
                let ref_delta = q_l1_ref.next_delta(coarse, 0.0, step_l1_fine)?;
                let fine = coarse + ref_delta;
                l1_fine_recon[idx] = fine;
                let prev_v =
                    prev_level_recon.map_or(0.0, |p| p[py * prev_w + i * l1_in_prev_stride]);
                l1_fine_delta[idx] = fine - prev_v;
            }
        }
        q_l1_ref.finish()?;

        for j in 0..l1_h {
            for i in 0..l1_w {
                l2_delta[(j * 2) * l2_w + (i * 2)] = l1_fine_delta[j * l1_w + i];
                l2_recon[(j * 2) * l2_w + (i * 2)] = l1_fine_recon[j * l1_w + i];
            }
        }

        if l2_count > 0 {
            let l2_flags = read_u8_checked(l2_slice, &mut c2)?;
            let mut q_l2 = QuantDecoder::parse_exact(l2_slice, &mut c2, l2_flags, l2_count)?;
            decode_refine_lossy(
                &mut l2_delta,
                &mut l2_recon,
                l2_w,
                l2_h,
                prev_level_recon,
                prev_w,
                l2_in_prev_stride,
                step_l2,
                &mut q_l2,
            )?;
            q_l2.finish()?;
        } else if c2 != l2_slice.len() {
            return Err(GridError::CorruptTilePayload("trailing bytes in L2"));
        }
    }

    if target_level == 2 {
        return Ok(DecodedTile {
            values: l2_recon,
            l1_coarse: l1_coarse_recon,
            mask,
        });
    }

    // --- Decode L3 ---
    let mut l3_delta = vec![0.0f32; tw * th];
    let mut l3_recon = vec![0.0f32; tw * th];
    for j in 0..l2_h {
        for i in 0..l2_w {
            l3_delta[(j * 2) * tw + (i * 2)] = l2_delta[j * l2_w + i];
            l3_recon[(j * 2) * tw + (i * 2)] = l2_recon[j * l2_w + i];
        }
    }

    let l3_count = tw * th - l2_w * l2_h;
    if l3_count == 0 {
        if !l3_slice.is_empty() {
            return Err(GridError::CorruptTilePayload("unexpected L3 payload"));
        }
    } else {
        let mut c3 = 0usize;
        let l3_flags = read_u8_checked(l3_slice, &mut c3)?;
        let mut q_l3 = QuantDecoder::parse_exact(l3_slice, &mut c3, l3_flags, l3_count)?;
        decode_refine_lossy(
            &mut l3_delta,
            &mut l3_recon,
            tw,
            th,
            prev_level_recon,
            prev_w,
            1,
            step_l3,
            &mut q_l3,
        )?;
        q_l3.finish()?;
    }

    Ok(DecodedTile {
        values: l3_recon,
        l1_coarse: l1_coarse_recon,
        mask,
    })
}

/// Fast-path lossy refinement decoder. Specializes I-frame (`prev == None`) interior loops
/// so `L3` scalar decoding runs at peak memory/ALU throughput.
#[allow(clippy::too_many_arguments)]
fn decode_refine_lossy(
    delta: &mut [f32],
    recon: &mut [f32],
    w: usize,
    h: usize,
    prev: Option<&[f32]>,
    prev_w: usize,
    prev_stride: usize,
    step: f32,
    q: &mut QuantDecoder,
) -> Result<(), GridError> {
    if prev.is_none() {
        // I-frame fast path: `delta` and `recon` are identical!
        // Compute in `recon` directly (copies even points are already in `recon`).
        decode_refine_lossy_iframe(recon, w, h, step, q)?;
        // Copy only if caller needs `delta` (L2 -> L3); when L3, caller drops `delta`.
        delta.copy_from_slice(recon);
        return Ok(());
    }

    let prev = prev.unwrap();
    // Pass 1: B = (odd x, even y)
    let mut y = 0;
    while y < h {
        let row_off = y * w;
        let prow = (y * prev_stride) * prev_w;
        let mut x = 1;
        while x < w {
            let pred = predict_1d_row_odd(&delta[row_off..row_off + w], x, w);
            let base = prev[prow + x * prev_stride];
            let d_hat = q.next_delta(base, pred, step)?;
            delta[row_off + x] = d_hat;
            recon[row_off + x] = base + d_hat;
            x += 2;
        }
        y += 2;
    }

    // Pass 2: C = (even x, odd y)
    let mut y = 1;
    while y < h {
        let row_off = y * w;
        let prow = (y * prev_stride) * prev_w;
        let mut x = 0;
        while x < w {
            let pred = predict_1d_col_odd(delta, w, h, x, y);
            let base = prev[prow + x * prev_stride];
            let d_hat = q.next_delta(base, pred, step)?;
            delta[row_off + x] = d_hat;
            recon[row_off + x] = base + d_hat;
            x += 2;
        }
        y += 2;
    }

    // Pass 3: D = (odd x, odd y)
    let mut y = 1;
    while y < h {
        let row_off = y * w;
        let prow = (y * prev_stride) * prev_w;
        let mut x = 1;
        while x < w {
            let pred = predict_d_point(delta, w, h, x, y);
            let base = prev[prow + x * prev_stride];
            let d_hat = q.next_delta(base, pred, step)?;
            delta[row_off + x] = d_hat;
            recon[row_off + x] = base + d_hat;
            x += 2;
        }
        y += 2;
    }
    Ok(())
}

/// Optimized I-frame refinement pass with hoisted interior loops for high scalar throughput.
fn decode_refine_lossy_iframe(
    grid: &mut [f32],
    w: usize,
    h: usize,
    step: f32,
    q: &mut QuantDecoder,
) -> Result<(), GridError> {
    // Pass 1: B = (odd x, even y)
    let mut y = 0;
    while y < h {
        let row = &mut grid[y * w..(y + 1) * w];
        if w >= 7 {
            // Left boundary x = 1
            let p1 = (3.0 * row[0] + 6.0 * row[2] - row[4]) * 0.125;
            row[1] = q.next_delta(0.0, p1, step)?;
            // Interior x = 3, 5, ..., while x + 3 < w
            let mut x = 3;
            while x + 3 < w {
                let p = (-row[x - 3] + 9.0 * row[x - 1] + 9.0 * row[x + 1] - row[x + 3]) * 0.0625;
                row[x] = q.next_delta(0.0, p, step)?;
                x += 2;
            }
            // Remaining right boundary odd x
            while x < w {
                let p = predict_1d_row_odd(row, x, w);
                row[x] = q.next_delta(0.0, p, step)?;
                x += 2;
            }
        } else {
            let mut x = 1;
            while x < w {
                let p = predict_1d_row_odd(row, x, w);
                row[x] = q.next_delta(0.0, p, step)?;
                x += 2;
            }
        }
        y += 2;
    }

    // Pass 2: C = (even x, odd y) — outer y, inner x (hoisted interior row check)
    let mut y = 1;
    while y < h {
        let row_off = y * w;
        if y >= 3 && y + 3 < h {
            let m3 = (y - 3) * w;
            let m1 = (y - 1) * w;
            let p1 = (y + 1) * w;
            let p3 = (y + 3) * w;
            let mut x = 0;
            while x < w {
                let p = (-grid[m3 + x]
                    + 9.0 * grid[m1 + x]
                    + 9.0 * grid[p1 + x]
                    - grid[p3 + x])
                    * 0.0625;
                grid[row_off + x] = q.next_delta(0.0, p, step)?;
                x += 2;
            }
        } else {
            let mut x = 0;
            while x < w {
                let p = predict_1d_col_odd(grid, w, h, x, y);
                grid[row_off + x] = q.next_delta(0.0, p, step)?;
                x += 2;
            }
        }
        y += 2;
    }

    // Pass 3: D = (odd x, odd y) — outer y, inner x (hoisted interior check)
    let mut y = 1;
    while y < h {
        let row_off = y * w;
        if y >= 3 && y + 3 < h && w >= 7 {
            let m3 = (y - 3) * w;
            let m1 = (y - 1) * w;
            let p1 = (y + 1) * w;
            let p3 = (y + 3) * w;

            // Left boundary x = 1
            let p_first = predict_d_point(grid, w, h, 1, y);
            grid[row_off + 1] = q.next_delta(0.0, p_first, step)?;

            // Interior x = 3, 5, ..., while x + 3 < w
            let mut x = 3;
            while x + 3 < w {
                let gx = abs_f32(grid[row_off + x + 1] - grid[row_off + x - 1]);
                let gy = abs_f32(grid[p1 + x] - grid[m1 + x]);
                let p = if gx <= gy {
                    (-grid[row_off + x - 3]
                        + 9.0 * grid[row_off + x - 1]
                        + 9.0 * grid[row_off + x + 1]
                        - grid[row_off + x + 3])
                        * 0.0625
                } else {
                    (-grid[m3 + x] + 9.0 * grid[m1 + x] + 9.0 * grid[p1 + x] - grid[p3 + x])
                        * 0.0625
                };
                grid[row_off + x] = q.next_delta(0.0, p, step)?;
                x += 2;
            }

            // Right boundary
            while x < w {
                let p = predict_d_point(grid, w, h, x, y);
                grid[row_off + x] = q.next_delta(0.0, p, step)?;
                x += 2;
            }
        } else {
            let mut x = 1;
            while x < w {
                let p = predict_d_point(grid, w, h, x, y);
                grid[row_off + x] = q.next_delta(0.0, p, step)?;
                x += 2;
            }
        }
        y += 2;
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Lossless tile encoder & progressive decoder (bit-exact IEEE-754 f32)
// ---------------------------------------------------------------------------

/// Encode one lossless tile (`tw x th`) with exact `f32::to_bits()` round-trip.
pub(crate) fn encode_tile_lossless(
    tile_filled: &[f32],
    prev_filled: Option<&[f32]>,
    tile_mask: Option<&[u8]>,
    tw: usize,
    th: usize,
) -> Result<(EncodedTileLevels, Vec<f32>), GridError> {
    let l1_w = tw.div_ceil(4);
    let l1_h = th.div_ceil(4);
    let l2_w = tw.div_ceil(2);
    let l2_h = th.div_ceil(2);

    // --- Level 1 ---
    let mut l1_delta = vec![0.0f32; l1_w * l1_h];
    let anchor = tile_filled[0];
    let base_00 = prev_filled.map_or(0.0, |p| p[0]);
    l1_delta[0] = anchor - base_00;

    let mut xor_l1 = XorPlanes::with_capacity(l1_w * l1_h - 1);
    for j in 0..l1_h {
        let fy = j * 4;
        for i in 0..l1_w {
            if i == 0 && j == 0 {
                continue;
            }
            let fidx = fy * tw + i * 4;
            let target = tile_filled[fidx];
            let base = prev_filled.map_or(0.0, |p| p[fidx]);
            let pred = base + predict_l1(&l1_delta, l1_w, i, j);
            xor_l1.push(target, pred);
            l1_delta[j * l1_w + i] = target - base;
        }
    }

    let mut l1_out = Vec::new();
    let l1_flags = if tile_mask.is_some() {
        SUB_HAS_NODATA
    } else {
        0
    };
    l1_out.push(l1_flags);
    l1_out.extend_from_slice(&anchor.to_bits().to_le_bytes());
    if let Some(mask_bytes) = tile_mask {
        let enc_mask = encode_bitmask(mask_bytes, tw * th)?;
        l1_out.extend_from_slice(&(enc_mask.len() as u32).to_le_bytes());
        l1_out.extend_from_slice(&enc_mask);
    }
    if l1_w * l1_h > 1 {
        xor_l1.write_to(&mut l1_out)?;
    }

    // --- Level 2 ---
    let mut l2_delta = vec![0.0f32; l2_w * l2_h];
    for j in 0..l1_h {
        for i in 0..l1_w {
            l2_delta[(j * 2) * l2_w + (i * 2)] = l1_delta[j * l1_w + i];
        }
    }
    let l2_count = l2_w * l2_h - l1_w * l1_h;
    let mut l2_out = Vec::new();
    if l2_count > 0 {
        let mut xor_l2 = XorPlanes::with_capacity(l2_count);
        encode_refine_lossless(
            &mut l2_delta,
            l2_w,
            l2_h,
            |x, y| {
                let fidx = (y * 2) * tw + (x * 2);
                (tile_filled[fidx], prev_filled.map_or(0.0, |p| p[fidx]))
            },
            &mut xor_l2,
        );
        xor_l2.write_to(&mut l2_out)?;
    }

    // --- Level 3 ---
    let mut l3_delta = vec![0.0f32; tw * th];
    for j in 0..l2_h {
        for i in 0..l2_w {
            l3_delta[(j * 2) * tw + (i * 2)] = l2_delta[j * l2_w + i];
        }
    }
    let l3_count = tw * th - l2_w * l2_h;
    let mut l3_out = Vec::new();
    if l3_count > 0 {
        let mut xor_l3 = XorPlanes::with_capacity(l3_count);
        encode_refine_lossless(
            &mut l3_delta,
            tw,
            th,
            |x, y| {
                let fidx = y * tw + x;
                (tile_filled[fidx], prev_filled.map_or(0.0, |p| p[fidx]))
            },
            &mut xor_l3,
        );
        xor_l3.write_to(&mut l3_out)?;
    }

    Ok((
        EncodedTileLevels {
            l1: l1_out,
            l2: l2_out,
            l3: l3_out,
        },
        tile_filled.to_vec(),
    ))
}

fn encode_refine_lossless<F>(
    delta: &mut [f32],
    w: usize,
    h: usize,
    sample: F,
    xor: &mut XorPlanes,
) where
    F: Fn(usize, usize) -> (f32, f32),
{
    let mut y = 0;
    while y < h {
        let row_off = y * w;
        let mut x = 1;
        while x < w {
            let pred_d = predict_1d_row_odd(&delta[row_off..row_off + w], x, w);
            let (target, base) = sample(x, y);
            xor.push(target, base + pred_d);
            delta[row_off + x] = target - base;
            x += 2;
        }
        y += 2;
    }
    let mut y = 1;
    while y < h {
        let row_off = y * w;
        let mut x = 0;
        while x < w {
            let pred_d = predict_1d_col_odd(delta, w, h, x, y);
            let (target, base) = sample(x, y);
            xor.push(target, base + pred_d);
            delta[row_off + x] = target - base;
            x += 2;
        }
        y += 2;
    }
    let mut y = 1;
    while y < h {
        let row_off = y * w;
        let mut x = 1;
        while x < w {
            let pred_d = predict_d_point(delta, w, h, x, y);
            let (target, base) = sample(x, y);
            xor.push(target, base + pred_d);
            delta[row_off + x] = target - base;
            x += 2;
        }
        y += 2;
    }
}

/// Decode one lossless tile up to `target_level` (`1`, `2`, or `3`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_tile_lossless(
    l1_slice: &[u8],
    l2_slice: &[u8],
    l3_slice: &[u8],
    prev_level_recon: Option<&[f32]>,
    tw: usize,
    th: usize,
    target_level: u8,
) -> Result<DecodedTile, GridError> {
    let l1_w = tw.div_ceil(4);
    let l1_h = th.div_ceil(4);
    let l2_w = tw.div_ceil(2);
    let l2_h = th.div_ceil(2);

    let mut cursor = 0usize;
    let l1_flags = read_u8_checked(l1_slice, &mut cursor)?;
    if (l1_flags & !SUB_HAS_NODATA) != 0 {
        return Err(GridError::CorruptTilePayload("invalid lossless L1 flags"));
    }
    let anchor = f32::from_bits(read_u32_checked(l1_slice, &mut cursor)?);
    let mask = if (l1_flags & SUB_HAS_NODATA) != 0 {
        let mask_len = read_u32_checked(l1_slice, &mut cursor)? as usize;
        let mask_slice = read_slice_checked(l1_slice, &mut cursor, mask_len)?;
        Some(decode_bitmask(mask_slice, tw * th)?)
    } else {
        None
    };

    let l1_count = l1_w * l1_h - 1;
    let mut xor_l1 = XorDecoder::parse(l1_slice, &mut cursor, l1_count)?;

    let prev_w = match target_level {
        1 => l1_w,
        2 => l2_w,
        _ => tw,
    };
    let l1_in_prev_stride = match target_level {
        1 => 1usize,
        2 => 2usize,
        _ => 4usize,
    };

    let mut l1_delta = vec![0.0f32; l1_w * l1_h];
    let mut l1_recon = vec![0.0f32; l1_w * l1_h];
    let base_00 = prev_level_recon.map_or(0.0, |p| p[0]);
    l1_recon[0] = anchor;
    l1_delta[0] = anchor - base_00;

    for j in 0..l1_h {
        let py = j * l1_in_prev_stride;
        for i in 0..l1_w {
            if i == 0 && j == 0 {
                continue;
            }
            let base = prev_level_recon.map_or(0.0, |p| p[py * prev_w + i * l1_in_prev_stride]);
            let pred = base + predict_l1(&l1_delta, l1_w, i, j);
            let val = xor_l1.next_f32(pred);
            l1_recon[j * l1_w + i] = val;
            l1_delta[j * l1_w + i] = val - base;
        }
    }

    if target_level == 1 {
        return Ok(DecodedTile {
            values: l1_recon,
            l1_coarse: Vec::new(),
            mask,
        });
    }

    // --- Level 2 ---
    let mut l2_delta = vec![0.0f32; l2_w * l2_h];
    let mut l2_recon = vec![0.0f32; l2_w * l2_h];
    for j in 0..l1_h {
        for i in 0..l1_w {
            l2_delta[(j * 2) * l2_w + (i * 2)] = l1_delta[j * l1_w + i];
            l2_recon[(j * 2) * l2_w + (i * 2)] = l1_recon[j * l1_w + i];
        }
    }
    let l2_count = l2_w * l2_h - l1_w * l1_h;
    if l2_count == 0 {
        if !l2_slice.is_empty() {
            return Err(GridError::CorruptTilePayload("unexpected L2 payload"));
        }
    } else {
        let mut c2 = 0usize;
        let mut xor_l2 = XorDecoder::parse(l2_slice, &mut c2, l2_count)?;
        let l2_in_prev_stride = if target_level == 2 { 1usize } else { 2usize };
        decode_refine_lossless(
            &mut l2_delta,
            &mut l2_recon,
            l2_w,
            l2_h,
            prev_level_recon,
            prev_w,
            l2_in_prev_stride,
            &mut xor_l2,
        );
    }

    if target_level == 2 {
        return Ok(DecodedTile {
            values: l2_recon,
            l1_coarse: Vec::new(),
            mask,
        });
    }

    // --- Level 3 ---
    let mut l3_delta = vec![0.0f32; tw * th];
    let mut l3_recon = vec![0.0f32; tw * th];
    for j in 0..l2_h {
        for i in 0..l2_w {
            l3_delta[(j * 2) * tw + (i * 2)] = l2_delta[j * l2_w + i];
            l3_recon[(j * 2) * tw + (i * 2)] = l2_recon[j * l2_w + i];
        }
    }
    let l3_count = tw * th - l2_w * l2_h;
    if l3_count == 0 {
        if !l3_slice.is_empty() {
            return Err(GridError::CorruptTilePayload("unexpected L3 payload"));
        }
    } else {
        let mut c3 = 0usize;
        let mut xor_l3 = XorDecoder::parse(l3_slice, &mut c3, l3_count)?;
        decode_refine_lossless(
            &mut l3_delta,
            &mut l3_recon,
            tw,
            th,
            prev_level_recon,
            prev_w,
            1,
            &mut xor_l3,
        );
    }

    Ok(DecodedTile {
        values: l3_recon,
        l1_coarse: Vec::new(),
        mask,
    })
}

#[allow(clippy::too_many_arguments)]
fn decode_refine_lossless(
    delta: &mut [f32],
    recon: &mut [f32],
    w: usize,
    h: usize,
    prev: Option<&[f32]>,
    prev_w: usize,
    prev_stride: usize,
    xor: &mut XorDecoder,
) {
    let mut y = 0;
    while y < h {
        let row_off = y * w;
        let prow = (y * prev_stride) * prev_w;
        let mut x = 1;
        while x < w {
            let pred_d = predict_1d_row_odd(&delta[row_off..row_off + w], x, w);
            let base = prev.map_or(0.0, |p| p[prow + x * prev_stride]);
            let val = xor.next_f32(base + pred_d);
            recon[row_off + x] = val;
            delta[row_off + x] = val - base;
            x += 2;
        }
        y += 2;
    }
    let mut y = 1;
    while y < h {
        let row_off = y * w;
        let prow = (y * prev_stride) * prev_w;
        let mut x = 0;
        while x < w {
            let pred_d = predict_1d_col_odd(delta, w, h, x, y);
            let base = prev.map_or(0.0, |p| p[prow + x * prev_stride]);
            let val = xor.next_f32(base + pred_d);
            recon[row_off + x] = val;
            delta[row_off + x] = val - base;
            x += 2;
        }
        y += 2;
    }
    let mut y = 1;
    while y < h {
        let row_off = y * w;
        let prow = (y * prev_stride) * prev_w;
        let mut x = 1;
        while x < w {
            let pred_d = predict_d_point(delta, w, h, x, y);
            let base = prev.map_or(0.0, |p| p[prow + x * prev_stride]);
            let val = xor.next_f32(base + pred_d);
            recon[row_off + x] = val;
            delta[row_off + x] = val - base;
            x += 2;
        }
        y += 2;
    }
}

// ---------------------------------------------------------------------------
// Checked cursor helpers
// ---------------------------------------------------------------------------

#[inline(always)]
fn read_u8_checked(data: &[u8], cursor: &mut usize) -> Result<u8, GridError> {
    if *cursor >= data.len() {
        return Err(GridError::TruncatedInput);
    }
    let v = data[*cursor];
    *cursor += 1;
    Ok(v)
}

#[inline(always)]
fn read_u32_checked(data: &[u8], cursor: &mut usize) -> Result<u32, GridError> {
    let end = cursor.checked_add(4).ok_or(GridError::TruncatedInput)?;
    if end > data.len() {
        return Err(GridError::TruncatedInput);
    }
    let v = read_u32_le(data, *cursor);
    *cursor = end;
    Ok(v)
}

#[inline(always)]
fn read_slice_checked<'a>(
    data: &'a [u8],
    cursor: &mut usize,
    len: usize,
) -> Result<&'a [u8], GridError> {
    let end = cursor.checked_add(len).ok_or(GridError::TruncatedInput)?;
    if end > data.len() {
        return Err(GridError::TruncatedInput);
    }
    let slice = &data[*cursor..end];
    *cursor = end;
    Ok(slice)
}
