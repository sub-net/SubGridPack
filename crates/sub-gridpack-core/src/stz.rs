//! 3-level STZ hierarchical decomposition (`arxiv:2509.01626`) with uniform
//! error-bounded quantization, lossless IEEE-754 XOR mode, and 8-way Recoil rANS entropy coding.
//!
//! Tile hierarchy (for a tile of valid dimensions `tw x th`, `1 <= tw, th <= 256`):
//! - **L1 (stride-4):** `(4*i, 4*j)` on `l1_w x l1_h` grid (`ceil(tw/4) x ceil(th/4)`),
//!   predicted with 1D cubic edge / 2D 2nd-order mixed Lorenzo interior, `eb_l1 = eb * 0.5`.
//! - **L2 (stride-2):** refines `l1_w x l1_h` into `l2_w x l2_h` (`ceil(tw/2) x ceil(th/2)`),
//!   sub-lattices `B`, `C`, `D` via directional 1D cubic spline (`[-1, 9, 9, -1]/16` interior,
//!   quadratic boundary), `eb_l2 = eb * 0.75`.
//! - **L3 (stride-1):** refines `l2_w x l2_h` into `tw x th`, sub-lattices `b`, `c`, `d` via
//!   the same directional 1D cubic spline kernel, `eb_l3 = eb`.

use alloc::vec::Vec;

use crate::bitmask::{decode_bitmask_into, encode_bitmask_with_scratch};
use crate::error::GridError;
use crate::format::read_u32_le;
use crate::rans::{
    decode_rans_dequant_f32_into_slice, decode_rans_into, decode_rans_into_slice,
    encode_rans_with_scratch, RansEncScratch, RansScratch,
};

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

/// Quantizer step multipliers slightly below `2.0` so `fl(pred + q * step)` eliminates
/// spurious IEEE-754 half-ULP dead-zone outliers on realistic elevation magnitudes
/// (e.g. 500–1000 m at 1 mm precision), improving both compression ratio and fused
/// zero-escape decode hit rate while strictly satisfying `|x - x_hat| <= eb`.
const STEP_MULT_L1C: f32 = 1.998;
const STEP_MULT_L1F: f32 = 1.86;
const STEP_MULT_L2: f32 = 1.90;
const STEP_MULT_L3: f32 = 1.92;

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

/// Reusable per-worker scratch buffers eliminating per-tile heap allocations on
/// both encode and decode.
pub(crate) struct TileScratch {
    pub rans_dec: RansScratch,
    pub rans_enc: RansEncScratch,
    pub tile_buf: Vec<f32>,
    pub mask_buf: Vec<u8>,
    pub l1_prefix: Vec<u8>,
    pub rans_tmp: Vec<u8>,
    pub ext_lo: Vec<u8>,
    pub ext_hi: Vec<u8>,
    pub ext_lo_enc: Vec<u8>,
    pub ext_hi_enc: Vec<u8>,
    pub syms: Vec<u8>,
    pub ext_q: Vec<i16>,
    pub outliers: Vec<u32>,
    pub deq_buf: Vec<f32>,
    pub outlier_patches: Vec<(u32, f32)>,
    pub cached_eb_bits: u32,
    pub lut_l1c: [f32; 256],
    pub lut_l1f: [f32; 256],
    pub lut_l2: [f32; 256],
    pub lut_l3: [f32; 256],
    pub xor_b0: Vec<u8>,
    pub xor_b1: Vec<u8>,
    pub xor_b2: Vec<u8>,
    pub xor_b3: Vec<u8>,
    pub a_delta: Vec<f32>,
    pub a_recon: Vec<f32>,
    pub b_delta: Vec<f32>,
    pub b_recon: Vec<f32>,
    pub l1_coarse_delta: Vec<f32>,
    pub l1_coarse_recon: Vec<f32>,
    pub l1_fine_delta: Vec<f32>,
    pub l1_fine_recon: Vec<f32>,
    pub l2_delta: Vec<f32>,
    pub l2_recon: Vec<f32>,
    pub l3_delta: Vec<f32>,
    pub l3_recon: Vec<f32>,
    pub pass_b_buf: Vec<f32>,
    pub pass_c_buf: Vec<f32>,
    pub prev_l1_coarse: Vec<f32>,
    pub prev_recon: Vec<f32>,
}

impl TileScratch {
    pub(crate) fn new() -> Self {
        Self {
            rans_dec: RansScratch::new(),
            rans_enc: RansEncScratch::new(),
            tile_buf: Vec::new(),
            mask_buf: Vec::new(),
            l1_prefix: Vec::new(),
            rans_tmp: Vec::new(),
            ext_lo: Vec::new(),
            ext_hi: Vec::new(),
            ext_lo_enc: Vec::new(),
            ext_hi_enc: Vec::new(),
            syms: Vec::new(),
            ext_q: Vec::new(),
            outliers: Vec::new(),
            deq_buf: Vec::new(),
            outlier_patches: Vec::new(),
            cached_eb_bits: u32::MAX,
            lut_l1c: [0.0; 256],
            lut_l1f: [0.0; 256],
            lut_l2: [0.0; 256],
            lut_l3: [0.0; 256],
            xor_b0: Vec::new(),
            xor_b1: Vec::new(),
            xor_b2: Vec::new(),
            xor_b3: Vec::new(),
            a_delta: Vec::new(),
            a_recon: Vec::new(),
            b_delta: Vec::new(),
            b_recon: Vec::new(),
            l1_coarse_delta: Vec::new(),
            l1_coarse_recon: Vec::new(),
            l1_fine_delta: Vec::new(),
            l1_fine_recon: Vec::new(),
            l2_delta: Vec::new(),
            l2_recon: Vec::new(),
            l3_delta: Vec::new(),
            l3_recon: Vec::new(),
            pass_b_buf: Vec::new(),
            pass_c_buf: Vec::new(),
            prev_l1_coarse: Vec::new(),
            prev_recon: Vec::new(),
        }
    }

    /// Populate cached `[f32; 256]` dequantization LUTs when `eb` changes (once per frame in ABS mode).
    #[inline(always)]
    fn ensure_deq_luts(&mut self, eb: f32) {
        let bits = eb.to_bits();
        if self.cached_eb_bits != bits {
            self.cached_eb_bits = bits;
            self.lut_l1c = build_deq_lut(coarse_l1_eb(eb) * STEP_MULT_L1C);
            self.lut_l1f = build_deq_lut((eb * 0.5) * STEP_MULT_L1F);
            self.lut_l2 = build_deq_lut((eb * 0.75) * STEP_MULT_L2);
            self.lut_l3 = build_deq_lut(eb * STEP_MULT_L3);
        }
    }

    /// View the decoded level output residing inside this scratch (zero copy).
    #[inline]
    pub(crate) fn decoded_values(&self, level_num: u8, len: usize) -> &[f32] {
        match level_num {
            1 => &self.l1_coarse_recon[..len],
            2 => &self.l2_recon[..len],
            _ => &self.l3_recon[..len],
        }
    }

    /// Swap the just-decoded buffers into `prev_*` for the next P-frame step (zero alloc).
    #[inline]
    pub(crate) fn promote_decoded_to_prev(&mut self, level_num: u8, is_lossless: bool) {
        if !is_lossless {
            core::mem::swap(&mut self.prev_l1_coarse, &mut self.l1_coarse_recon);
            match level_num {
                1 => {}
                2 => core::mem::swap(&mut self.prev_recon, &mut self.l2_recon),
                _ => core::mem::swap(&mut self.prev_recon, &mut self.l3_recon),
            }
        } else {
            match level_num {
                1 => core::mem::swap(&mut self.prev_recon, &mut self.l1_coarse_recon),
                2 => core::mem::swap(&mut self.prev_recon, &mut self.l2_recon),
                _ => core::mem::swap(&mut self.prev_recon, &mut self.l3_recon),
            }
        }
    }
}

#[inline(always)]
fn ensure_f32_len(buf: &mut Vec<f32>, len: usize) -> &mut [f32] {
    if buf.len() < len {
        buf.resize(len, 0.0);
    }
    &mut buf[..len]
}

#[inline(always)]
fn ensure_u8_len(buf: &mut Vec<u8>, len: usize) -> &mut [u8] {
    if buf.len() < len {
        buf.resize(len, 0);
    }
    &mut buf[..len]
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
fn eb_safe_f32(eb: f32) -> f32 {
    // Subtract 4 ULPs from eb so `abs_f32(target - x_hat) <= eb_safe` strictly
    // guarantees `|f64(target) - f64(x_hat)| <= f64(eb)` for all finite f32 pairs.
    if eb > 0.0 && eb.is_finite() {
        f32::from_bits(eb.to_bits().saturating_sub(4))
    } else {
        0.0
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

#[inline]
fn build_deq_lut(step: f32) -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    for (s, slot) in lut.iter_mut().enumerate() {
        *slot = ((s as i32 - SYM_CENTER) as f32) * step;
    }
    lut
}

/// Reusable accumulator for quantized residuals backed by `TileScratch` vectors.
struct QuantAcc<'a> {
    syms: &'a mut Vec<u8>,
    ext_q: &'a mut Vec<i16>,
    outliers: &'a mut Vec<u32>,
    non_zero_acc: i32,
}

impl<'a> QuantAcc<'a> {
    fn reset(
        syms: &'a mut Vec<u8>,
        ext_q: &'a mut Vec<i16>,
        outliers: &'a mut Vec<u32>,
        expected_cap: usize,
    ) -> Self {
        syms.clear();
        if syms.capacity() < expected_cap {
            syms.reserve(expected_cap - syms.capacity());
        }
        ext_q.clear();
        outliers.clear();
        Self {
            syms,
            ext_q,
            outliers,
            non_zero_acc: 0,
        }
    }

    #[inline(always)]
    fn is_all_zero(&self) -> bool {
        self.non_zero_acc == 0 && self.ext_q.is_empty() && self.outliers.is_empty()
    }

    /// Fast I-frame (`base == 0.0`) quantizer with f32 fast path and exact f64 fallback.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn push_iframe(
        &mut self,
        target: f32,
        pred: f32,
        eb: f32,
        eb_safe: f32,
        step: f32,
        inv_step_f32: f32,
        inv_step_f64: f64,
    ) -> f32 {
        let diff_f32 = target - pred;
        if diff_f32.is_finite() && eb_safe > 0.0 {
            let qf = diff_f32 * inv_step_f32;
            if abs_f32(qf) < 126.0 {
                let q = if qf >= 0.0 {
                    (qf + 0.5) as i32
                } else {
                    (qf - 0.5) as i32
                };
                let x_hat = pred + (q as f32) * step;
                if x_hat.is_finite() && abs_f32(target - x_hat) <= eb_safe {
                    self.non_zero_acc |= q;
                    self.syms.push((q + SYM_CENTER) as u8);
                    return x_hat;
                }
            }
        }
        self.push_quant_slow(target, 0.0, pred, eb, step, inv_step_f64)
    }

    /// General quantizer (P-frames or L1) with hoisted `inv_step_f64`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn push_quant(
        &mut self,
        target: f32,
        base: f32,
        pred_delta: f32,
        eb: f32,
        eb_safe: f32,
        step: f32,
        inv_step_f32: f32,
        inv_step_f64: f64,
    ) -> f32 {
        let total_pred = base + pred_delta;
        let diff_f32 = target - total_pred;
        if diff_f32.is_finite() && eb_safe > 0.0 {
            let qf = diff_f32 * inv_step_f32;
            if abs_f32(qf) < 126.0 {
                let q = if qf >= 0.0 {
                    (qf + 0.5) as i32
                } else {
                    (qf - 0.5) as i32
                };
                let delta_hat = pred_delta + (q as f32) * step;
                let x_hat = base + delta_hat;
                if x_hat.is_finite() && abs_f32(target - x_hat) <= eb_safe {
                    self.non_zero_acc |= q;
                    self.syms.push((q + SYM_CENTER) as u8);
                    return delta_hat;
                }
            }
        }
        self.push_quant_slow(target, base, pred_delta, eb, step, inv_step_f64)
    }

    #[cold]
    fn push_quant_slow(
        &mut self,
        target: f32,
        base: f32,
        pred_delta: f32,
        eb: f32,
        step: f32,
        inv_step_f64: f64,
    ) -> f32 {
        let total_pred = base + pred_delta;
        if eb > 0.0 && total_pred.is_finite() {
            let diff = f64::from(target) - f64::from(total_pred);
            let qf = diff * inv_step_f64;
            if abs_f64(qf) < (QUANT_RADIUS as f64) - 0.5 {
                let q = round_f64_to_i32(qf);
                let try_q = |cand: i32| -> Option<f32> {
                    if cand > -QUANT_RADIUS && cand < QUANT_RADIUS {
                        let delta_hat = pred_delta + (cand as f32) * step;
                        let x_hat = base + delta_hat;
                        let err_f32 = abs_f32(target - x_hat);
                        let err_f64 = abs_f64(f64::from(target) - f64::from(x_hat));
                        if x_hat.is_finite() && err_f32 <= eb && err_f64 <= f64::from(eb) {
                            return Some(delta_hat);
                        }
                    }
                    None
                };
                if let Some(d_hat) = try_q(q) {
                    self.emit_q(q);
                    return d_hat;
                }
                let q_alt = if f64::from(base + pred_delta + (q as f32) * step) > f64::from(target)
                {
                    q - 1
                } else {
                    q + 1
                };
                if let Some(d_hat) = try_q(q_alt) {
                    self.emit_q(q_alt);
                    return d_hat;
                }
            }
        } else if eb == 0.0 && total_pred.is_finite() && abs_f32(target - total_pred) == 0.0 {
            self.emit_q(0);
            return pred_delta;
        }

        // Exact IEEE-754 fallback guarantees strict error bound under any FP rounding edge case.
        self.non_zero_acc = 1;
        self.syms.push(SYM_OUTLIER);
        self.outliers.push(target.to_bits());
        target - base
    }

    #[inline(always)]
    fn emit_q(&mut self, q: i32) {
        self.non_zero_acc |= q;
        if (-127..=126).contains(&q) {
            self.syms.push((q + SYM_CENTER) as u8);
        } else {
            self.syms.push(SYM_EXT_Q);
            self.ext_q.push(q as i16);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn write_payload(
        &self,
        out: &mut Vec<u8>,
        extra_flags: u8,
        prefix: &[u8],
        rans_enc: &mut RansEncScratch,
        rans_tmp: &mut Vec<u8>,
        ext_lo: &mut Vec<u8>,
        ext_hi: &mut Vec<u8>,
        ext_lo_enc: &mut Vec<u8>,
        ext_hi_enc: &mut Vec<u8>,
    ) -> Result<(), GridError> {
        let all_zero = self.is_all_zero();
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
        out.extend_from_slice(prefix);

        if !all_zero && !self.syms.is_empty() {
            rans_tmp.clear();
            encode_rans_with_scratch(
                self.syms,
                split_count_for(self.syms.len()),
                rans_enc,
                rans_tmp,
            )?;
            out.extend_from_slice(&(rans_tmp.len() as u32).to_le_bytes());
            out.extend_from_slice(rans_tmp);
        }

        if !self.ext_q.is_empty() {
            out.extend_from_slice(&(self.ext_q.len() as u32).to_le_bytes());
            let raw_bytes = self.ext_q.len() * 2;
            if self.ext_q.len() >= 8 {
                ext_lo.clear();
                ext_hi.clear();
                ext_lo.reserve(self.ext_q.len().saturating_sub(ext_lo.capacity()));
                ext_hi.reserve(self.ext_q.len().saturating_sub(ext_hi.capacity()));
                for &q in self.ext_q.iter() {
                    let zz = ((q << 1) ^ (q >> 15)) as u16;
                    ext_lo.push(zz as u8);
                    ext_hi.push((zz >> 8) as u8);
                }
                ext_lo_enc.clear();
                ext_hi_enc.clear();
                encode_rans_with_scratch(ext_lo, 0, rans_enc, ext_lo_enc)?;
                encode_rans_with_scratch(ext_hi, 0, rans_enc, ext_hi_enc)?;
                if ext_lo_enc.len() + ext_hi_enc.len() + 8 < raw_bytes {
                    out.push(EXT_MODE_RANS);
                    out.extend_from_slice(&(ext_lo_enc.len() as u32).to_le_bytes());
                    out.extend_from_slice(ext_lo_enc);
                    out.extend_from_slice(&(ext_hi_enc.len() as u32).to_le_bytes());
                    out.extend_from_slice(ext_hi_enc);
                } else {
                    out.push(EXT_MODE_RAW);
                    for &q in self.ext_q.iter() {
                        out.extend_from_slice(&q.to_le_bytes());
                    }
                }
            } else {
                out.push(EXT_MODE_RAW);
                for &q in self.ext_q.iter() {
                    out.extend_from_slice(&q.to_le_bytes());
                }
            }
        }

        if !self.outliers.is_empty() {
            out.extend_from_slice(&(self.outliers.len() as u32).to_le_bytes());
            for &bits in self.outliers.iter() {
                out.extend_from_slice(&bits.to_le_bytes());
            }
        }

        Ok(())
    }
}

/// Zero-allocation quantization side-stream decoder backed by `TileScratch` slices.
struct QuantStreamDec<'a> {
    all_zero: bool,
    syms: &'a [u8],
    ext_q: &'a [i16],
    outliers: &'a [u32],
    sym_idx: usize,
    ext_idx: usize,
    out_idx: usize,
}

impl<'a> QuantStreamDec<'a> {
    #[inline(always)]
    fn next_delta(
        &mut self,
        base: f32,
        pred_delta: f32,
        step: f32,
        deq_lut: &[f32; 256],
    ) -> Result<f32, GridError> {
        if self.all_zero {
            return Ok(pred_delta);
        }
        let s = self.syms[self.sym_idx];
        self.sym_idx += 1;
        if s != SYM_OUTLIER && s != SYM_EXT_Q {
            return Ok(pred_delta + deq_lut[s as usize]);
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

/// Parse quantization streams into reusable scratch buffers (general path).
#[allow(clippy::too_many_arguments)]
fn parse_quant_into_scratch(
    data: &[u8],
    cursor: &mut usize,
    flags: u8,
    expected_syms: usize,
    exact: bool,
    rans_dec: &mut RansScratch,
    syms: &mut Vec<u8>,
    ext_q: &mut Vec<i16>,
    outliers: &mut Vec<u32>,
    ext_lo: &mut Vec<u8>,
    ext_hi: &mut Vec<u8>,
) -> Result<bool, GridError> {
    let all_zero = (flags & SUB_ALL_ZERO_Q) != 0;
    syms.clear();
    ext_q.clear();
    outliers.clear();

    if !all_zero && expected_syms > 0 {
        let sym_len = read_u32_checked(data, cursor)? as usize;
        let sym_slice = read_slice_checked(data, cursor, sym_len)?;
        decode_rans_into(sym_slice, expected_syms, rans_dec, syms)?;
    }

    if (flags & SUB_HAS_EXT_Q) != 0 {
        let ext_count = read_u32_checked(data, cursor)? as usize;
        if ext_count > expected_syms {
            return Err(GridError::CorruptTilePayload("ext_q count exceeds symbols"));
        }
        let mode = read_u8_checked(data, cursor)?;
        match mode {
            EXT_MODE_RAW => {
                let bytes = read_slice_checked(data, cursor, ext_count * 2)?;
                ext_q.reserve(ext_count.saturating_sub(ext_q.capacity()));
                for chunk in bytes.chunks_exact(2) {
                    ext_q.push(i16::from_le_bytes([chunk[0], chunk[1]]));
                }
            }
            EXT_MODE_RANS => {
                let lo_len = read_u32_checked(data, cursor)? as usize;
                let lo_slice = read_slice_checked(data, cursor, lo_len)?;
                let hi_len = read_u32_checked(data, cursor)? as usize;
                let hi_slice = read_slice_checked(data, cursor, hi_len)?;
                ext_lo.clear();
                ext_hi.clear();
                decode_rans_into(lo_slice, ext_count, rans_dec, ext_lo)?;
                decode_rans_into(hi_slice, ext_count, rans_dec, ext_hi)?;
                ext_q.reserve(ext_count.saturating_sub(ext_q.capacity()));
                for i in 0..ext_count {
                    let zz = u16::from_le_bytes([ext_lo[i], ext_hi[i]]);
                    let q = ((zz >> 1) as i16) ^ -((zz & 1) as i16);
                    ext_q.push(q);
                }
            }
            _ => return Err(GridError::CorruptTilePayload("invalid ext_q mode")),
        }
    }

    if (flags & SUB_HAS_OUTLIERS) != 0 {
        let out_count = read_u32_checked(data, cursor)? as usize;
        if out_count > expected_syms {
            return Err(GridError::CorruptTilePayload("outlier count exceeds symbols"));
        }
        let bytes = read_slice_checked(data, cursor, out_count * 4)?;
        outliers.reserve(out_count.saturating_sub(outliers.capacity()));
        for chunk in bytes.chunks_exact(4) {
            outliers.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
    }

    if *cursor > data.len() {
        return Err(GridError::TruncatedInput);
    }
    if exact && *cursor != data.len() {
        return Err(GridError::CorruptTilePayload("trailing bytes in tile level"));
    }
    Ok(all_zero)
}

/// Unified I-frame residual parser writing `expected_syms` dequantized residuals into `deq_buf`
/// and recording any sparse exact IEEE-754 outlier replacements `(sym_idx, f32)` into `outlier_patches`.
///
/// - When `!all_zero && !has_ext_q && !has_outliers`: uses fused `decode_rans_dequant_f32_into_slice`
///   directly into `deq_buf` with zero intermediate `syms` buffer.
/// - When `has_ext_q || has_outliers`: decodes `syms` + side-streams into scratch and performs one
///   tight linear pass filling `deq_buf` and sorted `outlier_patches` so 100% of I-frame tiles
///   (including tiles with sparse cliff/ridge outliers) stay on the vectorized STZ path.
#[allow(clippy::too_many_arguments)]
fn parse_deq_and_patches_into(
    data: &[u8],
    cursor: &mut usize,
    flags: u8,
    expected_syms: usize,
    exact: bool,
    step: f32,
    deq_lut: &[f32; 256],
    rans_dec: &mut RansScratch,
    syms: &mut Vec<u8>,
    ext_q: &mut Vec<i16>,
    outliers: &mut Vec<u32>,
    ext_lo: &mut Vec<u8>,
    ext_hi: &mut Vec<u8>,
    deq_buf: &mut Vec<f32>,
    outlier_patches: &mut Vec<(u32, f32)>,
) -> Result<(), GridError> {
    let all_zero = (flags & SUB_ALL_ZERO_Q) != 0;
    let has_ext_q = (flags & SUB_HAS_EXT_Q) != 0;
    let has_outliers = (flags & SUB_HAS_OUTLIERS) != 0;
    outlier_patches.clear();

    if all_zero {
        if has_ext_q || has_outliers {
            return Err(GridError::CorruptTilePayload("unused side-stream entries"));
        }
        if exact && *cursor != data.len() {
            return Err(GridError::CorruptTilePayload("trailing bytes in tile level"));
        }
        let dst = ensure_f32_len(deq_buf, expected_syms);
        dst.fill(0.0);
        return Ok(());
    }

    if !has_ext_q && !has_outliers {
        if expected_syms == 0 {
            if exact && *cursor != data.len() {
                return Err(GridError::CorruptTilePayload("trailing bytes in tile level"));
            }
            return Ok(());
        }
        let sym_len = read_u32_checked(data, cursor)? as usize;
        let sym_slice = read_slice_checked(data, cursor, sym_len)?;
        if exact && *cursor != data.len() {
            return Err(GridError::CorruptTilePayload("trailing bytes in tile level"));
        }
        let dst = ensure_f32_len(deq_buf, expected_syms);
        decode_rans_dequant_f32_into_slice(sym_slice, deq_lut, dst, rans_dec)?;
        return Ok(());
    }

    // `has_ext_q || has_outliers`: decode syms + side-streams and expand once into `deq_buf` + `outlier_patches`.
    let _ = parse_quant_into_scratch(
        data,
        cursor,
        flags,
        expected_syms,
        exact,
        rans_dec,
        syms,
        ext_q,
        outliers,
        ext_lo,
        ext_hi,
    )?;

    let deq = ensure_f32_len(deq_buf, expected_syms);
    let syms_slice = &syms[..expected_syms];
    let mut ext_idx = 0usize;
    let mut out_idx = 0usize;
    for (i, (&s, slot)) in syms_slice.iter().zip(deq.iter_mut()).enumerate() {
        if s.wrapping_sub(1) < 254 {
            *slot = deq_lut[s as usize];
        } else if s == SYM_EXT_Q {
            if ext_idx >= ext_q.len() {
                return Err(GridError::CorruptTilePayload("ext_q stream underflow"));
            }
            let q = i32::from(ext_q[ext_idx]);
            ext_idx += 1;
            *slot = (q as f32) * step;
        } else {
            if out_idx >= outliers.len() {
                return Err(GridError::CorruptTilePayload("outlier stream underflow"));
            }
            *slot = 0.0;
            outlier_patches.push((i as u32, f32::from_bits(outliers[out_idx])));
            out_idx += 1;
        }
    }
    if ext_idx != ext_q.len() || out_idx != outliers.len() {
        return Err(GridError::CorruptTilePayload("unused side-stream entries"));
    }
    Ok(())
}

/// 4-plane XOR residual encoder backed by `TileScratch` vectors.
struct XorAcc<'a> {
    b0: &'a mut Vec<u8>,
    b1: &'a mut Vec<u8>,
    b2: &'a mut Vec<u8>,
    b3: &'a mut Vec<u8>,
}

impl<'a> XorAcc<'a> {
    fn reset(
        b0: &'a mut Vec<u8>,
        b1: &'a mut Vec<u8>,
        b2: &'a mut Vec<u8>,
        b3: &'a mut Vec<u8>,
        cap: usize,
    ) -> Self {
        for b in [&mut *b0, &mut *b1, &mut *b2, &mut *b3] {
            b.clear();
            if b.capacity() < cap {
                b.reserve(cap - b.capacity());
            }
        }
        Self { b0, b1, b2, b3 }
    }

    #[inline(always)]
    fn push(&mut self, target: f32, pred: f32) {
        let xor = target.to_bits() ^ pred.to_bits();
        self.b0.push(xor as u8);
        self.b1.push((xor >> 8) as u8);
        self.b2.push((xor >> 16) as u8);
        self.b3.push((xor >> 24) as u8);
    }

    fn write_to(
        &self,
        out: &mut Vec<u8>,
        rans_enc: &mut RansEncScratch,
        rans_tmp: &mut Vec<u8>,
    ) -> Result<(), GridError> {
        let splits = split_count_for(self.b0.len());
        for plane in [&*self.b0, &*self.b1, &*self.b2, &*self.b3] {
            rans_tmp.clear();
            encode_rans_with_scratch(plane, splits, rans_enc, rans_tmp)?;
            out.extend_from_slice(&(rans_tmp.len() as u32).to_le_bytes());
            out.extend_from_slice(rans_tmp);
        }
        Ok(())
    }
}

struct XorDecRef<'a> {
    b0: &'a [u8],
    b1: &'a [u8],
    b2: &'a [u8],
    b3: &'a [u8],
    idx: usize,
}

impl<'a> XorDecRef<'a> {
    #[inline(always)]
    fn next_f32(&mut self, pred: f32) -> f32 {
        let i = self.idx;
        self.idx += 1;
        let xor = u32::from_le_bytes([self.b0[i], self.b1[i], self.b2[i], self.b3[i]]);
        f32::from_bits(pred.to_bits() ^ xor)
    }
}

#[allow(clippy::too_many_arguments)]
fn parse_xor_into_scratch(
    data: &[u8],
    cursor: &mut usize,
    count: usize,
    rans_dec: &mut RansScratch,
    b0: &mut Vec<u8>,
    b1: &mut Vec<u8>,
    b2: &mut Vec<u8>,
    b3: &mut Vec<u8>,
) -> Result<(), GridError> {
    b0.clear();
    b1.clear();
    b2.clear();
    b3.clear();
    if count == 0 {
        if *cursor != data.len() {
            return Err(GridError::CorruptTilePayload("trailing lossless bytes"));
        }
        return Ok(());
    }
    for plane in [b0, b1, b2, b3] {
        let len = read_u32_checked(data, cursor)? as usize;
        let slice = read_slice_checked(data, cursor, len)?;
        let dst = ensure_u8_len(plane, count);
        decode_rans_into_slice(slice, dst, rans_dec)?;
    }
    if *cursor != data.len() {
        return Err(GridError::CorruptTilePayload("trailing lossless bytes"));
    }
    Ok(())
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
    } else if x >= 5 {
        (3.0 * row[x - 5] - 10.0 * row[x - 3] + 15.0 * row[x - 1]) * 0.125
    } else if x >= 3 {
        1.5 * row[x - 1] - 0.5 * row[x - 3]
    } else {
        row[x - 1]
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
        let px = predict_1d_row_odd(row, x, w);
        let py = predict_1d_col_odd(grid, w, h, x, y);
        0.5 * (px + py)
    }
}

/// Compact 1D horizontal stencil reading unit-stride even samples `c_row` (`len == ceil(w/2)`)
/// for odd position `x = 2*k + 1`. Bit-identical to `predict_1d_row_odd`.
#[inline(always)]
fn predict_compact_row(c_row: &[f32], k: usize) -> f32 {
    let c_w = c_row.len();
    if k + 1 < c_w {
        let has_left = k >= 1;
        let has_right = k + 2 < c_w;
        if has_left && has_right {
            (-c_row[k - 1] + 9.0 * c_row[k] + 9.0 * c_row[k + 1] - c_row[k + 2]) * 0.0625
        } else if has_right {
            (3.0 * c_row[k] + 6.0 * c_row[k + 1] - c_row[k + 2]) * 0.125
        } else if has_left {
            (-c_row[k - 1] + 6.0 * c_row[k] + 3.0 * c_row[k + 1]) * 0.125
        } else {
            0.5 * (c_row[k] + c_row[k + 1])
        }
    } else if k >= 2 {
        (3.0 * c_row[k - 2] - 10.0 * c_row[k - 1] + 15.0 * c_row[k]) * 0.125
    } else if k >= 1 {
        1.5 * c_row[k] - 0.5 * c_row[k - 1]
    } else {
        c_row[k]
    }
}

/// Compact 1D vertical stencil reading compact `b_grid` (`b_w x c_h`, even rows) for odd row `y = 2*j + 1`
/// and column `k`. Bit-identical to `predict_1d_col_odd`.
#[inline(always)]
fn predict_compact_col(b_grid: &[f32], b_w: usize, c_h: usize, k: usize, j: usize) -> f32 {
    if j + 1 < c_h {
        let has_up = j >= 1;
        let has_down = j + 2 < c_h;
        if has_up && has_down {
            (-b_grid[(j - 1) * b_w + k]
                + 9.0 * b_grid[j * b_w + k]
                + 9.0 * b_grid[(j + 1) * b_w + k]
                - b_grid[(j + 2) * b_w + k])
                * 0.0625
        } else if has_down {
            (3.0 * b_grid[j * b_w + k]
                + 6.0 * b_grid[(j + 1) * b_w + k]
                - b_grid[(j + 2) * b_w + k])
                * 0.125
        } else if has_up {
            (-b_grid[(j - 1) * b_w + k]
                + 6.0 * b_grid[j * b_w + k]
                + 3.0 * b_grid[(j + 1) * b_w + k])
                * 0.125
        } else {
            0.5 * (b_grid[j * b_w + k] + b_grid[(j + 1) * b_w + k])
        }
    } else if j >= 2 {
        (3.0 * b_grid[(j - 2) * b_w + k]
            - 10.0 * b_grid[(j - 1) * b_w + k]
            + 15.0 * b_grid[j * b_w + k])
            * 0.125
    } else if j >= 1 {
        1.5 * b_grid[j * b_w + k] - 0.5 * b_grid[(j - 1) * b_w + k]
    } else {
        b_grid[j * b_w + k]
    }
}

/// Compact directional D stencil reading `c_row` and `b_grid`. Bit-identical to `predict_d_point`.
#[inline(always)]
fn predict_compact_d(
    c_row: &[f32],
    b_grid: &[f32],
    b_w: usize,
    c_h: usize,
    k: usize,
    j: usize,
) -> f32 {
    let x_interp = k + 1 < c_row.len();
    let y_interp = j + 1 < c_h;
    if x_interp && y_interp {
        let gx = abs_f32(c_row[k + 1] - c_row[k]);
        let gy = abs_f32(b_grid[(j + 1) * b_w + k] - b_grid[j * b_w + k]);
        if gx <= gy {
            predict_compact_row(c_row, k)
        } else {
            predict_compact_col(b_grid, b_w, c_h, k, j)
        }
    } else if x_interp {
        predict_compact_row(c_row, k)
    } else if y_interp {
        predict_compact_col(b_grid, b_w, c_h, k, j)
    } else {
        let px = predict_compact_row(c_row, k);
        let py = predict_compact_col(b_grid, b_w, c_h, k, j);
        0.5 * (px + py)
    }
}

// ---------------------------------------------------------------------------
// Auto-vectorizable unit-stride I-frame refinement decoder (Pass 1 + fused Pass 2/3)
// ---------------------------------------------------------------------------

/// High-throughput I-frame refinement kernel reading compact `coarse` (`ceil(w/2) x ceil(h/2)`)
/// and contiguous pre-dequantized residuals `deq` (`w*h - ceil(w/2)*ceil(h/2)`), writing
/// the full `w x h` level output into `dst` with zero per-tile allocations, zero aliasing,
/// zero bounds checks in interior loops, branchless `gx <= gy` blending, and sparse outlier
/// patching (`patches`, sorted by symbol index offset by `patch_base`).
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
    let c_w = w.div_ceil(2);
    let c_h = h.div_ceil(2);
    let b_w = w / 2;
    let c_h_odd = h / 2;

    let b_count = b_w * c_h;
    let c_count = c_w * c_h_odd;
    let b_deq = &deq[..b_count];
    let c_deq = &deq[b_count..b_count + c_count];
    let d_deq = &deq[b_count + c_count..];

    // --- Pass 1: B = (odd x, even y), fused with coarse -> dst even-row scatter ---
    for j in 0..c_h {
        let src = &coarse[j * c_w..(j + 1) * c_w];
        let dst_row = &mut dst[(2 * j) * w..(2 * j + 1) * w];

        if c_w >= 4 {
            let b_row = &mut b_grid[j * b_w..(j + 1) * b_w];
            let bd_row = &b_deq[j * b_w..(j + 1) * b_w];

            // Left boundary k = 0 (x = 1)
            let v0 = (3.0 * src[0] + 6.0 * src[1] - src[2]) * 0.125 + bd_row[0];
            dst_row[0] = src[0];
            dst_row[1] = v0;
            b_row[0] = v0;

            // Interior k = 1..(c_w - 2): unit-stride SIMD + contiguous pair store
            let n = c_w - 3;
            let s0 = &src[..n];
            let s1 = &src[1..n + 1];
            let s2 = &src[2..n + 2];
            let s3 = &src[3..n + 3];
            let bd = &bd_row[1..1 + n];
            let bo = &mut b_row[1..1 + n];
            let dm = &mut dst_row[2..2 + 2 * n];
            for (i, pair) in dm.chunks_exact_mut(2).enumerate() {
                let a = s0[i];
                let b = s1[i];
                let c = s2[i];
                let d = s3[i];
                let v = (-a + 9.0 * b + 9.0 * c - d) * 0.0625 + bd[i];
                bo[i] = v;
                pair[0] = b;
                pair[1] = v;
            }

            // Right boundary k = c_w - 2
            let kr = c_w - 2;
            let vr = (-src[kr - 1] + 6.0 * src[kr] + 3.0 * src[kr + 1]) * 0.125 + bd_row[kr];
            dst_row[2 * kr] = src[kr];
            dst_row[2 * kr + 1] = vr;
            b_row[kr] = vr;

            if (w & 1) == 0 {
                // Trailing odd column k = c_w - 1 (x = w - 1 >= 7)
                let kl = c_w - 1;
                let vl = (3.0 * src[kl - 2] - 10.0 * src[kl - 1] + 15.0 * src[kl]) * 0.125
                    + bd_row[kl];
                dst_row[w - 2] = src[kl];
                dst_row[w - 1] = vl;
                b_row[kl] = vl;
            } else {
                dst_row[w - 1] = src[c_w - 1];
            }
        } else {
            for (i, &val) in src.iter().enumerate() {
                dst_row[2 * i] = val;
            }
            if b_w > 0 {
                let b_row = &mut b_grid[j * b_w..(j + 1) * b_w];
                let bd_row = &b_deq[j * b_w..(j + 1) * b_w];
                for k in 0..b_w {
                    let v = predict_compact_row(src, k) + bd_row[k];
                    dst_row[2 * k + 1] = v;
                    b_row[k] = v;
                }
            }
        }
    }

    // Patch sparse Pass 1 (B) outliers into both `b_grid` and `dst` before Pass 2/3.
    let mut pc = 0usize;
    if !patches.is_empty() {
        while pc < patches.len() {
            let (raw_idx, val) = patches[pc];
            let local_idx = (raw_idx as usize) - patch_base;
            if local_idx >= b_count {
                break;
            }
            let j = local_idx / b_w;
            let k = local_idx % b_w;
            b_grid[local_idx] = val;
            dst[(2 * j) * w + (2 * k + 1)] = val;
            pc += 1;
        }
    }

    if c_h_odd == 0 {
        return;
    }

    let d_base = b_count + c_count;
    let p_d_start = if pc < patches.len() {
        pc + patches[pc..].partition_point(|&(raw_idx, _)| (raw_idx as usize) - patch_base < d_base)
    } else {
        patches.len()
    };
    let mut pd = p_d_start;

    // --- Fused Pass 2 (C) + Pass 3 (D) per odd row y = 2*j + 1 ---
    // Max tile edge is 256 -> max c_w = 128 -> 512 bytes hot in L1d/registers.
    let mut c_row_buf = [0.0f32; 128];
    let c_row = &mut c_row_buf[..c_w];

    for j in 0..c_h_odd {
        let y = 2 * j + 1;
        let cd = &c_deq[j * c_w..(j + 1) * c_w];

        // Step 2a: compute compact C row from unit-stride rows of `coarse`
        if j + 1 < c_h {
            if j >= 1 && j + 2 < c_h {
                let r_m3 = &coarse[(j - 1) * c_w..j * c_w];
                let r_m1 = &coarse[j * c_w..(j + 1) * c_w];
                let r_p1 = &coarse[(j + 1) * c_w..(j + 2) * c_w];
                let r_p3 = &coarse[(j + 2) * c_w..(j + 3) * c_w];
                for i in 0..c_w {
                    c_row[i] =
                        (-r_m3[i] + 9.0 * r_m1[i] + 9.0 * r_p1[i] - r_p3[i]) * 0.0625 + cd[i];
                }
            } else if j + 2 < c_h {
                // j == 0, c_h >= 3
                let r_m1 = &coarse[..c_w];
                let r_p1 = &coarse[c_w..2 * c_w];
                let r_p3 = &coarse[2 * c_w..3 * c_w];
                for i in 0..c_w {
                    c_row[i] = (3.0 * r_m1[i] + 6.0 * r_p1[i] - r_p3[i]) * 0.125 + cd[i];
                }
            } else if j >= 1 {
                // j == c_h - 2, j >= 1
                let r_m3 = &coarse[(j - 1) * c_w..j * c_w];
                let r_m1 = &coarse[j * c_w..(j + 1) * c_w];
                let r_p1 = &coarse[(j + 1) * c_w..(j + 2) * c_w];
                for i in 0..c_w {
                    c_row[i] = (-r_m3[i] + 6.0 * r_m1[i] + 3.0 * r_p1[i]) * 0.125 + cd[i];
                }
            } else {
                // j == 0, c_h == 2
                let r_m1 = &coarse[..c_w];
                let r_p1 = &coarse[c_w..2 * c_w];
                for i in 0..c_w {
                    c_row[i] = 0.5 * (r_m1[i] + r_p1[i]) + cd[i];
                }
            }
        } else if j >= 2 {
            // Trailing odd row y == h - 1, y >= 5
            let r_m5 = &coarse[(j - 2) * c_w..(j - 1) * c_w];
            let r_m3 = &coarse[(j - 1) * c_w..j * c_w];
            let r_m1 = &coarse[j * c_w..(j + 1) * c_w];
            for i in 0..c_w {
                c_row[i] = (3.0 * r_m5[i] - 10.0 * r_m3[i] + 15.0 * r_m1[i]) * 0.125 + cd[i];
            }
        } else if j >= 1 {
            // Trailing odd row y == 3
            let r_m3 = &coarse[(j - 1) * c_w..j * c_w];
            let r_m1 = &coarse[j * c_w..(j + 1) * c_w];
            for i in 0..c_w {
                c_row[i] = 1.5 * r_m1[i] - 0.5 * r_m3[i] + cd[i];
            }
        } else {
            // Trailing odd row y == 1 (h == 2)
            let r_m1 = &coarse[..c_w];
            for i in 0..c_w {
                c_row[i] = r_m1[i] + cd[i];
            }
        }

        // Patch any sparse C outliers in odd row `j` into `c_row` BEFORE Step 2b reads it!
        if pc < p_d_start {
            let c_row_base = b_count + j * c_w;
            let c_row_end = c_row_base + c_w;
            while pc < p_d_start {
                let (raw_idx, val) = patches[pc];
                let local_idx = (raw_idx as usize) - patch_base;
                if local_idx >= c_row_end {
                    break;
                }
                c_row[local_idx - c_row_base] = val;
                pc += 1;
            }
        }

        // Step 2b: compute D and write interleaved (C, D) into dst[y]
        let dst_row = &mut dst[y * w..(y + 1) * w];
        if j >= 1 && j + 2 < c_h && c_w >= 4 {
            let b_m3 = &b_grid[(j - 1) * b_w..j * b_w];
            let b_m1 = &b_grid[j * b_w..(j + 1) * b_w];
            let b_p1 = &b_grid[(j + 1) * b_w..(j + 2) * b_w];
            let b_p3 = &b_grid[(j + 2) * b_w..(j + 3) * b_w];
            let dd = &d_deq[j * b_w..(j + 1) * b_w];

            // Left boundary k = 0 (x = 1)
            let gx0 = abs_f32(c_row[1] - c_row[0]);
            let gy0 = abs_f32(b_p1[0] - b_m1[0]);
            let px0 = (3.0 * c_row[0] + 6.0 * c_row[1] - c_row[2]) * 0.125;
            let py0 = (-b_m3[0] + 9.0 * b_m1[0] + 9.0 * b_p1[0] - b_p3[0]) * 0.0625;
            dst_row[0] = c_row[0];
            dst_row[1] = (if gx0 <= gy0 { px0 } else { py0 }) + dd[0];

            // Interior k = 1..(c_w - 2): branchless unit-stride SIMD
            let n = c_w - 3;
            let c0 = &c_row[..n];
            let c1 = &c_row[1..n + 1];
            let c2 = &c_row[2..n + 2];
            let c3 = &c_row[3..n + 3];
            let bm3 = &b_m3[1..1 + n];
            let bm1 = &b_m1[1..1 + n];
            let bp1 = &b_p1[1..1 + n];
            let bp3 = &b_p3[1..1 + n];
            let dm_d = &dd[1..1 + n];
            let dst_mid = &mut dst_row[2..2 + 2 * n];
            for (i, pair) in dst_mid.chunks_exact_mut(2).enumerate() {
                let r1 = c1[i];
                let r2 = c2[i];
                let m1 = bm1[i];
                let p1 = bp1[i];
                let gx = abs_f32(r2 - r1);
                let gy = abs_f32(p1 - m1);
                let px = (-c0[i] + 9.0 * r1 + 9.0 * r2 - c3[i]) * 0.0625;
                let py = (-bm3[i] + 9.0 * m1 + 9.0 * p1 - bp3[i]) * 0.0625;
                let pred = if gx <= gy { px } else { py };
                pair[0] = r1;
                pair[1] = pred + dm_d[i];
            }

            // Right boundary k = c_w - 2
            let kr = c_w - 2;
            let gxr = abs_f32(c_row[kr + 1] - c_row[kr]);
            let gyr = abs_f32(b_p1[kr] - b_m1[kr]);
            let pxr = (-c_row[kr - 1] + 6.0 * c_row[kr] + 3.0 * c_row[kr + 1]) * 0.125;
            let pyr = (-b_m3[kr] + 9.0 * b_m1[kr] + 9.0 * b_p1[kr] - b_p3[kr]) * 0.0625;
            dst_row[2 * kr] = c_row[kr];
            dst_row[2 * kr + 1] = (if gxr <= gyr { pxr } else { pyr }) + dd[kr];

            if (w & 1) == 0 {
                // Trailing odd col k = c_w - 1 (`!x_interp && y_interp` -> vertical py)
                let kl = c_w - 1;
                let pyl = (-b_m3[kl] + 9.0 * b_m1[kl] + 9.0 * b_p1[kl] - b_p3[kl]) * 0.0625;
                dst_row[w - 2] = c_row[kl];
                dst_row[w - 1] = pyl + dd[kl];
            } else {
                dst_row[w - 1] = c_row[c_w - 1];
            }
        } else {
            for (i, &val) in c_row.iter().enumerate() {
                dst_row[2 * i] = val;
            }
            if b_w > 0 {
                let dd = &d_deq[j * b_w..(j + 1) * b_w];
                for k in 0..b_w {
                    dst_row[2 * k + 1] = predict_compact_d(c_row, b_grid, b_w, c_h, k, j) + dd[k];
                }
            }
        }

        // Patch any sparse D outliers in odd row `j` into `dst_row`.
        if pd < patches.len() {
            let d_row_base = d_base + j * b_w;
            let d_row_end = d_row_base + b_w;
            while pd < patches.len() {
                let (raw_idx, val) = patches[pd];
                let local_idx = (raw_idx as usize) - patch_base;
                if local_idx >= d_row_end {
                    break;
                }
                dst_row[2 * (local_idx - d_row_base) + 1] = val;
                pd += 1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Optimized I-frame lossy refinement encoder (zero closure indirection, unit-stride reads)
// ---------------------------------------------------------------------------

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
    let c_w = w.div_ceil(2);
    let c_h = h.div_ceil(2);
    let b_w = w / 2;
    let c_h_odd = h / 2;

    let eb_safe = eb_safe_f32(eb);
    let inv_step_f64 = if step > 0.0 && step.is_finite() {
        1.0 / f64::from(step)
    } else {
        0.0
    };
    let inv_step_f32 = inv_step_f64 as f32;

    // Pass 1: B = (odd x, even y)
    for j in 0..c_h {
        let src = &coarse[j * c_w..(j + 1) * c_w];
        let tf_off = (2 * j * tile_stride) * tw;

        if write_dst {
            let dst_row = &mut dst[(2 * j) * w..(2 * j + 1) * w];
            for (i, &val) in src.iter().enumerate() {
                dst_row[2 * i] = val;
            }
        }

        if b_w == 0 {
            continue;
        }
        let b_row = &mut b_grid[j * b_w..(j + 1) * b_w];

        if c_w >= 4 {
            // Left boundary k = 0 (x = 1)
            let p0 = (3.0 * src[0] + 6.0 * src[1] - src[2]) * 0.125;
            let v0 = q.push_iframe(
                tile_filled[tf_off + tile_stride],
                p0,
                eb,
                eb_safe,
                step,
                inv_step_f32,
                inv_step_f64,
            );
            b_row[0] = v0;

            // Interior k = 1..(c_w - 2)
            let n = c_w - 3;
            let s0 = &src[..n];
            let s1 = &src[1..n + 1];
            let s2 = &src[2..n + 2];
            let s3 = &src[3..n + 3];
            let bo = &mut b_row[1..1 + n];
            if tile_stride == 1 {
                let tf_row = &tile_filled[tf_off..tf_off + w];
                for i in 0..n {
                    let pred = (-s0[i] + 9.0 * s1[i] + 9.0 * s2[i] - s3[i]) * 0.0625;
                    bo[i] = q.push_iframe(
                        tf_row[2 * i + 3],
                        pred,
                        eb,
                        eb_safe,
                        step,
                        inv_step_f32,
                        inv_step_f64,
                    );
                }
            } else {
                for i in 0..n {
                    let pred = (-s0[i] + 9.0 * s1[i] + 9.0 * s2[i] - s3[i]) * 0.0625;
                    bo[i] = q.push_iframe(
                        tile_filled[tf_off + (2 * i + 3) * tile_stride],
                        pred,
                        eb,
                        eb_safe,
                        step,
                        inv_step_f32,
                        inv_step_f64,
                    );
                }
            }

            // Right boundary k = c_w - 2
            let kr = c_w - 2;
            let pr = (-src[kr - 1] + 6.0 * src[kr] + 3.0 * src[kr + 1]) * 0.125;
            b_row[kr] = q.push_iframe(
                tile_filled[tf_off + (2 * kr + 1) * tile_stride],
                pr,
                eb,
                eb_safe,
                step,
                inv_step_f32,
                inv_step_f64,
            );

            if (w & 1) == 0 {
                let kl = c_w - 1;
                let pl = (3.0 * src[kl - 2] - 10.0 * src[kl - 1] + 15.0 * src[kl]) * 0.125;
                b_row[kl] = q.push_iframe(
                    tile_filled[tf_off + (2 * kl + 1) * tile_stride],
                    pl,
                    eb,
                    eb_safe,
                    step,
                    inv_step_f32,
                    inv_step_f64,
                );
            }
        } else {
            for k in 0..b_w {
                let pred = predict_compact_row(src, k);
                b_row[k] = q.push_iframe(
                    tile_filled[tf_off + (2 * k + 1) * tile_stride],
                    pred,
                    eb,
                    eb_safe,
                    step,
                    inv_step_f32,
                    inv_step_f64,
                );
            }
        }

        if write_dst {
            let dst_row = &mut dst[(2 * j) * w..(2 * j + 1) * w];
            for (k, &v) in b_row.iter().enumerate() {
                dst_row[2 * k + 1] = v;
            }
        }
    }

    if c_h_odd == 0 {
        return;
    }

    // Pass 2: C = (even x, odd y) — unit-stride reads from `coarse`
    for j in 0..c_h_odd {
        let y = 2 * j + 1;
        let tf_off = (y * tile_stride) * tw;
        let c_row = &mut c_grid[j * c_w..(j + 1) * c_w];

        if j + 1 < c_h && j >= 1 && j + 2 < c_h {
            let r_m3 = &coarse[(j - 1) * c_w..j * c_w];
            let r_m1 = &coarse[j * c_w..(j + 1) * c_w];
            let r_p1 = &coarse[(j + 1) * c_w..(j + 2) * c_w];
            let r_p3 = &coarse[(j + 2) * c_w..(j + 3) * c_w];
            if tile_stride == 1 {
                let tf_row = &tile_filled[tf_off..tf_off + w];
                for i in 0..c_w {
                    let pred =
                        (-r_m3[i] + 9.0 * r_m1[i] + 9.0 * r_p1[i] - r_p3[i]) * 0.0625;
                    c_row[i] = q.push_iframe(
                        tf_row[2 * i],
                        pred,
                        eb,
                        eb_safe,
                        step,
                        inv_step_f32,
                        inv_step_f64,
                    );
                }
            } else {
                for i in 0..c_w {
                    let pred =
                        (-r_m3[i] + 9.0 * r_m1[i] + 9.0 * r_p1[i] - r_p3[i]) * 0.0625;
                    c_row[i] = q.push_iframe(
                        tile_filled[tf_off + (2 * i) * tile_stride],
                        pred,
                        eb,
                        eb_safe,
                        step,
                        inv_step_f32,
                        inv_step_f64,
                    );
                }
            }
        } else {
            for i in 0..c_w {
                let pred = predict_compact_col(coarse, c_w, c_h, i, j);
                c_row[i] = q.push_iframe(
                    tile_filled[tf_off + (2 * i) * tile_stride],
                    pred,
                    eb,
                    eb_safe,
                    step,
                    inv_step_f32,
                    inv_step_f64,
                );
            }
        }

        if write_dst {
            let dst_row = &mut dst[y * w..(y + 1) * w];
            for (i, &v) in c_row.iter().enumerate() {
                dst_row[2 * i] = v;
            }
        }
    }

    if b_w == 0 {
        return;
    }

    // Pass 3: D = (odd x, odd y) — reads compact `c_grid` and `b_grid`
    for j in 0..c_h_odd {
        let y = 2 * j + 1;
        let tf_off = (y * tile_stride) * tw;
        let c_row = &c_grid[j * c_w..(j + 1) * c_w];

        if j >= 1 && j + 2 < c_h && c_w >= 4 {
            let b_m3 = &b_grid[(j - 1) * b_w..j * b_w];
            let b_m1 = &b_grid[j * b_w..(j + 1) * b_w];
            let b_p1 = &b_grid[(j + 1) * b_w..(j + 2) * b_w];
            let b_p3 = &b_grid[(j + 2) * b_w..(j + 3) * b_w];

            // k = 0
            let gx0 = abs_f32(c_row[1] - c_row[0]);
            let gy0 = abs_f32(b_p1[0] - b_m1[0]);
            let px0 = (3.0 * c_row[0] + 6.0 * c_row[1] - c_row[2]) * 0.125;
            let py0 = (-b_m3[0] + 9.0 * b_m1[0] + 9.0 * b_p1[0] - b_p3[0]) * 0.0625;
            let v0 = q.push_iframe(
                tile_filled[tf_off + tile_stride],
                if gx0 <= gy0 { px0 } else { py0 },
                eb,
                eb_safe,
                step,
                inv_step_f32,
                inv_step_f64,
            );
            if write_dst {
                dst[y * w + 1] = v0;
            }

            // Interior k = 1..(c_w - 2)
            let n = c_w - 3;
            let c0 = &c_row[..n];
            let c1 = &c_row[1..n + 1];
            let c2 = &c_row[2..n + 2];
            let c3 = &c_row[3..n + 3];
            let bm3 = &b_m3[1..1 + n];
            let bm1 = &b_m1[1..1 + n];
            let bp1 = &b_p1[1..1 + n];
            let bp3 = &b_p3[1..1 + n];
            if write_dst {
                let dst_row = &mut dst[y * w..(y + 1) * w];
                for i in 0..n {
                    let r1 = c1[i];
                    let r2 = c2[i];
                    let m1 = bm1[i];
                    let p1 = bp1[i];
                    let gx = abs_f32(r2 - r1);
                    let gy = abs_f32(p1 - m1);
                    let px = (-c0[i] + 9.0 * r1 + 9.0 * r2 - c3[i]) * 0.0625;
                    let py = (-bm3[i] + 9.0 * m1 + 9.0 * p1 - bp3[i]) * 0.0625;
                    let pred = if gx <= gy { px } else { py };
                    dst_row[2 * i + 3] = q.push_iframe(
                        tile_filled[tf_off + (2 * i + 3) * tile_stride],
                        pred,
                        eb,
                        eb_safe,
                        step,
                        inv_step_f32,
                        inv_step_f64,
                    );
                }
            } else if tile_stride == 1 {
                let tf_row = &tile_filled[tf_off..tf_off + w];
                for i in 0..n {
                    let r1 = c1[i];
                    let r2 = c2[i];
                    let m1 = bm1[i];
                    let p1 = bp1[i];
                    let gx = abs_f32(r2 - r1);
                    let gy = abs_f32(p1 - m1);
                    let px = (-c0[i] + 9.0 * r1 + 9.0 * r2 - c3[i]) * 0.0625;
                    let py = (-bm3[i] + 9.0 * m1 + 9.0 * p1 - bp3[i]) * 0.0625;
                    let pred = if gx <= gy { px } else { py };
                    let _ = q.push_iframe(
                        tf_row[2 * i + 3],
                        pred,
                        eb,
                        eb_safe,
                        step,
                        inv_step_f32,
                        inv_step_f64,
                    );
                }
            } else {
                for i in 0..n {
                    let r1 = c1[i];
                    let r2 = c2[i];
                    let m1 = bm1[i];
                    let p1 = bp1[i];
                    let gx = abs_f32(r2 - r1);
                    let gy = abs_f32(p1 - m1);
                    let px = (-c0[i] + 9.0 * r1 + 9.0 * r2 - c3[i]) * 0.0625;
                    let py = (-bm3[i] + 9.0 * m1 + 9.0 * p1 - bp3[i]) * 0.0625;
                    let pred = if gx <= gy { px } else { py };
                    let _ = q.push_iframe(
                        tile_filled[tf_off + (2 * i + 3) * tile_stride],
                        pred,
                        eb,
                        eb_safe,
                        step,
                        inv_step_f32,
                        inv_step_f64,
                    );
                }
            }

            // Right boundary k = c_w - 2
            let kr = c_w - 2;
            let gxr = abs_f32(c_row[kr + 1] - c_row[kr]);
            let gyr = abs_f32(b_p1[kr] - b_m1[kr]);
            let pxr = (-c_row[kr - 1] + 6.0 * c_row[kr] + 3.0 * c_row[kr + 1]) * 0.125;
            let pyr = (-b_m3[kr] + 9.0 * b_m1[kr] + 9.0 * b_p1[kr] - b_p3[kr]) * 0.0625;
            let vr = q.push_iframe(
                tile_filled[tf_off + (2 * kr + 1) * tile_stride],
                if gxr <= gyr { pxr } else { pyr },
                eb,
                eb_safe,
                step,
                inv_step_f32,
                inv_step_f64,
            );
            if write_dst {
                dst[y * w + 2 * kr + 1] = vr;
            }

            if (w & 1) == 0 {
                let kl = c_w - 1;
                let pyl = (-b_m3[kl] + 9.0 * b_m1[kl] + 9.0 * b_p1[kl] - b_p3[kl]) * 0.0625;
                let vl = q.push_iframe(
                    tile_filled[tf_off + (2 * kl + 1) * tile_stride],
                    pyl,
                    eb,
                    eb_safe,
                    step,
                    inv_step_f32,
                    inv_step_f64,
                );
                if write_dst {
                    dst[y * w + w - 1] = vl;
                }
            }
        } else {
            for k in 0..b_w {
                let pred = predict_compact_d(c_row, b_grid, b_w, c_h, k, j);
                let v = q.push_iframe(
                    tile_filled[tf_off + (2 * k + 1) * tile_stride],
                    pred,
                    eb,
                    eb_safe,
                    step,
                    inv_step_f32,
                    inv_step_f64,
                );
                if write_dst {
                    dst[y * w + 2 * k + 1] = v;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Lossy tile encoder & progressive decoder (zero per-tile heap allocations)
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

/// Encode one lossy tile (`tw x th`, already staged in `scratch.tile_buf[..tw*th]`)
/// into L1, L2, L3 byte payloads using reusable `TileScratch`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_tile_lossy_with_scratch(
    prev_state: Option<&TileReconState>,
    has_mask: bool,
    tw: usize,
    th: usize,
    eb: f32,
    write_effective_eb: bool,
    need_recon_state: bool,
    scratch: &mut TileScratch,
) -> Result<(EncodedTileLevels, Option<TileReconState>), GridError> {
    let l1_w = tw.div_ceil(4);
    let l1_h = th.div_ceil(4);
    let l2_w = tw.div_ceil(2);
    let l2_h = th.div_ceil(2);
    let l1_len = l1_w * l1_h;
    let l2_len = l2_w * l2_h;
    let l3_len = tw * th;

    let eb_l1_coarse = coarse_l1_eb(eb);
    let eb_l1_fine = eb * 0.5;
    let eb_l2 = eb * 0.75;
    let eb_l3 = eb;
    let step_l1_coarse = eb_l1_coarse * STEP_MULT_L1C;
    let step_l1_fine = eb_l1_fine * STEP_MULT_L1F;
    let step_l2 = eb_l2 * STEP_MULT_L2;
    let step_l3 = eb_l3 * STEP_MULT_L3;

    let prev_l1_coarse = prev_state.map(|s| s.l1_coarse.as_slice());
    let prev_full = prev_state.map(|s| s.full.as_slice());
    let is_iframe = prev_state.is_none();

    let anchor = scratch.tile_buf[0];

    // --- Level 1 (stride-4 coarse preview) ---
    let l1_sym_count = l1_len - 1;
    let mut l1_out = Vec::new();
    {
        let tile_filled = &scratch.tile_buf[..l3_len];
        let l1_coarse_recon = ensure_f32_len(&mut scratch.l1_coarse_recon, l1_len);
        let mut q_l1 = QuantAcc::reset(
            &mut scratch.syms,
            &mut scratch.ext_q,
            &mut scratch.outliers,
            l1_sym_count,
        );
        if is_iframe {
            encode_l1_hierarchy_lossy_iframe(
                tile_filled,
                tw,
                l1_w,
                l1_h,
                eb_l1_coarse,
                step_l1_coarse,
                ensure_f32_len(&mut scratch.a_recon, l1_w.div_ceil(4) * l1_h.div_ceil(4)),
                ensure_f32_len(&mut scratch.b_recon, l1_w.div_ceil(2) * l1_h.div_ceil(2)),
                l1_coarse_recon,
                ensure_f32_len(&mut scratch.pass_b_buf, (l1_w / 2) * l1_h.div_ceil(2)),
                ensure_f32_len(&mut scratch.pass_c_buf, l1_w.div_ceil(2) * (l1_h / 2)),
                &mut q_l1,
            );
        } else {
            let l1_coarse_delta = ensure_f32_len(&mut scratch.l1_coarse_delta, l1_len);
            encode_l1_hierarchy_lossy_pframe(
                tile_filled,
                prev_l1_coarse.unwrap(),
                tw,
                l1_w,
                l1_h,
                eb_l1_coarse,
                step_l1_coarse,
                ensure_f32_len(&mut scratch.a_delta, l1_w.div_ceil(4) * l1_h.div_ceil(4)),
                ensure_f32_len(&mut scratch.a_recon, l1_w.div_ceil(4) * l1_h.div_ceil(4)),
                ensure_f32_len(&mut scratch.b_delta, l1_w.div_ceil(2) * l1_h.div_ceil(2)),
                ensure_f32_len(&mut scratch.b_recon, l1_w.div_ceil(2) * l1_h.div_ceil(2)),
                l1_coarse_delta,
                l1_coarse_recon,
                &mut q_l1,
            );
        }

        scratch.l1_prefix.clear();
        let mut l1_extra_flags = 0u8;
        if write_effective_eb {
            l1_extra_flags |= SUB_HAS_EFFECTIVE_EB;
            scratch.l1_prefix.extend_from_slice(&eb.to_le_bytes());
        }
        scratch.l1_prefix.extend_from_slice(&anchor.to_le_bytes());
        if has_mask {
            l1_extra_flags |= SUB_HAS_NODATA;
            scratch.rans_tmp.clear();
            encode_bitmask_with_scratch(
                &scratch.mask_buf,
                l3_len,
                &mut scratch.rans_enc,
                &mut scratch.rans_tmp,
            )?;
            scratch
                .l1_prefix
                .extend_from_slice(&(scratch.rans_tmp.len() as u32).to_le_bytes());
            scratch.l1_prefix.extend_from_slice(&scratch.rans_tmp);
        }
        q_l1.write_payload(
            &mut l1_out,
            l1_extra_flags,
            &scratch.l1_prefix,
            &mut scratch.rans_enc,
            &mut scratch.rans_tmp,
            &mut scratch.ext_lo,
            &mut scratch.ext_hi,
            &mut scratch.ext_lo_enc,
            &mut scratch.ext_hi_enc,
        )?;
    }

    // --- Level 2: first refine L1 coarse -> L1 fine (eb * 0.5), then predict B, C, D ---
    let l2_count = l2_len - l1_len;
    let mut l2_out = Vec::new();
    {
        let tile_filled = &scratch.tile_buf[..l3_len];
        let l1_coarse_recon = &scratch.l1_coarse_recon[..l1_len];
        let l1_fine_recon = ensure_f32_len(&mut scratch.l1_fine_recon, l1_len);
        l1_fine_recon[0] = anchor;

        let eb_safe_l1f = eb_safe_f32(eb_l1_fine);
        let inv_l1f_f64 = if step_l1_fine > 0.0 && step_l1_fine.is_finite() {
            1.0 / f64::from(step_l1_fine)
        } else {
            0.0
        };
        let inv_l1f_f32 = inv_l1f_f64 as f32;

        let mut q_l1_ref = QuantAcc::reset(
            &mut scratch.syms,
            &mut scratch.ext_q,
            &mut scratch.outliers,
            l1_sym_count,
        );
        if is_iframe {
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
                    let ref_delta = q_l1_ref.push_quant(
                        target,
                        coarse,
                        0.0,
                        eb_l1_fine,
                        eb_safe_l1f,
                        step_l1_fine,
                        inv_l1f_f32,
                        inv_l1f_f64,
                    );
                    l1_fine_recon[idx] = coarse + ref_delta;
                }
            }
        } else {
            let p_full = prev_full.unwrap();
            let l1_fine_delta = ensure_f32_len(&mut scratch.l1_fine_delta, l1_len);
            l1_fine_delta[0] = anchor - p_full[0];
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
                    let ref_delta = q_l1_ref.push_quant(
                        target,
                        coarse,
                        0.0,
                        eb_l1_fine,
                        eb_safe_l1f,
                        step_l1_fine,
                        inv_l1f_f32,
                        inv_l1f_f64,
                    );
                    let fine = coarse + ref_delta;
                    l1_fine_recon[idx] = fine;
                    l1_fine_delta[idx] = fine - p_full[fidx];
                }
            }
        }

        if l1_sym_count > 0 || l2_count > 0 {
            q_l1_ref.write_payload(
                &mut l2_out,
                0,
                &[],
                &mut scratch.rans_enc,
                &mut scratch.rans_tmp,
                &mut scratch.ext_lo,
                &mut scratch.ext_hi,
                &mut scratch.ext_lo_enc,
                &mut scratch.ext_hi_enc,
            )?;
            if l2_count > 0 {
                let mut q_l2 = QuantAcc::reset(
                    &mut scratch.syms,
                    &mut scratch.ext_q,
                    &mut scratch.outliers,
                    l2_count,
                );
                let l2_recon = ensure_f32_len(&mut scratch.l2_recon, l2_len);
                if is_iframe {
                    let b_grid = ensure_f32_len(&mut scratch.pass_b_buf, (l2_w / 2) * l1_h);
                    let c_grid = ensure_f32_len(&mut scratch.pass_c_buf, l1_w * (l2_h / 2));
                    encode_refine_lossy_iframe(
                        &scratch.l1_fine_recon[..l1_len],
                        tile_filled,
                        tw,
                        2,
                        l2_w,
                        l2_h,
                        eb_l2,
                        step_l2,
                        true,
                        l2_recon,
                        b_grid,
                        c_grid,
                        &mut q_l2,
                    );
                } else {
                    let p_full = prev_full.unwrap();
                    let l2_delta = ensure_f32_len(&mut scratch.l2_delta, l2_len);
                    let l1_fine_delta = &scratch.l1_fine_delta[..l1_len];
                    let l1_fine_recon = &scratch.l1_fine_recon[..l1_len];
                    for j in 0..l1_h {
                        for i in 0..l1_w {
                            l2_delta[(j * 2) * l2_w + (i * 2)] = l1_fine_delta[j * l1_w + i];
                            l2_recon[(j * 2) * l2_w + (i * 2)] = l1_fine_recon[j * l1_w + i];
                        }
                    }
                    encode_refine_lossy_pframe(
                        l2_delta,
                        l2_recon,
                        l2_w,
                        l2_h,
                        tile_filled,
                        p_full,
                        tw,
                        2,
                        eb_l2,
                        step_l2,
                        &mut q_l2,
                    );
                }
                q_l2.write_payload(
                    &mut l2_out,
                    0,
                    &[],
                    &mut scratch.rans_enc,
                    &mut scratch.rans_tmp,
                    &mut scratch.ext_lo,
                    &mut scratch.ext_hi,
                    &mut scratch.ext_lo_enc,
                    &mut scratch.ext_hi_enc,
                )?;
            } else {
                let l2_recon = ensure_f32_len(&mut scratch.l2_recon, l2_len);
                l2_recon[0] = scratch.l1_fine_recon[0];
                if !is_iframe {
                    let l2_delta = ensure_f32_len(&mut scratch.l2_delta, l2_len);
                    l2_delta[0] = scratch.l1_fine_delta[0];
                }
            }
        } else {
            let l2_recon = ensure_f32_len(&mut scratch.l2_recon, l2_len);
            l2_recon[0] = scratch.l1_fine_recon[0];
            if !is_iframe {
                let l2_delta = ensure_f32_len(&mut scratch.l2_delta, l2_len);
                l2_delta[0] = scratch.l1_fine_delta[0];
            }
        }
    }

    // --- Level 3 (stride-1) ---
    let l3_count = l3_len - l2_len;
    let mut l3_out = Vec::new();
    {
        let tile_filled = &scratch.tile_buf[..l3_len];
        if l3_count > 0 {
            let mut q_l3 = QuantAcc::reset(
                &mut scratch.syms,
                &mut scratch.ext_q,
                &mut scratch.outliers,
                l3_count,
            );
            if is_iframe {
                let l3_recon = if need_recon_state {
                    ensure_f32_len(&mut scratch.l3_recon, l3_len)
                } else {
                    &mut []
                };
                let b_grid = ensure_f32_len(&mut scratch.pass_b_buf, (tw / 2) * l2_h);
                let c_grid = ensure_f32_len(&mut scratch.pass_c_buf, l2_w * (th / 2));
                encode_refine_lossy_iframe(
                    &scratch.l2_recon[..l2_len],
                    tile_filled,
                    tw,
                    1,
                    tw,
                    th,
                    eb_l3,
                    step_l3,
                    need_recon_state,
                    l3_recon,
                    b_grid,
                    c_grid,
                    &mut q_l3,
                );
            } else {
                let p_full = prev_full.unwrap();
                let l3_delta = ensure_f32_len(&mut scratch.l3_delta, l3_len);
                let l3_recon = ensure_f32_len(&mut scratch.l3_recon, l3_len);
                let l2_delta = &scratch.l2_delta[..l2_len];
                let l2_recon = &scratch.l2_recon[..l2_len];
                for j in 0..l2_h {
                    for i in 0..l2_w {
                        l3_delta[(j * 2) * tw + (i * 2)] = l2_delta[j * l2_w + i];
                        l3_recon[(j * 2) * tw + (i * 2)] = l2_recon[j * l2_w + i];
                    }
                }
                encode_refine_lossy_pframe(
                    l3_delta,
                    l3_recon,
                    tw,
                    th,
                    tile_filled,
                    p_full,
                    tw,
                    1,
                    eb_l3,
                    step_l3,
                    &mut q_l3,
                );
            }
            q_l3.write_payload(
                &mut l3_out,
                0,
                &[],
                &mut scratch.rans_enc,
                &mut scratch.rans_tmp,
                &mut scratch.ext_lo,
                &mut scratch.ext_hi,
                &mut scratch.ext_lo_enc,
                &mut scratch.ext_hi_enc,
            )?;
        } else if need_recon_state {
            let l3_recon = ensure_f32_len(&mut scratch.l3_recon, l3_len);
            l3_recon[0] = scratch.l2_recon[0];
        }
    }

    let recon_state = if need_recon_state {
        Some(TileReconState {
            l1_coarse: scratch.l1_coarse_recon[..l1_len].to_vec(),
            full: scratch.l3_recon[..l3_len].to_vec(),
        })
    } else {
        None
    };

    Ok((
        EncodedTileLevels {
            l1: l1_out,
            l2: l2_out,
            l3: l3_out,
        },
        recon_state,
    ))
}

#[allow(clippy::too_many_arguments)]
fn encode_l1_hierarchy_lossy_iframe(
    tile_filled: &[f32],
    tw: usize,
    l1_w: usize,
    l1_h: usize,
    eb_l1: f32,
    step_l1: f32,
    a_recon: &mut [f32],
    b_recon: &mut [f32],
    l1_recon: &mut [f32],
    pass_b_buf: &mut [f32],
    pass_c_buf: &mut [f32],
    q_l1: &mut QuantAcc<'_>,
) {
    let eb_safe = eb_safe_f32(eb_l1);
    let inv_f64 = if step_l1 > 0.0 && step_l1.is_finite() {
        1.0 / f64::from(step_l1)
    } else {
        0.0
    };
    let inv_f32 = inv_f64 as f32;
    let anchor = tile_filled[0];

    if l1_w <= 4 && l1_h <= 4 {
        l1_recon[0] = anchor;
        for j in 0..l1_h {
            let fy = j * 4;
            for i in 0..l1_w {
                if i == 0 && j == 0 {
                    continue;
                }
                let pred = predict_l1(l1_recon, l1_w, i, j);
                l1_recon[j * l1_w + i] = q_l1.push_iframe(
                    tile_filled[fy * tw + i * 4],
                    pred,
                    eb_l1,
                    eb_safe,
                    step_l1,
                    inv_f32,
                    inv_f64,
                );
            }
        }
        return;
    }

    let m_w = l1_w.div_ceil(2);
    let m_h = l1_h.div_ceil(2);
    let b_w = m_w.div_ceil(2);
    let b_h = m_h.div_ceil(2);

    a_recon[0] = anchor;
    for j in 0..b_h {
        let fy = j * 16;
        for i in 0..b_w {
            if i == 0 && j == 0 {
                continue;
            }
            let pred = predict_l1(a_recon, b_w, i, j);
            a_recon[j * b_w + i] = q_l1.push_iframe(
                tile_filled[fy * tw + i * 16],
                pred,
                eb_l1,
                eb_safe,
                step_l1,
                inv_f32,
                inv_f64,
            );
        }
    }

    encode_refine_lossy_iframe(
        &a_recon[..b_w * b_h],
        tile_filled,
        tw,
        8,
        m_w,
        m_h,
        eb_l1,
        step_l1,
        true,
        &mut b_recon[..m_w * m_h],
        &mut pass_b_buf[..(m_w / 2) * b_h],
        &mut pass_c_buf[..b_w * (m_h / 2)],
        q_l1,
    );

    encode_refine_lossy_iframe(
        &b_recon[..m_w * m_h],
        tile_filled,
        tw,
        4,
        l1_w,
        l1_h,
        eb_l1,
        step_l1,
        true,
        &mut l1_recon[..l1_w * l1_h],
        &mut pass_b_buf[..(l1_w / 2) * m_h],
        &mut pass_c_buf[..m_w * (l1_h / 2)],
        q_l1,
    );
}

#[allow(clippy::too_many_arguments)]
fn encode_l1_hierarchy_lossy_pframe(
    tile_filled: &[f32],
    prev_l1_coarse: &[f32],
    tw: usize,
    l1_w: usize,
    l1_h: usize,
    eb_l1: f32,
    step_l1: f32,
    a_delta: &mut [f32],
    a_recon: &mut [f32],
    b_delta: &mut [f32],
    b_recon: &mut [f32],
    l1_delta: &mut [f32],
    l1_recon: &mut [f32],
    q_l1: &mut QuantAcc<'_>,
) {
    let eb_safe = eb_safe_f32(eb_l1);
    let inv_f64 = if step_l1 > 0.0 && step_l1.is_finite() {
        1.0 / f64::from(step_l1)
    } else {
        0.0
    };
    let inv_f32 = inv_f64 as f32;
    let base_00 = prev_l1_coarse[0];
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
                let base = prev_l1_coarse[j * l1_w + i];
                let pred = predict_l1(l1_delta, l1_w, i, j);
                let d_hat = q_l1.push_quant(
                    target,
                    base,
                    pred,
                    eb_l1,
                    eb_safe,
                    step_l1,
                    inv_f32,
                    inv_f64,
                );
                l1_delta[j * l1_w + i] = d_hat;
                l1_recon[j * l1_w + i] = base + d_hat;
            }
        }
        return;
    }

    let m_w = l1_w.div_ceil(2);
    let m_h = l1_h.div_ceil(2);
    let b_w = m_w.div_ceil(2);
    let b_h = m_h.div_ceil(2);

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
            let base = prev_l1_coarse[(j * 4) * l1_w + (i * 4)];
            let pred = predict_l1(a_delta, b_w, i, j);
            let d_hat = q_l1.push_quant(
                target,
                base,
                pred,
                eb_l1,
                eb_safe,
                step_l1,
                inv_f32,
                inv_f64,
            );
            a_delta[j * b_w + i] = d_hat;
            a_recon[j * b_w + i] = base + d_hat;
        }
    }

    for j in 0..b_h {
        for i in 0..b_w {
            b_delta[(j * 2) * m_w + (i * 2)] = a_delta[j * b_w + i];
            b_recon[(j * 2) * m_w + (i * 2)] = a_recon[j * b_w + i];
        }
    }
    encode_refine_lossy_pframe_strided(
        b_delta,
        b_recon,
        m_w,
        m_h,
        tile_filled,
        tw,
        8,
        prev_l1_coarse,
        l1_w,
        2,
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
    encode_refine_lossy_pframe_strided(
        l1_delta,
        l1_recon,
        l1_w,
        l1_h,
        tile_filled,
        tw,
        4,
        prev_l1_coarse,
        l1_w,
        1,
        eb_l1,
        step_l1,
        q_l1,
    );
}

#[allow(clippy::too_many_arguments)]
fn encode_refine_lossy_pframe(
    delta: &mut [f32],
    recon: &mut [f32],
    w: usize,
    h: usize,
    tile_filled: &[f32],
    prev_full: &[f32],
    tw: usize,
    stride: usize,
    eb: f32,
    step: f32,
    q: &mut QuantAcc<'_>,
) {
    encode_refine_lossy_pframe_strided(
        delta,
        recon,
        w,
        h,
        tile_filled,
        tw,
        stride,
        prev_full,
        tw,
        stride,
        eb,
        step,
        q,
    );
}

#[allow(clippy::too_many_arguments)]
fn encode_refine_lossy_pframe_strided(
    delta: &mut [f32],
    recon: &mut [f32],
    w: usize,
    h: usize,
    tile_filled: &[f32],
    tw: usize,
    t_stride: usize,
    prev: &[f32],
    prev_w: usize,
    p_stride: usize,
    eb: f32,
    step: f32,
    q: &mut QuantAcc<'_>,
) {
    let eb_safe = eb_safe_f32(eb);
    let inv_f64 = if step > 0.0 && step.is_finite() {
        1.0 / f64::from(step)
    } else {
        0.0
    };
    let inv_f32 = inv_f64 as f32;

    let mut y = 0;
    while y < h {
        let row_off = y * w;
        let trow = (y * t_stride) * tw;
        let prow = (y * p_stride) * prev_w;
        let mut x = 1;
        while x < w {
            let pred = predict_1d_row_odd(&delta[row_off..row_off + w], x, w);
            let target = tile_filled[trow + x * t_stride];
            let base = prev[prow + x * p_stride];
            let d_hat = q.push_quant(target, base, pred, eb, eb_safe, step, inv_f32, inv_f64);
            delta[row_off + x] = d_hat;
            recon[row_off + x] = base + d_hat;
            x += 2;
        }
        y += 2;
    }

    let mut y = 1;
    while y < h {
        let row_off = y * w;
        let trow = (y * t_stride) * tw;
        let prow = (y * p_stride) * prev_w;
        let mut x = 0;
        while x < w {
            let pred = predict_1d_col_odd(delta, w, h, x, y);
            let target = tile_filled[trow + x * t_stride];
            let base = prev[prow + x * p_stride];
            let d_hat = q.push_quant(target, base, pred, eb, eb_safe, step, inv_f32, inv_f64);
            delta[row_off + x] = d_hat;
            recon[row_off + x] = base + d_hat;
            x += 2;
        }
        y += 2;
    }

    let mut y = 1;
    while y < h {
        let row_off = y * w;
        let trow = (y * t_stride) * tw;
        let prow = (y * p_stride) * prev_w;
        let mut x = 1;
        while x < w {
            let pred = predict_d_point(delta, w, h, x, y);
            let target = tile_filled[trow + x * t_stride];
            let base = prev[prow + x * p_stride];
            let d_hat = q.push_quant(target, base, pred, eb, eb_safe, step, inv_f32, inv_f64);
            delta[row_off + x] = d_hat;
            recon[row_off + x] = base + d_hat;
            x += 2;
        }
        y += 2;
    }
}

/// Decode one lossy tile up to `target_level` (`1`, `2`, or `3`) directly into `scratch`.
///
/// Returns `Ok(has_mask)`; when `true`, the decoded bitmask resides in `scratch.mask_buf`.
/// Decoded grid values reside in `scratch.decoded_values(target_level, tile_lw * tile_lh)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_tile_lossy_into(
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
    let l1_w = tw.div_ceil(4);
    let l1_h = th.div_ceil(4);
    let l2_w = tw.div_ceil(2);
    let l2_h = th.div_ceil(2);
    let l1_len = l1_w * l1_h;
    let l2_len = l2_w * l2_h;
    let l3_len = tw * th;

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
    let has_mask = if (l1_flags & SUB_HAS_NODATA) != 0 {
        let mask_len = read_u32_checked(l1_slice, &mut cursor)? as usize;
        let mask_slice = read_slice_checked(l1_slice, &mut cursor, mask_len)?;
        decode_bitmask_into(mask_slice, l3_len, &mut scratch.rans_dec, &mut scratch.mask_buf)?;
        true
    } else {
        false
    };

    let step_l1_coarse = coarse_l1_eb(eb) * STEP_MULT_L1C;
    let step_l1_fine = (eb * 0.5) * STEP_MULT_L1F;
    let step_l2 = (eb * 0.75) * STEP_MULT_L2;
    let step_l3 = eb * STEP_MULT_L3;
    scratch.ensure_deq_luts(eb);

    let l1_sym_count = l1_len - 1;

    if !has_prev {
        parse_deq_and_patches_into(
            l1_slice,
            &mut cursor,
            l1_flags,
            l1_sym_count,
            true,
            step_l1_coarse,
            &scratch.lut_l1c,
            &mut scratch.rans_dec,
            &mut scratch.syms,
            &mut scratch.ext_q,
            &mut scratch.outliers,
            &mut scratch.ext_lo,
            &mut scratch.ext_hi,
            &mut scratch.deq_buf,
            &mut scratch.outlier_patches,
        )?;
        decode_l1_hierarchy_iframe_deq(
            anchor,
            l1_w,
            l1_h,
            &scratch.deq_buf[..l1_sym_count],
            &scratch.outlier_patches,
            ensure_f32_len(&mut scratch.a_recon, l1_w.div_ceil(4) * l1_h.div_ceil(4)),
            ensure_f32_len(&mut scratch.b_recon, l1_w.div_ceil(2) * l1_h.div_ceil(2)),
            ensure_f32_len(&mut scratch.l1_coarse_recon, l1_len),
            ensure_f32_len(&mut scratch.pass_b_buf, (l1_w / 2) * l1_h.div_ceil(2)),
        );
    } else {
        let all_zero = parse_quant_into_scratch(
            l1_slice,
            &mut cursor,
            l1_flags,
            l1_sym_count,
            true,
            &mut scratch.rans_dec,
            &mut scratch.syms,
            &mut scratch.ext_q,
            &mut scratch.outliers,
            &mut scratch.ext_lo,
            &mut scratch.ext_hi,
        )?;
        let prev_l1 = &scratch.prev_l1_coarse[..l1_len];
        let mut q_l1 = QuantStreamDec {
            all_zero,
            syms: &scratch.syms,
            ext_q: &scratch.ext_q,
            outliers: &scratch.outliers,
            sym_idx: 0,
            ext_idx: 0,
            out_idx: 0,
        };
        decode_l1_hierarchy_lossy_pframe(
            anchor,
            prev_l1,
            l1_w,
            l1_h,
            step_l1_coarse,
            &scratch.lut_l1c,
            ensure_f32_len(&mut scratch.a_delta, l1_w.div_ceil(4) * l1_h.div_ceil(4)),
            ensure_f32_len(&mut scratch.a_recon, l1_w.div_ceil(4) * l1_h.div_ceil(4)),
            ensure_f32_len(&mut scratch.b_delta, l1_w.div_ceil(2) * l1_h.div_ceil(2)),
            ensure_f32_len(&mut scratch.b_recon, l1_w.div_ceil(2) * l1_h.div_ceil(2)),
            ensure_f32_len(&mut scratch.l1_coarse_delta, l1_len),
            ensure_f32_len(&mut scratch.l1_coarse_recon, l1_len),
            &mut q_l1,
        )?;
        q_l1.finish()?;
    }

    if target_level == 1 {
        return Ok(has_mask);
    }

    // --- Decode L2: first refine L1 coarse -> L1 fine, then B, C, D ---
    let prev_w = if target_level == 2 { l2_w } else { tw };
    let prev_len = if target_level == 2 { l2_len } else { l3_len };
    let l1_in_prev_stride = if target_level == 2 { 2usize } else { 4usize };
    let l2_in_prev_stride = if target_level == 2 { 1usize } else { 2usize };

    let l2_count = l2_len - l1_len;
    if l1_sym_count == 0 && l2_count == 0 {
        if !l2_slice.is_empty() {
            return Err(GridError::CorruptTilePayload("unexpected L2 payload"));
        }
        let l2_recon = ensure_f32_len(&mut scratch.l2_recon, l2_len);
        l2_recon[0] = anchor;
        if has_prev {
            let l2_delta = ensure_f32_len(&mut scratch.l2_delta, l2_len);
            l2_delta[0] = anchor - scratch.prev_recon[0];
        }
    } else {
        let mut c2 = 0usize;
        let ref_flags = read_u8_checked(l2_slice, &mut c2)?;

        if !has_prev {
            parse_deq_and_patches_into(
                l2_slice,
                &mut c2,
                ref_flags,
                l1_sym_count,
                false,
                step_l1_fine,
                &scratch.lut_l1f,
                &mut scratch.rans_dec,
                &mut scratch.syms,
                &mut scratch.ext_q,
                &mut scratch.outliers,
                &mut scratch.ext_lo,
                &mut scratch.ext_hi,
                &mut scratch.deq_buf,
                &mut scratch.outlier_patches,
            )?;
            let l1_coarse = &scratch.l1_coarse_recon[..l1_len];
            let l1_fine = ensure_f32_len(&mut scratch.l1_fine_recon, l1_len);
            let deq = &scratch.deq_buf[..l1_sym_count];
            l1_fine[0] = anchor;
            for idx in 1..l1_len {
                l1_fine[idx] = l1_coarse[idx] + deq[idx - 1];
            }
            for &(idx, val) in &scratch.outlier_patches {
                l1_fine[idx as usize + 1] = val;
            }
        } else {
            let all_zero = parse_quant_into_scratch(
                l2_slice,
                &mut c2,
                ref_flags,
                l1_sym_count,
                false,
                &mut scratch.rans_dec,
                &mut scratch.syms,
                &mut scratch.ext_q,
                &mut scratch.outliers,
                &mut scratch.ext_lo,
                &mut scratch.ext_hi,
            )?;
            let mut q_l1_ref = QuantStreamDec {
                all_zero,
                syms: &scratch.syms,
                ext_q: &scratch.ext_q,
                outliers: &scratch.outliers,
                sym_idx: 0,
                ext_idx: 0,
                out_idx: 0,
            };
            let l1_coarse = &scratch.l1_coarse_recon[..l1_len];
            let l1_fine = ensure_f32_len(&mut scratch.l1_fine_recon, l1_len);
            let prev_recon = &scratch.prev_recon[..prev_len];
            let l1_fine_delta = ensure_f32_len(&mut scratch.l1_fine_delta, l1_len);
            l1_fine[0] = anchor;
            l1_fine_delta[0] = anchor - prev_recon[0];
            for j in 0..l1_h {
                let py = j * l1_in_prev_stride;
                for i in 0..l1_w {
                    if i == 0 && j == 0 {
                        continue;
                    }
                    let idx = j * l1_w + i;
                    let coarse = l1_coarse[idx];
                    let ref_delta =
                        q_l1_ref.next_delta(coarse, 0.0, step_l1_fine, &scratch.lut_l1f)?;
                    let fine = coarse + ref_delta;
                    l1_fine[idx] = fine;
                    l1_fine_delta[idx] = fine - prev_recon[py * prev_w + i * l1_in_prev_stride];
                }
            }
            q_l1_ref.finish()?;
        }

        if l2_count > 0 {
            let l2_flags = read_u8_checked(l2_slice, &mut c2)?;
            if !has_prev {
                parse_deq_and_patches_into(
                    l2_slice,
                    &mut c2,
                    l2_flags,
                    l2_count,
                    true,
                    step_l2,
                    &scratch.lut_l2,
                    &mut scratch.rans_dec,
                    &mut scratch.syms,
                    &mut scratch.ext_q,
                    &mut scratch.outliers,
                    &mut scratch.ext_lo,
                    &mut scratch.ext_hi,
                    &mut scratch.deq_buf,
                    &mut scratch.outlier_patches,
                )?;
                decode_refine_iframe_from_coarse_deq(
                    &scratch.l1_fine_recon[..l1_len],
                    ensure_f32_len(&mut scratch.l2_recon, l2_len),
                    ensure_f32_len(&mut scratch.pass_b_buf, (l2_w / 2) * l1_h),
                    l2_w,
                    l2_h,
                    &scratch.deq_buf[..l2_count],
                    &scratch.outlier_patches,
                    0,
                );
            } else {
                let all_zero = parse_quant_into_scratch(
                    l2_slice,
                    &mut c2,
                    l2_flags,
                    l2_count,
                    true,
                    &mut scratch.rans_dec,
                    &mut scratch.syms,
                    &mut scratch.ext_q,
                    &mut scratch.outliers,
                    &mut scratch.ext_lo,
                    &mut scratch.ext_hi,
                )?;
                let mut q_l2 = QuantStreamDec {
                    all_zero,
                    syms: &scratch.syms,
                    ext_q: &scratch.ext_q,
                    outliers: &scratch.outliers,
                    sym_idx: 0,
                    ext_idx: 0,
                    out_idx: 0,
                };
                let l2_recon = ensure_f32_len(&mut scratch.l2_recon, l2_len);
                let l2_delta = ensure_f32_len(&mut scratch.l2_delta, l2_len);
                let l1_fine = &scratch.l1_fine_recon[..l1_len];
                let l1_fine_delta = &scratch.l1_fine_delta[..l1_len];
                for j in 0..l1_h {
                    for i in 0..l1_w {
                        l2_delta[(j * 2) * l2_w + (i * 2)] = l1_fine_delta[j * l1_w + i];
                        l2_recon[(j * 2) * l2_w + (i * 2)] = l1_fine[j * l1_w + i];
                    }
                }
                decode_refine_lossy_pframe(
                    l2_delta,
                    l2_recon,
                    l2_w,
                    l2_h,
                    &scratch.prev_recon[..prev_len],
                    prev_w,
                    l2_in_prev_stride,
                    step_l2,
                    &scratch.lut_l2,
                    &mut q_l2,
                )?;
                q_l2.finish()?;
            }
        } else {
            if c2 != l2_slice.len() {
                return Err(GridError::CorruptTilePayload("trailing bytes in L2"));
            }
            let l2_recon = ensure_f32_len(&mut scratch.l2_recon, l2_len);
            l2_recon[0] = scratch.l1_fine_recon[0];
            if has_prev {
                let l2_delta = ensure_f32_len(&mut scratch.l2_delta, l2_len);
                l2_delta[0] = scratch.l1_fine_delta[0];
            }
        }
    }

    if target_level == 2 {
        return Ok(has_mask);
    }

    // --- Decode L3 (stride-1) ---
    let l3_count = l3_len - l2_len;
    if l3_count == 0 {
        if !l3_slice.is_empty() {
            return Err(GridError::CorruptTilePayload("unexpected L3 payload"));
        }
        let l3_recon = ensure_f32_len(&mut scratch.l3_recon, l3_len);
        l3_recon[0] = scratch.l2_recon[0];
    } else {
        let mut c3 = 0usize;
        let l3_flags = read_u8_checked(l3_slice, &mut c3)?;

        if !has_prev {
            parse_deq_and_patches_into(
                l3_slice,
                &mut c3,
                l3_flags,
                l3_count,
                true,
                step_l3,
                &scratch.lut_l3,
                &mut scratch.rans_dec,
                &mut scratch.syms,
                &mut scratch.ext_q,
                &mut scratch.outliers,
                &mut scratch.ext_lo,
                &mut scratch.ext_hi,
                &mut scratch.deq_buf,
                &mut scratch.outlier_patches,
            )?;
            decode_refine_iframe_from_coarse_deq(
                &scratch.l2_recon[..l2_len],
                ensure_f32_len(&mut scratch.l3_recon, l3_len),
                ensure_f32_len(&mut scratch.pass_b_buf, (tw / 2) * l2_h),
                tw,
                th,
                &scratch.deq_buf[..l3_count],
                &scratch.outlier_patches,
                0,
            );
        } else {
            let all_zero = parse_quant_into_scratch(
                l3_slice,
                &mut c3,
                l3_flags,
                l3_count,
                true,
                &mut scratch.rans_dec,
                &mut scratch.syms,
                &mut scratch.ext_q,
                &mut scratch.outliers,
                &mut scratch.ext_lo,
                &mut scratch.ext_hi,
            )?;
            let mut q_l3 = QuantStreamDec {
                all_zero,
                syms: &scratch.syms,
                ext_q: &scratch.ext_q,
                outliers: &scratch.outliers,
                sym_idx: 0,
                ext_idx: 0,
                out_idx: 0,
            };
            let l3_recon = ensure_f32_len(&mut scratch.l3_recon, l3_len);
            let l3_delta = ensure_f32_len(&mut scratch.l3_delta, l3_len);
            let l2_recon = &scratch.l2_recon[..l2_len];
            let l2_delta = &scratch.l2_delta[..l2_len];
            for j in 0..l2_h {
                for i in 0..l2_w {
                    l3_delta[(j * 2) * tw + (i * 2)] = l2_delta[j * l2_w + i];
                    l3_recon[(j * 2) * tw + (i * 2)] = l2_recon[j * l2_w + i];
                }
            }
            decode_refine_lossy_pframe(
                l3_delta,
                l3_recon,
                tw,
                th,
                &scratch.prev_recon[..prev_len],
                prev_w,
                1,
                step_l3,
                &scratch.lut_l3,
                &mut q_l3,
            )?;
            q_l3.finish()?;
        }
    }

    Ok(has_mask)
}

#[allow(clippy::too_many_arguments)]
fn decode_l1_hierarchy_iframe_deq(
    anchor: f32,
    l1_w: usize,
    l1_h: usize,
    deq: &[f32],
    patches: &[(u32, f32)],
    a_recon: &mut [f32],
    b_recon: &mut [f32],
    l1_recon: &mut [f32],
    pass_b_buf: &mut [f32],
) {
    let mut p = 0usize;
    if l1_w <= 4 && l1_h <= 4 {
        l1_recon[0] = anchor;
        let mut idx = 0usize;
        for j in 0..l1_h {
            for i in 0..l1_w {
                if i == 0 && j == 0 {
                    continue;
                }
                let val = if p < patches.len() && patches[p].0 as usize == idx {
                    let v = patches[p].1;
                    p += 1;
                    v
                } else {
                    predict_l1(l1_recon, l1_w, i, j) + deq[idx]
                };
                l1_recon[j * l1_w + i] = val;
                idx += 1;
            }
        }
        return;
    }

    let m_w = l1_w.div_ceil(2);
    let m_h = l1_h.div_ceil(2);
    let b_w = m_w.div_ceil(2);
    let b_h = m_h.div_ceil(2);

    a_recon[0] = anchor;
    let mut off = 0usize;
    for j in 0..b_h {
        for i in 0..b_w {
            if i == 0 && j == 0 {
                continue;
            }
            let val = if p < patches.len() && patches[p].0 as usize == off {
                let v = patches[p].1;
                p += 1;
                v
            } else {
                predict_l1(a_recon, b_w, i, j) + deq[off]
            };
            a_recon[j * b_w + i] = val;
            off += 1;
        }
    }

    let b_count = m_w * m_h - b_w * b_h;
    let b_end = off + b_count;
    let p_b_end = p + patches[p..].partition_point(|&(raw_idx, _)| (raw_idx as usize) < b_end);
    decode_refine_iframe_from_coarse_deq(
        &a_recon[..b_w * b_h],
        &mut b_recon[..m_w * m_h],
        &mut pass_b_buf[..(m_w / 2) * b_h],
        m_w,
        m_h,
        &deq[off..b_end],
        &patches[p..p_b_end],
        off,
    );

    decode_refine_iframe_from_coarse_deq(
        &b_recon[..m_w * m_h],
        &mut l1_recon[..l1_w * l1_h],
        &mut pass_b_buf[..(l1_w / 2) * m_h],
        l1_w,
        l1_h,
        &deq[b_end..],
        &patches[p_b_end..],
        b_end,
    );
}

#[allow(clippy::too_many_arguments)]
fn decode_l1_hierarchy_lossy_pframe(
    anchor: f32,
    prev_l1_coarse: &[f32],
    l1_w: usize,
    l1_h: usize,
    step_l1: f32,
    deq_lut: &[f32; 256],
    a_delta: &mut [f32],
    a_recon: &mut [f32],
    b_delta: &mut [f32],
    b_recon: &mut [f32],
    l1_delta: &mut [f32],
    l1_recon: &mut [f32],
    q_l1: &mut QuantStreamDec<'_>,
) -> Result<(), GridError> {
    let base_00 = prev_l1_coarse[0];

    if l1_w <= 4 && l1_h <= 4 {
        l1_recon[0] = anchor;
        l1_delta[0] = anchor - base_00;
        for j in 0..l1_h {
            for i in 0..l1_w {
                if i == 0 && j == 0 {
                    continue;
                }
                let base = prev_l1_coarse[j * l1_w + i];
                let pred = predict_l1(l1_delta, l1_w, i, j);
                let d_hat = q_l1.next_delta(base, pred, step_l1, deq_lut)?;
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

    a_recon[0] = anchor;
    a_delta[0] = anchor - base_00;
    for j in 0..b_h {
        for i in 0..b_w {
            if i == 0 && j == 0 {
                continue;
            }
            let base = prev_l1_coarse[(j * 4) * l1_w + (i * 4)];
            let pred = predict_l1(a_delta, b_w, i, j);
            let d_hat = q_l1.next_delta(base, pred, step_l1, deq_lut)?;
            a_delta[j * b_w + i] = d_hat;
            a_recon[j * b_w + i] = base + d_hat;
        }
    }

    for j in 0..b_h {
        for i in 0..b_w {
            b_delta[(j * 2) * m_w + (i * 2)] = a_delta[j * b_w + i];
            b_recon[(j * 2) * m_w + (i * 2)] = a_recon[j * b_w + i];
        }
    }
    decode_refine_lossy_pframe(
        b_delta,
        b_recon,
        m_w,
        m_h,
        prev_l1_coarse,
        l1_w,
        2,
        step_l1,
        deq_lut,
        q_l1,
    )?;

    for j in 0..m_h {
        for i in 0..m_w {
            l1_delta[(j * 2) * l1_w + (i * 2)] = b_delta[j * m_w + i];
            l1_recon[(j * 2) * l1_w + (i * 2)] = b_recon[j * m_w + i];
        }
    }
    decode_refine_lossy_pframe(
        l1_delta,
        l1_recon,
        l1_w,
        l1_h,
        prev_l1_coarse,
        l1_w,
        1,
        step_l1,
        deq_lut,
        q_l1,
    )
}

/// General P-frame refinement decoder (handles outliers + temporal base).
#[allow(clippy::too_many_arguments)]
fn decode_refine_lossy_pframe(
    delta: &mut [f32],
    recon: &mut [f32],
    w: usize,
    h: usize,
    prev: &[f32],
    prev_w: usize,
    prev_stride: usize,
    step: f32,
    deq_lut: &[f32; 256],
    q: &mut QuantStreamDec<'_>,
) -> Result<(), GridError> {
    let mut y = 0;
    while y < h {
        let row_off = y * w;
        let prow = (y * prev_stride) * prev_w;
        let mut x = 1;
        while x < w {
            let pred = predict_1d_row_odd(&delta[row_off..row_off + w], x, w);
            let base = prev[prow + x * prev_stride];
            let d_hat = q.next_delta(base, pred, step, deq_lut)?;
            delta[row_off + x] = d_hat;
            recon[row_off + x] = base + d_hat;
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
            let pred = predict_1d_col_odd(delta, w, h, x, y);
            let base = prev[prow + x * prev_stride];
            let d_hat = q.next_delta(base, pred, step, deq_lut)?;
            delta[row_off + x] = d_hat;
            recon[row_off + x] = base + d_hat;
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
            let pred = predict_d_point(delta, w, h, x, y);
            let base = prev[prow + x * prev_stride];
            let d_hat = q.next_delta(base, pred, step, deq_lut)?;
            delta[row_off + x] = d_hat;
            recon[row_off + x] = base + d_hat;
            x += 2;
        }
        y += 2;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Lossless tile encoder & progressive decoder (bit-exact IEEE-754 f32)
// ---------------------------------------------------------------------------

/// Encode one lossless tile (`tw x th`, staged in `scratch.tile_buf[..tw*th]`).
pub(crate) fn encode_tile_lossless_with_scratch(
    prev_filled: Option<&[f32]>,
    has_mask: bool,
    tw: usize,
    th: usize,
    need_recon_state: bool,
    scratch: &mut TileScratch,
) -> Result<(EncodedTileLevels, Option<Vec<f32>>), GridError> {
    let l1_w = tw.div_ceil(4);
    let l1_h = th.div_ceil(4);
    let l2_w = tw.div_ceil(2);
    let l2_h = th.div_ceil(2);
    let l1_len = l1_w * l1_h;
    let l2_len = l2_w * l2_h;
    let l3_len = tw * th;

    let tile_filled = &scratch.tile_buf[..l3_len];
    let anchor = tile_filled[0];
    let base_00 = prev_filled.map_or(0.0, |p| p[0]);

    // --- Level 1 ---
    let mut l1_out = Vec::new();
    {
        let l1_delta = ensure_f32_len(&mut scratch.l1_coarse_delta, l1_len);
        l1_delta[0] = anchor - base_00;

        let mut xor_l1 = XorAcc::reset(
            &mut scratch.xor_b0,
            &mut scratch.xor_b1,
            &mut scratch.xor_b2,
            &mut scratch.xor_b3,
            l1_len - 1,
        );
        for j in 0..l1_h {
            let fy = j * 4;
            for i in 0..l1_w {
                if i == 0 && j == 0 {
                    continue;
                }
                let fidx = fy * tw + i * 4;
                let target = tile_filled[fidx];
                let base = prev_filled.map_or(0.0, |p| p[fidx]);
                let pred = base + predict_l1(l1_delta, l1_w, i, j);
                xor_l1.push(target, pred);
                l1_delta[j * l1_w + i] = target - base;
            }
        }

        let l1_flags = if has_mask {
            SUB_HAS_NODATA
        } else {
            0
        };
        l1_out.push(l1_flags);
        l1_out.extend_from_slice(&anchor.to_bits().to_le_bytes());
        if has_mask {
            scratch.rans_tmp.clear();
            encode_bitmask_with_scratch(
                &scratch.mask_buf,
                l3_len,
                &mut scratch.rans_enc,
                &mut scratch.rans_tmp,
            )?;
            l1_out.extend_from_slice(&(scratch.rans_tmp.len() as u32).to_le_bytes());
            l1_out.extend_from_slice(&scratch.rans_tmp);
        }
        if l1_len > 1 {
            xor_l1.write_to(&mut l1_out, &mut scratch.rans_enc, &mut scratch.rans_tmp)?;
        }
    }

    // --- Level 2 ---
    let l2_count = l2_len - l1_len;
    let mut l2_out = Vec::new();
    {
        let l2_delta = ensure_f32_len(&mut scratch.l2_delta, l2_len);
        let l1_delta = &scratch.l1_coarse_delta[..l1_len];
        for j in 0..l1_h {
            for i in 0..l1_w {
                l2_delta[(j * 2) * l2_w + (i * 2)] = l1_delta[j * l1_w + i];
            }
        }
        if l2_count > 0 {
            let mut xor_l2 = XorAcc::reset(
                &mut scratch.xor_b0,
                &mut scratch.xor_b1,
                &mut scratch.xor_b2,
                &mut scratch.xor_b3,
                l2_count,
            );
            encode_refine_lossless(
                l2_delta,
                l2_w,
                l2_h,
                tile_filled,
                prev_filled,
                tw,
                2,
                &mut xor_l2,
            );
            xor_l2.write_to(&mut l2_out, &mut scratch.rans_enc, &mut scratch.rans_tmp)?;
        }
    }

    // --- Level 3 ---
    let l3_count = l3_len - l2_len;
    let mut l3_out = Vec::new();
    if l3_count > 0 {
        let l3_delta = ensure_f32_len(&mut scratch.l3_delta, l3_len);
        let l2_delta = &scratch.l2_delta[..l2_len];
        for j in 0..l2_h {
            for i in 0..l2_w {
                l3_delta[(j * 2) * tw + (i * 2)] = l2_delta[j * l2_w + i];
            }
        }
        let mut xor_l3 = XorAcc::reset(
            &mut scratch.xor_b0,
            &mut scratch.xor_b1,
            &mut scratch.xor_b2,
            &mut scratch.xor_b3,
            l3_count,
        );
        encode_refine_lossless(
            l3_delta,
            tw,
            th,
            tile_filled,
            prev_filled,
            tw,
            1,
            &mut xor_l3,
        );
        xor_l3.write_to(&mut l3_out, &mut scratch.rans_enc, &mut scratch.rans_tmp)?;
    }

    let recon_opt = if need_recon_state {
        Some(tile_filled.to_vec())
    } else {
        None
    };

    Ok((
        EncodedTileLevels {
            l1: l1_out,
            l2: l2_out,
            l3: l3_out,
        },
        recon_opt,
    ))
}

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
    let mut y = 0;
    while y < h {
        let row_off = y * w;
        let frow = (y * stride) * tw;
        let mut x = 1;
        while x < w {
            let pred_d = predict_1d_row_odd(&delta[row_off..row_off + w], x, w);
            let fidx = frow + x * stride;
            let target = tile_filled[fidx];
            let base = prev_filled.map_or(0.0, |p| p[fidx]);
            xor.push(target, base + pred_d);
            delta[row_off + x] = target - base;
            x += 2;
        }
        y += 2;
    }
    let mut y = 1;
    while y < h {
        let row_off = y * w;
        let frow = (y * stride) * tw;
        let mut x = 0;
        while x < w {
            let pred_d = predict_1d_col_odd(delta, w, h, x, y);
            let fidx = frow + x * stride;
            let target = tile_filled[fidx];
            let base = prev_filled.map_or(0.0, |p| p[fidx]);
            xor.push(target, base + pred_d);
            delta[row_off + x] = target - base;
            x += 2;
        }
        y += 2;
    }
    let mut y = 1;
    while y < h {
        let row_off = y * w;
        let frow = (y * stride) * tw;
        let mut x = 1;
        while x < w {
            let pred_d = predict_d_point(delta, w, h, x, y);
            let fidx = frow + x * stride;
            let target = tile_filled[fidx];
            let base = prev_filled.map_or(0.0, |p| p[fidx]);
            xor.push(target, base + pred_d);
            delta[row_off + x] = target - base;
            x += 2;
        }
        y += 2;
    }
}

/// Decode one lossless tile up to `target_level` (`1`, `2`, or `3`) directly into `scratch`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_tile_lossless_into(
    l1_slice: &[u8],
    l2_slice: &[u8],
    l3_slice: &[u8],
    has_prev: bool,
    tw: usize,
    th: usize,
    target_level: u8,
    scratch: &mut TileScratch,
) -> Result<bool, GridError> {
    let l1_w = tw.div_ceil(4);
    let l1_h = th.div_ceil(4);
    let l2_w = tw.div_ceil(2);
    let l2_h = th.div_ceil(2);
    let l1_len = l1_w * l1_h;
    let l2_len = l2_w * l2_h;
    let l3_len = tw * th;

    let mut cursor = 0usize;
    let l1_flags = read_u8_checked(l1_slice, &mut cursor)?;
    if (l1_flags & !SUB_HAS_NODATA) != 0 {
        return Err(GridError::CorruptTilePayload("invalid lossless L1 flags"));
    }
    let anchor = f32::from_bits(read_u32_checked(l1_slice, &mut cursor)?);
    let has_mask = if (l1_flags & SUB_HAS_NODATA) != 0 {
        let mask_len = read_u32_checked(l1_slice, &mut cursor)? as usize;
        let mask_slice = read_slice_checked(l1_slice, &mut cursor, mask_len)?;
        decode_bitmask_into(mask_slice, l3_len, &mut scratch.rans_dec, &mut scratch.mask_buf)?;
        true
    } else {
        false
    };

    let l1_count = l1_len - 1;
    parse_xor_into_scratch(
        l1_slice,
        &mut cursor,
        l1_count,
        &mut scratch.rans_dec,
        &mut scratch.xor_b0,
        &mut scratch.xor_b1,
        &mut scratch.xor_b2,
        &mut scratch.xor_b3,
    )?;

    let prev_w = match target_level {
        1 => l1_w,
        2 => l2_w,
        _ => tw,
    };
    let prev_len = match target_level {
        1 => l1_len,
        2 => l2_len,
        _ => l3_len,
    };
    let l1_in_prev_stride = match target_level {
        1 => 1usize,
        2 => 2usize,
        _ => 4usize,
    };

    {
        let prev_recon = if has_prev {
            Some(&scratch.prev_recon[..prev_len])
        } else {
            None
        };
        let mut xor_l1 = XorDecRef {
            b0: &scratch.xor_b0,
            b1: &scratch.xor_b1,
            b2: &scratch.xor_b2,
            b3: &scratch.xor_b3,
            idx: 0,
        };
        let l1_delta = ensure_f32_len(&mut scratch.l1_coarse_delta, l1_len);
        let l1_recon = ensure_f32_len(&mut scratch.l1_coarse_recon, l1_len);
        let base_00 = prev_recon.map_or(0.0, |p| p[0]);
        l1_recon[0] = anchor;
        l1_delta[0] = anchor - base_00;

        for j in 0..l1_h {
            let py = j * l1_in_prev_stride;
            for i in 0..l1_w {
                if i == 0 && j == 0 {
                    continue;
                }
                let base = prev_recon.map_or(0.0, |p| p[py * prev_w + i * l1_in_prev_stride]);
                let pred = base + predict_l1(l1_delta, l1_w, i, j);
                let val = xor_l1.next_f32(pred);
                l1_recon[j * l1_w + i] = val;
                l1_delta[j * l1_w + i] = val - base;
            }
        }
    }

    if target_level == 1 {
        return Ok(has_mask);
    }

    // --- Level 2 ---
    {
        let l2_delta = ensure_f32_len(&mut scratch.l2_delta, l2_len);
        let l2_recon = ensure_f32_len(&mut scratch.l2_recon, l2_len);
        let l1_delta = &scratch.l1_coarse_delta[..l1_len];
        let l1_recon = &scratch.l1_coarse_recon[..l1_len];
        for j in 0..l1_h {
            for i in 0..l1_w {
                l2_delta[(j * 2) * l2_w + (i * 2)] = l1_delta[j * l1_w + i];
                l2_recon[(j * 2) * l2_w + (i * 2)] = l1_recon[j * l1_w + i];
            }
        }
    }
    let l2_count = l2_len - l1_len;
    if l2_count == 0 {
        if !l2_slice.is_empty() {
            return Err(GridError::CorruptTilePayload("unexpected L2 payload"));
        }
    } else {
        let mut c2 = 0usize;
        parse_xor_into_scratch(
            l2_slice,
            &mut c2,
            l2_count,
            &mut scratch.rans_dec,
            &mut scratch.xor_b0,
            &mut scratch.xor_b1,
            &mut scratch.xor_b2,
            &mut scratch.xor_b3,
        )?;
        let prev_recon = if has_prev {
            Some(&scratch.prev_recon[..prev_len])
        } else {
            None
        };
        let mut xor_l2 = XorDecRef {
            b0: &scratch.xor_b0,
            b1: &scratch.xor_b1,
            b2: &scratch.xor_b2,
            b3: &scratch.xor_b3,
            idx: 0,
        };
        let l2_in_prev_stride = if target_level == 2 { 1usize } else { 2usize };
        decode_refine_lossless(
            &mut scratch.l2_delta[..l2_len],
            &mut scratch.l2_recon[..l2_len],
            l2_w,
            l2_h,
            prev_recon,
            prev_w,
            l2_in_prev_stride,
            &mut xor_l2,
        );
    }

    if target_level == 2 {
        return Ok(has_mask);
    }

    // --- Level 3 ---
    {
        let l3_delta = ensure_f32_len(&mut scratch.l3_delta, l3_len);
        let l3_recon = ensure_f32_len(&mut scratch.l3_recon, l3_len);
        let l2_delta = &scratch.l2_delta[..l2_len];
        let l2_recon = &scratch.l2_recon[..l2_len];
        for j in 0..l2_h {
            for i in 0..l2_w {
                l3_delta[(j * 2) * tw + (i * 2)] = l2_delta[j * l2_w + i];
                l3_recon[(j * 2) * tw + (i * 2)] = l2_recon[j * l2_w + i];
            }
        }
    }
    let l3_count = l3_len - l2_len;
    if l3_count == 0 {
        if !l3_slice.is_empty() {
            return Err(GridError::CorruptTilePayload("unexpected L3 payload"));
        }
    } else {
        let mut c3 = 0usize;
        parse_xor_into_scratch(
            l3_slice,
            &mut c3,
            l3_count,
            &mut scratch.rans_dec,
            &mut scratch.xor_b0,
            &mut scratch.xor_b1,
            &mut scratch.xor_b2,
            &mut scratch.xor_b3,
        )?;
        let prev_recon = if has_prev {
            Some(&scratch.prev_recon[..prev_len])
        } else {
            None
        };
        let mut xor_l3 = XorDecRef {
            b0: &scratch.xor_b0,
            b1: &scratch.xor_b1,
            b2: &scratch.xor_b2,
            b3: &scratch.xor_b3,
            idx: 0,
        };
        decode_refine_lossless(
            &mut scratch.l3_delta[..l3_len],
            &mut scratch.l3_recon[..l3_len],
            tw,
            th,
            prev_recon,
            prev_w,
            1,
            &mut xor_l3,
        );
    }

    Ok(has_mask)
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
    xor: &mut XorDecRef<'_>,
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
