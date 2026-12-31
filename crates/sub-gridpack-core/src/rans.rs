//! 8-way 16-bit-renorm branchless interleaved rANS codec with adaptive
//! `PROB_BITS = 10` / `PROB_BITS = 12` precision and Recoil split points
//! (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`).
//!
//! Implements 8-lane interleaved rANS (`LANES = 8`, `RANS_L = 1 << 16`, exact
//! reciprocal division for encoding) automatically selecting `PROB_BITS_10 = 10`
//! (`PROB_SCALE_10 = 1024`, 4 KiB L1d LUT) for streams `<= 16_384` symbols and
//! `PROB_BITS_12 = 12` (`PROB_SCALE_12 = 4096`, 16 KiB LUT) for larger streams,
//! augmented with compact Recoil intermediate-state split points recorded at
//! 8-symbol renormalization boundaries so decoders can dynamically merge splits
//! to any worker count without re-encoding.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

/// Number of interleaved rANS lanes (`8`-way ILP).
pub const LANES: usize = 8;
/// Compact probability precision (`PROB_SCALE_10 = 1024`, 4 KiB decode LUT).
pub const PROB_BITS_10: u32 = 10;
/// Sum of all normalized symbol frequencies for `PROB_BITS_10`.
pub const PROB_SCALE_10: u32 = 1 << PROB_BITS_10;
/// Bitmask `(1 << PROB_BITS_10) - 1`.
pub const PROB_MASK_10: u32 = PROB_SCALE_10 - 1;
/// High probability precision (`PROB_SCALE_12 = 4096`, 16 KiB decode LUT).
pub const PROB_BITS_12: u32 = 12;
/// Sum of all normalized symbol frequencies for `PROB_BITS_12`.
pub const PROB_SCALE_12: u32 = 1 << PROB_BITS_12;
/// Bitmask `(1 << PROB_BITS_12) - 1`.
pub const PROB_MASK_12: u32 = PROB_SCALE_12 - 1;
/// Maximum probability precision bits supported (`12`).
pub const PROB_BITS: u32 = PROB_BITS_12;
/// Maximum normalized frequency sum (`4096`).
pub const PROB_SCALE: u32 = PROB_SCALE_12;
/// Streams with `symbols.len() <= PROB10_MAX_LEN` automatically use `PROB_BITS_10`
/// (4 KiB LUT, 4x faster LUT build, 4x smaller L1d footprint).
pub const PROB10_MAX_LEN: usize = 16_384;
/// Lower bound of the 32-bit rANS state interval (`[RANS_L, 2^32)`).
pub const RANS_L: u32 = 1 << 16;
/// Maximum Recoil split count supported by the wire header (`1..=64`).
pub const MAX_SPLITS: u16 = 64;
/// Upper guard on decoded symbol count to prevent allocation bombs (256 MiB).
pub const MAX_DECODE_LEN: usize = 268_435_456;

const FLAG_SINGLE_SYMBOL: u8 = 0x80;
const FLAG_SPARSE_TABLE: u8 = 0x40;
const FLAG_PROB10: u8 = 0x20;
const FLAG_MULTI_SPLIT: u8 = 0x10;
const RESERVED_HEADER_MASK: u8 = 0x0F;
/// Use sparse `(sym, freq)` table instead of 32-byte bitmask when active symbols <= this.
const SPARSE_THRESHOLD: usize = 24;
/// Bounded growth step (1 MiB, multiple of `LANES = 8`) so truncated streams cannot OOM.
const DECODE_CHUNK_CAP: usize = 1 << 20;

/// Errors returned by the Recoil interleaved rANS encoder and decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RansError {
    /// Frequency table or header flags are invalid or do not sum to `prob_scale`.
    InvalidTable,
    /// Input stream ended before all expected header, split, or payload bytes were read.
    TruncatedStream,
    /// Bitstream alignment, rANS states, split offsets, or trailing bytes are invalid.
    CorruptStream,
    /// Requested or encoded split count exceeds `MAX_SPLITS` (64) or overflows bounds.
    SplitOverflow,
    /// Expected output length is incompatible with the stream or exceeds `MAX_DECODE_LEN`.
    LengthMismatch,
}

impl fmt::Display for RansError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidTable => write!(f, "invalid rANS frequency table or header"),
            Self::TruncatedStream => write!(f, "truncated rANS stream"),
            Self::CorruptStream => write!(f, "corrupt rANS stream or final state mismatch"),
            Self::SplitOverflow => write!(f, "rANS Recoil split count or offset overflow"),
            Self::LengthMismatch => write!(f, "rANS output length mismatch"),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LastHeaderMode {
    Empty,
    Single(u8),
    Multi,
}

/// Reusable decode scratch space holding the decode LUT (up to 16 KiB) and
/// header parse buffers so per-tile decodes perform zero heap allocations and
/// zero redundant LUT zero-initialization.
pub struct RansScratch {
    lut: Box<[u32; PROB_SCALE_12 as usize]>,
    freq: [u32; 256],
    splits: Box<[(usize, [u32; LANES]); MAX_SPLITS as usize]>,
    last_mode: LastHeaderMode,
}

impl RansScratch {
    /// Allocate a fresh reusable decode scratch buffer.
    #[must_use]
    pub fn new() -> Self {
        let lut = vec![0u32; PROB_SCALE_12 as usize]
            .into_boxed_slice()
            .try_into()
            .ok()
            .unwrap();
        let splits = vec![(0usize, [0u32; LANES]); MAX_SPLITS as usize]
            .into_boxed_slice()
            .try_into()
            .ok()
            .unwrap();
        Self {
            lut,
            freq: [0u32; 256],
            splits,
            last_mode: LastHeaderMode::Empty,
        }
    }

    /// Returns `true` if `sym` had non-zero probability in the most recently
    /// parsed rANS header on this scratch buffer.
    ///
    /// Used by lossy STZ decoding to reject escape symbols (`0` / `255`) on
    /// side-stream-free fused paths with zero inner-loop overhead.
    #[inline]
    pub fn symbol_present(&self, sym: u8) -> bool {
        match self.last_mode {
            LastHeaderMode::Empty => false,
            LastHeaderMode::Single(s) => s == sym,
            LastHeaderMode::Multi => self.freq[sym as usize] != 0,
        }
    }
}

impl Default for RansScratch {
    fn default() -> Self {
        Self::new()
    }
}

/// Reusable encode scratch space holding the reverse-order emitted `u16` word
/// buffer across tiles so encoding avoids repeated heap allocations.
pub struct RansEncScratch {
    words_rev: Vec<u16>,
}

impl RansEncScratch {
    /// Allocate a fresh reusable encode scratch buffer.
    #[must_use]
    pub fn new() -> Self {
        Self {
            words_rev: Vec::new(),
        }
    }
}

impl Default for RansEncScratch {
    fn default() -> Self {
        Self::new()
    }
}

/// Validated Recoil rANS header with ready-to-use pre-subtracted decode LUT slice.
///
/// Returned by [`parse_rans_header`] for both portable and downstream SIMD
/// (`sub-gridpack-simd`) decoders.
pub enum ParsedRansHeader<'a> {
    /// Empty stream (`expected_len == 0 && encoded.is_empty()`).
    Empty,
    /// Single-symbol constant stream: fill output with this byte.
    SingleSymbol(u8),
    /// Multi-symbol 8-lane interleaved rANS stream ready for decoding.
    Multi {
        /// Probability precision (`PROB_BITS_10 = 10` or `PROB_BITS_12 = 12`).
        prob_bits: u32,
        /// Mask `(1 << prob_bits) - 1` (`1023` or `4095`).
        prob_mask: u32,
        /// Pre-subtracted 32-bit LUT slice of exact length `1 << prob_bits` (`1024` or `4096`).
        /// Entry layout: `(freq << 20) | (sym << 12) | (slot - cum)`.
        lut: &'a [u32],
        /// Number of stored Recoil split points (`1..=64`).
        stored_splits: u16,
        /// Split table slice of exact length `stored_splits`: `(word_offset, [u32; 8])`.
        /// Every initial state satisfies `s >= RANS_L` and `splits[stored - 1].0 * 2 <= stream.len()`.
        splits: &'a [(usize, [u32; LANES])],
        /// Forward-order 16-bit-word payload bytes (guaranteed even length).
        stream: &'a [u8],
    },
}

/// Precomputed exact 42-bit reciprocals `ceil(2^42 / w)` for `w in 1..=1024`.
///
/// After 10-bit rANS renormalization (`x < (w << 22)`):
/// - `u64::from(x) * RECIP_10_U64[w] < 2^64` (never overflows `u64`), and
/// - `((u64::from(x) * RECIP_10_U64[w]) >> 42) as u32 == x / w` with zero error
///   for all `w in 1..=1024` and all `x < (w << 22)`.
static RECIP_10_U64: [u64; 1025] = {
    let mut lut = [0u64; 1025];
    let mut w = 1usize;
    while w <= 1024 {
        lut[w] = (1u64 << 42).div_ceil(w as u64);
        w += 1;
    }
    lut
};

/// Precomputed exact 44-bit reciprocals `ceil(2^44 / w)` for `w in 1..=4096`.
///
/// After 12-bit rANS renormalization (`x < (w << 20)`):
/// - `u64::from(x) * RECIP_12_U64[w] < 2^64` (never overflows `u64`), and
/// - `((u64::from(x) * RECIP_12_U64[w]) >> 44) as u32 == x / w` with zero error
///   for all `w in 1..=4096` and all `x < (w << 20)`.
static RECIP_12_U64: [u64; 4097] = {
    let mut lut = [0u64; 4097];
    let mut w = 1usize;
    while w <= 4096 {
        lut[w] = (1u64 << 44).div_ceil(w as u64);
        w += 1;
    }
    lut
};

/// 16-byte per-symbol encode entry avoiding dependent reciprocal lookups and
/// redundant shifts/subtractions in the inner encode loop.
#[derive(Clone, Copy)]
struct EncSym {
    recip: u64,
    max_x: u32,
    bias: u16,
    cum: u16,
}

impl EncSym {
    const ZERO: Self = Self {
        recip: 0,
        max_x: 0,
        bias: 0,
        cum: 0,
    };
}

/// Normalize symbol counts into frequencies summing to `prob_scale` (`1024` or `4096`),
/// preserving `freq[s] >= 1` for every symbol with `counts[s] > 0`.
fn normalize_counts(counts: &[u64; 256], prob_scale: u32) -> [u32; 256] {
    let mut freq = [0u32; 256];
    let mut used = 0u32;
    let mut total = 0u64;
    for &c in counts {
        if c != 0 {
            used += 1;
            total += c;
        }
    }
    if total == 0 {
        freq[0] = prob_scale;
        return freq;
    }
    let mut end = 0u32;
    let mut cur = total / 2;
    let rem = u64::from(prob_scale - used);
    for (i, &c) in counts.iter().enumerate() {
        if c != 0 {
            cur += c * rem;
            let next = (cur / total) as u32;
            freq[i] = 1 + next - end;
            end = next;
        }
    }
    freq
}

/// 4-way unrolled byte histogram avoiding store-to-load forwarding stalls on
/// skewed streams with repeated symbols.
#[inline(always)]
fn histogram_symbols(symbols: &[u8]) -> [u64; 256] {
    let mut c0 = [0u32; 256];
    let mut c1 = [0u32; 256];
    let mut c2 = [0u32; 256];
    let mut c3 = [0u32; 256];
    let mut chunks = symbols.chunks_exact(4);
    for chunk in chunks.by_ref() {
        c0[chunk[0] as usize] += 1;
        c1[chunk[1] as usize] += 1;
        c2[chunk[2] as usize] += 1;
        c3[chunk[3] as usize] += 1;
    }
    for &b in chunks.remainder() {
        c0[b as usize] += 1;
    }
    let mut counts = [0u64; 256];
    for i in 0..256 {
        counts[i] = u64::from(c0[i]) + u64::from(c1[i]) + u64::from(c2[i]) + u64::from(c3[i]);
    }
    counts
}

#[inline]
fn write_freq_varint(out: &mut Vec<u8>, f: u32) {
    if f < 128 {
        out.push(f as u8);
    } else {
        out.push(((f & 0x7F) | 0x80) as u8);
        out.push((f >> 7) as u8);
    }
}

#[inline]
fn read_freq_varint(input: &[u8], pos: &mut usize) -> Result<u32, RansError> {
    let b0 = *input.get(*pos).ok_or(RansError::TruncatedStream)?;
    *pos += 1;
    if (b0 & 0x80) == 0 {
        Ok(u32::from(b0))
    } else {
        let b1 = *input.get(*pos).ok_or(RansError::TruncatedStream)?;
        *pos += 1;
        let v = u32::from(b0 & 0x7F) | (u32::from(b1) << 7);
        if v < 128 {
            return Err(RansError::InvalidTable);
        }
        Ok(v)
    }
}

#[inline]
pub(crate) fn write_u32_varint(out: &mut Vec<u8>, mut v: u32) {
    while v >= 0x80 {
        out.push(((v as u8) & 0x7F) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

#[inline]
pub(crate) fn read_u32_varint(input: &[u8], pos: &mut usize) -> Result<u32, RansError> {
    let mut result = 0u32;
    let mut shift = 0u32;
    for _ in 0..5 {
        let b = *input.get(*pos).ok_or(RansError::TruncatedStream)?;
        *pos += 1;
        if shift == 28 && (b & 0xF0) != 0 {
            return Err(RansError::CorruptStream);
        }
        if shift > 0 && b == 0 {
            return Err(RansError::CorruptStream);
        }
        result |= u32::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            return Ok(result);
        }
        shift += 7;
    }
    Err(RansError::CorruptStream)
}

/// Compactly serialize 8 rANS states (`s >= RANS_L = 1 << 16`).
///
/// Each state `s` has `hi = (s >> 16) as u16 >= 1` and `lo = s as u16`.
/// Storing 4-bit `nbits = 15 - hi.leading_zeros()` per lane (4 bytes), the
/// bit-packed remainders with the implicit MSB elided (`0..=15` bytes,
/// averaging 7.5 bytes for log-uniform rANS states), and the 8 low `u16`
/// halves (16 bytes) averages 27.5 bytes instead of 32 bytes.
fn write_states8_packed(out: &mut Vec<u8>, states: [u32; LANES]) {
    let mut tags = [0u8; 4];
    let mut acc = 0u128;
    let mut bit_pos = 0u32;

    for (k, &s) in states.iter().enumerate() {
        let hi = (s >> 16) as u16;
        debug_assert!(hi >= 1);
        let nbits = 15 - hi.leading_zeros();
        let rem = u128::from(hi ^ (1u16 << nbits));
        if (k & 1) == 0 {
            tags[k >> 1] = nbits as u8;
        } else {
            tags[k >> 1] |= (nbits as u8) << 4;
        }
        acc |= rem << bit_pos;
        bit_pos += nbits;
    }

    out.extend_from_slice(&tags);
    let nbytes = bit_pos.div_ceil(8) as usize;
    let acc_bytes = acc.to_le_bytes();
    out.extend_from_slice(&acc_bytes[..nbytes]);

    let mut lo_bytes = [0u8; LANES * 2];
    for (k, &s) in states.iter().enumerate() {
        let le = (s as u16).to_le_bytes();
        lo_bytes[k * 2] = le[0];
        lo_bytes[k * 2 + 1] = le[1];
    }
    out.extend_from_slice(&lo_bytes);
}

fn read_states8_packed(input: &[u8], pos: &mut usize) -> Result<[u32; LANES], RansError> {
    let tag_end = pos.checked_add(4).ok_or(RansError::TruncatedStream)?;
    let tags = input.get(*pos..tag_end).ok_or(RansError::TruncatedStream)?;
    *pos = tag_end;

    let mut nbits_arr = [0u32; LANES];
    let mut total_bits = 0u32;
    for k in 0..4 {
        let t = tags[k];
        let a = u32::from(t & 0x0F);
        let b = u32::from(t >> 4);
        nbits_arr[k * 2] = a;
        nbits_arr[k * 2 + 1] = b;
        total_bits += a + b;
    }

    let nbytes = total_bits.div_ceil(8) as usize;
    let rem_end = pos.checked_add(nbytes).ok_or(RansError::TruncatedStream)?;
    let rem_slice = input.get(*pos..rem_end).ok_or(RansError::TruncatedStream)?;
    *pos = rem_end;

    let mut acc_bytes = [0u8; 16];
    acc_bytes[..nbytes].copy_from_slice(rem_slice);
    let acc = u128::from_le_bytes(acc_bytes);
    if total_bits < (nbytes as u32) * 8 && (acc >> total_bits) != 0 {
        return Err(RansError::CorruptStream);
    }

    let lo_end = pos
        .checked_add(LANES * 2)
        .ok_or(RansError::TruncatedStream)?;
    let lo_slice = input.get(*pos..lo_end).ok_or(RansError::TruncatedStream)?;
    *pos = lo_end;

    let mut states = [0u32; LANES];
    let mut bit_pos = 0u32;
    for k in 0..LANES {
        let nbits = nbits_arr[k];
        let mask = (1u128 << nbits) - 1;
        let rem = ((acc >> bit_pos) & mask) as u32;
        bit_pos += nbits;
        let hi = (1u32 << nbits) | rem;
        let lo = u32::from(u16::from_le_bytes([lo_slice[k * 2], lo_slice[k * 2 + 1]]));
        states[k] = (hi << 16) | lo;
    }
    Ok(states)
}

/// Deterministic 8-symbol-aligned byte offset for Recoil split `split_idx` out of `total_splits`.
#[inline]
pub fn split_sym_offset(split_idx: usize, total_splits: usize, total_groups: u64) -> usize {
    (((split_idx as u64) * total_groups) / (total_splits as u64)) as usize * LANES
}

#[inline(always)]
fn encode_one_lane<const SHIFT: u32>(
    x: &mut u32,
    es: EncSym,
    tmp: &mut [u16; LANES],
    n: &mut usize,
) {
    let renorm = *x >= es.max_x;
    tmp[*n & 7] = *x as u16;
    *n += usize::from(renorm);
    let cur = if renorm { *x >> 16 } else { *x };
    let q = ((u64::from(cur) * es.recip) >> SHIFT) as u32;
    *x = cur + q * u32::from(es.bias) + u32::from(es.cum);
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn encode_segments<const SHIFT: u32>(
    symbols: &[u8],
    enc_lut: &[EncSym; 256],
    effective_splits: usize,
    split_syms: &[usize; MAX_SPLITS as usize],
    words_rev: &mut Vec<u16>,
    snap_states: &mut [[u32; LANES]; MAX_SPLITS as usize],
    snap_words_after: &mut [usize; MAX_SPLITS as usize],
) -> [u32; LANES] {
    let mut s0 = RANS_L;
    let mut s1 = RANS_L;
    let mut s2 = RANS_L;
    let mut s3 = RANS_L;
    let mut s4 = RANS_L;
    let mut s5 = RANS_L;
    let mut s6 = RANS_L;
    let mut s7 = RANS_L;

    // Encode trailing symbols (`symbols.len() % 8`) first in reverse so forward
    // decoding consumes lanes `0..rem` in order.
    let full_end = (symbols.len() / LANES) * LANES;
    if full_end < symbols.len() {
        let mut states = [s0, s1, s2, s3, s4, s5, s6, s7];
        for (lane, &sym_u8) in symbols[full_end..].iter().enumerate().rev() {
            let es = enc_lut[sym_u8 as usize];
            let x = &mut states[lane];
            if *x >= es.max_x {
                words_rev.push(*x as u16);
                *x >>= 16;
            }
            let q = ((u64::from(*x) * es.recip) >> SHIFT) as u32;
            *x = *x + q * u32::from(es.bias) + u32::from(es.cum);
        }
        [s0, s1, s2, s3, s4, s5, s6, s7] = states;
    }

    // Encode each Recoil segment in reverse chunks of 8 symbols with zero split
    // checks and branchless renormalization inside the hot loop.
    for seg in (0..effective_splits).rev() {
        let seg_start = split_syms[seg];
        let seg_end = if seg + 1 == effective_splits {
            full_end
        } else {
            split_syms[seg + 1]
        };

        for chunk in symbols[seg_start..seg_end].chunks_exact(LANES).rev() {
            let mut tmp = [0u16; LANES];
            let mut n = 0usize;
            encode_one_lane::<SHIFT>(&mut s7, enc_lut[chunk[7] as usize], &mut tmp, &mut n);
            encode_one_lane::<SHIFT>(&mut s6, enc_lut[chunk[6] as usize], &mut tmp, &mut n);
            encode_one_lane::<SHIFT>(&mut s5, enc_lut[chunk[5] as usize], &mut tmp, &mut n);
            encode_one_lane::<SHIFT>(&mut s4, enc_lut[chunk[4] as usize], &mut tmp, &mut n);
            encode_one_lane::<SHIFT>(&mut s3, enc_lut[chunk[3] as usize], &mut tmp, &mut n);
            encode_one_lane::<SHIFT>(&mut s2, enc_lut[chunk[2] as usize], &mut tmp, &mut n);
            encode_one_lane::<SHIFT>(&mut s1, enc_lut[chunk[1] as usize], &mut tmp, &mut n);
            encode_one_lane::<SHIFT>(&mut s0, enc_lut[chunk[0] as usize], &mut tmp, &mut n);
            words_rev.extend_from_slice(&tmp[..n]);
        }

        if seg > 0 {
            snap_states[seg] = [s0, s1, s2, s3, s4, s5, s6, s7];
            snap_words_after[seg] = words_rev.len();
        }
    }

    [s0, s1, s2, s3, s4, s5, s6, s7]
}

/// Always-inlined adaptive `PROB_BITS = 10/12` rANS encoder intended to be wrapped
/// once inside a single `#[target_feature]` leaf function in downstream SIMD crates.
#[inline(always)]
pub fn encode_rans_with_scratch_inline(
    symbols: &[u8],
    num_splits: u16,
    scratch: &mut RansEncScratch,
    out: &mut Vec<u8>,
) -> Result<(), RansError> {
    out.clear();
    if num_splits > MAX_SPLITS {
        return Err(RansError::SplitOverflow);
    }
    if symbols.is_empty() {
        return Ok(());
    }
    if symbols.len() > MAX_DECODE_LEN {
        return Err(RansError::LengthMismatch);
    }

    let use_prob10 = symbols.len() <= PROB10_MAX_LEN;
    let prob_bits = if use_prob10 {
        PROB_BITS_10
    } else {
        PROB_BITS_12
    };
    let prob_scale = 1u32 << prob_bits;

    let counts = histogram_symbols(symbols);
    let freq = normalize_counts(&counts, prob_scale);

    let mut active_count = 0usize;
    let mut single_sym = None;
    for (s, &f) in freq.iter().enumerate() {
        if f != 0 {
            active_count += 1;
            if f == prob_scale {
                single_sym = Some(s as u8);
            }
        }
    }

    // Single-symbol constant fast path: 2 bytes total regardless of length.
    if let Some(sym) = single_sym {
        out.reserve(2);
        out.push(FLAG_SINGLE_SYMBOL);
        out.push(sym);
        return Ok(());
    }

    let total_groups = (symbols.len() / LANES) as u64;
    let requested_splits = num_splits.max(1) as usize;
    let effective_splits = requested_splits.min((total_groups as usize).max(1));

    let mut enc_lut = [EncSym::ZERO; 256];
    let mut acc = 0u32;
    let max_x_shift = 32 - prob_bits;
    for (s, &f) in freq.iter().enumerate() {
        if f != 0 {
            let recip = if use_prob10 {
                RECIP_10_U64[f as usize]
            } else {
                RECIP_12_U64[f as usize]
            };
            enc_lut[s] = EncSym {
                recip,
                max_x: f << max_x_shift,
                bias: (prob_scale - f) as u16,
                cum: acc as u16,
            };
            acc += f;
        }
    }

    // Precompute deterministic 8-symbol-aligned split indices for 1..effective_splits.
    let mut split_syms = [0usize; MAX_SPLITS as usize];
    for (s, slot) in split_syms
        .iter_mut()
        .enumerate()
        .take(effective_splits)
        .skip(1)
    {
        *slot = split_sym_offset(s, effective_splits, total_groups);
    }

    let mut snap_states = [[0u32; LANES]; MAX_SPLITS as usize];
    let mut snap_words_after = [0usize; MAX_SPLITS as usize];

    let words_rev = &mut scratch.words_rev;
    words_rev.clear();
    let est_words = symbols.len() / 2 + 32;
    words_rev.reserve(est_words);

    let state = if use_prob10 {
        encode_segments::<42>(
            symbols,
            &enc_lut,
            effective_splits,
            &split_syms,
            words_rev,
            &mut snap_states,
            &mut snap_words_after,
        )
    } else {
        encode_segments::<44>(
            symbols,
            &enc_lut,
            effective_splits,
            &split_syms,
            words_rev,
            &mut snap_states,
            &mut snap_words_after,
        )
    };

    let total_words = words_rev.len();
    let use_sparse = active_count <= SPARSE_THRESHOLD;
    let is_multi_split = effective_splits > 1;
    let mut header_byte = 0u8;
    if use_sparse {
        header_byte |= FLAG_SPARSE_TABLE;
    }
    if use_prob10 {
        header_byte |= FLAG_PROB10;
    }
    if is_multi_split {
        header_byte |= FLAG_MULTI_SPLIT;
    }

    let split_table_est = (effective_splits - 1) * 32 + usize::from(is_multi_split);
    let table_est = if use_sparse {
        2 + active_count * 3
    } else {
        33 + active_count * 2
    };
    out.reserve(table_est + 36 + split_table_est + total_words * 2);
    out.push(header_byte);
    if is_multi_split {
        out.push((effective_splits - 2) as u8);
    }

    if use_sparse {
        out.push(active_count as u8);
        for (s, &f) in freq.iter().enumerate() {
            if f != 0 {
                out.push(s as u8);
                write_freq_varint(out, f);
            }
        }
    } else {
        let mut mask = [0u8; 32];
        for (s, &f) in freq.iter().enumerate() {
            if f != 0 {
                mask[s >> 3] |= 1u8 << (s & 7);
            }
        }
        out.extend_from_slice(&mask);
        for &f in &freq {
            if f != 0 {
                write_freq_varint(out, f);
            }
        }
    }

    // Initial 8-lane states for segment 0 (compactly packed).
    write_states8_packed(out, state);

    // Recoil intermediate split points (delta-coded u16 word offsets + compact 8-lane states).
    let mut prev_word_pos = 0usize;
    for s in 1..effective_splits {
        let word_pos = total_words - snap_words_after[s];
        let delta = word_pos - prev_word_pos;
        let delta_u32 = u32::try_from(delta).map_err(|_| RansError::SplitOverflow)?;
        write_u32_varint(out, delta_u32);
        write_states8_packed(out, snap_states[s]);
        prev_word_pos = word_pos;
    }

    // Bitstream payload in forward decode order.
    let payload_start = out.len();
    out.resize(payload_start + total_words * 2, 0);
    for (&w, pair) in words_rev
        .iter()
        .rev()
        .zip(out[payload_start..].chunks_exact_mut(2))
    {
        let b = w.to_le_bytes();
        pair[0] = b[0];
        pair[1] = b[1];
    }
    Ok(())
}

/// Encode `symbols` into `out` (cleared first) using 8-way 16-bit-renorm
/// branchless interleaved rANS with adaptive `PROB_BITS = 10` (`<= 16_384`
/// symbols) / `PROB_BITS = 12` (`> 16_384` symbols) and optional Recoil split
/// points, reusing `scratch` and `out` capacity across calls.
///
/// - `num_splits == 0` or `1` emits a single segment with zero split-table overhead.
/// - `num_splits in 2..=64` records intermediate 8-lane states and word offsets at
///   8-symbol renormalization boundaries (clamped to `symbols.len() / 8` when the
///   input is shorter than `8 * num_splits`).
/// - `num_splits > 64` returns `Err(RansError::SplitOverflow)`.
/// - Empty input clears `out` and returns `Ok(())`.
#[inline(never)]
pub fn encode_rans_with_scratch(
    symbols: &[u8],
    num_splits: u16,
    scratch: &mut RansEncScratch,
    out: &mut Vec<u8>,
) -> Result<(), RansError> {
    encode_rans_with_scratch_inline(symbols, num_splits, scratch, out)
}

/// Encode `symbols` using 8-way 16-bit-renorm interleaved rANS with optional Recoil split points.
///
/// Convenience wrapper around [`encode_rans_with_scratch`].
pub fn encode_rans(symbols: &[u8], num_splits: u16) -> Result<Vec<u8>, RansError> {
    let mut scratch = RansEncScratch::new();
    let mut out = Vec::new();
    encode_rans_with_scratch(symbols, num_splits, &mut scratch, &mut out)?;
    Ok(out)
}

enum HeaderKind<'a> {
    SingleSymbol(u8),
    Multi {
        prob_bits: u32,
        stored_splits: u16,
        stream: &'a [u8],
    },
}

fn parse_header<'a>(
    encoded: &'a [u8],
    freq: &mut [u32; 256],
    splits: &mut [(usize, [u32; LANES]); MAX_SPLITS as usize],
) -> Result<HeaderKind<'a>, RansError> {
    let header_byte = *encoded.first().ok_or(RansError::TruncatedStream)?;
    let is_single = (header_byte & FLAG_SINGLE_SYMBOL) != 0;

    if is_single {
        if header_byte != FLAG_SINGLE_SYMBOL {
            return Err(RansError::InvalidTable);
        }
        if encoded.len() < 2 {
            return Err(RansError::TruncatedStream);
        }
        if encoded.len() > 2 {
            return Err(RansError::CorruptStream);
        }
        return Ok(HeaderKind::SingleSymbol(encoded[1]));
    }

    if (header_byte & RESERVED_HEADER_MASK) != 0 {
        return Err(RansError::InvalidTable);
    }

    let is_sparse = (header_byte & FLAG_SPARSE_TABLE) != 0;
    let is_prob10 = (header_byte & FLAG_PROB10) != 0;
    let is_multi_split = (header_byte & FLAG_MULTI_SPLIT) != 0;

    let prob_bits = if is_prob10 {
        PROB_BITS_10
    } else {
        PROB_BITS_12
    };
    let prob_scale = 1u32 << prob_bits;

    let mut pos = 1usize;
    let stored_splits = if is_multi_split {
        let raw = *encoded.get(pos).ok_or(RansError::TruncatedStream)?;
        pos += 1;
        let s = u16::from(raw) + 2;
        if s > MAX_SPLITS {
            return Err(RansError::SplitOverflow);
        }
        s
    } else {
        1
    };

    freq.fill(0);
    let mut sum = 0u32;

    if is_sparse {
        let count = *encoded.get(pos).ok_or(RansError::TruncatedStream)? as usize;
        pos += 1;
        if !(2..=64).contains(&count) {
            return Err(RansError::InvalidTable);
        }
        let mut prev_sym: Option<u8> = None;
        for _ in 0..count {
            let sym = *encoded.get(pos).ok_or(RansError::TruncatedStream)?;
            pos += 1;
            if prev_sym.is_some_and(|p| sym <= p) {
                return Err(RansError::InvalidTable);
            }
            prev_sym = Some(sym);
            let f = read_freq_varint(encoded, &mut pos)?;
            if f == 0 || f >= prob_scale || sum + f > prob_scale {
                return Err(RansError::InvalidTable);
            }
            freq[sym as usize] = f;
            sum += f;
        }
    } else {
        let mask_end = pos.checked_add(32).ok_or(RansError::TruncatedStream)?;
        let mask = encoded
            .get(pos..mask_end)
            .ok_or(RansError::TruncatedStream)?;
        pos = mask_end;
        for (byte_idx, &m) in mask.iter().enumerate() {
            if m == 0 {
                continue;
            }
            for bit in 0..8usize {
                if (m & (1u8 << bit)) != 0 {
                    let f = read_freq_varint(encoded, &mut pos)?;
                    if f == 0 || f >= prob_scale || sum + f > prob_scale {
                        return Err(RansError::InvalidTable);
                    }
                    let sym = (byte_idx << 3) | bit;
                    freq[sym] = f;
                    sum += f;
                }
            }
        }
    }

    if sum != prob_scale {
        return Err(RansError::InvalidTable);
    }

    splits[0] = (0, read_states8_packed(encoded, &mut pos)?);

    let mut cur_word_pos = 0usize;
    for slot in splits.iter_mut().take(stored_splits as usize).skip(1) {
        let delta = read_u32_varint(encoded, &mut pos)?;
        cur_word_pos = cur_word_pos
            .checked_add(delta as usize)
            .ok_or(RansError::SplitOverflow)?;
        let states = read_states8_packed(encoded, &mut pos)?;
        *slot = (cur_word_pos, states);
    }

    let stream = &encoded[pos..];
    if (stream.len() & 1) != 0 {
        return Err(RansError::CorruptStream);
    }
    let total_words = stream.len() >> 1;
    if cur_word_pos > total_words {
        return Err(RansError::CorruptStream);
    }

    Ok(HeaderKind::Multi {
        prob_bits,
        stored_splits,
        stream,
    })
}

/// Populate the L1d-resident decode lookup table (`1024` entries = 4 KiB for
/// `PROB_BITS_10`, `4096` entries = 16 KiB for `PROB_BITS_12`) in-place without
/// prior zero-initialization (caller guarantees `sum(freq) == lut.len()`).
///
/// Entry layout (identical for both precisions; `f in 1..prob_scale`, `slot - cum in 0..f`):
/// - bits `20..32`: `f` (10 or 12 bits)
/// - bits `12..20`: `sym` (8 bits)
/// - bits `0..12`:  `slot - cum` (10 or 12 bits, pre-subtracted offset)
#[inline(always)]
fn build_decode_lut_into(freq: &[u32; 256], lut: &mut [u32]) {
    let mut cum = 0usize;
    for (s, &f) in freq.iter().enumerate() {
        if f != 0 {
            let base = (f << 20) | ((s as u32) << 12);
            let f_usize = f as usize;
            let dst = &mut lut[cum..cum + f_usize];
            for (offset, slot) in dst.iter_mut().enumerate() {
                *slot = base | (offset as u32);
            }
            cum += f_usize;
        }
    }
}

/// Validate a Recoil rANS stream header, build its pre-subtracted decode LUT in
/// `scratch`, and return a [`ParsedRansHeader`] ready for portable or SIMD decoding.
pub fn parse_rans_header<'a>(
    encoded: &'a [u8],
    expected_len: usize,
    scratch: &'a mut RansScratch,
) -> Result<ParsedRansHeader<'a>, RansError> {
    scratch.last_mode = LastHeaderMode::Empty;
    if expected_len > MAX_DECODE_LEN {
        return Err(RansError::LengthMismatch);
    }
    if expected_len == 0 {
        if !encoded.is_empty() {
            return Err(RansError::LengthMismatch);
        }
        return Ok(ParsedRansHeader::Empty);
    }
    if encoded.is_empty() {
        return Err(RansError::TruncatedStream);
    }

    match parse_header(encoded, &mut scratch.freq, &mut scratch.splits)? {
        HeaderKind::SingleSymbol(sym) => {
            scratch.last_mode = LastHeaderMode::Single(sym);
            Ok(ParsedRansHeader::SingleSymbol(sym))
        }
        HeaderKind::Multi {
            prob_bits,
            stored_splits,
            stream,
        } => {
            let stored = stored_splits as usize;
            if stored > 1 && expected_len < stored * LANES {
                return Err(RansError::LengthMismatch);
            }
            let prob_scale = 1usize << prob_bits;
            let prob_mask = (prob_scale as u32) - 1;
            let lut = &mut scratch.lut[..prob_scale];
            build_decode_lut_into(&scratch.freq, lut);
            scratch.last_mode = LastHeaderMode::Multi;
            Ok(ParsedRansHeader::Multi {
                prob_bits,
                prob_mask,
                lut,
                stored_splits,
                splits: &scratch.splits[..stored],
                stream,
            })
        }
    }
}

/// Inspect and validate a Recoil rANS stream header, returning its stored split count.
///
/// Returns `Ok(0)` for an empty stream, `Ok(1)` for a single-segment or constant stream,
/// and `Ok(2..=64)` for a multi-split Recoil stream.
pub fn decode_rans_split_count(encoded: &[u8]) -> Result<u16, RansError> {
    if encoded.is_empty() {
        return Ok(0);
    }
    let mut freq = [0u32; 256];
    let mut splits = [(0usize, [0u32; LANES]); MAX_SPLITS as usize];
    match parse_header(encoded, &mut freq, &mut splits)? {
        HeaderKind::SingleSymbol(_) => Ok(1),
        HeaderKind::Multi { stored_splits, .. } => Ok(stored_splits),
    }
}

/// Inspect and validate a Recoil rANS stream header, returning its probability
/// precision (`0` for empty/constant streams, `10` for `PROB_BITS_10`, `12` for
/// `PROB_BITS_12`).
pub fn decode_rans_prob_bits(encoded: &[u8]) -> Result<u32, RansError> {
    if encoded.is_empty() {
        return Ok(0);
    }
    let mut freq = [0u32; 256];
    let mut splits = [(0usize, [0u32; LANES]); MAX_SPLITS as usize];
    match parse_header(encoded, &mut freq, &mut splits)? {
        HeaderKind::SingleSymbol(_) => Ok(0),
        HeaderKind::Multi { prob_bits, .. } => Ok(prob_bits),
    }
}

#[inline(always)]
fn refill_scalar_tail(tail: &mut &[u8], s: &mut u32) -> Result<(), RansError> {
    if *s < RANS_L {
        let pair = tail.first_chunk::<2>().ok_or(RansError::TruncatedStream)?;
        let w = u16::from_le_bytes(*pair);
        *s = (*s << 16) | u32::from(w);
        *tail = &tail[2..];
    }
    Ok(())
}

/// Refill one lane from a pre-checked 16-byte stream window (`off in {0, 2, .., 14}`).
///
/// Invariant: called for lanes `1..=7` after at most 7 prior 2-byte refills (`0..=14`),
/// so `*off` is always an even byte offset `<= 14`; masking `& 14` proves `i + 1 < 16`
/// to the optimizer without affecting the exact byte count `*off` (0..=16) returned to
/// advance `cur`.
#[inline(always)]
fn refill_one_win16(win: &[u8; 16], off: &mut usize, s: &mut u32) {
    if *s < RANS_L {
        let i = *off & 14;
        let w = u32::from(u16::from_le_bytes([win[i], win[i + 1]]));
        *s = (*s << 16) | w;
        *off += 2;
    }
}

#[inline(always)]
fn decode_chunk_u8<const PB: u32, const SCALE: usize>(
    lut: &[u32; SCALE],
    tail: &mut &[u8],
    s: &mut [u32; LANES],
    dst: &mut [u8],
) -> Result<(), RansError> {
    let mask = (SCALE as u32) - 1;
    let [mut s0, mut s1, mut s2, mut s3, mut s4, mut s5, mut s6, mut s7] = *s;
    let mut cur = *tail;
    let mut chunks = dst.chunks_exact_mut(LANES);
    for chunk in chunks.by_ref() {
        let e0 = lut[(s0 & mask) as usize];
        chunk[0] = (e0 >> 12) as u8;
        s0 = (e0 >> 20) * (s0 >> PB) + (e0 & mask);

        let e1 = lut[(s1 & mask) as usize];
        chunk[1] = (e1 >> 12) as u8;
        s1 = (e1 >> 20) * (s1 >> PB) + (e1 & mask);

        let e2 = lut[(s2 & mask) as usize];
        chunk[2] = (e2 >> 12) as u8;
        s2 = (e2 >> 20) * (s2 >> PB) + (e2 & mask);

        let e3 = lut[(s3 & mask) as usize];
        chunk[3] = (e3 >> 12) as u8;
        s3 = (e3 >> 20) * (s3 >> PB) + (e3 & mask);

        let e4 = lut[(s4 & mask) as usize];
        chunk[4] = (e4 >> 12) as u8;
        s4 = (e4 >> 20) * (s4 >> PB) + (e4 & mask);

        let e5 = lut[(s5 & mask) as usize];
        chunk[5] = (e5 >> 12) as u8;
        s5 = (e5 >> 20) * (s5 >> PB) + (e5 & mask);

        let e6 = lut[(s6 & mask) as usize];
        chunk[6] = (e6 >> 12) as u8;
        s6 = (e6 >> 20) * (s6 >> PB) + (e6 & mask);

        let e7 = lut[(s7 & mask) as usize];
        chunk[7] = (e7 >> 12) as u8;
        s7 = (e7 >> 20) * (s7 >> PB) + (e7 & mask);

        if let Some(win) = cur.first_chunk::<16>() {
            let mut off = 0usize;
            if s0 < RANS_L {
                s0 = (s0 << 16) | u32::from(u16::from_le_bytes([win[0], win[1]]));
                off = 2;
            }
            refill_one_win16(win, &mut off, &mut s1);
            refill_one_win16(win, &mut off, &mut s2);
            refill_one_win16(win, &mut off, &mut s3);
            refill_one_win16(win, &mut off, &mut s4);
            refill_one_win16(win, &mut off, &mut s5);
            refill_one_win16(win, &mut off, &mut s6);
            refill_one_win16(win, &mut off, &mut s7);
            cur = &cur[off..];
        } else {
            refill_scalar_tail(&mut cur, &mut s0)?;
            refill_scalar_tail(&mut cur, &mut s1)?;
            refill_scalar_tail(&mut cur, &mut s2)?;
            refill_scalar_tail(&mut cur, &mut s3)?;
            refill_scalar_tail(&mut cur, &mut s4)?;
            refill_scalar_tail(&mut cur, &mut s5)?;
            refill_scalar_tail(&mut cur, &mut s6)?;
            refill_scalar_tail(&mut cur, &mut s7)?;
        }
    }

    let mut states = [s0, s1, s2, s3, s4, s5, s6, s7];
    let rem = chunks.into_remainder();
    for (lane, out_byte) in rem.iter_mut().enumerate() {
        let st = &mut states[lane];
        let e = lut[(*st & mask) as usize];
        *out_byte = (e >> 12) as u8;
        *st = (e >> 20) * (*st >> PB) + (e & mask);
        refill_scalar_tail(&mut cur, st)?;
    }
    *s = states;
    *tail = cur;
    Ok(())
}

#[inline(always)]
fn decode_chunk_dequant_f32<const PB: u32, const SCALE: usize>(
    lut: &[u32; SCALE],
    deq_lut: &[f32; 256],
    tail: &mut &[u8],
    s: &mut [u32; LANES],
    dst: &mut [f32],
) -> Result<(), RansError> {
    let mask = (SCALE as u32) - 1;
    let [mut s0, mut s1, mut s2, mut s3, mut s4, mut s5, mut s6, mut s7] = *s;
    let mut cur = *tail;
    let mut chunks = dst.chunks_exact_mut(LANES);
    for chunk in chunks.by_ref() {
        let e0 = lut[(s0 & mask) as usize];
        chunk[0] = deq_lut[((e0 >> 12) as u8) as usize];
        s0 = (e0 >> 20) * (s0 >> PB) + (e0 & mask);

        let e1 = lut[(s1 & mask) as usize];
        chunk[1] = deq_lut[((e1 >> 12) as u8) as usize];
        s1 = (e1 >> 20) * (s1 >> PB) + (e1 & mask);

        let e2 = lut[(s2 & mask) as usize];
        chunk[2] = deq_lut[((e2 >> 12) as u8) as usize];
        s2 = (e2 >> 20) * (s2 >> PB) + (e2 & mask);

        let e3 = lut[(s3 & mask) as usize];
        chunk[3] = deq_lut[((e3 >> 12) as u8) as usize];
        s3 = (e3 >> 20) * (s3 >> PB) + (e3 & mask);

        let e4 = lut[(s4 & mask) as usize];
        chunk[4] = deq_lut[((e4 >> 12) as u8) as usize];
        s4 = (e4 >> 20) * (s4 >> PB) + (e4 & mask);

        let e5 = lut[(s5 & mask) as usize];
        chunk[5] = deq_lut[((e5 >> 12) as u8) as usize];
        s5 = (e5 >> 20) * (s5 >> PB) + (e5 & mask);

        let e6 = lut[(s6 & mask) as usize];
        chunk[6] = deq_lut[((e6 >> 12) as u8) as usize];
        s6 = (e6 >> 20) * (s6 >> PB) + (e6 & mask);

        let e7 = lut[(s7 & mask) as usize];
        chunk[7] = deq_lut[((e7 >> 12) as u8) as usize];
        s7 = (e7 >> 20) * (s7 >> PB) + (e7 & mask);

        if let Some(win) = cur.first_chunk::<16>() {
            let mut off = 0usize;
            if s0 < RANS_L {
                s0 = (s0 << 16) | u32::from(u16::from_le_bytes([win[0], win[1]]));
                off = 2;
            }
            refill_one_win16(win, &mut off, &mut s1);
            refill_one_win16(win, &mut off, &mut s2);
            refill_one_win16(win, &mut off, &mut s3);
            refill_one_win16(win, &mut off, &mut s4);
            refill_one_win16(win, &mut off, &mut s5);
            refill_one_win16(win, &mut off, &mut s6);
            refill_one_win16(win, &mut off, &mut s7);
            cur = &cur[off..];
        } else {
            refill_scalar_tail(&mut cur, &mut s0)?;
            refill_scalar_tail(&mut cur, &mut s1)?;
            refill_scalar_tail(&mut cur, &mut s2)?;
            refill_scalar_tail(&mut cur, &mut s3)?;
            refill_scalar_tail(&mut cur, &mut s4)?;
            refill_scalar_tail(&mut cur, &mut s5)?;
            refill_scalar_tail(&mut cur, &mut s6)?;
            refill_scalar_tail(&mut cur, &mut s7)?;
        }
    }

    let mut states = [s0, s1, s2, s3, s4, s5, s6, s7];
    let rem = chunks.into_remainder();
    for (lane, out_f32) in rem.iter_mut().enumerate() {
        let st = &mut states[lane];
        let e = lut[(*st & mask) as usize];
        *out_f32 = deq_lut[((e >> 12) as u8) as usize];
        *st = (e >> 20) * (*st >> PB) + (e & mask);
        refill_scalar_tail(&mut cur, st)?;
    }
    *s = states;
    *tail = cur;
    Ok(())
}

fn decode_chunk_u8_dispatch(
    prob_bits: u32,
    lut: &[u32],
    tail: &mut &[u8],
    s: &mut [u32; LANES],
    dst: &mut [u8],
) -> Result<(), RansError> {
    if prob_bits == PROB_BITS_10 {
        let lut_arr: &[u32; PROB_SCALE_10 as usize] =
            lut.try_into().map_err(|_| RansError::InvalidTable)?;
        decode_chunk_u8::<PROB_BITS_10, { PROB_SCALE_10 as usize }>(lut_arr, tail, s, dst)
    } else {
        let lut_arr: &[u32; PROB_SCALE_12 as usize] =
            lut.try_into().map_err(|_| RansError::InvalidTable)?;
        decode_chunk_u8::<PROB_BITS_12, { PROB_SCALE_12 as usize }>(lut_arr, tail, s, dst)
    }
}

fn decode_chunk_dequant_f32_dispatch(
    prob_bits: u32,
    lut: &[u32],
    deq_lut: &[f32; 256],
    tail: &mut &[u8],
    s: &mut [u32; LANES],
    dst: &mut [f32],
) -> Result<(), RansError> {
    if prob_bits == PROB_BITS_10 {
        let lut_arr: &[u32; PROB_SCALE_10 as usize] =
            lut.try_into().map_err(|_| RansError::InvalidTable)?;
        decode_chunk_dequant_f32::<PROB_BITS_10, { PROB_SCALE_10 as usize }>(
            lut_arr, deq_lut, tail, s, dst,
        )
    } else {
        let lut_arr: &[u32; PROB_SCALE_12 as usize] =
            lut.try_into().map_err(|_| RansError::InvalidTable)?;
        decode_chunk_dequant_f32::<PROB_BITS_12, { PROB_SCALE_12 as usize }>(
            lut_arr, deq_lut, tail, s, dst,
        )
    }
}

fn decode_segment_into_slice(
    prob_bits: u32,
    lut: &[u32],
    stream: &[u8],
    start_states: [u32; LANES],
    expected_end_states: [u32; LANES],
    dst: &mut [u8],
) -> Result<(), RansError> {
    let mut s = start_states;
    let mut tail = stream;
    decode_chunk_u8_dispatch(prob_bits, lut, &mut tail, &mut s, dst)?;
    if !tail.is_empty() || s != expected_end_states {
        return Err(RansError::CorruptStream);
    }
    Ok(())
}

fn decode_segment_growing(
    prob_bits: u32,
    lut: &[u32],
    stream: &[u8],
    start_states: [u32; LANES],
    expected_end_states: [u32; LANES],
    seg_len: usize,
    out: &mut Vec<u8>,
) -> Result<(), RansError> {
    let mut s = start_states;
    let mut tail = stream;
    let mut done = 0usize;

    while done < seg_len {
        let step = (seg_len - done).min(DECODE_CHUNK_CAP);
        let base = out.len();
        out.resize(base + step, 0);
        decode_chunk_u8_dispatch(
            prob_bits,
            lut,
            &mut tail,
            &mut s,
            &mut out[base..base + step],
        )?;
        done += step;
    }

    if !tail.is_empty() || s != expected_end_states {
        return Err(RansError::CorruptStream);
    }
    Ok(())
}

/// Decode a Recoil interleaved rANS stream directly into a caller-provided slice
/// `out` with zero heap allocations and zero redundant zero-initialization.
#[inline(never)]
pub fn decode_rans_into_slice(
    encoded: &[u8],
    out: &mut [u8],
    scratch: &mut RansScratch,
) -> Result<(), RansError> {
    match parse_rans_header(encoded, out.len(), scratch)? {
        ParsedRansHeader::Empty => Ok(()),
        ParsedRansHeader::SingleSymbol(sym) => {
            out.fill(sym);
            Ok(())
        }
        ParsedRansHeader::Multi {
            prob_bits,
            lut,
            splits,
            stream,
            ..
        } => decode_segment_into_slice(prob_bits, lut, stream, splits[0].1, [RANS_L; LANES], out),
    }
}

/// Decode a Recoil interleaved rANS stream into `out`, reusing `scratch` and
/// `out`'s existing allocation without zero-filling when `out.len() >= expected_len`.
///
/// For `expected_len > 1 MiB`, `out` grows in bounded 1 MiB chunks so truncated
/// adversarial streams cannot force large upfront allocations.
pub fn decode_rans_into(
    encoded: &[u8],
    expected_len: usize,
    scratch: &mut RansScratch,
    out: &mut Vec<u8>,
) -> Result<(), RansError> {
    decode_rans_with_workers_into(encoded, expected_len, 1, scratch, out)
}

/// Decode a Recoil interleaved rANS stream into `out` by dynamically merging its
/// stored split points into `num_workers` independent decode segments, reusing
/// `scratch` and `out`.
pub fn decode_rans_with_workers_into(
    encoded: &[u8],
    expected_len: usize,
    num_workers: usize,
    scratch: &mut RansScratch,
    out: &mut Vec<u8>,
) -> Result<(), RansError> {
    match parse_rans_header(encoded, expected_len, scratch)? {
        ParsedRansHeader::Empty => {
            out.clear();
            Ok(())
        }
        ParsedRansHeader::SingleSymbol(sym) => {
            if out.len() >= expected_len {
                out.truncate(expected_len);
                out.fill(sym);
            } else {
                out.clear();
                out.resize(expected_len, sym);
            }
            Ok(())
        }
        ParsedRansHeader::Multi {
            prob_bits,
            lut,
            stored_splits,
            splits,
            stream,
            ..
        } => {
            let stored = stored_splits as usize;
            let workers = num_workers.max(1).min(stored);
            let total_groups = (expected_len / LANES) as u64;

            if expected_len <= DECODE_CHUNK_CAP {
                if out.len() < expected_len {
                    out.resize(expected_len, 0);
                } else {
                    out.truncate(expected_len);
                }
                for w in 0..workers {
                    let s_start = (w * stored) / workers;
                    let s_end = ((w + 1) * stored) / workers;
                    let sym_start = split_sym_offset(s_start, stored, total_groups);
                    let sym_end = if s_end == stored {
                        expected_len
                    } else {
                        split_sym_offset(s_end, stored, total_groups)
                    };
                    let byte_start = splits[s_start].0 * 2;
                    let byte_end = if s_end == stored {
                        stream.len()
                    } else {
                        splits[s_end].0 * 2
                    };
                    if byte_start > byte_end || byte_end > stream.len() {
                        return Err(RansError::CorruptStream);
                    }
                    let start_states = splits[s_start].1;
                    let expected_end_states = if s_end == stored {
                        [RANS_L; LANES]
                    } else {
                        splits[s_end].1
                    };
                    decode_segment_into_slice(
                        prob_bits,
                        lut,
                        &stream[byte_start..byte_end],
                        start_states,
                        expected_end_states,
                        &mut out[sym_start..sym_end],
                    )?;
                }
            } else {
                out.clear();
                for w in 0..workers {
                    let s_start = (w * stored) / workers;
                    let s_end = ((w + 1) * stored) / workers;
                    let sym_start = split_sym_offset(s_start, stored, total_groups);
                    let sym_end = if s_end == stored {
                        expected_len
                    } else {
                        split_sym_offset(s_end, stored, total_groups)
                    };
                    let byte_start = splits[s_start].0 * 2;
                    let byte_end = if s_end == stored {
                        stream.len()
                    } else {
                        splits[s_end].0 * 2
                    };
                    if byte_start > byte_end || byte_end > stream.len() {
                        return Err(RansError::CorruptStream);
                    }
                    let start_states = splits[s_start].1;
                    let expected_end_states = if s_end == stored {
                        [RANS_L; LANES]
                    } else {
                        splits[s_end].1
                    };
                    decode_segment_growing(
                        prob_bits,
                        lut,
                        &stream[byte_start..byte_end],
                        start_states,
                        expected_end_states,
                        sym_end - sym_start,
                        out,
                    )?;
                }
            }
            Ok(())
        }
    }
}

/// Fused rANS decode + `f32` dequantization directly into a caller-provided slice
/// `out` using a 256-entry `deq_lut`, avoiding an intermediate `u8` pass.
#[inline(never)]
pub fn decode_rans_dequant_f32_into_slice(
    encoded: &[u8],
    deq_lut: &[f32; 256],
    out: &mut [f32],
    scratch: &mut RansScratch,
) -> Result<(), RansError> {
    match parse_rans_header(encoded, out.len(), scratch)? {
        ParsedRansHeader::Empty => Ok(()),
        ParsedRansHeader::SingleSymbol(sym) => {
            out.fill(deq_lut[sym as usize]);
            Ok(())
        }
        ParsedRansHeader::Multi {
            prob_bits,
            lut,
            splits,
            stream,
            ..
        } => {
            let mut s = splits[0].1;
            let mut tail = stream;
            decode_chunk_dequant_f32_dispatch(prob_bits, lut, deq_lut, &mut tail, &mut s, out)?;
            if !tail.is_empty() || s != [RANS_L; LANES] {
                return Err(RansError::CorruptStream);
            }
            Ok(())
        }
    }
}

/// Fused rANS decode + `f32` dequantization into `out` using a 256-entry
/// `deq_lut`, reusing `scratch` and `out`'s existing allocation.
pub fn decode_rans_dequant_f32_into(
    encoded: &[u8],
    expected_len: usize,
    deq_lut: &[f32; 256],
    scratch: &mut RansScratch,
    out: &mut Vec<f32>,
) -> Result<(), RansError> {
    if expected_len <= DECODE_CHUNK_CAP {
        if expected_len == 0 {
            if !encoded.is_empty() {
                return Err(RansError::LengthMismatch);
            }
            out.clear();
            return Ok(());
        }
        if out.len() < expected_len {
            out.resize(expected_len, 0.0);
        } else {
            out.truncate(expected_len);
        }
        decode_rans_dequant_f32_into_slice(encoded, deq_lut, out, scratch)
    } else {
        match parse_rans_header(encoded, expected_len, scratch)? {
            ParsedRansHeader::Empty => {
                out.clear();
                Ok(())
            }
            ParsedRansHeader::SingleSymbol(sym) => {
                let val = deq_lut[sym as usize];
                out.clear();
                out.resize(expected_len, val);
                Ok(())
            }
            ParsedRansHeader::Multi {
                prob_bits,
                lut,
                splits,
                stream,
                ..
            } => {
                let mut s = splits[0].1;
                let mut tail = stream;
                let mut done = 0usize;
                out.clear();
                while done < expected_len {
                    let step = (expected_len - done).min(DECODE_CHUNK_CAP);
                    let base = out.len();
                    out.resize(base + step, 0.0);
                    decode_chunk_dequant_f32_dispatch(
                        prob_bits,
                        lut,
                        deq_lut,
                        &mut tail,
                        &mut s,
                        &mut out[base..base + step],
                    )?;
                    done += step;
                }
                if !tail.is_empty() || s != [RANS_L; LANES] {
                    return Err(RansError::CorruptStream);
                }
                Ok(())
            }
        }
    }
}

/// Decode a Recoil interleaved rANS stream of exact output length `expected_len`
/// using a single merged decode pass.
pub fn decode_rans(encoded: &[u8], expected_len: usize) -> Result<Vec<u8>, RansError> {
    decode_rans_with_workers(encoded, expected_len, 1)
}

/// Decode a Recoil interleaved rANS stream by dynamically merging its stored
/// split points into `num_workers` independent decode segments and stitching
/// the output identically to [`decode_rans`].
///
/// `num_workers == 0` is treated as `1`; values larger than the stream's stored
/// split count are clamped to the stored split count.
pub fn decode_rans_with_workers(
    encoded: &[u8],
    expected_len: usize,
    num_workers: usize,
) -> Result<Vec<u8>, RansError> {
    let mut scratch = RansScratch::new();
    let mut out = Vec::new();
    decode_rans_with_workers_into(encoded, expected_len, num_workers, &mut scratch, &mut out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn skewed_geometric_payload(len: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        let mut state = 0x9E37_79B9u32;
        for _ in 0..len {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let r = state >> 16;
            // Geometric-like centered residual distribution typical of spline predictors.
            let sym = if r < 30_000 {
                128u8
            } else if r < 48_000 {
                128u8.wrapping_add(((r & 1) as u8) * 2).wrapping_sub(1)
            } else if r < 58_000 {
                128u8.wrapping_add((((r >> 1) & 3) as u8).wrapping_sub(2))
            } else if r < 63_500 {
                128u8.wrapping_add((((r >> 2) & 15) as u8).wrapping_sub(8))
            } else {
                (r & 0xFF) as u8
            };
            out.push(sym);
        }
        out
    }

    fn cli_measure_skewed_payload(len: usize) -> Vec<u8> {
        let mut payload = Vec::with_capacity(len);
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..len {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let r = (state >> 48) as u16;
            let sym: u8 = if r < 42000 {
                128
            } else if r < 54000 {
                127
            } else if r < 61000 {
                129
            } else if r < 63500 {
                126
            } else if r < 64800 {
                130
            } else {
                (120u16 + (r % 17)) as u8
            };
            payload.push(sym);
        }
        payload
    }

    fn uniform_random_payload(len: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        let mut state = 0x1234_5678u32;
        for _ in 0..len {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            out.push((state >> 24) as u8);
        }
        out
    }

    #[test]
    fn recip_10_and_12_exact_without_overflow_at_all_boundaries() {
        for w in 1u32..=1024 {
            let recip = RECIP_10_U64[w as usize];
            let max_x = ((u64::from(w) << 22) - 1) as u32;
            let probes = [
                0u32,
                1,
                w.saturating_sub(1),
                w,
                w.saturating_add(1),
                RANS_L,
                RANS_L.saturating_sub(1),
                max_x.saturating_sub(w.saturating_add(1)),
                max_x.saturating_sub(w),
                max_x.saturating_sub(w.saturating_sub(1)),
                max_x.saturating_sub(1),
                max_x,
            ];
            for x in probes {
                if u64::from(x) < (u64::from(w) << 22) {
                    let prod = u64::from(x)
                        .checked_mul(recip)
                        .expect("RECIP_10_U64 overflow");
                    assert_eq!(
                        (prod >> 42) as u32,
                        x / w,
                        "RECIP_10_U64 mismatch for w={w}, x={x}"
                    );
                }
            }
        }

        for w in 1u32..=4096 {
            let recip = RECIP_12_U64[w as usize];
            let max_x = ((u64::from(w) << 20) - 1) as u32;
            let probes = [
                0u32,
                1,
                w.saturating_sub(1),
                w,
                w.saturating_add(1),
                RANS_L,
                max_x.saturating_sub(w.saturating_add(1)),
                max_x.saturating_sub(w),
                max_x.saturating_sub(1),
                max_x,
            ];
            for x in probes {
                if u64::from(x) < (u64::from(w) << 20) {
                    let prod = u64::from(x)
                        .checked_mul(recip)
                        .expect("RECIP_12_U64 overflow");
                    assert_eq!(
                        (prod >> 44) as u32,
                        x / w,
                        "RECIP_12_U64 mismatch for w={w}, x={x}"
                    );
                }
            }
        }
    }

    #[test]
    fn adaptive_prob_bits_selection_and_max_splits_64() {
        let small = skewed_geometric_payload(PROB10_MAX_LEN);
        let enc_small = encode_rans(&small, 1).unwrap();
        assert_eq!(decode_rans_prob_bits(&enc_small).unwrap(), PROB_BITS_10);
        assert_eq!(decode_rans_split_count(&enc_small).unwrap(), 1);
        assert_eq!(decode_rans(&enc_small, small.len()).unwrap(), small);

        // Single-segment header has 0 extra split bytes (FLAG_MULTI_SPLIT == 0).
        assert_eq!(enc_small[0] & FLAG_MULTI_SPLIT, 0);
        assert_ne!(enc_small[0] & FLAG_PROB10, 0);

        let large = skewed_geometric_payload(PROB10_MAX_LEN + 1);
        let enc_large = encode_rans(&large, 1).unwrap();
        assert_eq!(decode_rans_prob_bits(&enc_large).unwrap(), PROB_BITS_12);
        assert_eq!(decode_rans_split_count(&enc_large).unwrap(), 1);
        assert_eq!(enc_large[0] & FLAG_PROB10, 0);
        assert_eq!(enc_large[0] & FLAG_MULTI_SPLIT, 0);
        assert_eq!(decode_rans(&enc_large, large.len()).unwrap(), large);

        // Full 256-symbol alphabet at PROB_BITS_10 (`used = 256 <= 1024`).
        let all_syms: Vec<u8> = (0..1024).map(|i| (i & 0xFF) as u8).collect();
        let enc_all = encode_rans(&all_syms, 4).unwrap();
        assert_eq!(decode_rans_prob_bits(&enc_all).unwrap(), PROB_BITS_10);
        assert_eq!(decode_rans_split_count(&enc_all).unwrap(), 4);
        assert_eq!(decode_rans(&enc_all, all_syms.len()).unwrap(), all_syms);
        assert_eq!(
            decode_rans_with_workers(&enc_all, all_syms.len(), 4).unwrap(),
            all_syms
        );

        // Maximum 64 splits on both PROB_BITS_10 and PROB_BITS_12.
        for &len in &[4096usize, PROB10_MAX_LEN + 1024] {
            let data = skewed_geometric_payload(len);
            let enc64 = encode_rans(&data, MAX_SPLITS).unwrap();
            assert_eq!(decode_rans_split_count(&enc64).unwrap(), MAX_SPLITS);
            assert_eq!(
                decode_rans_with_workers(&enc64, len, 16).unwrap(),
                data,
                "MAX_SPLITS=64 len={len}"
            );
        }
    }

    #[test]
    fn packed_states_roundtrip_extremes() {
        let cases: [[u32; LANES]; 4] = [
            [RANS_L; LANES],
            [u32::MAX; LANES],
            [
                RANS_L,
                0x0002_1234,
                0x000F_ABCD,
                0x00FF_0001,
                0x0100_FFFF,
                0x7FFF_8000,
                0x8000_0000,
                u32::MAX,
            ],
            [
                0x0001_FFFF,
                0x0003_0000,
                0x0010_5555,
                0x0040_AAAA,
                0x0400_1111,
                0x1234_5678,
                0x5555_AAAA,
                0xFFFF_0000,
            ],
        ];
        for states in cases {
            let mut buf = Vec::new();
            write_states8_packed(&mut buf, states);
            let mut pos = 0usize;
            let dec = read_states8_packed(&buf, &mut pos).unwrap();
            assert_eq!(dec, states);
            assert_eq!(pos, buf.len());
        }
    }

    #[test]
    fn empty_and_single_symbol_roundtrip() {
        let enc = encode_rans(&[], 0).unwrap();
        assert!(enc.is_empty());
        assert_eq!(decode_rans_split_count(&enc).unwrap(), 0);
        assert_eq!(decode_rans(&enc, 0).unwrap(), Vec::<u8>::new());
        assert_eq!(
            decode_rans_with_workers(&enc, 0, 4).unwrap(),
            Vec::<u8>::new()
        );
        assert_eq!(decode_rans(&[0], 0), Err(RansError::LengthMismatch));
        assert_eq!(decode_rans(&[], 1), Err(RansError::TruncatedStream));

        let constant = vec![0x5Au8; 10_000];
        let enc_const = encode_rans(&constant, 16).unwrap();
        assert_eq!(enc_const.len(), 2);
        assert_eq!(decode_rans_split_count(&enc_const).unwrap(), 1);
        assert_eq!(decode_rans(&enc_const, constant.len()).unwrap(), constant);
        assert_eq!(
            decode_rans_with_workers(&enc_const, constant.len(), 8).unwrap(),
            constant
        );
    }

    #[test]
    fn split_count_validation_and_tail_lengths() {
        assert_eq!(
            encode_rans(&[1, 2, 3, 4], 65),
            Err(RansError::SplitOverflow)
        );
        assert_eq!(encode_rans(&[], 65), Err(RansError::SplitOverflow));

        let mut enc_scratch = RansEncScratch::new();
        let mut dec_scratch = RansScratch::new();
        let mut enc_buf = Vec::new();
        let mut dec_buf = Vec::new();

        for len in 1..=75usize {
            let data: Vec<u8> = (0..len).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
            for splits in [0u16, 1, 4, 8, 16] {
                encode_rans_with_scratch(&data, splits, &mut enc_scratch, &mut enc_buf).unwrap();
                decode_rans_into(&enc_buf, len, &mut dec_scratch, &mut dec_buf).unwrap();
                assert_eq!(dec_buf, data, "len={len}, splits={splits}");

                let mut slice_out = vec![0xAAu8; len];
                decode_rans_into_slice(&enc_buf, &mut slice_out, &mut dec_scratch).unwrap();
                assert_eq!(slice_out, data, "slice len={len}, splits={splits}");

                for workers in [1usize, 2, 4, 8, 16] {
                    let dec_w = decode_rans_with_workers(&enc_buf, len, workers).unwrap();
                    assert_eq!(dec_w, data, "len={len}, splits={splits}, workers={workers}");
                }
            }
        }
    }

    #[test]
    fn scratch_reuse_and_fused_dequant_f32_roundtrip() {
        let mut deq_lut = [0.0f32; 256];
        for (i, slot) in deq_lut.iter_mut().enumerate() {
            *slot = ((i as i32) - 128) as f32 * 0.002f32;
        }

        let mut enc_scratch = RansEncScratch::new();
        let mut dec_scratch = RansScratch::new();
        let mut enc = Vec::new();
        let mut dec_u8 = Vec::new();
        let mut dec_f32 = Vec::new();

        for (len, splits) in [(17usize, 0u16), (1024, 1), (12_288, 0), (49_152, 4)] {
            let data = skewed_geometric_payload(len);
            encode_rans_with_scratch(&data, splits, &mut enc_scratch, &mut enc).unwrap();
            decode_rans_into(&enc, len, &mut dec_scratch, &mut dec_u8).unwrap();
            assert_eq!(dec_u8, data);

            decode_rans_dequant_f32_into(&enc, len, &deq_lut, &mut dec_scratch, &mut dec_f32)
                .unwrap();
            let expected_f32: Vec<f32> = data.iter().map(|&s| deq_lut[s as usize]).collect();
            assert_eq!(dec_f32, expected_f32);

            let mut slice_f32 = vec![0.0f32; len];
            decode_rans_dequant_f32_into_slice(&enc, &deq_lut, &mut slice_f32, &mut dec_scratch)
                .unwrap();
            assert_eq!(slice_f32, expected_f32);
        }

        // Single-symbol constant stream fused dequant.
        let constant = vec![128u8; 513];
        encode_rans_with_scratch(&constant, 4, &mut enc_scratch, &mut enc).unwrap();
        decode_rans_dequant_f32_into(
            &enc,
            constant.len(),
            &deq_lut,
            &mut dec_scratch,
            &mut dec_f32,
        )
        .unwrap();
        assert_eq!(dec_f32, vec![deq_lut[128]; constant.len()]);
    }

    #[test]
    fn recoil_split_equivalence_skewed_and_uniform() {
        for (name, data) in [
            ("skewed_p10", skewed_geometric_payload(12_289)),
            ("uniform_p10", uniform_random_payload(12_291)),
            ("skewed_p12", skewed_geometric_payload(16_385)),
            ("uniform_p12", uniform_random_payload(16_387)),
        ] {
            for &splits in &[0u16, 1, 4, 8, 16] {
                let enc = encode_rans(&data, splits).unwrap();
                let expected_stored = splits.max(1);
                assert_eq!(
                    decode_rans_split_count(&enc).unwrap(),
                    expected_stored,
                    "{name} splits={splits}"
                );
                let baseline = decode_rans(&enc, data.len()).unwrap();
                assert_eq!(baseline, data, "{name} baseline splits={splits}");

                for &workers in &[1usize, 2, 4, 8, 16] {
                    let merged = decode_rans_with_workers(&enc, data.len(), workers).unwrap();
                    assert_eq!(merged, data, "{name} splits={splits} workers={workers}");
                }
            }
        }
    }

    #[test]
    fn recoil_16_split_overhead_within_gate() {
        for (name, data) in [
            ("skewed_unit", skewed_geometric_payload(1 << 20)),
            ("skewed_cli_measure", cli_measure_skewed_payload(1 << 20)),
        ] {
            let enc_1 = encode_rans(&data, 1).unwrap();
            let enc_16 = encode_rans(&data, 16).unwrap();

            assert_eq!(decode_rans_prob_bits(&enc_1).unwrap(), PROB_BITS_12);
            assert_eq!(decode_rans_split_count(&enc_1).unwrap(), 1);
            assert_eq!(decode_rans_split_count(&enc_16).unwrap(), 16);
            assert!(enc_1.len() < data.len() / 2);

            let overhead_bytes = enc_16.len().saturating_sub(enc_1.len());
            let overhead_ratio = (overhead_bytes as f64) / (enc_1.len() as f64);
            assert!(
                overhead_ratio <= 0.0025,
                "{name}: 16-split overhead {:.4}% ({overhead_bytes} / {} bytes) exceeds 0.25% gate",
                overhead_ratio * 100.0,
                enc_1.len()
            );

            let dec = decode_rans_with_workers(&enc_16, data.len(), 8).unwrap();
            assert_eq!(dec, data);
        }
    }

    #[test]
    fn rejects_adversarial_corrupted_truncated_and_bad_table_inputs() {
        let data = skewed_geometric_payload(4096);
        let enc = encode_rans(&data, 8).unwrap();

        // Truncated at every prefix length.
        for cut in [1usize, 2, 10, enc.len() - 3, enc.len() - 2, enc.len() - 1] {
            assert!(
                decode_rans(&enc[..cut], data.len()).is_err(),
                "expected error for truncation at {cut}"
            );
        }

        // Trailing garbage bytes.
        let mut extra = enc.clone();
        extra.extend_from_slice(&[0u8, 0u8]);
        assert!(decode_rans(&extra, data.len()).is_err());

        // Corrupted payload word.
        let mut bad_payload = enc.clone();
        let last = bad_payload.len() - 1;
        bad_payload[last] ^= 0x01;
        assert!(decode_rans(&bad_payload, data.len()).is_err());
        assert!(decode_rans_with_workers(&bad_payload, data.len(), 4).is_err());

        // Reserved header bits must be rejected.
        assert_eq!(decode_rans(&[0x01, 0x00], 16), Err(RansError::InvalidTable));
        assert_eq!(
            decode_rans(&[FLAG_SINGLE_SYMBOL | FLAG_PROB10, 0x00], 16),
            Err(RansError::InvalidTable)
        );
        // Split overflow in multi-split header byte (63 -> 65 > MAX_SPLITS).
        assert_eq!(
            decode_rans(&[FLAG_MULTI_SPLIT, 63], 128),
            Err(RansError::SplitOverflow)
        );

        // Bad frequency sum (bitmask mode: 2 symbols summing to 4095 != 4096).
        let mut bad_freq = vec![0u8; 33];
        bad_freq[0] = 0x00; // PROB_BITS_12, bitmask, 1 split
        bad_freq[1] = 0x03; // symbols 0 and 1 active
        write_freq_varint(&mut bad_freq, 2048);
        write_freq_varint(&mut bad_freq, 2047);
        bad_freq.extend_from_slice(&[0u8; 32]);
        assert_eq!(decode_rans(&bad_freq, 16), Err(RansError::InvalidTable));

        // Bad frequency sum for PROB_BITS_10 (2 symbols summing to 1025 != 1024).
        let mut bad_freq10 = vec![FLAG_PROB10 | FLAG_SPARSE_TABLE, 2, 0];
        write_freq_varint(&mut bad_freq10, 512);
        bad_freq10.push(1);
        write_freq_varint(&mut bad_freq10, 513);
        assert_eq!(decode_rans(&bad_freq10, 16), Err(RansError::InvalidTable));

        // Bad sparse table: duplicate symbol.
        let mut dup_sparse = vec![FLAG_SPARSE_TABLE, 2, 5];
        write_freq_varint(&mut dup_sparse, 2048);
        dup_sparse.push(5);
        write_freq_varint(&mut dup_sparse, 2048);
        assert_eq!(decode_rans(&dup_sparse, 16), Err(RansError::InvalidTable));

        // Allocation bomb guard.
        assert_eq!(
            decode_rans(&enc, MAX_DECODE_LEN + 1),
            Err(RansError::LengthMismatch)
        );

        // Wrong expected_len (too short for 8 splits -> < 64).
        assert_eq!(decode_rans(&enc, 16), Err(RansError::LengthMismatch));
    }
}
