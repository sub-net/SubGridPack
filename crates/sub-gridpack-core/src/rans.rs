//! 8-way 16-bit-renorm branchless interleaved rANS codec with Recoil split points
//! (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`).
//!
//! Implements 8-lane interleaved rANS (`LANES = 8`, `PROB_BITS = 12`,
//! `PROB_SCALE = 4096`, `RANS_L = 1 << 16`, exact 44-bit reciprocal division for
//! encoding) augmented with compact Recoil intermediate-state split points
//! recorded at 8-symbol renormalization boundaries so decoders can dynamically
//! merge splits to any worker count without re-encoding.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

/// Number of interleaved rANS lanes (`8`-way ILP).
pub const LANES: usize = 8;
/// Precision bits for normalized symbol probabilities (`PROB_SCALE = 4096`).
pub const PROB_BITS: u32 = 12;
/// Sum of all normalized symbol frequencies (`1 << PROB_BITS`).
pub const PROB_SCALE: u32 = 1 << PROB_BITS;
const PROB_MASK: u32 = PROB_SCALE - 1;
/// Lower bound of the 32-bit rANS state interval (`[RANS_L, 2^32)`).
pub const RANS_L: u32 = 1 << 16;
/// Maximum Recoil split count supported by the wire header (`1..=64`).
pub const MAX_SPLITS: u16 = 64;
/// Upper guard on decoded symbol count to prevent allocation bombs (256 MiB).
pub const MAX_DECODE_LEN: usize = 268_435_456;

const FLAG_SINGLE_SYMBOL: u8 = 0x80;
const FLAG_SPARSE_TABLE: u8 = 0x40;
const SPLIT_COUNT_MASK: u8 = 0x3F;
/// Use sparse `(sym, freq)` table instead of 32-byte bitmask when active symbols <= this.
const SPARSE_THRESHOLD: usize = 24;
/// Bounded growth step (1 MiB, multiple of `LANES = 8`) so truncated streams cannot OOM.
const DECODE_CHUNK_CAP: usize = 1 << 20;

/// Errors returned by the Recoil interleaved rANS encoder and decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RansError {
    /// Frequency table or header flags are invalid or do not sum to `PROB_SCALE`.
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

/// Reusable decode scratch space holding the 16 KiB L1d-resident decode LUT and
/// header parse buffers so per-tile decodes perform zero heap allocations and
/// zero redundant LUT zero-initialization.
pub struct RansScratch {
    lut: Box<[u32; PROB_SCALE as usize]>,
    freq: [u32; 256],
    splits: Box<[(usize, [u32; LANES]); MAX_SPLITS as usize]>,
}

impl RansScratch {
    /// Allocate a fresh reusable decode scratch buffer.
    #[must_use]
    pub fn new() -> Self {
        let lut = vec![0u32; PROB_SCALE as usize]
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

/// Precomputed exact 44-bit reciprocals `ceil(2^44 / w)` for `w in 1..=4096`.
///
/// After 12-bit rANS renormalization (`x < (w << 20)`):
/// - `u64::from(x) * RECIP_U64[w] < 2^64` (never overflows `u64`), and
/// - `((u64::from(x) * RECIP_U64[w]) >> 44) as u32 == x / w` with zero error
///   for all `w in 1..=4096` and all `x < (w << 20)`.
static RECIP_U64: [u64; 4097] = {
    let mut lut = [0u64; 4097];
    let mut w = 1usize;
    while w <= 4096 {
        lut[w] = (1u64 << 44).div_ceil(w as u64);
        w += 1;
    }
    lut
};

/// 16-byte cache-aligned per-symbol encode entry avoiding dependent `RECIP_U64`
/// lookups and redundant shifts/subtractions in the inner encode loop.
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

/// Normalize symbol counts into frequencies summing to `PROB_SCALE` (4096),
/// preserving `freq[s] >= 1` for every symbol with `counts[s] > 0`.
fn normalize_counts(counts: &[u64; 256]) -> [u32; 256] {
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
        freq[0] = PROB_SCALE;
        return freq;
    }
    let mut end = 0u32;
    let mut cur = total / 2;
    let rem = u64::from(PROB_SCALE - used);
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
        counts[i] =
            u64::from(c0[i]) + u64::from(c1[i]) + u64::from(c2[i]) + u64::from(c3[i]);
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

#[inline]
fn split_sym_offset(split_idx: usize, total_splits: usize, total_groups: u64) -> usize {
    (((split_idx as u64) * total_groups) / (total_splits as u64)) as usize * LANES
}

#[inline(always)]
fn encode_one_lane(x: &mut u32, es: EncSym, tmp: &mut [u16; LANES], n: &mut usize) {
    let renorm = *x >= es.max_x;
    tmp[*n & 7] = *x as u16;
    *n += usize::from(renorm);
    let cur = if renorm { *x >> 16 } else { *x };
    let q = ((u64::from(cur) * es.recip) >> 44) as u32;
    *x = cur + q * u32::from(es.bias) + u32::from(es.cum);
}

/// Encode `symbols` into `out` (cleared first) using 8-way 16-bit-renorm
/// branchless interleaved rANS with optional Recoil split points, reusing
/// `scratch` and `out` capacity across calls.
///
/// - `num_splits == 0` or `1` emits a single segment with zero split-table overhead.
/// - `num_splits in 2..=64` records intermediate 8-lane states and word offsets at
///   8-symbol renormalization boundaries (clamped to `symbols.len() / 8` when the
///   input is shorter than `8 * num_splits`).
/// - `num_splits > 64` returns `Err(RansError::SplitOverflow)`.
/// - Empty input clears `out` and returns `Ok(())`.
pub fn encode_rans_with_scratch(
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

    let counts = histogram_symbols(symbols);
    let freq = normalize_counts(&counts);

    let mut active_count = 0usize;
    let mut single_sym = None;
    for (s, &f) in freq.iter().enumerate() {
        if f != 0 {
            active_count += 1;
            if f == PROB_SCALE {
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
    for (s, &f) in freq.iter().enumerate() {
        if f != 0 {
            enc_lut[s] = EncSym {
                recip: RECIP_U64[f as usize],
                max_x: f << (32 - PROB_BITS),
                bias: (PROB_SCALE - f) as u16,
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
    if words_rev.capacity() < est_words {
        words_rev.reserve(est_words - words_rev.capacity());
    }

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
            let q = ((u64::from(*x) * es.recip) >> 44) as u32;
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
            encode_one_lane(&mut s7, enc_lut[chunk[7] as usize], &mut tmp, &mut n);
            encode_one_lane(&mut s6, enc_lut[chunk[6] as usize], &mut tmp, &mut n);
            encode_one_lane(&mut s5, enc_lut[chunk[5] as usize], &mut tmp, &mut n);
            encode_one_lane(&mut s4, enc_lut[chunk[4] as usize], &mut tmp, &mut n);
            encode_one_lane(&mut s3, enc_lut[chunk[3] as usize], &mut tmp, &mut n);
            encode_one_lane(&mut s2, enc_lut[chunk[2] as usize], &mut tmp, &mut n);
            encode_one_lane(&mut s1, enc_lut[chunk[1] as usize], &mut tmp, &mut n);
            encode_one_lane(&mut s0, enc_lut[chunk[0] as usize], &mut tmp, &mut n);
            words_rev.extend_from_slice(&tmp[..n]);
        }

        if seg > 0 {
            snap_states[seg] = [s0, s1, s2, s3, s4, s5, s6, s7];
            snap_words_after[seg] = words_rev.len();
        }
    }

    let state = [s0, s1, s2, s3, s4, s5, s6, s7];
    let total_words = words_rev.len();
    let use_sparse = active_count <= SPARSE_THRESHOLD;
    let header_byte =
        ((effective_splits - 1) as u8) | if use_sparse { FLAG_SPARSE_TABLE } else { 0 };

    let split_table_est = (effective_splits - 1) * 32;
    let table_est = if use_sparse {
        2 + active_count * 3
    } else {
        33 + active_count * 2
    };
    out.reserve(table_est + 36 + split_table_est + total_words * 2);
    out.push(header_byte);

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
    let is_sparse = (header_byte & FLAG_SPARSE_TABLE) != 0;
    let stored_splits = u16::from(header_byte & SPLIT_COUNT_MASK) + 1;

    if is_single {
        if is_sparse || stored_splits != 1 {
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

    let mut pos = 1usize;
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
            if f == 0 || f >= PROB_SCALE || sum + f > PROB_SCALE {
                return Err(RansError::InvalidTable);
            }
            freq[sym as usize] = f;
            sum += f;
        }
    } else {
        let mask_end = pos.checked_add(32).ok_or(RansError::TruncatedStream)?;
        let mask = encoded.get(pos..mask_end).ok_or(RansError::TruncatedStream)?;
        pos = mask_end;
        for (byte_idx, &m) in mask.iter().enumerate() {
            if m == 0 {
                continue;
            }
            for bit in 0..8usize {
                if (m & (1u8 << bit)) != 0 {
                    let f = read_freq_varint(encoded, &mut pos)?;
                    if f == 0 || f >= PROB_SCALE || sum + f > PROB_SCALE {
                        return Err(RansError::InvalidTable);
                    }
                    let sym = (byte_idx << 3) | bit;
                    freq[sym] = f;
                    sum += f;
                }
            }
        }
    }

    if sum != PROB_SCALE {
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
        stored_splits,
        stream,
    })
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

#[inline(always)]
fn refill_scalar(stream: &[u8], bpos: &mut usize, s: &mut u32) -> Result<(), RansError> {
    if *s < RANS_L {
        let end = bpos.checked_add(2).ok_or(RansError::TruncatedStream)?;
        let pair = stream.get(*bpos..end).ok_or(RansError::TruncatedStream)?;
        let w = u16::from_le_bytes([pair[0], pair[1]]);
        *s = (*s << 16) | u32::from(w);
        *bpos = end;
    }
    Ok(())
}

/// Populate the 16 KiB L1d-resident 4096-entry decode lookup table in-place
/// without prior zero-initialization (caller guarantees `sum(freq) == PROB_SCALE`).
///
/// Entry layout (exact 32-bit packing with `f in 1..=4095`, `slot - cum in 0..f`):
/// - bits `20..32`: `f` (12 bits)
/// - bits `12..20`: `sym` (8 bits)
/// - bits `0..12`:  `slot - cum` (12 bits, pre-subtracted offset)
fn build_decode_lut_into(freq: &[u32; 256], lut: &mut [u32; PROB_SCALE as usize]) {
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

/// Branchless 8-lane 16-bit renormalization using a single 16-byte load (`u128`)
/// split into two 4-lane cumulative-shift refills.
#[inline(always)]
fn refill_8_branchless(bytes: &[u8; 16], bpos: &mut usize, s: &mut [u32; LANES]) {
    let raw = u128::from_le_bytes(*bytes);

    let word0 = raw as u64;
    let f0 = s[0] < RANS_L;
    let f1 = s[1] < RANS_L;
    let f2 = s[2] < RANS_L;
    let f3 = s[3] < RANS_L;
    let c1 = u32::from(f0);
    let c2 = c1 + u32::from(f1);
    let c3 = c2 + u32::from(f2);
    let n0 = c3 + u32::from(f3);
    let w0 = (word0 as u32) & 0xFFFF;
    let w1 = ((word0 >> (16 * c1)) as u32) & 0xFFFF;
    let w2 = ((word0 >> (16 * c2)) as u32) & 0xFFFF;
    let w3 = ((word0 >> (16 * c3)) as u32) & 0xFFFF;
    s[0] = if f0 { (s[0] << 16) | w0 } else { s[0] };
    s[1] = if f1 { (s[1] << 16) | w1 } else { s[1] };
    s[2] = if f2 { (s[2] << 16) | w2 } else { s[2] };
    s[3] = if f3 { (s[3] << 16) | w3 } else { s[3] };

    let word1 = (raw >> (16 * n0)) as u64;
    let f4 = s[4] < RANS_L;
    let f5 = s[5] < RANS_L;
    let f6 = s[6] < RANS_L;
    let f7 = s[7] < RANS_L;
    let c5 = u32::from(f4);
    let c6 = c5 + u32::from(f5);
    let c7 = c6 + u32::from(f6);
    let n1 = c7 + u32::from(f7);
    let w4 = (word1 as u32) & 0xFFFF;
    let w5 = ((word1 >> (16 * c5)) as u32) & 0xFFFF;
    let w6 = ((word1 >> (16 * c6)) as u32) & 0xFFFF;
    let w7 = ((word1 >> (16 * c7)) as u32) & 0xFFFF;
    s[4] = if f4 { (s[4] << 16) | w4 } else { s[4] };
    s[5] = if f5 { (s[5] << 16) | w5 } else { s[5] };
    s[6] = if f6 { (s[6] << 16) | w6 } else { s[6] };
    s[7] = if f7 { (s[7] << 16) | w7 } else { s[7] };

    *bpos += 2 * (n0 + n1) as usize;
}

#[inline(always)]
fn refill_8_scalar(stream: &[u8], bpos: &mut usize, s: &mut [u32; LANES]) -> Result<(), RansError> {
    for st in s.iter_mut() {
        refill_scalar(stream, bpos, st)?;
    }
    Ok(())
}

fn decode_chunk_u8(
    lut: &[u32; PROB_SCALE as usize],
    stream: &[u8],
    bpos: &mut usize,
    s: &mut [u32; LANES],
    dst: &mut [u8],
) -> Result<(), RansError> {
    let mut states = *s;
    let mut bp = *bpos;
    let mut chunks = dst.chunks_exact_mut(LANES);
    for chunk in chunks.by_ref() {
        let e0 = lut[(states[0] & PROB_MASK) as usize];
        chunk[0] = (e0 >> 12) as u8;
        states[0] = (e0 >> 20) * (states[0] >> PROB_BITS) + (e0 & PROB_MASK);

        let e1 = lut[(states[1] & PROB_MASK) as usize];
        chunk[1] = (e1 >> 12) as u8;
        states[1] = (e1 >> 20) * (states[1] >> PROB_BITS) + (e1 & PROB_MASK);

        let e2 = lut[(states[2] & PROB_MASK) as usize];
        chunk[2] = (e2 >> 12) as u8;
        states[2] = (e2 >> 20) * (states[2] >> PROB_BITS) + (e2 & PROB_MASK);

        let e3 = lut[(states[3] & PROB_MASK) as usize];
        chunk[3] = (e3 >> 12) as u8;
        states[3] = (e3 >> 20) * (states[3] >> PROB_BITS) + (e3 & PROB_MASK);

        let e4 = lut[(states[4] & PROB_MASK) as usize];
        chunk[4] = (e4 >> 12) as u8;
        states[4] = (e4 >> 20) * (states[4] >> PROB_BITS) + (e4 & PROB_MASK);

        let e5 = lut[(states[5] & PROB_MASK) as usize];
        chunk[5] = (e5 >> 12) as u8;
        states[5] = (e5 >> 20) * (states[5] >> PROB_BITS) + (e5 & PROB_MASK);

        let e6 = lut[(states[6] & PROB_MASK) as usize];
        chunk[6] = (e6 >> 12) as u8;
        states[6] = (e6 >> 20) * (states[6] >> PROB_BITS) + (e6 & PROB_MASK);

        let e7 = lut[(states[7] & PROB_MASK) as usize];
        chunk[7] = (e7 >> 12) as u8;
        states[7] = (e7 >> 20) * (states[7] >> PROB_BITS) + (e7 & PROB_MASK);

        if let Some(bytes) = stream.get(bp..).and_then(<[u8]>::first_chunk::<16>) {
            refill_8_branchless(bytes, &mut bp, &mut states);
        } else {
            refill_8_scalar(stream, &mut bp, &mut states)?;
        }
    }

    let rem = chunks.into_remainder();
    for (lane, out_byte) in rem.iter_mut().enumerate() {
        let st = &mut states[lane];
        let e = lut[(*st & PROB_MASK) as usize];
        *out_byte = (e >> 12) as u8;
        *st = (e >> 20) * (*st >> PROB_BITS) + (e & PROB_MASK);
        refill_scalar(stream, &mut bp, st)?;
    }
    *s = states;
    *bpos = bp;
    Ok(())
}

fn decode_chunk_dequant_f32(
    lut: &[u32; PROB_SCALE as usize],
    deq_lut: &[f32; 256],
    stream: &[u8],
    bpos: &mut usize,
    s: &mut [u32; LANES],
    dst: &mut [f32],
) -> Result<(), RansError> {
    let mut states = *s;
    let mut bp = *bpos;
    let mut chunks = dst.chunks_exact_mut(LANES);
    for chunk in chunks.by_ref() {
        let e0 = lut[(states[0] & PROB_MASK) as usize];
        chunk[0] = deq_lut[((e0 >> 12) as u8) as usize];
        states[0] = (e0 >> 20) * (states[0] >> PROB_BITS) + (e0 & PROB_MASK);

        let e1 = lut[(states[1] & PROB_MASK) as usize];
        chunk[1] = deq_lut[((e1 >> 12) as u8) as usize];
        states[1] = (e1 >> 20) * (states[1] >> PROB_BITS) + (e1 & PROB_MASK);

        let e2 = lut[(states[2] & PROB_MASK) as usize];
        chunk[2] = deq_lut[((e2 >> 12) as u8) as usize];
        states[2] = (e2 >> 20) * (states[2] >> PROB_BITS) + (e2 & PROB_MASK);

        let e3 = lut[(states[3] & PROB_MASK) as usize];
        chunk[3] = deq_lut[((e3 >> 12) as u8) as usize];
        states[3] = (e3 >> 20) * (states[3] >> PROB_BITS) + (e3 & PROB_MASK);

        let e4 = lut[(states[4] & PROB_MASK) as usize];
        chunk[4] = deq_lut[((e4 >> 12) as u8) as usize];
        states[4] = (e4 >> 20) * (states[4] >> PROB_BITS) + (e4 & PROB_MASK);

        let e5 = lut[(states[5] & PROB_MASK) as usize];
        chunk[5] = deq_lut[((e5 >> 12) as u8) as usize];
        states[5] = (e5 >> 20) * (states[5] >> PROB_BITS) + (e5 & PROB_MASK);

        let e6 = lut[(states[6] & PROB_MASK) as usize];
        chunk[6] = deq_lut[((e6 >> 12) as u8) as usize];
        states[6] = (e6 >> 20) * (states[6] >> PROB_BITS) + (e6 & PROB_MASK);

        let e7 = lut[(states[7] & PROB_MASK) as usize];
        chunk[7] = deq_lut[((e7 >> 12) as u8) as usize];
        states[7] = (e7 >> 20) * (states[7] >> PROB_BITS) + (e7 & PROB_MASK);

        if let Some(bytes) = stream.get(bp..).and_then(<[u8]>::first_chunk::<16>) {
            refill_8_branchless(bytes, &mut bp, &mut states);
        } else {
            refill_8_scalar(stream, &mut bp, &mut states)?;
        }
    }

    let rem = chunks.into_remainder();
    for (lane, out_f32) in rem.iter_mut().enumerate() {
        let st = &mut states[lane];
        let e = lut[(*st & PROB_MASK) as usize];
        *out_f32 = deq_lut[((e >> 12) as u8) as usize];
        *st = (e >> 20) * (*st >> PROB_BITS) + (e & PROB_MASK);
        refill_scalar(stream, &mut bp, st)?;
    }
    *s = states;
    *bpos = bp;
    Ok(())
}

fn decode_segment_into_slice(
    lut: &[u32; PROB_SCALE as usize],
    stream: &[u8],
    start_states: [u32; LANES],
    expected_end_states: [u32; LANES],
    dst: &mut [u8],
) -> Result<(), RansError> {
    let mut s = start_states;
    let mut bpos = 0usize;
    decode_chunk_u8(lut, stream, &mut bpos, &mut s, dst)?;
    if bpos != stream.len() || s != expected_end_states {
        return Err(RansError::CorruptStream);
    }
    Ok(())
}

fn decode_segment_growing(
    lut: &[u32; PROB_SCALE as usize],
    stream: &[u8],
    start_states: [u32; LANES],
    expected_end_states: [u32; LANES],
    seg_len: usize,
    out: &mut Vec<u8>,
) -> Result<(), RansError> {
    let mut s = start_states;
    let mut bpos = 0usize;
    let mut done = 0usize;

    while done < seg_len {
        let step = (seg_len - done).min(DECODE_CHUNK_CAP);
        let base = out.len();
        out.resize(base + step, 0);
        decode_chunk_u8(lut, stream, &mut bpos, &mut s, &mut out[base..base + step])?;
        done += step;
    }

    if bpos != stream.len() || s != expected_end_states {
        return Err(RansError::CorruptStream);
    }
    Ok(())
}

/// Decode a Recoil interleaved rANS stream directly into a caller-provided slice
/// `out` with zero heap allocations and zero redundant zero-initialization.
pub fn decode_rans_into_slice(
    encoded: &[u8],
    out: &mut [u8],
    scratch: &mut RansScratch,
) -> Result<(), RansError> {
    let expected_len = out.len();
    if expected_len > MAX_DECODE_LEN {
        return Err(RansError::LengthMismatch);
    }
    if expected_len == 0 {
        if !encoded.is_empty() {
            return Err(RansError::LengthMismatch);
        }
        return Ok(());
    }
    if encoded.is_empty() {
        return Err(RansError::TruncatedStream);
    }

    match parse_header(encoded, &mut scratch.freq, &mut scratch.splits)? {
        HeaderKind::SingleSymbol(sym) => {
            out.fill(sym);
            Ok(())
        }
        HeaderKind::Multi {
            stored_splits,
            stream,
        } => {
            let stored = stored_splits as usize;
            if stored > 1 && expected_len < stored * LANES {
                return Err(RansError::LengthMismatch);
            }
            build_decode_lut_into(&scratch.freq, &mut scratch.lut);
            decode_segment_into_slice(&scratch.lut, stream, scratch.splits[0].1, [RANS_L; LANES], out)
        }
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
    if expected_len > MAX_DECODE_LEN {
        return Err(RansError::LengthMismatch);
    }
    if expected_len == 0 {
        if !encoded.is_empty() {
            return Err(RansError::LengthMismatch);
        }
        out.clear();
        return Ok(());
    }
    if encoded.is_empty() {
        return Err(RansError::TruncatedStream);
    }

    match parse_header(encoded, &mut scratch.freq, &mut scratch.splits)? {
        HeaderKind::SingleSymbol(sym) => {
            if out.len() >= expected_len {
                out.truncate(expected_len);
                out.fill(sym);
            } else {
                out.clear();
                out.resize(expected_len, sym);
            }
            Ok(())
        }
        HeaderKind::Multi {
            stored_splits,
            stream,
        } => {
            let stored = stored_splits as usize;
            if stored > 1 && expected_len < stored * LANES {
                return Err(RansError::LengthMismatch);
            }
            build_decode_lut_into(&scratch.freq, &mut scratch.lut);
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
                    let byte_start = scratch.splits[s_start].0 * 2;
                    let byte_end = if s_end == stored {
                        stream.len()
                    } else {
                        scratch.splits[s_end].0 * 2
                    };
                    if byte_start > byte_end || byte_end > stream.len() {
                        return Err(RansError::CorruptStream);
                    }
                    let start_states = scratch.splits[s_start].1;
                    let expected_end_states = if s_end == stored {
                        [RANS_L; LANES]
                    } else {
                        scratch.splits[s_end].1
                    };
                    decode_segment_into_slice(
                        &scratch.lut,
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
                    let byte_start = scratch.splits[s_start].0 * 2;
                    let byte_end = if s_end == stored {
                        stream.len()
                    } else {
                        scratch.splits[s_end].0 * 2
                    };
                    if byte_start > byte_end || byte_end > stream.len() {
                        return Err(RansError::CorruptStream);
                    }
                    let start_states = scratch.splits[s_start].1;
                    let expected_end_states = if s_end == stored {
                        [RANS_L; LANES]
                    } else {
                        scratch.splits[s_end].1
                    };
                    decode_segment_growing(
                        &scratch.lut,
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
pub fn decode_rans_dequant_f32_into_slice(
    encoded: &[u8],
    deq_lut: &[f32; 256],
    out: &mut [f32],
    scratch: &mut RansScratch,
) -> Result<(), RansError> {
    let expected_len = out.len();
    if expected_len > MAX_DECODE_LEN {
        return Err(RansError::LengthMismatch);
    }
    if expected_len == 0 {
        if !encoded.is_empty() {
            return Err(RansError::LengthMismatch);
        }
        return Ok(());
    }
    if encoded.is_empty() {
        return Err(RansError::TruncatedStream);
    }

    match parse_header(encoded, &mut scratch.freq, &mut scratch.splits)? {
        HeaderKind::SingleSymbol(sym) => {
            out.fill(deq_lut[sym as usize]);
            Ok(())
        }
        HeaderKind::Multi {
            stored_splits,
            stream,
        } => {
            let stored = stored_splits as usize;
            if stored > 1 && expected_len < stored * LANES {
                return Err(RansError::LengthMismatch);
            }
            build_decode_lut_into(&scratch.freq, &mut scratch.lut);
            let mut s = scratch.splits[0].1;
            let mut bpos = 0usize;
            decode_chunk_dequant_f32(&scratch.lut, deq_lut, stream, &mut bpos, &mut s, out)?;
            if bpos != stream.len() || s != [RANS_L; LANES] {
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
    if expected_len > MAX_DECODE_LEN {
        return Err(RansError::LengthMismatch);
    }
    if expected_len == 0 {
        if !encoded.is_empty() {
            return Err(RansError::LengthMismatch);
        }
        out.clear();
        return Ok(());
    }
    if encoded.is_empty() {
        return Err(RansError::TruncatedStream);
    }

    if expected_len <= DECODE_CHUNK_CAP {
        if out.len() < expected_len {
            out.resize(expected_len, 0.0);
        } else {
            out.truncate(expected_len);
        }
        decode_rans_dequant_f32_into_slice(encoded, deq_lut, out, scratch)
    } else {
        match parse_header(encoded, &mut scratch.freq, &mut scratch.splits)? {
            HeaderKind::SingleSymbol(sym) => {
                let val = deq_lut[sym as usize];
                out.clear();
                out.resize(expected_len, val);
                Ok(())
            }
            HeaderKind::Multi {
                stored_splits,
                stream,
            } => {
                let stored = stored_splits as usize;
                if stored > 1 && expected_len < stored * LANES {
                    return Err(RansError::LengthMismatch);
                }
                build_decode_lut_into(&scratch.freq, &mut scratch.lut);
                let mut s = scratch.splits[0].1;
                let mut bpos = 0usize;
                let mut done = 0usize;
                out.clear();
                while done < expected_len {
                    let step = (expected_len - done).min(DECODE_CHUNK_CAP);
                    let base = out.len();
                    out.resize(base + step, 0.0);
                    decode_chunk_dequant_f32(
                        &scratch.lut,
                        deq_lut,
                        stream,
                        &mut bpos,
                        &mut s,
                        &mut out[base..base + step],
                    )?;
                    done += step;
                }
                if bpos != stream.len() || s != [RANS_L; LANES] {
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
        decode_rans_dequant_f32_into(&enc, constant.len(), &deq_lut, &mut dec_scratch, &mut dec_f32)
            .unwrap();
        assert_eq!(dec_f32, vec![deq_lut[128]; constant.len()]);
    }

    #[test]
    fn recoil_split_equivalence_skewed_and_uniform() {
        for (name, data) in [
            ("skewed", skewed_geometric_payload(16_385)),
            ("uniform", uniform_random_payload(16_387)),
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

        // Bad frequency sum (bitmask mode: 2 symbols summing to 4095 != 4096).
        let mut bad_freq = vec![0u8; 33];
        bad_freq[0] = 0x00; // bitmask, 1 split
        bad_freq[1] = 0x03; // symbols 0 and 1 active
        write_freq_varint(&mut bad_freq, 2048);
        write_freq_varint(&mut bad_freq, 2047);
        bad_freq.extend_from_slice(&[0u8; 32]);
        assert_eq!(decode_rans(&bad_freq, 16), Err(RansError::InvalidTable));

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
