//! 4-way 16-bit-renorm branchless interleaved rANS codec with Recoil split points
//! (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`).
//!
//! Implements 4-lane interleaved rANS (`PROB_BITS = 12`, `PROB_SCALE = 4096`,
//! `RANS_L = 1 << 16`, exact 44-bit reciprocal division for encoding) augmented
//! with Recoil intermediate-state split points recorded at renormalization
//! boundaries so decoders can dynamically merge splits to any worker count
//! without re-encoding.

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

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
/// Bounded growth step (1 MiB, multiple of 4) so truncated streams cannot OOM.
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

/// Precomputed exact 44-bit reciprocals `ceil(2^44 / w)` for `w in 1..=4096`.
///
/// After 12-bit rANS renormalization (`(x >> 20) < w`), `x < w * 2^20`, so:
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

#[inline(always)]
fn rans_div(x: u32, width: u32) -> u32 {
    ((u64::from(x) * RECIP_U64[width as usize]) >> 44) as u32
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

#[inline]
fn split_sym_offset(split_idx: usize, total_splits: usize, total_groups: u64) -> usize {
    (((split_idx as u64) * total_groups) / (total_splits as u64)) as usize * 4
}

/// Encode `symbols` using 4-way 16-bit-renorm interleaved rANS with optional Recoil split points.
///
/// - `num_splits == 0` or `1` emits a single segment with zero split-table overhead.
/// - `num_splits in 2..=64` records intermediate 4-lane states and word offsets at
///   4-symbol renormalization boundaries (clamped to `symbols.len() / 4` when the
///   input is shorter than `4 * num_splits`).
/// - `num_splits > 64` returns `Err(RansError::SplitOverflow)`.
/// - Empty input returns `Ok(Vec::new())`.
pub fn encode_rans(symbols: &[u8], num_splits: u16) -> Result<Vec<u8>, RansError> {
    if num_splits > MAX_SPLITS {
        return Err(RansError::SplitOverflow);
    }
    if symbols.is_empty() {
        return Ok(Vec::new());
    }
    if symbols.len() > MAX_DECODE_LEN {
        return Err(RansError::LengthMismatch);
    }

    let mut counts = [0u64; 256];
    for &b in symbols {
        counts[b as usize] += 1;
    }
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
        return Ok(vec![FLAG_SINGLE_SYMBOL, sym]);
    }

    let total_groups = (symbols.len() / 4) as u64;
    let requested_splits = num_splits.max(1) as usize;
    let effective_splits = requested_splits.min((total_groups as usize).max(1));

    let mut cum = [0u32; 256];
    let mut acc = 0u32;
    for (c, &f) in cum.iter_mut().zip(freq.iter()) {
        *c = acc;
        acc += f;
    }

    // Precompute deterministic 4-symbol-aligned split indices for 1..effective_splits.
    let mut split_syms = [0usize; MAX_SPLITS as usize];
    for (s, slot) in split_syms.iter_mut().enumerate().take(effective_splits).skip(1) {
        *slot = split_sym_offset(s, effective_splits, total_groups);
    }
    let mut next_split_rev = effective_splits - 1;
    let mut snap_states = [[0u32; 4]; MAX_SPLITS as usize];
    let mut snap_words_after = [0usize; MAX_SPLITS as usize];

    let mut state = [RANS_L; 4];
    let mut words_rev: Vec<u16> = Vec::with_capacity(symbols.len() / 2 + 16);

    for (i, &sym_u8) in symbols.iter().enumerate().rev() {
        let sym = sym_u8 as usize;
        let w = freq[sym];
        let x = &mut state[i & 3];
        if (*x >> (32 - PROB_BITS)) >= w {
            words_rev.push(*x as u16);
            *x >>= 16;
        }
        let q = rans_div(*x, w);
        *x = *x + q * (PROB_SCALE - w) + cum[sym];

        if next_split_rev > 0 && i == split_syms[next_split_rev] {
            snap_states[next_split_rev] = state;
            snap_words_after[next_split_rev] = words_rev.len();
            next_split_rev -= 1;
        }
    }

    let total_words = words_rev.len();
    let use_sparse = active_count <= SPARSE_THRESHOLD;
    let header_byte = ((effective_splits - 1) as u8) | if use_sparse { FLAG_SPARSE_TABLE } else { 0 };

    let split_table_est = (effective_splits - 1) * 20;
    let table_est = if use_sparse { 2 + active_count * 3 } else { 33 + active_count * 2 };
    let mut out = Vec::with_capacity(table_est + 16 + split_table_est + total_words * 2);
    out.push(header_byte);

    if use_sparse {
        out.push(active_count as u8);
        for (s, &f) in freq.iter().enumerate() {
            if f != 0 {
                out.push(s as u8);
                write_freq_varint(&mut out, f);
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
                write_freq_varint(&mut out, f);
            }
        }
    }

    // Initial 4-lane states for segment 0.
    for s in state {
        out.extend_from_slice(&s.to_le_bytes());
    }

    // Recoil intermediate split points (delta-coded u16 word offsets + 4-lane states).
    let mut prev_word_pos = 0usize;
    for s in 1..effective_splits {
        let word_pos = total_words - snap_words_after[s];
        let delta = word_pos - prev_word_pos;
        let delta_u32 = u32::try_from(delta).map_err(|_| RansError::SplitOverflow)?;
        write_u32_varint(&mut out, delta_u32);
        for st in snap_states[s] {
            out.extend_from_slice(&st.to_le_bytes());
        }
        prev_word_pos = word_pos;
    }

    // Bitstream payload in forward decode order.
    for &w in words_rev.iter().rev() {
        out.extend_from_slice(&w.to_le_bytes());
    }
    Ok(out)
}

enum HeaderKind<'a> {
    SingleSymbol(u8),
    Multi {
        stored_splits: u16,
        stream: &'a [u8],
    },
}

fn read_states4(input: &[u8], pos: &mut usize) -> Result<[u32; 4], RansError> {
    let end = pos.checked_add(16).ok_or(RansError::TruncatedStream)?;
    let slice = input.get(*pos..end).ok_or(RansError::TruncatedStream)?;
    *pos = end;
    let s0 = u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]);
    let s1 = u32::from_le_bytes([slice[4], slice[5], slice[6], slice[7]]);
    let s2 = u32::from_le_bytes([slice[8], slice[9], slice[10], slice[11]]);
    let s3 = u32::from_le_bytes([slice[12], slice[13], slice[14], slice[15]]);
    if s0 < RANS_L || s1 < RANS_L || s2 < RANS_L || s3 < RANS_L {
        return Err(RansError::CorruptStream);
    }
    Ok([s0, s1, s2, s3])
}

fn parse_header<'a>(
    encoded: &'a [u8],
    freq: &mut [u32; 256],
    splits: &mut [(usize, [u32; 4]); MAX_SPLITS as usize],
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

    splits[0] = (0, read_states4(encoded, &mut pos)?);

    let mut cur_word_pos = 0usize;
    for slot in splits.iter_mut().take(stored_splits as usize).skip(1) {
        let delta = read_u32_varint(encoded, &mut pos)?;
        cur_word_pos = cur_word_pos
            .checked_add(delta as usize)
            .ok_or(RansError::SplitOverflow)?;
        let states = read_states4(encoded, &mut pos)?;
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
    let mut splits = [(0usize, [0u32; 4]); MAX_SPLITS as usize];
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

/// Build the 16 KiB L1d-resident 4096-entry decode lookup table.
///
/// Entry layout (exact 32-bit packing with `f in 1..=4095`):
/// - bits `20..32`: `f` (12 bits)
/// - bits `8..20`:  `cum` (12 bits)
/// - bits `0..8`:   `sym` (8 bits)
fn build_decode_lut(freq: &[u32; 256]) -> [u32; PROB_SCALE as usize] {
    let mut lut = [0u32; PROB_SCALE as usize];
    let mut cum = 0u32;
    for (s, &f) in freq.iter().enumerate() {
        if f != 0 {
            let entry = (f << 20) | (cum << 8) | (s as u32);
            let start = cum as usize;
            let end = (cum + f) as usize;
            lut[start..end].fill(entry);
            cum += f;
        }
    }
    lut
}

fn decode_segment(
    lut: &[u32; PROB_SCALE as usize],
    stream: &[u8],
    start_states: [u32; 4],
    expected_end_states: [u32; 4],
    seg_len: usize,
    out: &mut Vec<u8>,
) -> Result<(), RansError> {
    let [mut s0, mut s1, mut s2, mut s3] = start_states;
    let mut bpos = 0usize;
    let mut done = 0usize;

    while done < seg_len {
        let step = (seg_len - done).min(DECODE_CHUNK_CAP);
        let base = out.len();
        out.resize(base + step, 0);
        let slice = &mut out[base..base + step];
        let mut chunks = slice.chunks_exact_mut(4);

        for chunk in chunks.by_ref() {
            let r0 = s0 & PROB_MASK;
            let r1 = s1 & PROB_MASK;
            let r2 = s2 & PROB_MASK;
            let r3 = s3 & PROB_MASK;
            let e0 = lut[r0 as usize];
            let e1 = lut[r1 as usize];
            let e2 = lut[r2 as usize];
            let e3 = lut[r3 as usize];
            chunk[0] = e0 as u8;
            chunk[1] = e1 as u8;
            chunk[2] = e2 as u8;
            chunk[3] = e3 as u8;
            s0 = (e0 >> 20) * (s0 >> PROB_BITS) + (r0 - ((e0 >> 8) & PROB_MASK));
            s1 = (e1 >> 20) * (s1 >> PROB_BITS) + (r1 - ((e1 >> 8) & PROB_MASK));
            s2 = (e2 >> 20) * (s2 >> PROB_BITS) + (r2 - ((e2 >> 8) & PROB_MASK));
            s3 = (e3 >> 20) * (s3 >> PROB_BITS) + (r3 - ((e3 >> 8) & PROB_MASK));

            if let Some(bytes) = stream.get(bpos..bpos + 8) {
                let word = u64::from_le_bytes([
                    bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
                ]);
                let f0 = s0 < RANS_L;
                let f1 = s1 < RANS_L;
                let f2 = s2 < RANS_L;
                let f3 = s3 < RANS_L;
                let c1 = u32::from(f0);
                let c2 = c1 + u32::from(f1);
                let c3 = c2 + u32::from(f2);
                let w0 = (word as u32) & 0xFFFF;
                let w1 = ((word >> (16 * c1)) as u32) & 0xFFFF;
                let w2 = ((word >> (16 * c2)) as u32) & 0xFFFF;
                let w3 = ((word >> (16 * c3)) as u32) & 0xFFFF;
                s0 = if f0 { (s0 << 16) | w0 } else { s0 };
                s1 = if f1 { (s1 << 16) | w1 } else { s1 };
                s2 = if f2 { (s2 << 16) | w2 } else { s2 };
                s3 = if f3 { (s3 << 16) | w3 } else { s3 };
                bpos += 2 * (c3 + u32::from(f3)) as usize;
            } else {
                refill_scalar(stream, &mut bpos, &mut s0)?;
                refill_scalar(stream, &mut bpos, &mut s1)?;
                refill_scalar(stream, &mut bpos, &mut s2)?;
                refill_scalar(stream, &mut bpos, &mut s3)?;
            }
        }

        let rem = chunks.into_remainder();
        if !rem.is_empty() {
            let mut states = [s0, s1, s2, s3];
            for (lane, dst) in rem.iter_mut().enumerate() {
                let st = &mut states[lane];
                let r = *st & PROB_MASK;
                let e = lut[r as usize];
                *dst = e as u8;
                *st = (e >> 20) * (*st >> PROB_BITS) + (r - ((e >> 8) & PROB_MASK));
                refill_scalar(stream, &mut bpos, st)?;
            }
            [s0, s1, s2, s3] = states;
        }
        done += step;
    }

    if bpos != stream.len() {
        return Err(RansError::CorruptStream);
    }
    if [s0, s1, s2, s3] != expected_end_states {
        return Err(RansError::CorruptStream);
    }
    Ok(())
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
    if expected_len > MAX_DECODE_LEN {
        return Err(RansError::LengthMismatch);
    }
    if expected_len == 0 {
        if !encoded.is_empty() {
            return Err(RansError::LengthMismatch);
        }
        return Ok(Vec::new());
    }
    if encoded.is_empty() {
        return Err(RansError::TruncatedStream);
    }

    let mut freq = [0u32; 256];
    let mut splits = [(0usize, [0u32; 4]); MAX_SPLITS as usize];
    match parse_header(encoded, &mut freq, &mut splits)? {
        HeaderKind::SingleSymbol(sym) => Ok(vec![sym; expected_len]),
        HeaderKind::Multi {
            stored_splits,
            stream,
        } => {
            let stored = stored_splits as usize;
            if stored > 1 && expected_len < stored * 4 {
                return Err(RansError::LengthMismatch);
            }
            let lut = build_decode_lut(&freq);
            let workers = num_workers.max(1).min(stored);
            let total_groups = (expected_len / 4) as u64;

            let mut out = Vec::with_capacity(expected_len.min(DECODE_CHUNK_CAP));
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
                    [RANS_L; 4]
                } else {
                    splits[s_end].1
                };
                decode_segment(
                    &lut,
                    &stream[byte_start..byte_end],
                    start_states,
                    expected_end_states,
                    sym_end - sym_start,
                    &mut out,
                )?;
            }
            Ok(out)
        }
    }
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
    fn empty_and_single_symbol_roundtrip() {
        let enc = encode_rans(&[], 0).unwrap();
        assert!(enc.is_empty());
        assert_eq!(decode_rans_split_count(&enc).unwrap(), 0);
        assert_eq!(decode_rans(&enc, 0).unwrap(), Vec::<u8>::new());
        assert_eq!(decode_rans_with_workers(&enc, 0, 4).unwrap(), Vec::<u8>::new());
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
        assert_eq!(encode_rans(&[1, 2, 3, 4], 65), Err(RansError::SplitOverflow));
        assert_eq!(encode_rans(&[], 65), Err(RansError::SplitOverflow));

        for len in 1..=35usize {
            let data: Vec<u8> = (0..len).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
            for splits in [0u16, 1, 4, 8, 16] {
                let enc = encode_rans(&data, splits).unwrap();
                let dec = decode_rans(&enc, len).unwrap();
                assert_eq!(dec, data, "len={len}, splits={splits}");
                for workers in [1usize, 2, 4, 8, 16] {
                    let dec_w = decode_rans_with_workers(&enc, len, workers).unwrap();
                    assert_eq!(dec_w, data, "len={len}, splits={splits}, workers={workers}");
                }
            }
        }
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
                    assert_eq!(
                        merged, data,
                        "{name} splits={splits} workers={workers}"
                    );
                }
            }
        }
    }

    #[test]
    fn recoil_16_split_overhead_within_gate() {
        // 1 MiB realistic skewed residual payload (~300+ KiB compressed).
        let data = skewed_geometric_payload(1 << 20);
        let enc_1 = encode_rans(&data, 1).unwrap();
        let enc_16 = encode_rans(&data, 16).unwrap();

        assert_eq!(decode_rans_split_count(&enc_1).unwrap(), 1);
        assert_eq!(decode_rans_split_count(&enc_16).unwrap(), 16);
        assert!(enc_1.len() < data.len() / 2);

        let overhead_bytes = enc_16.len().saturating_sub(enc_1.len());
        let overhead_ratio = (overhead_bytes as f64) / (enc_1.len() as f64);
        assert!(
            overhead_ratio <= 0.0025,
            "16-split overhead {:.4}% ({overhead_bytes} / {} bytes) exceeds 0.25% gate",
            overhead_ratio * 100.0,
            enc_1.len()
        );

        let dec = decode_rans_with_workers(&enc_16, data.len(), 8).unwrap();
        assert_eq!(dec, data);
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
        bad_freq.extend_from_slice(&[0u8; 16]);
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

        // Wrong expected_len (too short for 8 splits -> < 32).
        assert_eq!(decode_rans(&enc, 16), Err(RansError::LengthMismatch));
    }
}
