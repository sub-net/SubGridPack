//! Explicit AVX2 8-lane `vpshufb` interleaved rANS decoder (`PROB_BITS = 10` and `12`).
//!
//! Splits the 8 interleaved rANS lanes into two decoupled 4-lane SIMD vectors
//! (`s_lo` = lanes `0..4`, `s_hi` = lanes `4..8`) so out-of-order execution
//! overlaps both halves and executes fast 4-lane AVX2 `vpgatherdd` + `vpmulld` +
//! `vpsllvd` + branchless `vpshufb` refill over a compact 256-byte (4-cache-line)
//! 16-entry shuffle table while at least 16 stream bytes remain, then transitions
//! cleanly to an exact scalar tail for the final `< 16` stream bytes and `< 8`
//! trailing symbols.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m128i, _mm_add_epi32, _mm_and_si128, _mm_castsi128_ps, _mm_cmpeq_epi32, _mm_cvtsi128_si32,
    _mm_i32gather_epi32, _mm_load_si128, _mm_loadl_epi64, _mm_loadu_si128, _mm_movemask_ps,
    _mm_mullo_epi32, _mm_or_si128, _mm_set1_epi32, _mm_setr_epi8, _mm_setzero_si128,
    _mm_shuffle_epi8, _mm_sllv_epi32, _mm_srli_epi32, _mm_storeu_si128,
};
#[cfg(target_arch = "x86_64")]
use sub_gridpack_core::dispatch::{
    parse_rans_header, split_sym_offset, ParsedRansHeader, LANES, PROB_BITS_10, PROB_BITS_12,
    RANS_L,
};
use sub_gridpack_core::dispatch::{RansDecoder, RansError, RansScratch, ScalarRansDecoder};

#[cfg(target_arch = "x86_64")]
use crate::has_avx2_fma_bmi2;

/// 16-byte-aligned wrapper for static AVX2 shuffle tables.
#[cfg(target_arch = "x86_64")]
#[repr(C, align(16))]
struct Align16<T>(T);

/// 16-entry 4-lane `vpshufb` refill shuffle table (`256 B`, 16-byte aligned).
///
/// For each 4-bit lane refill bitmask `m in 0..16` (bit `k` set iff lane `k`
/// has `s[k] < RANS_L`), `SHUF_LUT_4.0[m]` maps an 8-byte stream window so
/// each active lane `k` receives its next little-endian `u16` word in bytes
/// `[4*k, 4*k+1]` with upper 16 bits zeroed (`0x80`), and inactive lanes are
/// zeroed (`0x80`).
#[cfg(target_arch = "x86_64")]
static SHUF_LUT_4: Align16<[[u8; 16]; 16]> = {
    let mut table = [[0x80u8; 16]; 16];
    let mut mask = 0usize;
    while mask < 16 {
        let mut src = 0u8;
        let mut lane = 0usize;
        while lane < 4 {
            if (mask & (1usize << lane)) != 0 {
                table[mask][lane * 4] = src;
                table[mask][lane * 4 + 1] = src + 1;
                src += 2;
            }
            lane += 1;
        }
        mask += 1;
    }
    Align16(table)
};

/// Number of stream bytes consumed (`2 * popcount(m)`, in `{0, 2, 4, 6, 8}`)
/// for each 4-bit lane refill bitmask `0..16`.
#[cfg(target_arch = "x86_64")]
static ADVANCE_LUT_4: [u8; 16] = {
    let mut table = [0u8; 16];
    let mut mask = 0usize;
    while mask < 16 {
        table[mask] = (mask.count_ones() as u8) * 2;
        mask += 1;
    }
    table
};

#[cfg(target_arch = "x86_64")]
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

/// Decoupled 2x4-lane AVX2 `vpgatherdd` + `vpmulld` + `vpshufb` rANS chunk
/// decoder for `u8` output (`PROB_BITS = 10` or `12`).
///
/// # Safety
/// Caller must guarantee runtime CPU support for `avx2`, `fma`, `bmi1`, and `bmi2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,bmi1,bmi2")]
#[inline(never)]
pub(crate) unsafe fn decode_chunk_u8_avx2<const PROB_BITS: i32>(
    lut: &[u32],
    tail: &mut &[u8],
    s_arr: &mut [u32; LANES],
    dst: &mut [u8],
) -> Result<(), RansError> {
    debug_assert!(PROB_BITS == 10 || PROB_BITS == 12);
    let prob_scale = 1usize << (PROB_BITS as u32);
    if lut.len() < prob_scale {
        return Err(RansError::InvalidTable);
    }
    let prob_mask = (prob_scale - 1) as u32;
    let prob_mask_vec = _mm_set1_epi32(prob_mask as i32);
    let zero = _mm_setzero_si128();
    let sixteen = _mm_set1_epi32(16);
    #[rustfmt::skip]
    let pack4 = _mm_setr_epi8(
        0, 4, 8, 12, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
    );

    // SAFETY: `s_arr` has exactly 8 `u32` elements (two contiguous 16-byte halves);
    // `_mm_loadu_si128` permits arbitrary alignment.
    let (mut s_lo, mut s_hi) = unsafe {
        (
            _mm_loadu_si128(s_arr.as_ptr().cast::<__m128i>()),
            _mm_loadu_si128(s_arr.as_ptr().add(4).cast::<__m128i>()),
        )
    };
    let mut cur = *tail;
    let full_len = dst.len() & !(LANES - 1);
    let mut chunks = dst[..full_len].chunks_exact_mut(LANES);

    while cur.len() >= 16 {
        let Some(chunk) = chunks.next() else {
            break;
        };
        let r_lo = _mm_and_si128(s_lo, prob_mask_vec);
        let r_hi = _mm_and_si128(s_hi, prob_mask_vec);
        // SAFETY: `lut.len() >= prob_scale` was checked above; every 32-bit lane
        // of `r_lo` and `r_hi` is masked to `0..prob_scale` (non-negative `i32`),
        // so every 4-byte-scaled gather load is strictly in bounds of `lut`.
        let (e_lo, e_hi) = unsafe {
            (
                _mm_i32gather_epi32::<4>(lut.as_ptr().cast::<i32>(), r_lo),
                _mm_i32gather_epi32::<4>(lut.as_ptr().cast::<i32>(), r_hi),
            )
        };
        let w0 = _mm_cvtsi128_si32(_mm_shuffle_epi8(_mm_srli_epi32::<12>(e_lo), pack4)) as u32;
        let w1 = _mm_cvtsi128_si32(_mm_shuffle_epi8(_mm_srli_epi32::<12>(e_hi), pack4)) as u32;
        chunk[0..4].copy_from_slice(&w0.to_le_bytes());
        chunk[4..8].copy_from_slice(&w1.to_le_bytes());

        let f_lo = _mm_srli_epi32::<20>(e_lo);
        let f_hi = _mm_srli_epi32::<20>(e_hi);
        s_lo = _mm_add_epi32(
            _mm_mullo_epi32(f_lo, _mm_srli_epi32::<PROB_BITS>(s_lo)),
            _mm_and_si128(e_lo, prob_mask_vec),
        );
        s_hi = _mm_add_epi32(
            _mm_mullo_epi32(f_hi, _mm_srli_epi32::<PROB_BITS>(s_hi)),
            _mm_and_si128(e_hi, prob_mask_vec),
        );

        let n_lo = _mm_cmpeq_epi32(_mm_srli_epi32::<16>(s_lo), zero);
        let n_hi = _mm_cmpeq_epi32(_mm_srli_epi32::<16>(s_hi), zero);
        let m_lo = (_mm_movemask_ps(_mm_castsi128_ps(n_lo)) as u32) as usize;
        let m_hi = (_mm_movemask_ps(_mm_castsi128_ps(n_hi)) as u32) as usize;

        // SAFETY:
        // - The `while` guard guarantees `cur.len() >= 16`.
        // - `m_lo` and `m_hi` are 4-bit movemasks strictly in `0..16`, matching
        //   both `ADVANCE_LUT_4` (len 16) and `SHUF_LUT_4.0` (len 16, 16-byte aligned).
        // - `adv_lo <= 8` and `adv_lo + adv_hi <= 16 <= cur.len()`, so `_mm_loadl_epi64`
        //   reads 8 bytes at `cur[0..8]` and `cur[adv_lo..adv_lo + 8]` (within `cur[0..16]`).
        let (w_lo, w_hi, adv_tot) = unsafe {
            let adv_lo = *ADVANCE_LUT_4.get_unchecked(m_lo) as usize;
            let adv_hi = *ADVANCE_LUT_4.get_unchecked(m_hi) as usize;
            let raw_lo = _mm_loadl_epi64(cur.as_ptr().cast::<__m128i>());
            let raw_hi = _mm_loadl_epi64(cur.as_ptr().add(adv_lo).cast::<__m128i>());
            let sh_lo =
                _mm_load_si128(SHUF_LUT_4.0.get_unchecked(m_lo).as_ptr().cast::<__m128i>());
            let sh_hi =
                _mm_load_si128(SHUF_LUT_4.0.get_unchecked(m_hi).as_ptr().cast::<__m128i>());
            (
                _mm_shuffle_epi8(raw_lo, sh_lo),
                _mm_shuffle_epi8(raw_hi, sh_hi),
                adv_lo + adv_hi,
            )
        };
        s_lo = _mm_or_si128(_mm_sllv_epi32(s_lo, _mm_and_si128(n_lo, sixteen)), w_lo);
        s_hi = _mm_or_si128(_mm_sllv_epi32(s_hi, _mm_and_si128(n_hi, sixteen)), w_hi);
        // SAFETY: `adv_tot = adv_lo + adv_hi <= 16 <= cur.len()`.
        cur = unsafe { cur.get_unchecked(adv_tot..) };
    }

    // Exact scalar tail for final `< 16` stream bytes and `< 8` trailing symbols.
    let mut states = [0u32; LANES];
    // SAFETY: `states` has 8 `u32` elements (two contiguous 16-byte halves).
    unsafe {
        _mm_storeu_si128(states.as_mut_ptr().cast::<__m128i>(), s_lo);
        _mm_storeu_si128(states.as_mut_ptr().add(4).cast::<__m128i>(), s_hi);
    }
    let prob_bits_u32 = PROB_BITS as u32;
    for chunk in chunks {
        for lane in 0..LANES {
            let st = &mut states[lane];
            let e = lut[(*st & prob_mask) as usize];
            chunk[lane] = (e >> 12) as u8;
            *st = (e >> 20) * (*st >> prob_bits_u32) + (e & prob_mask);
        }
        for st in &mut states {
            refill_scalar_tail(&mut cur, st)?;
        }
    }
    for (lane, out_byte) in dst[full_len..].iter_mut().enumerate() {
        let st = &mut states[lane];
        let e = lut[(*st & prob_mask) as usize];
        *out_byte = (e >> 12) as u8;
        *st = (e >> 20) * (*st >> prob_bits_u32) + (e & prob_mask);
        refill_scalar_tail(&mut cur, st)?;
    }
    *s_arr = states;
    *tail = cur;
    Ok(())
}

/// Decoupled 2x4-lane AVX2 `vpgatherdd` + `vpmulld` + `vpshufb` fused rANS
/// decode + `f32` dequantize chunk decoder (`PROB_BITS = 10` or `12`).
///
/// # Safety
/// Caller must guarantee runtime CPU support for `avx2`, `fma`, `bmi1`, and `bmi2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,bmi1,bmi2")]
#[inline(never)]
pub(crate) unsafe fn decode_chunk_dequant_f32_avx2<const PROB_BITS: i32>(
    lut: &[u32],
    deq_lut: &[f32; 256],
    tail: &mut &[u8],
    s_arr: &mut [u32; LANES],
    dst: &mut [f32],
) -> Result<(), RansError> {
    debug_assert!(PROB_BITS == 10 || PROB_BITS == 12);
    let prob_scale = 1usize << (PROB_BITS as u32);
    if lut.len() < prob_scale {
        return Err(RansError::InvalidTable);
    }
    let prob_mask = (prob_scale - 1) as u32;
    let prob_mask_vec = _mm_set1_epi32(prob_mask as i32);
    let zero = _mm_setzero_si128();
    let sixteen = _mm_set1_epi32(16);
    #[rustfmt::skip]
    let pack4 = _mm_setr_epi8(
        0, 4, 8, 12, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
    );

    // SAFETY: `s_arr` has 8 `u32` elements (two contiguous 16-byte halves).
    let (mut s_lo, mut s_hi) = unsafe {
        (
            _mm_loadu_si128(s_arr.as_ptr().cast::<__m128i>()),
            _mm_loadu_si128(s_arr.as_ptr().add(4).cast::<__m128i>()),
        )
    };
    let mut cur = *tail;
    let full_len = dst.len() & !(LANES - 1);
    let mut chunks = dst[..full_len].chunks_exact_mut(LANES);

    while cur.len() >= 16 {
        let Some(chunk) = chunks.next() else {
            break;
        };
        let r_lo = _mm_and_si128(s_lo, prob_mask_vec);
        let r_hi = _mm_and_si128(s_hi, prob_mask_vec);
        // SAFETY: `lut.len() >= prob_scale` was verified above; every 32-bit lane
        // of `r_lo` and `r_hi` is in `0..prob_scale`; every extracted byte in
        // `b0`/`b1` is a `u8` in `0..=255 < deq_lut.len() == 256`.
        let (e_lo, e_hi) = unsafe {
            let e_lo = _mm_i32gather_epi32::<4>(lut.as_ptr().cast::<i32>(), r_lo);
            let e_hi = _mm_i32gather_epi32::<4>(lut.as_ptr().cast::<i32>(), r_hi);
            let b0 = (_mm_cvtsi128_si32(_mm_shuffle_epi8(_mm_srli_epi32::<12>(e_lo), pack4))
                as u32)
                .to_le_bytes();
            let b1 = (_mm_cvtsi128_si32(_mm_shuffle_epi8(_mm_srli_epi32::<12>(e_hi), pack4))
                as u32)
                .to_le_bytes();
            chunk[0] = *deq_lut.get_unchecked(b0[0] as usize);
            chunk[1] = *deq_lut.get_unchecked(b0[1] as usize);
            chunk[2] = *deq_lut.get_unchecked(b0[2] as usize);
            chunk[3] = *deq_lut.get_unchecked(b0[3] as usize);
            chunk[4] = *deq_lut.get_unchecked(b1[0] as usize);
            chunk[5] = *deq_lut.get_unchecked(b1[1] as usize);
            chunk[6] = *deq_lut.get_unchecked(b1[2] as usize);
            chunk[7] = *deq_lut.get_unchecked(b1[3] as usize);
            (e_lo, e_hi)
        };

        let f_lo = _mm_srli_epi32::<20>(e_lo);
        let f_hi = _mm_srli_epi32::<20>(e_hi);
        s_lo = _mm_add_epi32(
            _mm_mullo_epi32(f_lo, _mm_srli_epi32::<PROB_BITS>(s_lo)),
            _mm_and_si128(e_lo, prob_mask_vec),
        );
        s_hi = _mm_add_epi32(
            _mm_mullo_epi32(f_hi, _mm_srli_epi32::<PROB_BITS>(s_hi)),
            _mm_and_si128(e_hi, prob_mask_vec),
        );

        let n_lo = _mm_cmpeq_epi32(_mm_srli_epi32::<16>(s_lo), zero);
        let n_hi = _mm_cmpeq_epi32(_mm_srli_epi32::<16>(s_hi), zero);
        let m_lo = (_mm_movemask_ps(_mm_castsi128_ps(n_lo)) as u32) as usize;
        let m_hi = (_mm_movemask_ps(_mm_castsi128_ps(n_hi)) as u32) as usize;

        // SAFETY:
        // - The `while` guard guarantees `cur.len() >= 16`.
        // - `m_lo` and `m_hi` are 4-bit movemasks strictly in `0..16`, matching
        //   `ADVANCE_LUT_4` (len 16) and `SHUF_LUT_4.0` (len 16, 16-byte aligned).
        // - `adv_lo <= 8` and `adv_lo + adv_hi <= 16 <= cur.len()`, so `_mm_loadl_epi64`
        //   reads 8 bytes at `cur[0..8]` and `cur[adv_lo..adv_lo + 8]` (within `cur[0..16]`).
        let (w_lo, w_hi, adv_tot) = unsafe {
            let adv_lo = *ADVANCE_LUT_4.get_unchecked(m_lo) as usize;
            let adv_hi = *ADVANCE_LUT_4.get_unchecked(m_hi) as usize;
            let raw_lo = _mm_loadl_epi64(cur.as_ptr().cast::<__m128i>());
            let raw_hi = _mm_loadl_epi64(cur.as_ptr().add(adv_lo).cast::<__m128i>());
            let sh_lo =
                _mm_load_si128(SHUF_LUT_4.0.get_unchecked(m_lo).as_ptr().cast::<__m128i>());
            let sh_hi =
                _mm_load_si128(SHUF_LUT_4.0.get_unchecked(m_hi).as_ptr().cast::<__m128i>());
            (
                _mm_shuffle_epi8(raw_lo, sh_lo),
                _mm_shuffle_epi8(raw_hi, sh_hi),
                adv_lo + adv_hi,
            )
        };
        s_lo = _mm_or_si128(_mm_sllv_epi32(s_lo, _mm_and_si128(n_lo, sixteen)), w_lo);
        s_hi = _mm_or_si128(_mm_sllv_epi32(s_hi, _mm_and_si128(n_hi, sixteen)), w_hi);
        // SAFETY: `adv_tot = adv_lo + adv_hi <= 16 <= cur.len()`.
        cur = unsafe { cur.get_unchecked(adv_tot..) };
    }

    // Exact scalar tail for final `< 16` stream bytes and `< 8` trailing symbols.
    let mut states = [0u32; LANES];
    // SAFETY: `states` has 8 `u32` elements (two contiguous 16-byte halves).
    unsafe {
        _mm_storeu_si128(states.as_mut_ptr().cast::<__m128i>(), s_lo);
        _mm_storeu_si128(states.as_mut_ptr().add(4).cast::<__m128i>(), s_hi);
    }
    let prob_bits_u32 = PROB_BITS as u32;
    for chunk in chunks {
        for lane in 0..LANES {
            let st = &mut states[lane];
            let e = lut[(*st & prob_mask) as usize];
            chunk[lane] = deq_lut[((e >> 12) as u8) as usize];
            *st = (e >> 20) * (*st >> prob_bits_u32) + (e & prob_mask);
        }
        for st in &mut states {
            refill_scalar_tail(&mut cur, st)?;
        }
    }
    for (lane, out_f32) in dst[full_len..].iter_mut().enumerate() {
        let st = &mut states[lane];
        let e = lut[(*st & prob_mask) as usize];
        *out_f32 = deq_lut[((e >> 12) as u8) as usize];
        *st = (e >> 20) * (*st >> prob_bits_u32) + (e & prob_mask);
        refill_scalar_tail(&mut cur, st)?;
    }
    *s_arr = states;
    *tail = cur;
    Ok(())
}

/// Bounded growth step (`1 MiB`, multiple of `LANES = 8`) matching
/// `sub_gridpack_core::rans` so truncated adversarial streams cannot trigger
/// upfront multi-hundred-MiB allocations.
#[cfg(target_arch = "x86_64")]
const DECODE_CHUNK_CAP: usize = 1 << 20;

/// Runtime-gated explicit AVX2 8-lane `vpshufb` [`RansDecoder`] with portable fallback.
pub struct Avx2RansDecoder;

#[cfg(target_arch = "x86_64")]
impl Avx2RansDecoder {
    #[inline]
    fn decode_chunk_u8_dispatch(
        prob_bits: u32,
        lut: &[u32],
        tail: &mut &[u8],
        s: &mut [u32; LANES],
        dst: &mut [u8],
    ) -> Result<(), RansError> {
        match prob_bits {
            PROB_BITS_10 => {
                // SAFETY: Caller verified `has_avx2_fma_bmi2()`.
                unsafe { decode_chunk_u8_avx2::<10>(lut, tail, s, dst) }
            }
            PROB_BITS_12 => {
                // SAFETY: Caller verified `has_avx2_fma_bmi2()`.
                unsafe { decode_chunk_u8_avx2::<12>(lut, tail, s, dst) }
            }
            _ => Err(RansError::InvalidTable),
        }
    }

    #[inline]
    fn decode_segment_u8_checked(
        prob_bits: u32,
        lut: &[u32],
        stream: &[u8],
        start_states: [u32; LANES],
        expected_end_states: [u32; LANES],
        dst: &mut [u8],
    ) -> Result<(), RansError> {
        let mut s = start_states;
        let mut tail = stream;
        Self::decode_chunk_u8_dispatch(prob_bits, lut, &mut tail, &mut s, dst)?;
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
            Self::decode_chunk_u8_dispatch(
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
}

impl Avx2RansDecoder {
    /// Decode a Recoil interleaved rANS stream by dynamically merging its stored
    /// split points into `num_workers` independent decode segments, reusing
    /// `scratch` and `out`.
    ///
    /// For `expected_len > 1 MiB`, `out` grows in bounded 1 MiB chunks matching
    /// `sub_gridpack_core::rans` so truncated streams cannot force large upfront
    /// allocations.
    pub fn decode_with_workers_into(
        encoded: &[u8],
        expected_len: usize,
        num_workers: usize,
        scratch: &mut RansScratch,
        out: &mut Vec<u8>,
    ) -> Result<(), RansError> {
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma_bmi2() {
            match parse_rans_header(encoded, expected_len, scratch)? {
                ParsedRansHeader::Empty => {
                    out.clear();
                    return Ok(());
                }
                ParsedRansHeader::SingleSymbol(sym) => {
                    if out.len() >= expected_len {
                        out.truncate(expected_len);
                        out.fill(sym);
                    } else {
                        out.clear();
                        out.resize(expected_len, sym);
                    }
                    return Ok(());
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
                            Self::decode_segment_u8_checked(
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
                            Self::decode_segment_growing(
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
                    return Ok(());
                }
            }
        }
        sub_gridpack_core::rans::decode_rans_with_workers_into(
            encoded,
            expected_len,
            num_workers,
            scratch,
            out,
        )
    }
}

impl RansDecoder for Avx2RansDecoder {
    #[inline]
    fn decode_u8_into_slice(
        encoded: &[u8],
        out: &mut [u8],
        scratch: &mut RansScratch,
    ) -> Result<(), RansError> {
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma_bmi2() {
            return match parse_rans_header(encoded, out.len(), scratch)? {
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
                } => Self::decode_segment_u8_checked(
                    prob_bits,
                    lut,
                    stream,
                    splits[0].1,
                    [RANS_L; LANES],
                    out,
                ),
            };
        }
        ScalarRansDecoder::decode_u8_into_slice(encoded, out, scratch)
    }

    #[inline]
    fn decode_dequant_f32_into_slice(
        encoded: &[u8],
        deq_lut: &[f32; 256],
        out: &mut [f32],
        scratch: &mut RansScratch,
    ) -> Result<(), RansError> {
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma_bmi2() {
            return match parse_rans_header(encoded, out.len(), scratch)? {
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
                    match prob_bits {
                        PROB_BITS_10 => {
                            // SAFETY: `has_avx2_fma_bmi2()` verified runtime AVX2+FMA+BMI1+BMI2.
                            unsafe {
                                decode_chunk_dequant_f32_avx2::<10>(
                                    lut, deq_lut, &mut tail, &mut s, out,
                                )?
                            }
                        }
                        PROB_BITS_12 => {
                            // SAFETY: `has_avx2_fma_bmi2()` verified runtime AVX2+FMA+BMI1+BMI2.
                            unsafe {
                                decode_chunk_dequant_f32_avx2::<12>(
                                    lut, deq_lut, &mut tail, &mut s, out,
                                )?
                            }
                        }
                        _ => return Err(RansError::InvalidTable),
                    }
                    if !tail.is_empty() || s != [RANS_L; LANES] {
                        return Err(RansError::CorruptStream);
                    }
                    Ok(())
                }
            };
        }
        ScalarRansDecoder::decode_dequant_f32_into_slice(encoded, deq_lut, out, scratch)
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod table_tests {
    use super::*;

    #[test]
    fn shuffle_and_advance_tables_satisfy_bounds_and_order() {
        for mask in 0usize..16 {
            let expected_adv = (mask.count_ones() as u8) * 2;
            assert_eq!(ADVANCE_LUT_4[mask], expected_adv);
            assert!(expected_adv <= 8);

            let row = SHUF_LUT_4.0[mask];
            let mut next_src = 0u8;
            for lane in 0..4 {
                let base = lane * 4;
                if (mask & (1 << lane)) != 0 {
                    assert_eq!(row[base], next_src);
                    assert_eq!(row[base + 1], next_src + 1);
                    assert_eq!(row[base + 2], 0x80);
                    assert_eq!(row[base + 3], 0x80);
                    next_src += 2;
                } else {
                    assert_eq!(&row[base..base + 4], &[0x80, 0x80, 0x80, 0x80]);
                }
            }
            assert_eq!(next_src, expected_adv);
        }
    }

    #[test]
    fn rejects_short_lut_without_out_of_bounds_gather() {
        if !has_avx2_fma_bmi2() {
            return;
        }
        let short_lut = [0u32; 512];
        let deq_lut = [0.0f32; 256];
        let mut s = [RANS_L; LANES];
        let mut tail: &[u8] = &[0u8; 32];
        let mut out_u8 = [0u8; 16];
        let mut out_f32 = [0.0f32; 16];
        // SAFETY: `has_avx2_fma_bmi2()` verified runtime AVX2+FMA+BMI1+BMI2.
        unsafe {
            assert_eq!(
                decode_chunk_u8_avx2::<10>(&short_lut, &mut tail, &mut s, &mut out_u8),
                Err(RansError::InvalidTable)
            );
            assert_eq!(
                decode_chunk_u8_avx2::<12>(&short_lut, &mut tail, &mut s, &mut out_u8),
                Err(RansError::InvalidTable)
            );
            assert_eq!(
                decode_chunk_dequant_f32_avx2::<10>(
                    &short_lut,
                    &deq_lut,
                    &mut tail,
                    &mut s,
                    &mut out_f32
                ),
                Err(RansError::InvalidTable)
            );
            assert_eq!(
                decode_chunk_dequant_f32_avx2::<12>(
                    &short_lut,
                    &deq_lut,
                    &mut tail,
                    &mut s,
                    &mut out_f32
                ),
                Err(RansError::InvalidTable)
            );
        }
    }
}
