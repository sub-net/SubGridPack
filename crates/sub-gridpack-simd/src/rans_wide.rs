//! Wide SIMD rANS decode helpers for SSE2/SSE4.1, AArch64 NEON, and WASM SIMD128.
//!
//! LUT gathers stay scalar (those ISAs have no `vpgatherdd`). State update,
//! symbol extract, and refill compares run 4 lanes at a time. The bitstream
//! and final states match the portable 8-lane decoder exactly.

#[cfg(not(any(
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
use sub_gridpack_core::dispatch::ScalarRansDecoder;
use sub_gridpack_core::dispatch::{
    parse_rans_header, ParsedRansHeader, RansDecoder, RansError, RansScratch,
};
use sub_gridpack_core::dispatch::{LANES, RANS_L};

/// Runtime-dispatched wide-SIMD [`RansDecoder`] with portable fallback.
pub struct WideRansDecoder;

impl WideRansDecoder {
    fn decode_chunk_u8(
        prob_bits: u32,
        lut: &[u32],
        tail: &mut &[u8],
        s: &mut [u32; LANES],
        dst: &mut [u8],
    ) -> Result<(), RansError> {
        #[cfg(target_arch = "x86_64")]
        {
            if has_sse41() {
                // SAFETY: runtime SSE4.1 (implies SSE2).
                return unsafe { decode_chunk_u8_sse41(prob_bits, lut, tail, s, dst) };
            }
            if has_sse2() {
                // SAFETY: runtime SSE2 (baseline on x86_64, still checked).
                return unsafe { decode_chunk_u8_sse2(prob_bits, lut, tail, s, dst) };
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON is mandatory on aarch64.
            unsafe { decode_chunk_u8_neon(prob_bits, lut, tail, s, dst) }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            decode_chunk_u8_wasm(prob_bits, lut, tail, s, dst)
        }
        #[cfg(not(any(
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        {
            decode_chunk_u8_scalar(prob_bits, lut, tail, s, dst)
        }
    }

    fn decode_chunk_f32(
        prob_bits: u32,
        lut: &[u32],
        deq_lut: &[f32; 256],
        tail: &mut &[u8],
        s: &mut [u32; LANES],
        dst: &mut [f32],
    ) -> Result<(), RansError> {
        let mut tmp = [0u8; 8];
        let full = dst.len() & !7;
        let mut i = 0usize;
        while i < full {
            Self::decode_chunk_u8(prob_bits, lut, tail, s, &mut tmp)?;
            for lane in 0..8 {
                dst[i + lane] = deq_lut[tmp[lane] as usize];
            }
            i += 8;
        }
        if i < dst.len() {
            let mut rest = vec![0u8; dst.len() - i];
            // Decode remaining symbols with the same state machine via scalar tail
            // by running the u8 path into a scratch then mapping. The u8 path
            // expects to consume the rest of the stream for `rest.len()` symbols
            // only if we pass the remaining slice. Do that.
            Self::decode_chunk_u8(prob_bits, lut, tail, s, &mut rest)?;
            for (k, &sym) in rest.iter().enumerate() {
                dst[i + k] = deq_lut[sym as usize];
            }
        }
        Ok(())
    }
}

#[cfg_attr(
    any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ),
    allow(dead_code)
)]
fn decode_chunk_u8_scalar(
    prob_bits: u32,
    lut: &[u32],
    tail: &mut &[u8],
    s: &mut [u32; LANES],
    dst: &mut [u8],
) -> Result<(), RansError> {
    let mask = if prob_bits == 10 { 1023u32 } else { 4095u32 };
    let mut chunks = dst.chunks_exact_mut(LANES);
    for chunk in chunks.by_ref() {
        for lane in 0..LANES {
            let st = &mut s[lane];
            let e = lut[(*st & mask) as usize];
            chunk[lane] = (e >> 12) as u8;
            *st = (e >> 20) * (*st >> prob_bits) + (e & mask);
        }
        for st in s.iter_mut() {
            refill_one(tail, st)?;
        }
    }
    let rem = chunks.into_remainder();
    for (lane, out_byte) in rem.iter_mut().enumerate() {
        let st = &mut s[lane];
        let e = lut[(*st & mask) as usize];
        *out_byte = (e >> 12) as u8;
        *st = (e >> 20) * (*st >> prob_bits) + (e & mask);
        refill_one(tail, st)?;
    }
    Ok(())
}

#[inline(always)]
fn refill_one(tail: &mut &[u8], s: &mut u32) -> Result<(), RansError> {
    if *s < RANS_L {
        let pair = tail.first_chunk::<2>().ok_or(RansError::TruncatedStream)?;
        *s = (*s << 16) | u32::from(u16::from_le_bytes(*pair));
        *tail = &tail[2..];
    }
    Ok(())
}

#[inline(always)]
fn gather8(lut: &[u32], s: &[u32; LANES], mask: u32) -> Result<[u32; LANES], RansError> {
    let mut e = [0u32; LANES];
    for lane in 0..LANES {
        let idx = (s[lane] & mask) as usize;
        e[lane] = *lut.get(idx).ok_or(RansError::InvalidTable)?;
    }
    Ok(e)
}

#[cfg(target_arch = "x86_64")]
fn has_sse2() -> bool {
    std::arch::is_x86_feature_detected!("sse2")
}

#[cfg(target_arch = "x86_64")]
fn has_sse41() -> bool {
    std::arch::is_x86_feature_detected!("sse4.1")
}

/// SSE2 4-lane 32-bit multiply using `_mm_mul_epu32` on even and odd lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn mullo_epu32(
    a: core::arch::x86_64::__m128i,
    b: core::arch::x86_64::__m128i,
) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::{
        _mm_and_si128, _mm_mul_epu32, _mm_or_si128, _mm_set1_epi32, _mm_shuffle_epi32,
        _mm_slli_si128,
    };
    unsafe {
        let even = _mm_mul_epu32(a, b);
        let a_odd = _mm_srli_epi32_shuffle(a);
        let b_odd = _mm_srli_epi32_shuffle(b);
        let odd = _mm_mul_epu32(a_odd, b_odd);
        let even_lo = _mm_and_si128(even, _mm_set1_epi32(0xFFFF_FFFFu32 as i32));
        let odd_lo = _mm_slli_si128::<4>(_mm_and_si128(odd, _mm_set1_epi32(0xFFFF_FFFFu32 as i32)));
        let _ = _mm_shuffle_epi32::<0>(even);
        _mm_or_si128(even_lo, odd_lo)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn _mm_srli_epi32_shuffle(v: core::arch::x86_64::__m128i) -> core::arch::x86_64::__m128i {
    unsafe { core::arch::x86_64::_mm_srli_si128::<4>(v) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn decode_chunk_u8_sse2(
    prob_bits: u32,
    lut: &[u32],
    tail: &mut &[u8],
    s: &mut [u32; LANES],
    dst: &mut [u8],
) -> Result<(), RansError> {
    unsafe { decode_chunk_u8_sse_impl(prob_bits, lut, tail, s, dst) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn decode_chunk_u8_sse41(
    prob_bits: u32,
    lut: &[u32],
    tail: &mut &[u8],
    s: &mut [u32; LANES],
    dst: &mut [u8],
) -> Result<(), RansError> {
    unsafe { decode_chunk_u8_sse_impl(prob_bits, lut, tail, s, dst) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn decode_chunk_u8_sse_impl(
    prob_bits: u32,
    lut: &[u32],
    tail: &mut &[u8],
    s: &mut [u32; LANES],
    dst: &mut [u8],
) -> Result<(), RansError> {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi32, _mm_and_si128, _mm_loadu_si128, _mm_set1_epi32, _mm_srli_epi32,
        _mm_storeu_si128,
    };

    let mask = if prob_bits == 10 { 1023u32 } else { 4095u32 };
    if lut.len() < (mask as usize + 1) {
        return Err(RansError::InvalidTable);
    }
    let mask_v = unsafe { _mm_set1_epi32(mask as i32) };
    let mut chunks = dst.chunks_exact_mut(LANES);
    for chunk in chunks.by_ref() {
        let e = gather8(lut, s, mask)?;
        for lane in 0..LANES {
            chunk[lane] = (e[lane] >> 12) as u8;
        }
        for half in 0..2 {
            let base = half * 4;
            unsafe {
                let sv = _mm_loadu_si128(s.as_ptr().add(base).cast::<__m128i>());
                let ev = _mm_loadu_si128(e.as_ptr().add(base).cast::<__m128i>());
                let freq = _mm_srli_epi32::<20>(ev);
                let shifted = if prob_bits == 10 {
                    _mm_srli_epi32::<10>(sv)
                } else {
                    _mm_srli_epi32::<12>(sv)
                };
                let prod = mullo_epu32(freq, shifted);
                let bias = _mm_and_si128(ev, mask_v);
                let next = _mm_add_epi32(prod, bias);
                _mm_storeu_si128(s.as_mut_ptr().add(base).cast::<__m128i>(), next);
            }
        }
        for st in s.iter_mut() {
            refill_one(tail, st)?;
        }
    }
    let rem = chunks.into_remainder();
    for (lane, out_byte) in rem.iter_mut().enumerate() {
        let st = &mut s[lane];
        let e = *lut
            .get((*st & mask) as usize)
            .ok_or(RansError::InvalidTable)?;
        *out_byte = (e >> 12) as u8;
        *st = (e >> 20) * (*st >> prob_bits) + (e & mask);
        refill_one(tail, st)?;
    }
    Ok(())
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn decode_chunk_u8_neon(
    prob_bits: u32,
    lut: &[u32],
    tail: &mut &[u8],
    s: &mut [u32; LANES],
    dst: &mut [u8],
) -> Result<(), RansError> {
    use core::arch::aarch64::{
        vaddq_u32, vandq_u32, vld1q_u32, vmulq_u32, vshlq_n_u32, vshrq_n_u32, vst1q_u32,
    };

    let mask = if prob_bits == 10 { 1023u32 } else { 4095u32 };
    if lut.len() < (mask as usize + 1) {
        return Err(RansError::InvalidTable);
    }
    let mut chunks = dst.chunks_exact_mut(LANES);
    for chunk in chunks.by_ref() {
        let e = gather8(lut, s, mask)?;
        for lane in 0..LANES {
            chunk[lane] = (e[lane] >> 12) as u8;
        }
        for half in 0..2 {
            let base = half * 4;
            unsafe {
                let sv = vld1q_u32(s.as_ptr().add(base));
                let ev = vld1q_u32(e.as_ptr().add(base));
                let freq = vshrq_n_u32::<20>(ev);
                let shifted = if prob_bits == 10 {
                    vshrq_n_u32::<10>(sv)
                } else {
                    vshrq_n_u32::<12>(sv)
                };
                let prod = vmulq_u32(freq, shifted);
                let bias = vandq_u32(ev, core::arch::aarch64::vdupq_n_u32(mask));
                let next = vaddq_u32(prod, bias);
                vst1q_u32(s.as_mut_ptr().add(base), next);
                let _ = vshlq_n_u32::<16>;
            }
        }
        for st in s.iter_mut() {
            refill_one(tail, st)?;
        }
    }
    let rem = chunks.into_remainder();
    for (lane, out_byte) in rem.iter_mut().enumerate() {
        let st = &mut s[lane];
        let e = *lut
            .get((*st & mask) as usize)
            .ok_or(RansError::InvalidTable)?;
        *out_byte = (e >> 12) as u8;
        *st = (e >> 20) * (*st >> prob_bits) + (e & mask);
        refill_one(tail, st)?;
    }
    Ok(())
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn decode_chunk_u8_wasm(
    prob_bits: u32,
    lut: &[u32],
    tail: &mut &[u8],
    s: &mut [u32; LANES],
    dst: &mut [u8],
) -> Result<(), RansError> {
    use core::arch::wasm32::{
        u32x4_add, u32x4_extract_lane, u32x4_mul, u32x4_shr, v128_and, v128_load,
    };

    let mask = if prob_bits == 10 { 1023u32 } else { 4095u32 };
    if lut.len() < (mask as usize + 1) {
        return Err(RansError::InvalidTable);
    }
    let mut chunks = dst.chunks_exact_mut(LANES);
    for chunk in chunks.by_ref() {
        let e = gather8(lut, s, mask)?;
        for lane in 0..LANES {
            chunk[lane] = (e[lane] >> 12) as u8;
        }
        for half in 0..2 {
            let base = half * 4;
            unsafe {
                let sv = v128_load(s.as_ptr().add(base).cast());
                let ev = v128_load(e.as_ptr().add(base).cast());
                let freq = u32x4_shr(ev, 20);
                let shifted = u32x4_shr(sv, prob_bits);
                let prod = u32x4_mul(freq, shifted);
                let maskv = core::arch::wasm32::u32x4_splat(mask);
                let bias = v128_and(ev, maskv);
                let next = u32x4_add(prod, bias);
                s[base] = u32x4_extract_lane::<0>(next);
                s[base + 1] = u32x4_extract_lane::<1>(next);
                s[base + 2] = u32x4_extract_lane::<2>(next);
                s[base + 3] = u32x4_extract_lane::<3>(next);
            }
        }
        for st in s.iter_mut() {
            refill_one(tail, st)?;
        }
    }
    let rem = chunks.into_remainder();
    for (lane, out_byte) in rem.iter_mut().enumerate() {
        let st = &mut s[lane];
        let e = *lut
            .get((*st & mask) as usize)
            .ok_or(RansError::InvalidTable)?;
        *out_byte = (e >> 12) as u8;
        *st = (e >> 20) * (*st >> prob_bits) + (e & mask);
        refill_one(tail, st)?;
    }
    Ok(())
}

fn decode_segment(
    encoded_header_prob: u32,
    lut: &[u32],
    stream: &[u8],
    start: [u32; LANES],
    expected_end: [u32; LANES],
    dst: &mut [u8],
) -> Result<(), RansError> {
    let mut s = start;
    let mut tail = stream;
    WideRansDecoder::decode_chunk_u8(encoded_header_prob, lut, &mut tail, &mut s, dst)?;
    if !tail.is_empty() || s != expected_end {
        return Err(RansError::CorruptStream);
    }
    Ok(())
}

impl RansDecoder for WideRansDecoder {
    fn decode_u8_into_slice(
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
            } => decode_segment(prob_bits, lut, stream, splits[0].1, [RANS_L; LANES], out),
        }
    }

    fn decode_dequant_f32_into_slice(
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
                WideRansDecoder::decode_chunk_f32(prob_bits, lut, deq_lut, &mut tail, &mut s, out)?;
                if !tail.is_empty() || s != [RANS_L; LANES] {
                    return Err(RansError::CorruptStream);
                }
                Ok(())
            }
        }
    }
}

/// Prefer AVX2 when present, otherwise the wide-SIMD decoder, otherwise scalar.
pub fn decode_u8_dispatch(
    encoded: &[u8],
    out: &mut [u8],
    scratch: &mut RansScratch,
) -> Result<(), RansError> {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::has_avx2_fma_bmi2() {
            return crate::Avx2RansDecoder::decode_u8_into_slice(encoded, out, scratch);
        }
        if has_sse2() {
            return WideRansDecoder::decode_u8_into_slice(encoded, out, scratch);
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        WideRansDecoder::decode_u8_into_slice(encoded, out, scratch)
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        WideRansDecoder::decode_u8_into_slice(encoded, out, scratch)
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        ScalarRansDecoder::decode_u8_into_slice(encoded, out, scratch)
    }
    #[cfg(target_arch = "x86_64")]
    {
        ScalarRansDecoder::decode_u8_into_slice(encoded, out, scratch)
    }
}
