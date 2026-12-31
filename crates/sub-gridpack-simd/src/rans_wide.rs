//! Wide SIMD rANS decode helpers for AArch64 NEON, with scalar fallback.
//!
//! LUT gathers stay scalar (NEON has no `vpgatherdd`). State update, symbol
//! extract, and refill compares run 4 lanes at a time. The bitstream and final
//! states match the portable 8-lane decoder exactly.
//!
//! Non-AVX2 x86-64 and WASM (baseline and SIMD128) keep [`ScalarRansDecoder`]:
//! emulated 4-lane gathers lose to the portable scalar kernel on those targets.

#[cfg(any(test, not(target_arch = "aarch64")))]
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
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON is mandatory on aarch64.
            unsafe { decode_chunk_u8_neon(prob_bits, lut, tail, s, dst) }
        }
        #[cfg(not(target_arch = "aarch64"))]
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
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON is mandatory on aarch64.
            unsafe { decode_chunk_f32_neon(prob_bits, lut, deq_lut, tail, s, dst) }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            decode_chunk_f32_scalar(prob_bits, lut, deq_lut, tail, s, dst)
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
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

#[cfg(not(target_arch = "aarch64"))]
fn decode_chunk_f32_scalar(
    prob_bits: u32,
    lut: &[u32],
    deq_lut: &[f32; 256],
    tail: &mut &[u8],
    s: &mut [u32; LANES],
    dst: &mut [f32],
) -> Result<(), RansError> {
    let mask = if prob_bits == 10 { 1023u32 } else { 4095u32 };
    let mut chunks = dst.chunks_exact_mut(LANES);
    for chunk in chunks.by_ref() {
        for lane in 0..LANES {
            let st = &mut s[lane];
            let e = lut[(*st & mask) as usize];
            chunk[lane] = deq_lut[((e >> 12) as u8) as usize];
            *st = (e >> 20) * (*st >> prob_bits) + (e & mask);
        }
        for st in s.iter_mut() {
            refill_one(tail, st)?;
        }
    }
    let rem = chunks.into_remainder();
    for (lane, out_val) in rem.iter_mut().enumerate() {
        let st = &mut s[lane];
        let e = lut[(*st & mask) as usize];
        *out_val = deq_lut[((e >> 12) as u8) as usize];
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

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn gather8(lut: &[u32], s: &[u32; LANES], mask: u32) -> Result<[u32; LANES], RansError> {
    let mut e = [0u32; LANES];
    for lane in 0..LANES {
        let idx = (s[lane] & mask) as usize;
        e[lane] = *lut.get(idx).ok_or(RansError::InvalidTable)?;
    }
    Ok(e)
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
    use core::arch::aarch64::{vaddq_u32, vandq_u32, vld1q_u32, vmulq_u32, vshrq_n_u32, vst1q_u32};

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
unsafe fn decode_chunk_f32_neon(
    prob_bits: u32,
    lut: &[u32],
    deq_lut: &[f32; 256],
    tail: &mut &[u8],
    s: &mut [u32; LANES],
    dst: &mut [f32],
) -> Result<(), RansError> {
    use core::arch::aarch64::{vaddq_u32, vandq_u32, vld1q_u32, vmulq_u32, vshrq_n_u32, vst1q_u32};

    let mask = if prob_bits == 10 { 1023u32 } else { 4095u32 };
    if lut.len() < (mask as usize + 1) {
        return Err(RansError::InvalidTable);
    }
    let mut chunks = dst.chunks_exact_mut(LANES);
    for chunk in chunks.by_ref() {
        let e = gather8(lut, s, mask)?;
        for lane in 0..LANES {
            chunk[lane] = deq_lut[((e[lane] >> 12) as u8) as usize];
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
            }
        }
        for st in s.iter_mut() {
            refill_one(tail, st)?;
        }
    }
    let rem = chunks.into_remainder();
    for (lane, out_val) in rem.iter_mut().enumerate() {
        let st = &mut s[lane];
        let e = *lut
            .get((*st & mask) as usize)
            .ok_or(RansError::InvalidTable)?;
        *out_val = deq_lut[((e >> 12) as u8) as usize];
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

/// Prefer AVX2 when present, otherwise AArch64 NEON wide decode, otherwise scalar.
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
        ScalarRansDecoder::decode_u8_into_slice(encoded, out, scratch)
    }
    #[cfg(target_arch = "aarch64")]
    {
        WideRansDecoder::decode_u8_into_slice(encoded, out, scratch)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        ScalarRansDecoder::decode_u8_into_slice(encoded, out, scratch)
    }
}

/// Prefer AVX2 fused dequant when present, otherwise AArch64 NEON fused decode,
/// otherwise the portable scalar fused decoder.
pub fn decode_f32_dispatch(
    encoded: &[u8],
    deq_lut: &[f32; 256],
    out: &mut [f32],
    scratch: &mut RansScratch,
) -> Result<(), RansError> {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::has_avx2_fma_bmi2() {
            return crate::Avx2RansDecoder::decode_dequant_f32_into_slice(
                encoded, deq_lut, out, scratch,
            );
        }
        ScalarRansDecoder::decode_dequant_f32_into_slice(encoded, deq_lut, out, scratch)
    }
    #[cfg(target_arch = "aarch64")]
    {
        WideRansDecoder::decode_dequant_f32_into_slice(encoded, deq_lut, out, scratch)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        ScalarRansDecoder::decode_dequant_f32_into_slice(encoded, deq_lut, out, scratch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sub_gridpack_core::rans::{decode_rans as core_decode_rans, encode_rans};

    #[test]
    fn wide_rans_matches_scalar_u8_and_fused_f32() {
        let mut deq_lut = [0.0f32; 256];
        for (i, slot) in deq_lut.iter_mut().enumerate() {
            *slot = ((i as i32) - 128) as f32 * 0.00192f32;
        }
        let mut scratch_wide = RansScratch::new();
        let mut scratch_scalar = RansScratch::new();
        for len in [1usize, 7, 8, 9, 63, 64, 513, 4096] {
            let mut data = vec![0u8; len];
            for (i, slot) in data.iter_mut().enumerate() {
                *slot = ((i * 17 + 3) & 0xFF) as u8;
            }
            let enc = encode_rans(&data, 0).unwrap();
            let mut wide_u8 = vec![0u8; len];
            let mut scalar_u8 = vec![0u8; len];
            WideRansDecoder::decode_u8_into_slice(&enc, &mut wide_u8, &mut scratch_wide).unwrap();
            ScalarRansDecoder::decode_u8_into_slice(&enc, &mut scalar_u8, &mut scratch_scalar)
                .unwrap();
            assert_eq!(wide_u8, scalar_u8, "u8 len={len}");
            assert_eq!(wide_u8, core_decode_rans(&enc, len).unwrap());

            let mut wide_f32 = vec![0.0f32; len];
            let mut scalar_f32 = vec![0.0f32; len];
            WideRansDecoder::decode_dequant_f32_into_slice(
                &enc,
                &deq_lut,
                &mut wide_f32,
                &mut scratch_wide,
            )
            .unwrap();
            ScalarRansDecoder::decode_dequant_f32_into_slice(
                &enc,
                &deq_lut,
                &mut scalar_f32,
                &mut scratch_scalar,
            )
            .unwrap();
            for i in 0..len {
                assert_eq!(
                    wide_f32[i].to_bits(),
                    scalar_f32[i].to_bits(),
                    "f32 len={len} i={i}"
                );
            }
        }
    }
}
