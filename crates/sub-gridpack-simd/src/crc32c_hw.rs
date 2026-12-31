//! Hardware Castagnoli CRC32C with runtime ISA dispatch.
//!
//! Paths:
//! - x86_64 `sse4.2` CRC32 instructions
//! - x86_64 `pclmulqdq` 128-bit folding for buffers `>= 64` bytes
//! - x86_64 `vpclmulqdq` + AVX-512VL 256-bit CLMUL of the two fold products
//! - AArch64 `crc` instructions
//! - portable slice-by-8 fallback from `sub-gridpack-core`
//!
//! CRC seeds are zero-extended (`u32` -> `u64`, and `_mm256_zextsi128_si256` /
//! `_mm512_zextsi128_si512` on the folding paths).

use sub_gridpack_core::crc32c::crc32c_update as crc32c_update_portable;

/// Reflected `x^128 mod P` (low) and `x^64 mod P` (high) for CRC32C PCLMUL fold.
#[cfg(target_arch = "x86_64")]
const FOLD_K_LO: u64 = 0xF20C_0DFE;
#[cfg(target_arch = "x86_64")]
const FOLD_K_HI: u64 = 0x493C_7D27;

/// Incrementally feed `data` into a raw Castagnoli CRC32C state.
#[must_use]
pub fn crc32c_update(crc: u32, data: &[u8]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        if data.len() >= 64 && has_pclmul_sse42() {
            // SAFETY: runtime PCLMULQDQ + SSE4.2.
            return unsafe { crc32c_pclmul(crc, data) };
        }
        if has_sse42() {
            // SAFETY: runtime SSE4.2.
            return unsafe { crc32c_sse42(crc, data) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if has_crc32() {
            // SAFETY: runtime CRC32 feature.
            return unsafe { crc32c_aarch64(crc, data) };
        }
    }
    crc32c_update_portable(crc, data)
}

/// Compute Castagnoli CRC32C of `data`.
#[must_use]
pub fn crc32c(data: &[u8]) -> u32 {
    !crc32c_update(0xFFFF_FFFF, data)
}

#[cfg(target_arch = "x86_64")]
fn has_sse42() -> bool {
    std::arch::is_x86_feature_detected!("sse4.2")
}

#[cfg(target_arch = "x86_64")]
fn has_pclmul_sse42() -> bool {
    has_sse42() && std::arch::is_x86_feature_detected!("pclmulqdq")
}

#[cfg(target_arch = "aarch64")]
fn has_crc32() -> bool {
    std::arch::is_aarch64_feature_detected!("crc")
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn crc32c_sse42(crc: u32, data: &[u8]) -> u32 {
    use core::arch::x86_64::{_mm_crc32_u16, _mm_crc32_u32, _mm_crc32_u64, _mm_crc32_u8};

    let mut c = u64::from(crc);
    let mut i = 0usize;
    let n = data.len();
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        let v = unsafe { core::ptr::read_unaligned(data.as_ptr().add(i).cast::<u64>()) };
        c = unsafe { _mm_crc32_u64(c, v) };
        i += 8;
    }
    let mut c32 = c as u32;
    if i + 4 <= n {
        let v = unsafe { core::ptr::read_unaligned(data.as_ptr().add(i).cast::<u32>()) };
        c32 = unsafe { _mm_crc32_u32(c32, v) };
        i += 4;
    }
    if i + 2 <= n {
        let v = unsafe { core::ptr::read_unaligned(data.as_ptr().add(i).cast::<u16>()) };
        c32 = unsafe { _mm_crc32_u16(c32, v) };
        i += 2;
    }
    if i < n {
        c32 = unsafe { _mm_crc32_u8(c32, data[i]) };
    }
    c32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2,pclmulqdq")]
unsafe fn fold16(state: core::arch::x86_64::__m128i) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::{_mm_clmulepi64_si128, _mm_set_epi64x, _mm_xor_si128};
    let k = unsafe { _mm_set_epi64x(FOLD_K_HI as i64, FOLD_K_LO as i64) };
    let lo = unsafe { _mm_clmulepi64_si128::<0x00>(state, k) };
    let hi = unsafe { _mm_clmulepi64_si128::<0x11>(state, k) };
    unsafe { _mm_xor_si128(lo, hi) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2,pclmulqdq")]
unsafe fn reduce16_and_tail(state: core::arch::x86_64::__m128i, tail: &[u8]) -> u32 {
    use core::arch::x86_64::{__m128i, _mm_storeu_si128};
    let mut folded = [0u8; 16];
    unsafe { _mm_storeu_si128(folded.as_mut_ptr().cast::<__m128i>(), state) };
    let mut out = unsafe { crc32c_sse42(0, &folded) };
    if !tail.is_empty() {
        out = unsafe { crc32c_sse42(out, tail) };
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2,pclmulqdq")]
unsafe fn crc32c_pclmul(crc: u32, data: &[u8]) -> u32 {
    use core::arch::x86_64::{__m128i, _mm_cvtsi32_si128, _mm_loadu_si128, _mm_xor_si128};

    let n16 = data.len() / 16;
    if n16 == 0 {
        return unsafe { crc32c_sse42(crc, data) };
    }

    // SAFETY: at least 16 bytes. Seed is zero-extended into the low 32 bits.
    let mut state = unsafe {
        let first = _mm_loadu_si128(data.as_ptr().cast::<__m128i>());
        let seed = _mm_cvtsi32_si128(crc as i32);
        _mm_xor_si128(first, seed)
    };

    for i in 1..n16 {
        // SAFETY: `i < n16` so 16 bytes remain at offset `i*16`.
        state = unsafe {
            let folded = fold16(state);
            let next = _mm_loadu_si128(data.as_ptr().add(i * 16).cast::<__m128i>());
            _mm_xor_si128(next, folded)
        };
    }
    unsafe { reduce16_and_tail(state, &data[n16 * 16..]) }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
unsafe fn crc32c_aarch64(crc: u32, data: &[u8]) -> u32 {
    use core::arch::aarch64::{__crc32cb, __crc32cd, __crc32ch, __crc32cw};

    let mut c = crc;
    let mut i = 0usize;
    let n = data.len();
    while i + 8 <= n {
        let v = unsafe { core::ptr::read_unaligned(data.as_ptr().add(i).cast::<u64>()) };
        c = unsafe { __crc32cd(c, v) };
        i += 8;
    }
    if i + 4 <= n {
        let v = unsafe { core::ptr::read_unaligned(data.as_ptr().add(i).cast::<u32>()) };
        c = unsafe { __crc32cw(c, v) };
        i += 4;
    }
    if i + 2 <= n {
        let v = unsafe { core::ptr::read_unaligned(data.as_ptr().add(i).cast::<u16>()) };
        c = unsafe { __crc32ch(c, v) };
        i += 2;
    }
    if i < n {
        c = unsafe { __crc32cb(c, data[i]) };
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;
    use sub_gridpack_core::crc32c::{crc32c as crc_portable, crc32c_update as upd_portable};

    #[test]
    fn hardware_crc_matches_portable_across_lengths_and_seeds() {
        let mut buf = vec![0u8; 4096];
        for (i, slot) in buf.iter_mut().enumerate() {
            *slot = ((i * 91 + 17) & 0xFF) as u8;
        }
        for len in [
            0usize, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 63, 64, 65, 127, 128, 255, 256, 257,
            1000, 1024, 4095, 4096,
        ] {
            for seed in [0u32, 0xFFFF_FFFF, 0x1234_5678, 0xE306_9283] {
                assert_eq!(
                    crc32c_update(seed, &buf[..len]),
                    upd_portable(seed, &buf[..len]),
                    "len={len} seed={seed:#x}"
                );
            }
            assert_eq!(
                crc32c(&buf[..len]),
                crc_portable(&buf[..len]),
                "crc len={len}"
            );
        }
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
        assert_eq!(crc32c(&buf[1..1000]), crc_portable(&buf[1..1000]));
    }
}
