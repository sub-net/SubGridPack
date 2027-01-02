//! Explicit SIMD cubic-spline prediction and I-frame quantization.
//!
//! All kernels match the scalar STZ arithmetic exactly: separate mul/add, no FMA
//! contraction, and the same `(-a + 9*b + 9*c - d) * 0.0625` association.

/// Interior 1D cubic stencil for `n` compact samples.
///
/// `src` must hold at least `n + 3` values. Writes `n` predictions.
pub fn cubic_interior(src: &[f32], dst: &mut [f32], n: usize) {
    assert!(src.len() >= n + 3);
    assert!(dst.len() >= n);
    #[cfg(target_arch = "x86_64")]
    {
        if crate::has_avx2_fma_bmi2() && n >= 8 {
            // SAFETY: runtime AVX2.
            unsafe { cubic_interior_avx2(src, dst, n) };
            return;
        }
        if has_sse2() && n >= 4 {
            // SAFETY: runtime SSE2.
            unsafe { cubic_interior_sse2(src, dst, n) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if n >= 4 {
            // SAFETY: NEON is mandatory on aarch64.
            unsafe { cubic_interior_neon(src, dst, n) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if n >= 4 {
            cubic_interior_wasm(src, dst, n);
            return;
        }
    }
    cubic_interior_scalar(src, dst, n);
}

fn cubic_interior_scalar(src: &[f32], dst: &mut [f32], n: usize) {
    for i in 0..n {
        dst[i] = (-src[i] + 9.0 * src[i + 1] + 9.0 * src[i + 2] - src[i + 3]) * 0.0625;
    }
}

#[cfg(target_arch = "x86_64")]
fn has_sse2() -> bool {
    std::arch::is_x86_feature_detected!("sse2")
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn cubic_interior_avx2(src: &[f32], dst: &mut [f32], n: usize) {
    use core::arch::x86_64::{
        _mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps,
        _mm256_sub_ps, _mm256_xor_ps,
    };
    let nine = unsafe { _mm256_set1_ps(9.0) };
    let scale = unsafe { _mm256_set1_ps(0.0625) };
    let sign = unsafe { _mm256_set1_ps(-0.0) };
    let mut i = 0usize;
    while i + 8 <= n {
        unsafe {
            let a = _mm256_loadu_ps(src.as_ptr().add(i));
            let b = _mm256_loadu_ps(src.as_ptr().add(i + 1));
            let c = _mm256_loadu_ps(src.as_ptr().add(i + 2));
            let d = _mm256_loadu_ps(src.as_ptr().add(i + 3));
            // Match scalar association: (-a + 9*b + 9*c - d) * 0.0625
            // Sign-bit XOR keeps IEEE-754 `-0.0`; `0.0 - a` would flush it to `+0.0`.
            let p = _mm256_mul_ps(
                _mm256_sub_ps(
                    _mm256_add_ps(
                        _mm256_add_ps(_mm256_xor_ps(a, sign), _mm256_mul_ps(nine, b)),
                        _mm256_mul_ps(nine, c),
                    ),
                    d,
                ),
                scale,
            );
            _mm256_storeu_ps(dst.as_mut_ptr().add(i), p);
        }
        i += 8;
    }
    cubic_interior_scalar(&src[i..], &mut dst[i..], n - i);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn cubic_interior_sse2(src: &[f32], dst: &mut [f32], n: usize) {
    use core::arch::x86_64::{
        _mm_add_ps, _mm_loadu_ps, _mm_mul_ps, _mm_set1_ps, _mm_storeu_ps, _mm_sub_ps, _mm_xor_ps,
    };
    let nine = unsafe { _mm_set1_ps(9.0) };
    let scale = unsafe { _mm_set1_ps(0.0625) };
    let sign = unsafe { _mm_set1_ps(-0.0) };
    let mut i = 0usize;
    while i + 4 <= n {
        unsafe {
            let a = _mm_loadu_ps(src.as_ptr().add(i));
            let b = _mm_loadu_ps(src.as_ptr().add(i + 1));
            let c = _mm_loadu_ps(src.as_ptr().add(i + 2));
            let d = _mm_loadu_ps(src.as_ptr().add(i + 3));
            let p = _mm_mul_ps(
                _mm_sub_ps(
                    _mm_add_ps(
                        _mm_add_ps(_mm_xor_ps(a, sign), _mm_mul_ps(nine, b)),
                        _mm_mul_ps(nine, c),
                    ),
                    d,
                ),
                scale,
            );
            _mm_storeu_ps(dst.as_mut_ptr().add(i), p);
        }
        i += 4;
    }
    cubic_interior_scalar(&src[i..], &mut dst[i..], n - i);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn cubic_interior_neon(src: &[f32], dst: &mut [f32], n: usize) {
    use core::arch::aarch64::{
        vaddq_f32, vdupq_n_f32, vld1q_f32, vmulq_f32, vnegq_f32, vst1q_f32, vsubq_f32,
    };
    let nine = unsafe { vdupq_n_f32(9.0) };
    let scale = unsafe { vdupq_n_f32(0.0625) };
    let mut i = 0usize;
    while i + 4 <= n {
        unsafe {
            let a = vld1q_f32(src.as_ptr().add(i));
            let b = vld1q_f32(src.as_ptr().add(i + 1));
            let c = vld1q_f32(src.as_ptr().add(i + 2));
            let d = vld1q_f32(src.as_ptr().add(i + 3));
            let p = vmulq_f32(
                vsubq_f32(
                    vaddq_f32(
                        vaddq_f32(vnegq_f32(a), vmulq_f32(nine, b)),
                        vmulq_f32(nine, c),
                    ),
                    d,
                ),
                scale,
            );
            vst1q_f32(dst.as_mut_ptr().add(i), p);
        }
        i += 4;
    }
    cubic_interior_scalar(&src[i..], &mut dst[i..], n - i);
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn cubic_interior_wasm(src: &[f32], dst: &mut [f32], n: usize) {
    use core::arch::wasm32::{
        f32x4_add, f32x4_mul, f32x4_neg, f32x4_splat, f32x4_sub, v128_load, v128_store,
    };
    let nine = f32x4_splat(9.0);
    let scale = f32x4_splat(0.0625);
    let mut i = 0usize;
    while i + 4 <= n {
        unsafe {
            let a = v128_load(src.as_ptr().add(i).cast());
            let b = v128_load(src.as_ptr().add(i + 1).cast());
            let c = v128_load(src.as_ptr().add(i + 2).cast());
            let d = v128_load(src.as_ptr().add(i + 3).cast());
            let p = f32x4_mul(
                f32x4_sub(
                    f32x4_add(
                        f32x4_add(f32x4_neg(a), f32x4_mul(nine, b)),
                        f32x4_mul(nine, c),
                    ),
                    d,
                ),
                scale,
            );
            v128_store(dst.as_mut_ptr().add(i).cast(), p);
        }
        i += 4;
    }
    cubic_interior_scalar(&src[i..], &mut dst[i..], n - i);
}

/// Fast I-frame quantize of `n` samples. Returns `false` if any lane needs the
/// exact scalar fallback (out of range, bound miss, or NoData collision).
#[allow(clippy::too_many_arguments)]
pub fn quantize_iframe_fast(
    tgts: &[f32],
    preds: &[f32],
    out: &mut [f32],
    syms: &mut [u8],
    n: usize,
    eb_safe: f32,
    step: f32,
    inv_step: f32,
    finite_nd_bits: u32,
) -> bool {
    if n == 0 {
        return true;
    }
    if tgts.len() < n || preds.len() < n || out.len() < n || syms.len() < n {
        return false;
    }
    if !(eb_safe > 0.0 && inv_step > 0.0 && inv_step.is_finite()) {
        return false;
    }
    let mut all_ok = true;
    for i in 0..n {
        let tgt = tgts[i];
        let pred = preds[i];
        let diff = tgt - pred;
        let qf = diff * inv_step;
        let in_range = qf.abs() < 126.0;
        let qf_safe = if in_range { qf } else { 0.0 };
        let bias = if qf_safe >= 0.0 { 0.5f32 } else { -0.5f32 };
        let qi = (qf_safe + bias) as i32;
        let x_hat = pred + (qi as f32) * step;
        let nd_ok = (x_hat.to_bits() != finite_nd_bits) | (tgt.to_bits() == finite_nd_bits);
        let ok = in_range & ((tgt - x_hat).abs() <= eb_safe) & nd_ok;
        all_ok &= ok;
        syms[i] = (qi + 128) as u8;
        out[i] = x_hat;
    }
    all_ok
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cubic_interior_matches_scalar_association() {
        let src: Vec<f32> = (0..67).map(|i| (i as f32) * 0.37 - 4.0).collect();
        for n in [0usize, 1, 3, 4, 7, 8, 9, 15, 16, 17, 32, 64] {
            let mut a = vec![0.0f32; n];
            let mut b = vec![0.0f32; n];
            cubic_interior(&src, &mut a, n);
            cubic_interior_scalar(&src, &mut b, n);
            for i in 0..n {
                assert_eq!(a[i].to_bits(), b[i].to_bits(), "n={n} i={i}");
            }
        }
    }

    #[test]
    fn cubic_interior_preserves_signed_zero_bits() {
        // `[+0, -0, -0, +0]` must keep scalar `-0.0` (`0x80000000`).
        // `0.0 - a` would flush that lane to `+0.0` (`0x00000000`).
        let pattern = [0.0f32, -0.0, -0.0, 0.0];
        for n in [4usize, 8, 12] {
            let mut src = Vec::with_capacity(n + 3);
            for i in 0..(n + 3) {
                src.push(pattern[i % 4]);
            }
            let mut simd = vec![0.0f32; n];
            let mut scalar = vec![0.0f32; n];
            cubic_interior(&src, &mut simd, n);
            cubic_interior_scalar(&src, &mut scalar, n);
            for i in 0..n {
                assert_eq!(
                    simd[i].to_bits(),
                    scalar[i].to_bits(),
                    "signed-zero n={n} i={i} simd=0x{:08x} scalar=0x{:08x}",
                    simd[i].to_bits(),
                    scalar[i].to_bits()
                );
            }
            assert_eq!(
                scalar[0].to_bits(),
                0x8000_0000,
                "scalar lane 0 must be -0.0"
            );
            assert_eq!(simd[0].to_bits(), 0x8000_0000, "simd lane 0 must be -0.0");
        }
    }

    #[test]
    fn quantize_iframe_fast_rejects_undersized_out() {
        let tgts = [1.0f32, 2.0];
        let preds = [0.0f32, 0.0];
        let mut out = [0.0f32; 1];
        let mut syms = [0u8; 2];
        let ok = quantize_iframe_fast(&tgts, &preds, &mut out, &mut syms, 2, 1e-3, 0.002, 500.0, 0);
        assert!(!ok, "out.len()=1 with n=2 must return false");
    }
}
