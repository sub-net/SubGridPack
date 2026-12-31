//! Deterministic synthetic scientific rasters for CLI testing and benchmarking.
//!
//! Generates realistic smooth multi-octave terrain elevation fields (DEMs) and
//! multi-frame shallow-water flood depth time-series using metric/SI units.

use std::f64::consts::{FRAC_1_SQRT_2, TAU};

/// Default NoData sentinel bit pattern (canonical quiet NaN).
pub const DEFAULT_NODATA_BITS: u32 = 0x7FC0_0000;

/// Generates a deterministic synthetic terrain elevation model (meters).
///
/// Produces smooth multi-octave ridges, valleys, drainage channels, and realistic
/// relief (~350 m to ~750 m elevation) at 1.0 m grid spacing. When `nodata_border`
/// is non-zero, cells within that border width are filled with `nodata_bits`.
pub fn generate_synthetic_dem(
    width: u32,
    height: u32,
    nodata_border: u32,
    nodata_bits: u32,
) -> Vec<f32> {
    let w = width as usize;
    let h = height as usize;
    let mut out = vec![0.0f32; w * h];
    let nodata = f32::from_bits(nodata_bits);
    let border = nodata_border as usize;

    // Precompute separable trigonometric terms per coordinate where possible
    // while combining rotated octaves for non-axis-aligned ridges and valleys.
    let inv_w = 1.0 / (w.max(1) as f64);
    let inv_h = 1.0 / (h.max(1) as f64);

    for y in 0..h {
        let yf = y as f64;
        let yn = yf * inv_h;
        let row = &mut out[y * w..(y + 1) * w];
        let in_y_border = border > 0 && (y < border || y + border >= h);

        for (x, dst) in row.iter_mut().enumerate() {
            if in_y_border || (border > 0 && (x < border || x + border >= w)) {
                *dst = nodata;
                continue;
            }
            let xf = x as f64;
            let xn = xf * inv_w;

            // Broad regional slope and macro-basin relief (wavelengths ~600 m - 1200 m).
            let base = 420.0 + 95.0 * xn + 65.0 * (1.0 - yn);

            // Rotated smooth ridge-and-valley octaves with ~1/f^2.2 amplitude decay.
            let u1 = 0.8660254 * xf + 0.5 * yf;
            let v1 = -0.5 * xf + 0.8660254 * yf;
            let oct1 = 115.0 * (TAU * u1 / 720.0).sin() * (TAU * v1 / 640.0).cos();

            let u2 = FRAC_1_SQRT_2 * xf - FRAC_1_SQRT_2 * yf;
            let v2 = FRAC_1_SQRT_2 * xf + FRAC_1_SQRT_2 * yf;
            let oct2 = 48.0 * (TAU * u2 / 340.0 + 0.7).sin() * (TAU * v2 / 310.0 + 0.3).cos();

            let u3 = 0.9659258 * xf + 0.2588190 * yf;
            let v3 = -0.2588190 * xf + 0.9659258 * yf;
            let oct3 = 16.5 * (TAU * u3 / 160.0 + 1.4).sin() + 12.0 * (TAU * v3 / 145.0).cos();

            let oct4 = 4.2 * (TAU * xf / 78.0 + 0.4).sin() * (TAU * yf / 72.0 + 1.1).cos();
            let oct5 = 0.95 * (TAU * (xf + 0.6 * yf) / 38.0).sin()
                + 0.65 * (TAU * (0.4 * xf - yf) / 34.0).cos();
            let oct6 = 0.14 * (TAU * (xf - 0.3 * yf) / 18.0).sin();

            // Smooth drainage valley carved along a gentle sinusoidal thalweg.
            let valley_center = (h as f64) * (0.5 + 0.14 * (TAU * xn * 1.2 + 0.5).sin());
            let dy = (yf - valley_center) / 68.0;
            let valley = -42.0 * (-0.5 * dy * dy).exp();

            *dst = (base + oct1 + oct2 + oct3 + oct4 + oct5 + oct6 + valley) as f32;
        }
    }

    out
}

/// Generates a deterministic multi-frame synthetic flood depth time-series (meters).
///
/// Models a shallow-water flood wave propagating down a meandering valley channel.
/// Dry cells outside the inundated floodplain remain exactly `0.0 m`; inundated
/// cells vary smoothly up to ~3.2 m across consecutive timesteps.
pub fn generate_synthetic_flood_series(width: u32, height: u32, frames: u32) -> Vec<Vec<f32>> {
    let w = width as usize;
    let h = height as usize;
    let n_frames = frames.max(1) as usize;
    let inv_w = 1.0 / (w.max(1) as f64);
    let mut series = Vec::with_capacity(n_frames);

    for t in 0..n_frames {
        let tf = t as f64 / (n_frames.saturating_sub(1).max(1) as f64);
        // Wavefront center advances from x = 0.18*W to x = 0.82*W across the series.
        let wave_x = (w as f64) * (0.18 + 0.64 * tf);
        let sigma_x = (w as f64) * (0.14 + 0.08 * tf);
        let inv_2sx2 = 1.0 / (2.0 * sigma_x * sigma_x).max(1.0);

        let mut grid = vec![0.0f32; w * h];
        for y in 0..h {
            let yf = y as f64;
            let row = &mut grid[y * w..(y + 1) * w];
            for (x, dst) in row.iter_mut().enumerate() {
                let xf = x as f64;
                let xn = xf * inv_w;

                let channel_y = (h as f64) * (0.5 + 0.16 * (TAU * xn * 1.3 + 0.4).sin());
                let half_width = (h as f64) * (0.09 + 0.05 * (0.5 + 0.5 * (TAU * xn).cos()));
                let dy = (yf - channel_y) / half_width.max(1.0);
                let cross = (1.0 - dy * dy).max(0.0);
                if cross <= 0.0 {
                    *dst = 0.0;
                    continue;
                }

                let dx = xf - wave_x;
                let longitudinal = (-dx * dx * inv_2sx2).exp();
                let pulse =
                    0.35 + 2.85 * longitudinal * (0.85 + 0.15 * (TAU * (xn * 2.0 - tf)).sin());
                let depth = cross * cross * pulse;
                *dst = if depth < 1e-4 { 0.0 } else { depth as f32 };
            }
        }
        series.push(grid);
    }

    series
}
