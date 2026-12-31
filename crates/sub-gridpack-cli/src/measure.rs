//! Deterministic synthetic benchmark suite and Section 5.2 gate checker.

use std::env;
use std::fs;
use std::hint::black_box;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{self, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use crate::inspect::inspect_container;
use crate::synthetic::{
    generate_synthetic_dem, generate_synthetic_flood_series, DEFAULT_NODATA_BITS,
};
use sub_gridpack_core::rans::{decode_rans_with_workers, encode_rans, RansScratch};
use sub_gridpack_core::{DecodeLevel, ErrorBound, GridSpec, Roi};
use sub_gridpack_simd::{
    active_isa_name, decode_frame, decode_frame_into, decode_frame_scalar,
    decode_frame_scalar_into, decode_rans_with_workers_into, decode_roi, decode_roi_scalar,
    encode_grid, encode_grid_scalar, encode_series, encode_series_scalar,
};

const FULL_WARMUP: usize = 3;
const FULL_ROUNDS: usize = 11;
const QUICK_WARMUP: usize = 1;
const QUICK_ROUNDS: usize = 3;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy)]
pub struct MeasureOptions {
    pub quick: bool,
    pub check_gates: bool,
    pub tile_size: u32,
    pub error_bound: f32,
    pub nodata_border: u32,
}

impl Default for MeasureOptions {
    fn default() -> Self {
        Self {
            quick: false,
            check_gates: false,
            tile_size: 128,
            error_bound: 1e-3,
            nodata_border: 0,
        }
    }
}

struct DemBenchResult {
    label: String,
    width: u32,
    height: u32,
    tile_size: u32,
    raw_bytes: usize,
    packed_bytes: usize,
    ratio_vs_raw: f64,
    zstd_bytes: Option<usize>,
    ratio_vs_zstd: Option<f64>,
    zstd_decode_ms: Option<(f64, &'static str)>,
    l1_prefix_bytes: u64,
    l1_prefix_pct: f64,
    encode_scalar_ms: f64,
    encode_scalar_mb_s: f64,
    encode_parallel_ms: f64,
    encode_parallel_mb_s: f64,
    decode_scalar_ms: f64,
    decode_scalar_mb_s: f64,
    decode_parallel_ms: f64,
    decode_parallel_mb_s: f64,
    decode_into_scalar_ms: f64,
    decode_into_scalar_mb_s: f64,
    decode_into_parallel_ms: f64,
    decode_into_parallel_mb_s: f64,
    decode_into_bit_exact: bool,
    roi_size: Option<(u32, u32)>,
    roi_scalar_ms: Option<f64>,
    roi_parallel_ms: Option<f64>,
    roi_speedup: Option<f64>,
    roi_parallel_speedup: Option<f64>,
    roi_bit_exact: bool,
    parallel_scalar_bit_exact: bool,
    max_abs_err: f32,
}

struct SeriesBenchResult {
    width: u32,
    height: u32,
    frames: u32,
    raw_bytes: usize,
    packed_bytes: usize,
    ratio_vs_raw: f64,
    zstd_bytes: Option<usize>,
    ratio_vs_zstd: Option<f64>,
    encode_scalar_ms: f64,
    encode_parallel_ms: f64,
    decode_last_scalar_ms: f64,
    decode_last_parallel_ms: f64,
    decode_last_into_scalar_ms: f64,
    decode_into_scalar_mb_s: f64,
    decode_last_into_parallel_ms: f64,
    decode_into_parallel_mb_s: f64,
    decode_into_bit_exact: bool,
    parallel_scalar_bit_exact: bool,
    max_abs_err: f32,
}

struct RecoilBenchResult {
    payload_bytes: usize,
    split1_bytes: usize,
    split16_bytes: usize,
    overhead_pct: f64,
    workers_exact: bool,
}

pub fn run_measure(opts: MeasureOptions) -> Result<(), String> {
    println!("isa_dispatch: {}", active_isa_name());
    let warmup = if opts.quick {
        QUICK_WARMUP
    } else {
        FULL_WARMUP
    };
    let rounds = if opts.quick {
        QUICK_ROUNDS
    } else {
        FULL_ROUNDS
    };

    let (w1, h1) = if opts.quick { (256, 256) } else { (1024, 1024) };
    let (w2, h2, roi_w, roi_h) = if opts.quick {
        (512, 512, 64, 64)
    } else {
        (2048, 2048, 256, 256)
    };
    let (fw, fh, fcount) = if opts.quick {
        (128, 128, 5)
    } else {
        (512, 512, 10)
    };

    let (dem1, _) = bench_dem(
        &format!("dem_{w1}x{h1}"),
        w1,
        h1,
        opts.tile_size,
        None,
        None,
        opts,
        warmup,
        rounds,
    )?;
    print_dem_result(&dem1, opts.error_bound);

    let (dem2, dem2_zstd) = bench_dem(
        &format!("dem_{w2}x{h2}"),
        w2,
        h2,
        opts.tile_size,
        Some((roi_w, roi_h)),
        None,
        opts,
        warmup,
        rounds,
    )?;
    print_dem_result(&dem2, opts.error_bound);

    let (dem2_t256, _) = bench_dem(
        &format!("dem_{w2}x{h2}_t256"),
        w2,
        h2,
        256,
        None,
        dem2_zstd.as_ref(),
        opts,
        warmup,
        rounds,
    )?;
    print_dem_result(&dem2_t256, opts.error_bound);

    let series = bench_flood_series(fw, fh, fcount, opts, warmup, rounds)?;
    print_series_result(&series, opts.error_bound);

    // Full-frame 1024x1024 symbol stream (1_048_576 symbols) matches Recoil paper's
    // full-frame split granularity; --quick uses 262_144 symbols for fast smoke checks.
    let recoil_len = if opts.quick { 262_144 } else { 1_048_576 };
    let recoil = bench_recoil_overhead(recoil_len)?;
    print_recoil_result(&recoil);

    if opts.check_gates {
        check_gates(&dem1, &dem2, &dem2_t256, &series, &recoil, opts)?;
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn bench_dem(
    label: &str,
    width: u32,
    height: u32,
    tile_size: u32,
    roi_dims: Option<(u32, u32)>,
    cached_zstd: Option<&ZstdResult>,
    opts: MeasureOptions,
    warmup: usize,
    rounds: usize,
) -> Result<(DemBenchResult, Option<ZstdResult>), String> {
    let values = generate_synthetic_dem(width, height, opts.nodata_border, DEFAULT_NODATA_BITS);
    let raw_bytes = values.len() * 4;
    let spec = GridSpec {
        width,
        height,
        origin_x_m: 500_000.0,
        origin_y_m: 5_200_000.0,
        cell_size_x_m: 1.0,
        cell_size_y_m: 1.0,
        origin_bottom_left: false,
        nodata_bits: if opts.nodata_border > 0 {
            Some(DEFAULT_NODATA_BITS)
        } else {
            None
        },
    };

    let bound = ErrorBound::Abs(opts.error_bound);
    let sgp = encode_grid_scalar(&spec, &values, bound, tile_size)
        .map_err(|e| format!("{label} scalar encode failed: {e}"))?;
    let sgp_parallel = encode_grid(&spec, &values, bound, tile_size)
        .map_err(|e| format!("{label} parallel encode failed: {e}"))?;
    if sgp != sgp_parallel {
        return Err(format!(
            "{label}: parallel encode bytes differ from scalar encode ({} B vs {} B)",
            sgp_parallel.len(),
            sgp.len()
        ));
    }

    let enc_warmup = if opts.quick { 0 } else { 1 };
    let enc_rounds = if opts.quick { 1 } else { 3 };
    let encode_scalar_ms = median_ms(enc_warmup, enc_rounds, || {
        let out = encode_grid_scalar(&spec, &values, bound, tile_size).expect("encode_grid_scalar");
        black_box(out.len());
    });
    let encode_parallel_ms = median_ms(enc_warmup, enc_rounds, || {
        let out = encode_grid(&spec, &values, bound, tile_size).expect("encode_grid");
        black_box(out.len());
    });
    let encode_scalar_mb_s = mb_per_s(raw_bytes, encode_scalar_ms);
    let encode_parallel_mb_s = mb_per_s(raw_bytes, encode_parallel_ms);

    let layout = inspect_container(&sgp)?;
    let decoded_scalar = decode_frame_scalar(&sgp, 0, DecodeLevel::L3Full)
        .map_err(|e| format!("{label} scalar decode failed: {e}"))?;
    let decoded_parallel = decode_frame(&sgp, 0, DecodeLevel::L3Full)
        .map_err(|e| format!("{label} parallel decode failed: {e}"))?;

    let parallel_scalar_bit_exact =
        slices_bit_exact(&decoded_scalar.values, &decoded_parallel.values);
    if !parallel_scalar_bit_exact {
        return Err(format!(
            "{label}: parallel full-frame decode is not bit-identical to scalar decode"
        ));
    }

    let max_abs_err = compute_max_abs_err(&values, &decoded_scalar.values, spec.nodata_bits)?;

    let decode_scalar_ms = median_ms(warmup, rounds, || {
        let d = decode_frame_scalar(&sgp, 0, DecodeLevel::L3Full).expect("decode_frame_scalar");
        black_box(d.values.len());
    });
    let decode_scalar_mb_s = mb_per_s(raw_bytes, decode_scalar_ms);

    let decode_parallel_ms = median_ms(warmup, rounds, || {
        let d = decode_frame(&sgp, 0, DecodeLevel::L3Full).expect("decode_frame");
        black_box(d.values.len());
    });
    let decode_parallel_mb_s = mb_per_s(raw_bytes, decode_parallel_ms);

    let mut hot_scalar_buf = vec![0.0f32; values.len()];
    let meta_s = decode_frame_scalar_into(&sgp, 0, DecodeLevel::L3Full, &mut hot_scalar_buf)
        .map_err(|e| format!("{label} scalar decode_into failed: {e}"))?;
    let mut hot_parallel_buf = vec![0.0f32; values.len()];
    let meta_p = decode_frame_into(&sgp, 0, DecodeLevel::L3Full, &mut hot_parallel_buf)
        .map_err(|e| format!("{label} parallel decode_into failed: {e}"))?;
    let decode_into_bit_exact = meta_s.width == decoded_scalar.width
        && meta_s.height == decoded_scalar.height
        && meta_p.width == decoded_parallel.width
        && meta_p.height == decoded_parallel.height
        && slices_bit_exact(&decoded_scalar.values, &hot_scalar_buf)
        && slices_bit_exact(&decoded_scalar.values, &hot_parallel_buf);
    if !decode_into_bit_exact {
        return Err(format!(
            "{label}: decode_frame_into output is not bit-identical to fresh-alloc decode"
        ));
    }

    let decode_into_scalar_ms = median_ms(warmup, rounds, || {
        let m = decode_frame_scalar_into(&sgp, 0, DecodeLevel::L3Full, &mut hot_scalar_buf)
            .expect("decode_frame_scalar_into");
        black_box((m.width, hot_scalar_buf[0]));
    });
    let decode_into_scalar_mb_s = mb_per_s(raw_bytes, decode_into_scalar_ms);

    let decode_into_parallel_ms = median_ms(warmup, rounds, || {
        let m = decode_frame_into(&sgp, 0, DecodeLevel::L3Full, &mut hot_parallel_buf)
            .expect("decode_frame_into");
        black_box((m.width, hot_parallel_buf[0]));
    });
    let decode_into_parallel_mb_s = mb_per_s(raw_bytes, decode_into_parallel_ms);

    let mut roi_scalar_ms = None;
    let mut roi_parallel_ms = None;
    let mut roi_speedup = None;
    let mut roi_parallel_speedup = None;
    let mut roi_bit_exact = true;

    if let Some((rw, rh)) = roi_dims {
        // Place ROI off-grid to exercise multi-tile intersections realistically.
        let rx = (width / 3).min(width.saturating_sub(rw));
        let ry = (height / 3).min(height.saturating_sub(rh));
        let roi = Roi {
            x: rx,
            y: ry,
            width: rw,
            height: rh,
        };
        let roi_scalar = decode_roi_scalar(&sgp, 0, roi, DecodeLevel::L3Full)
            .map_err(|e| format!("{label} scalar ROI decode failed: {e}"))?;
        let roi_parallel = decode_roi(&sgp, 0, roi, DecodeLevel::L3Full)
            .map_err(|e| format!("{label} parallel ROI decode failed: {e}"))?;

        roi_bit_exact =
            verify_roi_crop_exact(&decoded_scalar.values, width, roi, &roi_scalar.values);
        if !roi_bit_exact {
            return Err(format!(
                "{label}: scalar ROI decode mismatch vs full-frame crop"
            ));
        }
        if !slices_bit_exact(&roi_scalar.values, &roi_parallel.values) {
            return Err(format!(
                "{label}: parallel ROI decode is not bit-identical to scalar ROI decode"
            ));
        }

        let s_ms = median_ms(warmup, rounds, || {
            let r =
                decode_roi_scalar(&sgp, 0, roi, DecodeLevel::L3Full).expect("decode_roi_scalar");
            black_box(r.values.len());
        });
        let p_ms = median_ms(warmup, rounds, || {
            let r = decode_roi(&sgp, 0, roi, DecodeLevel::L3Full).expect("decode_roi");
            black_box(r.values.len());
        });
        roi_scalar_ms = Some(s_ms);
        roi_parallel_ms = Some(p_ms);
        roi_speedup = Some(decode_scalar_ms / s_ms.max(1e-9));
        roi_parallel_speedup = Some(decode_parallel_ms / p_ms.max(1e-9));
    }

    let zstd = match cached_zstd {
        Some(z) => Some(*z),
        None => {
            let raw_le = f32_slice_to_le_bytes(&values);
            zstd_baseline(&raw_le, label, warmup, rounds)
        }
    };
    let zstd_bytes = zstd.as_ref().map(|z| z.bytes);
    let ratio_vs_zstd = zstd_bytes.map(|zb| (zb as f64) / (sgp.len() as f64));
    let zstd_decode_ms = zstd.as_ref().map(|z| (z.decode_median_ms, z.timer));

    let result = DemBenchResult {
        label: label.to_string(),
        width,
        height,
        tile_size,
        raw_bytes,
        packed_bytes: sgp.len(),
        ratio_vs_raw: (raw_bytes as f64) / (sgp.len() as f64),
        zstd_bytes,
        ratio_vs_zstd,
        zstd_decode_ms,
        l1_prefix_bytes: layout.frame0_l1_prefix_end,
        l1_prefix_pct: layout.l1_preview_pct(),
        encode_scalar_ms,
        encode_scalar_mb_s,
        encode_parallel_ms,
        encode_parallel_mb_s,
        decode_scalar_ms,
        decode_scalar_mb_s,
        decode_parallel_ms,
        decode_parallel_mb_s,
        decode_into_scalar_ms,
        decode_into_scalar_mb_s,
        decode_into_parallel_ms,
        decode_into_parallel_mb_s,
        decode_into_bit_exact,
        roi_size: roi_dims,
        roi_scalar_ms,
        roi_parallel_ms,
        roi_speedup,
        roi_parallel_speedup,
        roi_bit_exact,
        parallel_scalar_bit_exact,
        max_abs_err,
    };
    Ok((result, zstd))
}

fn bench_flood_series(
    width: u32,
    height: u32,
    frames: u32,
    opts: MeasureOptions,
    warmup: usize,
    rounds: usize,
) -> Result<SeriesBenchResult, String> {
    let series = generate_synthetic_flood_series(width, height, frames);
    let refs: Vec<&[f32]> = series.iter().map(|v| v.as_slice()).collect();
    let frame_cells = (width as usize) * (height as usize);
    let frame_raw_bytes = frame_cells * 4;
    let raw_bytes = frame_raw_bytes * (frames as usize);
    let spec = GridSpec {
        width,
        height,
        origin_x_m: 0.0,
        origin_y_m: 0.0,
        cell_size_x_m: 2.0,
        cell_size_y_m: 2.0,
        origin_bottom_left: false,
        nodata_bits: None,
    };

    let bound = ErrorBound::Abs(opts.error_bound);
    let t_enc_s = Instant::now();
    let sgp = encode_series_scalar(&spec, &refs, bound, opts.tile_size, frames)
        .map_err(|e| format!("flood series scalar encode failed: {e}"))?;
    let encode_scalar_ms = t_enc_s.elapsed().as_secs_f64() * 1000.0;

    let t_enc_p = Instant::now();
    let sgp_par = encode_series(&spec, &refs, bound, opts.tile_size, frames)
        .map_err(|e| format!("flood series parallel encode failed: {e}"))?;
    let encode_parallel_ms = t_enc_p.elapsed().as_secs_f64() * 1000.0;
    if sgp != sgp_par {
        return Err(format!(
            "flood_series: parallel encode bytes differ from scalar encode ({} B vs {} B)",
            sgp_par.len(),
            sgp.len()
        ));
    }

    let mut max_abs_err = 0.0f32;
    let mut decode_last_scalar_ms = 0.0f64;
    let mut decode_last_parallel_ms = 0.0f64;
    let parallel_scalar_bit_exact = true;
    let decode_into_bit_exact = true;
    let mut hot_scalar_buf = vec![0.0f32; frame_cells];
    let mut hot_parallel_buf = vec![0.0f32; frame_cells];
    for (idx, frame) in series.iter().enumerate() {
        let t0 = Instant::now();
        let dec_s = decode_frame_scalar(&sgp, idx as u32, DecodeLevel::L3Full)
            .map_err(|e| format!("flood frame {idx} scalar decode failed: {e}"))?;
        let s_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let dec_p = decode_frame(&sgp, idx as u32, DecodeLevel::L3Full)
            .map_err(|e| format!("flood frame {idx} parallel decode failed: {e}"))?;
        let p_ms = t1.elapsed().as_secs_f64() * 1000.0;

        if !slices_bit_exact(&dec_s.values, &dec_p.values) {
            return Err(format!(
                "flood frame {idx}: parallel decode not bit-identical to scalar decode"
            ));
        }

        let meta_s =
            decode_frame_scalar_into(&sgp, idx as u32, DecodeLevel::L3Full, &mut hot_scalar_buf)
                .map_err(|e| format!("flood frame {idx} scalar decode_into failed: {e}"))?;
        let meta_p =
            decode_frame_into(&sgp, idx as u32, DecodeLevel::L3Full, &mut hot_parallel_buf)
                .map_err(|e| format!("flood frame {idx} parallel decode_into failed: {e}"))?;
        if meta_s.width != dec_s.width
            || meta_s.height != dec_s.height
            || meta_p.width != dec_p.width
            || meta_p.height != dec_p.height
            || !slices_bit_exact(&dec_s.values, &hot_scalar_buf)
            || !slices_bit_exact(&dec_s.values, &hot_parallel_buf)
        {
            return Err(format!(
                "flood frame {idx}: decode_frame_into not bit-identical to fresh-alloc decode"
            ));
        }

        if idx + 1 == series.len() {
            decode_last_scalar_ms = s_ms;
            decode_last_parallel_ms = p_ms;
        }
        let err = compute_max_abs_err(frame, &dec_s.values, None)?;
        if err > max_abs_err {
            max_abs_err = err;
        }
    }

    let last_idx = frames - 1;
    let decode_last_into_scalar_ms = median_ms(warmup, rounds, || {
        let m = decode_frame_scalar_into(&sgp, last_idx, DecodeLevel::L3Full, &mut hot_scalar_buf)
            .expect("flood decode_frame_scalar_into");
        black_box((m.width, hot_scalar_buf[0]));
    });
    let decode_into_scalar_mb_s = mb_per_s(frame_raw_bytes, decode_last_into_scalar_ms);

    let decode_last_into_parallel_ms = median_ms(warmup, rounds, || {
        let m = decode_frame_into(&sgp, last_idx, DecodeLevel::L3Full, &mut hot_parallel_buf)
            .expect("flood decode_frame_into");
        black_box((m.width, hot_parallel_buf[0]));
    });
    let decode_into_parallel_mb_s = mb_per_s(frame_raw_bytes, decode_last_into_parallel_ms);

    let mut raw_le = Vec::with_capacity(raw_bytes);
    for frame in &series {
        for &v in frame {
            raw_le.extend_from_slice(&v.to_le_bytes());
        }
    }
    let zstd_bytes = zstd_compress_size(&raw_le, "flood");
    let ratio_vs_zstd = zstd_bytes.map(|zb| (zb as f64) / (sgp.len() as f64));

    Ok(SeriesBenchResult {
        width,
        height,
        frames,
        raw_bytes,
        packed_bytes: sgp.len(),
        ratio_vs_raw: (raw_bytes as f64) / (sgp.len() as f64),
        zstd_bytes,
        ratio_vs_zstd,
        encode_scalar_ms,
        encode_parallel_ms,
        decode_last_scalar_ms,
        decode_last_parallel_ms,
        decode_last_into_scalar_ms,
        decode_into_scalar_mb_s,
        decode_last_into_parallel_ms,
        decode_into_parallel_mb_s,
        decode_into_bit_exact,
        parallel_scalar_bit_exact,
        max_abs_err,
    })
}

fn bench_recoil_overhead(payload_bytes: usize) -> Result<RecoilBenchResult, String> {
    // Deterministic skewed geometric symbol distribution representative of STZ quantization residuals.
    let mut payload = Vec::with_capacity(payload_bytes);
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..payload_bytes {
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

    let enc1 = encode_rans(&payload, 1).map_err(|e| format!("recoil 1-split encode: {e:?}"))?;
    let enc16 = encode_rans(&payload, 16).map_err(|e| format!("recoil 16-split encode: {e:?}"))?;
    let dec16 = decode_rans_with_workers(&enc16, payload.len(), 4)
        .map_err(|e| format!("recoil 16-split decode: {e:?}"))?;
    let mut rans_scratch = RansScratch::new();
    let mut dec16_simd = Vec::new();
    decode_rans_with_workers_into(&enc16, payload.len(), 4, &mut rans_scratch, &mut dec16_simd)
        .map_err(|e| format!("recoil 16-split simd decode: {e:?}"))?;
    let workers_exact = dec16 == payload && dec16_simd == payload;

    let overhead_pct = if enc1.is_empty() {
        0.0
    } else {
        ((enc16.len() as f64) - (enc1.len() as f64)) * 100.0 / (enc1.len() as f64)
    };

    Ok(RecoilBenchResult {
        payload_bytes,
        split1_bytes: enc1.len(),
        split16_bytes: enc16.len(),
        overhead_pct,
        workers_exact,
    })
}

fn print_dem_result(r: &DemBenchResult, eb: f32) {
    println!(
        "=== measure {} ({}x{}, tile_size={}, eb={} m) ===",
        r.label, r.width, r.height, r.tile_size, eb
    );
    println!("raw_f32_bytes {}", r.raw_bytes);
    println!("sgp_bytes {}", r.packed_bytes);
    println!("ratio_vs_raw {:.2}x", r.ratio_vs_raw);
    match (r.zstd_bytes, r.ratio_vs_zstd) {
        (Some(zb), Some(rz)) => {
            println!("zstd19_bytes {zb}");
            println!("ratio_vs_zstd19 {:.2}x", rz);
            if let Some((ms, timer)) = r.zstd_decode_ms {
                println!("zstd19_decode_median_ms {ms:.3}");
                println!("zstd19_decode_timer {timer}");
            }
        }
        _ => println!("zstd19 unavailable (zstd binary not found on PATH)"),
    }
    println!("l1_prefix_bytes {}", r.l1_prefix_bytes);
    println!("l1_prefix_pct {:.2}%", r.l1_prefix_pct);
    println!("encode_scalar_ms {:.3}", r.encode_scalar_ms);
    println!("encode_scalar_mb_s {:.2}", r.encode_scalar_mb_s);
    println!("encode_parallel_ms {:.3}", r.encode_parallel_ms);
    println!("encode_parallel_mb_s {:.2}", r.encode_parallel_mb_s);
    println!("decode_scalar_ms {:.3}", r.decode_scalar_ms);
    println!("decode_scalar_mb_s {:.2}", r.decode_scalar_mb_s);
    println!("decode_parallel_ms {:.3}", r.decode_parallel_ms);
    println!("decode_parallel_mb_s {:.2}", r.decode_parallel_mb_s);
    println!("decode_into_scalar_ms {:.3}", r.decode_into_scalar_ms);
    println!("decode_into_scalar_mb_s {:.2}", r.decode_into_scalar_mb_s);
    println!("decode_into_parallel_ms {:.3}", r.decode_into_parallel_ms);
    println!(
        "decode_into_parallel_mb_s {:.2}",
        r.decode_into_parallel_mb_s
    );
    println!("decode_into_bit_exact {}", r.decode_into_bit_exact);
    if let (Some((rw, rh)), Some(s_ms), Some(p_ms), Some(sp), Some(psp)) = (
        r.roi_size,
        r.roi_scalar_ms,
        r.roi_parallel_ms,
        r.roi_speedup,
        r.roi_parallel_speedup,
    ) {
        println!("roi_{rw}x{rh}_scalar_ms {s_ms:.3}");
        println!("roi_{rw}x{rh}_parallel_ms {p_ms:.3}");
        println!("roi_speedup_vs_full {:.2}x", sp);
        println!("roi_parallel_speedup_vs_full {:.2}x", psp);
        println!("roi_bit_exact {}", r.roi_bit_exact);
    }
    println!("parallel_scalar_bit_exact {}", r.parallel_scalar_bit_exact);
    println!("max_abs_err_m {:.9}", r.max_abs_err);
    println!("error_bound_ok {}", r.max_abs_err <= eb);
}

fn print_series_result(r: &SeriesBenchResult, eb: f32) {
    println!(
        "=== measure flood_series ({}x{} x {} frames, I+P, eb={} m) ===",
        r.width, r.height, r.frames, eb
    );
    println!("raw_f32_bytes {}", r.raw_bytes);
    println!("sgp_bytes {}", r.packed_bytes);
    println!("ratio_vs_raw {:.2}x", r.ratio_vs_raw);
    match (r.zstd_bytes, r.ratio_vs_zstd) {
        (Some(zb), Some(rz)) => {
            println!("zstd19_bytes {zb}");
            println!("ratio_vs_zstd19 {:.2}x", rz);
        }
        _ => println!("zstd19 unavailable"),
    }
    println!("encode_scalar_ms {:.3}", r.encode_scalar_ms);
    println!("encode_parallel_ms {:.3}", r.encode_parallel_ms);
    println!("decode_last_frame_scalar_ms {:.3}", r.decode_last_scalar_ms);
    println!(
        "decode_last_frame_parallel_ms {:.3}",
        r.decode_last_parallel_ms
    );
    println!(
        "decode_last_frame_into_scalar_ms {:.3}",
        r.decode_last_into_scalar_ms
    );
    println!("decode_into_scalar_mb_s {:.2}", r.decode_into_scalar_mb_s);
    println!(
        "decode_last_frame_into_parallel_ms {:.3}",
        r.decode_last_into_parallel_ms
    );
    println!(
        "decode_into_parallel_mb_s {:.2}",
        r.decode_into_parallel_mb_s
    );
    println!("decode_into_bit_exact {}", r.decode_into_bit_exact);
    println!("parallel_scalar_bit_exact {}", r.parallel_scalar_bit_exact);
    println!("max_abs_err_m {:.9}", r.max_abs_err);
    println!("error_bound_ok {}", r.max_abs_err <= eb);
}

fn print_recoil_result(r: &RecoilBenchResult) {
    println!(
        "=== measure recoil_splits (payload {} B) ===",
        r.payload_bytes
    );
    println!("recoil_1split_bytes {}", r.split1_bytes);
    println!("recoil_16split_bytes {}", r.split16_bytes);
    println!("recoil_16split_overhead_pct {:.4}%", r.overhead_pct);
    println!("recoil_4worker_exact {}", r.workers_exact);
}

fn check_gates(
    dem1: &DemBenchResult,
    dem2: &DemBenchResult,
    dem2_t256: &DemBenchResult,
    series: &SeriesBenchResult,
    recoil: &RecoilBenchResult,
    opts: MeasureOptions,
) -> Result<(), String> {
    let mut failures: Vec<String> = Vec::new();

    // Error bound strictness and parallel-vs-scalar bit-exactness across all runs.
    for dem in [dem1, dem2, dem2_t256] {
        if dem.max_abs_err > opts.error_bound {
            failures.push(format!(
                "{} max_abs_err {} > {}",
                dem.label, dem.max_abs_err, opts.error_bound
            ));
        }
        if !dem.parallel_scalar_bit_exact {
            failures.push(format!(
                "{} parallel decode not bit-identical to scalar decode",
                dem.label
            ));
        }
        if !dem.decode_into_bit_exact {
            failures.push(format!(
                "{} decode_frame_into not bit-identical to fresh-alloc decode",
                dem.label
            ));
        }
    }
    if series.max_abs_err > opts.error_bound {
        failures.push(format!(
            "flood_series max_abs_err {} > {}",
            series.max_abs_err, opts.error_bound
        ));
    }
    if !series.parallel_scalar_bit_exact {
        failures.push("flood_series parallel decode not bit-identical to scalar decode".into());
    }
    if !series.decode_into_bit_exact {
        failures
            .push("flood_series decode_frame_into not bit-identical to fresh-alloc decode".into());
    }
    if !dem2.roi_bit_exact {
        failures.push("ROI decode not bit-identical to full-frame crop".into());
    }
    if !recoil.workers_exact {
        failures.push("Recoil multi-worker decode mismatch".into());
    }

    // Section 5.2 quantitative gates.
    for dem in [dem1, dem2, dem2_t256] {
        if dem.ratio_vs_raw < 8.0 {
            failures.push(format!(
                "{} ratio_vs_raw {:.2}x < 8.00x",
                dem.label, dem.ratio_vs_raw
            ));
        }
        if let Some(rz) = dem.ratio_vs_zstd {
            if rz < 2.5 {
                failures.push(format!("{} ratio_vs_zstd19 {:.2}x < 2.50x", dem.label, rz));
            }
        }
        if dem.l1_prefix_pct > 10.0 {
            failures.push(format!(
                "{} l1_prefix_pct {:.2}% > 10.00%",
                dem.label, dem.l1_prefix_pct
            ));
        }
    }

    // Strictly gate single-core scalar decode throughput (never hide regressions behind parallel).
    let best_scalar_mb_s = dem1.decode_scalar_mb_s.max(dem2.decode_scalar_mb_s);
    if best_scalar_mb_s < 150.0 {
        failures.push(format!(
            "decode_scalar_mb_s {:.2} MB/s < 150.00 MB/s (dem1={:.2}, dem2={:.2})",
            best_scalar_mb_s, dem1.decode_scalar_mb_s, dem2.decode_scalar_mb_s
        ));
    }

    if let Some(sp) = dem2.roi_speedup {
        if sp < 5.0 {
            failures.push(format!("roi_speedup_vs_full {:.2}x < 5.00x", sp));
        }
    } else {
        failures.push("ROI benchmark did not execute".into());
    }

    if recoil.overhead_pct > 0.25 {
        failures.push(format!(
            "recoil_16split_overhead_pct {:.4}% > 0.25%",
            recoil.overhead_pct
        ));
    }

    if failures.is_empty() {
        println!("gates_status PASS");
        Ok(())
    } else {
        println!("gates_status FAIL");
        for f in &failures {
            println!("gate_failure {f}");
        }
        Err(format!("{} benchmark gate(s) failed", failures.len()))
    }
}

fn mb_per_s(bytes: usize, ms: f64) -> f64 {
    ((bytes as f64) / 1_000_000.0) / (ms / 1000.0).max(1e-9)
}

fn slices_bit_exact(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(x, y)| x.to_bits() == y.to_bits())
}

pub fn compute_max_abs_err(
    reference: &[f32],
    decoded: &[f32],
    nodata_bits: Option<u32>,
) -> Result<f32, String> {
    if reference.len() != decoded.len() {
        return Err(format!(
            "length mismatch: reference {} vs decoded {}",
            reference.len(),
            decoded.len()
        ));
    }
    let mut max_err = 0.0f32;
    for (idx, (&r, &d)) in reference.iter().zip(decoded.iter()).enumerate() {
        let ref_is_nodata = match nodata_bits {
            Some(bits) => r.to_bits() == bits || (f32::from_bits(bits).is_nan() && r.is_nan()),
            None => false,
        };
        if ref_is_nodata {
            let expected = nodata_bits.unwrap();
            if d.to_bits() != expected {
                return Err(format!(
                    "NoData bit mismatch at cell {idx}: expected 0x{expected:08x}, got 0x{:08x}",
                    d.to_bits()
                ));
            }
            continue;
        }
        if !d.is_finite() {
            return Err(format!("non-finite decoded value at cell {idx}"));
        }
        if let Some(bits) = nodata_bits {
            if !f32::from_bits(bits).is_nan() && d.to_bits() == bits {
                return Err(format!(
                    "valid cell {idx} collided with finite NoData sentinel 0x{bits:08x}"
                ));
            }
        }
        let err = (r - d).abs();
        if err > max_err {
            max_err = err;
        }
    }
    Ok(max_err)
}

pub fn verify_roi_crop_exact(
    full_values: &[f32],
    full_width: u32,
    roi: Roi,
    roi_values: &[f32],
) -> bool {
    let expected_len = (roi.width as usize) * (roi.height as usize);
    if roi_values.len() != expected_len {
        return false;
    }
    let fw = full_width as usize;
    let rw = roi.width as usize;
    for ry in 0..(roi.height as usize) {
        let src_row = ((roi.y as usize) + ry) * fw + (roi.x as usize);
        let dst_row = ry * rw;
        for rx in 0..rw {
            if full_values[src_row + rx].to_bits() != roi_values[dst_row + rx].to_bits() {
                return false;
            }
        }
    }
    true
}

fn f32_slice_to_le_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn median_ms(warmup: usize, rounds: usize, mut f: impl FnMut()) -> f64 {
    for _ in 0..warmup {
        f();
    }
    let mut ts = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t0 = Instant::now();
        f();
        ts.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    ts[rounds / 2]
}

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn unique_temp_path(tag: &str, ext: &str) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    env::temp_dir().join(format!("sub-gridpack-{}-{seq}-{tag}.{ext}", process::id()))
}

#[derive(Clone, Copy)]
struct ZstdResult {
    bytes: usize,
    decode_median_ms: f64,
    timer: &'static str,
}

fn which_zstd() -> Option<String> {
    if Command::new("zstd")
        .arg("--version")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .is_some()
    {
        Some("zstd".into())
    } else {
        None
    }
}

fn zstd_compress_size(data: &[u8], tag: &str) -> Option<usize> {
    let zstd = which_zstd()?;
    let tmp = TempFileGuard(unique_temp_path(tag, "zst"));
    let mut child = Command::new(&zstd)
        .args(["-19", "-q", "-f", "-o"])
        .arg(&tmp.0)
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    {
        let mut stdin = child.stdin.take()?;
        stdin.write_all(data).ok()?;
    }
    let status = child.wait().ok()?;
    if !status.success() {
        return None;
    }
    Some(fs::metadata(&tmp.0).ok()?.len() as usize)
}

fn zstd_baseline(data: &[u8], tag: &str, warmup: usize, rounds: usize) -> Option<ZstdResult> {
    let zstd = which_zstd()?;
    let tmp = TempFileGuard(unique_temp_path(tag, "zst"));
    let mut child = Command::new(&zstd)
        .args(["-19", "-q", "-f", "-o"])
        .arg(&tmp.0)
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    {
        let mut stdin = child.stdin.take()?;
        stdin.write_all(data).ok()?;
    }
    let status = child.wait().ok()?;
    if !status.success() {
        return None;
    }
    let zbytes = fs::metadata(&tmp.0).ok()?.len() as usize;
    let (decode_median_ms, timer) = match time_zstd_python(&tmp.0, warmup, rounds) {
        Some(ms) => (ms, "python3-zstandard-in-memory"),
        None => (
            time_zstd_cli(&zstd, &tmp.0, warmup, rounds)?,
            "zstd-cli-decompress-with-spawn",
        ),
    };
    Some(ZstdResult {
        bytes: zbytes,
        decode_median_ms,
        timer,
    })
}

fn time_zstd_python(zst_path: &Path, warmup: usize, rounds: usize) -> Option<f64> {
    let script = format!(
        "import sys, time, zstandard\n\
         comp = open(sys.argv[1], 'rb').read()\n\
         d = zstandard.ZstdDecompressor()\n\
         for _ in range({warmup}): d.decompress(comp)\n\
         ts = []\n\
         for _ in range({rounds}):\n\
             t = time.perf_counter(); d.decompress(comp); ts.append((time.perf_counter() - t) * 1000.0)\n\
         ts.sort(); print(ts[len(ts) // 2])\n"
    );
    let out = Command::new("python3")
        .arg("-c")
        .arg(&script)
        .arg(zst_path)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let ms: f64 = String::from_utf8_lossy(&out.stdout).trim().parse().ok()?;
    if ms.is_finite() && ms >= 0.0 {
        Some(ms)
    } else {
        None
    }
}

fn time_zstd_cli(zstd: &str, zst_path: &Path, warmup: usize, rounds: usize) -> Option<f64> {
    let ok = Command::new(zstd)
        .args(["-dq", "-c"])
        .arg(zst_path)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .ok()?
        .success();
    if !ok {
        return None;
    }
    let ms = median_ms(warmup, rounds, || {
        let status = Command::new(zstd)
            .args(["-dq", "-c"])
            .arg(zst_path)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .expect("zstd decompress");
        assert!(status.success(), "zstd decompress failed");
    });
    Some(ms)
}

#[cfg(test)]
mod tests {
    use super::compute_max_abs_err;

    #[test]
    fn compute_max_abs_err_rejects_finite_nodata_collision() {
        let sentinel = 0.0f32.to_bits();
        let reference = [1.92f32, 0.1f32, 0.0f32];
        let collided = [1.92f32, 0.0f32, 0.0f32];
        let err = compute_max_abs_err(&reference, &collided, Some(sentinel))
            .expect_err("valid cell decoded to finite NoData sentinel must fail");
        assert!(err.contains("finite NoData sentinel"));

        let clean = [1.92f32, 0.1f32, 0.0f32];
        assert_eq!(
            compute_max_abs_err(&reference, &clean, Some(sentinel)).unwrap(),
            0.0
        );
    }
}
