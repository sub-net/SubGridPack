//! End-to-end integration tests for the `sub-gridpack` CLI binary.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::{self, Command};
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!(
            "sub-gridpack-cli-test-{}-{seq}-{tag}",
            process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn bin() -> PathBuf {
    if let Some(path) = env::var_os("CARGO_BIN_EXE_sub-gridpack") {
        let pb = PathBuf::from(path);
        if pb.is_file() {
            return pb;
        }
    }
    if let Some(path) = option_env!("CARGO_BIN_EXE_sub-gridpack") {
        let pb = PathBuf::from(path);
        if pb.is_file() {
            return pb;
        }
    }
    let exe = env::current_exe().expect("current_exe");
    for ancestor in exe.ancestors().skip(1) {
        let candidate = ancestor.join("sub-gridpack");
        if candidate.is_file() {
            return candidate;
        }
    }
    panic!(
        "could not locate sub-gridpack binary near {}",
        exe.display()
    );
}

fn run_ok(args: &[&str]) -> String {
    let out = Command::new(bin())
        .args(args)
        .output()
        .expect("spawn sub-gridpack");
    if !out.status.success() {
        panic!(
            "sub-gridpack {:?} failed (status {:?}):\nstdout:\n{}\nstderr:\n{}",
            args,
            out.status.code(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn write_f32_le(path: &PathBuf, vals: &[f32]) {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, bytes).expect("write raw f32");
}

fn read_f32_le(path: &PathBuf) -> Vec<f32> {
    let bytes = fs::read(path).expect("read raw f32");
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// Smooth asymmetric grid with distinct landmark values for orientation verification.
fn make_asymmetric_grid(width: u32, height: u32, with_nodata: bool) -> Vec<f32> {
    let w = width as usize;
    let h = height as usize;
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let xf = x as f32;
            let yf = y as f32;
            // Strictly asymmetric slope in X and Y so flips or transposes fail immediately.
            out[y * w + x] =
                100.0 + 0.75 * xf + 2.25 * yf + 3.0 * (xf * 0.05).sin() * (yf * 0.04).cos();
        }
    }
    if with_nodata {
        let nd = f32::from_bits(0x7FC0_0000);
        out[0] = nd;
        out[w - 1] = nd;
        out[(h / 2) * w + (w / 3)] = nd;
    }
    out
}

#[test]
fn cli_pack_info_unpack_roi_verify_roundtrip() {
    let dir = TempDirGuard::new("roundtrip");
    let width = 160u32;
    let height = 144u32;
    let grid = make_asymmetric_grid(width, height, true);

    let raw_in = dir.path("in.raw");
    let sgp = dir.path("out.sgp");
    let raw_l3 = dir.path("out_l3.raw");
    let raw_l1 = dir.path("out_l1.raw");
    let raw_roi = dir.path("roi.raw");
    write_f32_le(&raw_in, &grid);

    run_ok(&[
        "pack",
        raw_in.to_str().unwrap(),
        "-o",
        sgp.to_str().unwrap(),
        "--width",
        "160",
        "--height",
        "144",
        "--error-bound",
        "1e-3",
        "--tile-size",
        "64",
        "--origin-x",
        "500000.5",
        "--origin-y",
        "5200000.25",
        "--cell-size-x",
        "1.0",
        "--cell-size-y",
        "1.0",
        "--nodata",
        "nan",
    ]);

    let info_txt = run_ok(&["info", sgp.to_str().unwrap()]);
    assert!(info_txt.contains("magic SGP1"));
    assert!(info_txt.contains("version 4"));
    assert!(info_txt.contains("dimensions 160x144"));
    assert!(info_txt.contains("has_nodata=true"));

    let info_json = run_ok(&["info", sgp.to_str().unwrap(), "--json"]);
    assert!(info_json.contains("\"magic\": \"SGP1\""));
    assert!(info_json.contains("\"version\": 4"));
    assert!(info_json.contains("\"width\": 160"));
    assert!(info_json.contains("\"height\": 144"));
    assert!(info_json.contains("\"origin\": \"top_left\""));

    run_ok(&[
        "unpack",
        sgp.to_str().unwrap(),
        "-o",
        raw_l3.to_str().unwrap(),
        "--level",
        "l3",
    ]);
    let dec_l3 = read_f32_le(&raw_l3);
    assert_eq!(dec_l3.len(), (width * height) as usize);

    // Check NoData bit-exact preservation.
    assert_eq!(dec_l3[0].to_bits(), 0x7FC0_0000);
    assert_eq!(dec_l3[(width as usize) - 1].to_bits(), 0x7FC0_0000);
    assert_eq!(
        dec_l3[((height / 2) * width + (width / 3)) as usize].to_bits(),
        0x7FC0_0000
    );

    // Verify >= 3 asymmetric landmarks for spatial orientation.
    let landmarks = [(10usize, 5usize), (140, 12), (25, 130), (150, 138)];
    for &(lx, ly) in &landmarks {
        let idx = ly * (width as usize) + lx;
        let diff = (grid[idx] - dec_l3[idx]).abs();
        assert!(
            diff <= 1e-3,
            "landmark ({lx},{ly}) err {diff} > 1e-3 (orig={} dec={})",
            grid[idx],
            dec_l3[idx]
        );
    }

    run_ok(&[
        "unpack",
        sgp.to_str().unwrap(),
        "-o",
        raw_l1.to_str().unwrap(),
        "--level",
        "l1",
    ]);
    let dec_l1 = read_f32_le(&raw_l1);
    assert_eq!(
        dec_l1.len(),
        (width.div_ceil(4) * height.div_ceil(4)) as usize
    );

    // Extract an asymmetric ROI spanning tile boundaries and confirm bit-identity with full L3 decode.
    let (rx, ry, rw, rh) = (45u32, 50u32, 70u32, 65u32);
    run_ok(&[
        "roi",
        sgp.to_str().unwrap(),
        "-o",
        raw_roi.to_str().unwrap(),
        "--x",
        "45",
        "--y",
        "50",
        "--width",
        "70",
        "--height",
        "65",
        "--level",
        "l3",
    ]);
    let dec_roi = read_f32_le(&raw_roi);
    assert_eq!(dec_roi.len(), (rw * rh) as usize);
    for y in 0..rh {
        for x in 0..rw {
            let full_val = dec_l3[((ry + y) * width + (rx + x)) as usize];
            let roi_val = dec_roi[(y * rw + x) as usize];
            assert_eq!(
                full_val.to_bits(),
                roi_val.to_bits(),
                "ROI mismatch at ({x},{y})"
            );
        }
    }

    let verify_out = run_ok(&[
        "verify",
        sgp.to_str().unwrap(),
        "--reference",
        raw_in.to_str().unwrap(),
    ]);
    assert!(verify_out.contains("ok=true"));
    assert!(verify_out.contains("roi_bit_exact=true"));
}

#[test]
fn cli_lossless_bottom_left_and_multiframe_series() {
    let dir = TempDirGuard::new("lossless_series");
    let width = 72u32;
    let height = 68u32;

    // 1. Lossless with --origin-bottom-left, -0.0, and subnormal values.
    let mut grid = make_asymmetric_grid(width, height, false);
    grid[3] = -0.0f32;
    grid[7] = f32::from_bits(1); // smallest positive subnormal
    let raw_in = dir.path("lossless.raw");
    let sgp = dir.path("lossless.sgp");
    write_f32_le(&raw_in, &grid);

    run_ok(&[
        "pack",
        raw_in.to_str().unwrap(),
        "-o",
        sgp.to_str().unwrap(),
        "--width",
        "72",
        "--height",
        "68",
        "--lossless",
        "--tile-size",
        "64",
        "--origin-bottom-left",
    ]);

    let info_json = run_ok(&["info", sgp.to_str().unwrap(), "--json"]);
    assert!(info_json.contains("\"lossless\": true"));
    assert!(info_json.contains("\"origin\": \"bottom_left\""));

    let verify_out = run_ok(&[
        "verify",
        sgp.to_str().unwrap(),
        "--reference",
        raw_in.to_str().unwrap(),
    ]);
    assert!(verify_out.contains("ok=true"));

    // 2. Multi-frame synthetic flood series pack + info + verify.
    let flood_sgp = dir.path("flood.sgp");
    run_ok(&[
        "pack",
        "--synthetic-flood",
        "--width",
        "64",
        "--height",
        "64",
        "--frames",
        "4",
        "--keyframe-interval",
        "4",
        "--error-bound",
        "1e-3",
        "--tile-size",
        "64",
        "-o",
        flood_sgp.to_str().unwrap(),
    ]);
    let flood_info = run_ok(&["info", flood_sgp.to_str().unwrap()]);
    assert!(flood_info.contains("frame_count 4"));
    assert!(flood_info.contains("frame[0] kind=I"));
    assert!(flood_info.contains("frame[1] kind=P"));

    let flood_verify = run_ok(&["verify", flood_sgp.to_str().unwrap()]);
    assert!(flood_verify.contains("frames=4"));
    assert!(flood_verify.contains("ok=true"));
}

#[test]
fn cli_measure_quick_succeeds() {
    let out = run_ok(&["measure", "--quick"]);
    assert!(
        out.contains("isa_dispatch: x86_64-avx2-fma-bmi2")
            || out.contains("isa_dispatch: x86_64-sse4.1")
            || out.contains("isa_dispatch: x86_64-sse2")
            || out.contains("isa_dispatch: aarch64-neon")
            || out.contains("isa_dispatch: portable"),
        "expected isa_dispatch line in measure output:\n{out}"
    );
    assert!(out.contains("=== measure dem_256x256"));
    assert!(out.contains("=== measure dem_512x512 "));
    assert!(out.contains("=== measure dem_512x512_t256"));
    assert!(out.contains("=== measure flood_series"));
    assert!(out.contains("=== measure recoil_splits"));
    assert!(out.contains("encode_scalar_mb_s"));
    assert!(out.contains("encode_parallel_mb_s"));
    assert!(out.contains("decode_scalar_mb_s"));
    assert!(out.contains("decode_parallel_mb_s"));
    assert!(out.contains("decode_into_scalar_mb_s"));
    assert!(out.contains("decode_into_parallel_mb_s"));
    assert!(out.contains("decode_into_bit_exact true"));
    assert!(out.contains("roi_64x64_scalar_ms"));
    assert!(out.contains("roi_64x64_parallel_ms"));
    assert!(out.contains("parallel_scalar_bit_exact true"));
    assert!(out.contains("error_bound_ok true"));
    assert!(out.contains("roi_bit_exact true"));
    assert!(out.contains("recoil_4worker_exact true"));
}
