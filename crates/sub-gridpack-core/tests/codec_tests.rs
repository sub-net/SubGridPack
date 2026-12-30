//! Integration, property, orientation, lossless, time-series, and adversarial tests
//! for `sub-gridpack-core` (`SGP1`).

use sub_gridpack_core::crc32c::crc32c;
use sub_gridpack_core::format::{
    inspect_frame_levels, read_frame_directory, ERROR_MODE_ABS, ERROR_MODE_LOSSLESS,
    FLAG_ORIGIN_BOTTOM_LEFT, FRAME_KIND_DELTA_PREV, FRAME_KIND_KEYFRAME, HEADER_LEN, VERSION,
};
use sub_gridpack_core::{
    compute_rel_error_bound, decode_frame, decode_frame_scalar, decode_roi, decode_roi_scalar,
    encode_grid, encode_grid_scalar, encode_series, encode_series_scalar, read_header, DecodeLevel,
    ErrorBound, GridError, GridSpec, Roi,
};

fn base_spec(width: u32, height: u32) -> GridSpec {
    GridSpec {
        width,
        height,
        origin_x_m: 500_000.0,
        origin_y_m: 5_200_000.0,
        cell_size_x_m: 1.0,
        cell_size_y_m: 1.0,
        origin_bottom_left: false,
        nodata_bits: None,
    }
}

/// Deterministic smooth multi-octave synthetic terrain elevation field (in meters).
fn synth_terrain(width: usize, height: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(width * height);
    for y in 0..height {
        let fy = y as f64 / 64.0;
        for x in 0..width {
            let fx = x as f64 / 64.0;
            let elev = 250.0
                + 85.0 * (fx * 0.7).sin() * (fy * 0.6).cos()
                + 30.0 * ((fx * 1.9 + fy * 1.1).sin())
                + 12.0 * ((fx * 3.7 - fy * 2.3).cos())
                + 3.5 * ((fx * 7.1 + fy * 5.9).sin())
                + 0.15 * (x as f64)
                - 0.08 * (y as f64);
            out.push(elev as f32);
        }
    }
    out
}

fn assert_error_bound(orig: &[f32], dec: &[f32], eb: f32, nodata_bits: Option<u32>) {
    assert_eq!(orig.len(), dec.len());
    let nd_is_nan = nodata_bits.is_some_and(|b| f32::from_bits(b).is_nan());
    for (idx, (&a, &b)) in orig.iter().zip(dec.iter()).enumerate() {
        if let Some(nd) = nodata_bits {
            let a_nd = (nd_is_nan && a.is_nan()) || a.to_bits() == nd;
            if a_nd {
                assert_eq!(
                    b.to_bits(),
                    nd,
                    "NoData sentinel mismatch at cell {idx}: got 0x{:08x}, expected 0x{nd:08x}",
                    b.to_bits()
                );
                continue;
            }
        }
        assert!(b.is_finite(), "non-finite decoded sample at cell {idx}");
        if let Some(nd) = nodata_bits {
            assert_ne!(
                b.to_bits(),
                nd,
                "valid cell {idx} collided with finite NoData sentinel 0x{nd:08x} (orig={a}, dec={b})"
            );
        }
        let err = (f64::from(a) - f64::from(b)).abs();
        assert!(
            err <= f64::from(eb),
            "error bound violated at cell {idx}: orig={a}, dec={b}, err={err} > eb={eb}"
        );
    }
}

fn crop_level(grid: &[f32], grid_w: u32, roi: Roi) -> Vec<f32> {
    let mut out = Vec::with_capacity((roi.width * roi.height) as usize);
    for dy in 0..roi.height {
        let row = ((roi.y + dy) * grid_w + roi.x) as usize;
        out.extend_from_slice(&grid[row..row + roi.width as usize]);
    }
    out
}

#[test]
fn error_bound_smooth_terrain_and_edge_tiles() {
    for &(w, h, tile_size, eb) in &[
        (256u32, 256u32, 128u32, 1e-3f32),
        (300, 211, 128, 1e-3),
        (193, 129, 64, 5e-4),
        (260, 257, 256, 1e-2),
        (1, 1, 64, 1e-3),
        (2, 3, 64, 1e-3),
        (7, 5, 64, 1e-4),
        (17, 19, 128, 1e-3),
    ] {
        let spec = base_spec(w, h);
        let data = synth_terrain(w as usize, h as usize);
        let sgp = encode_grid(&spec, &data, ErrorBound::Abs(eb), tile_size).unwrap();
        let hdr = read_header(&sgp).unwrap();
        assert_eq!(hdr.width, w);
        assert_eq!(hdr.height, h);
        assert_eq!(hdr.tile_size(), tile_size);
        assert_eq!(hdr.error_mode, ERROR_MODE_ABS);

        let dec = decode_frame(&sgp, 0, DecodeLevel::L3Full).unwrap();
        assert_eq!(dec.width, w);
        assert_eq!(dec.height, h);
        assert_error_bound(&data, &dec.values, eb, None);

        // L1 coarse preview respects coarse preview bound (120 * eb); L2 respects 0.75 * eb.
        let l1 = decode_frame(&sgp, 0, DecodeLevel::L1Coarse).unwrap();
        assert_eq!(l1.width, w.div_ceil(4));
        assert_eq!(l1.height, h.div_ceil(4));
        for ly in 0..l1.height {
            for lx in 0..l1.width {
                let orig = data[(ly * 4 * w + lx * 4) as usize];
                let got = l1.values[(ly * l1.width + lx) as usize];
                assert!((f64::from(orig) - f64::from(got)).abs() <= f64::from(eb) * 120.0);
            }
        }

        let l2 = decode_frame(&sgp, 0, DecodeLevel::L2Mid).unwrap();
        assert_eq!(l2.width, w.div_ceil(2));
        assert_eq!(l2.height, h.div_ceil(2));
        for ly in 0..l2.height {
            for lx in 0..l2.width {
                let orig = data[(ly * 2 * w + lx * 2) as usize];
                let got = l2.values[(ly * l2.width + lx) as usize];
                assert!((f64::from(orig) - f64::from(got)).abs() <= f64::from(eb) * 0.75);
            }
        }
    }
}

#[test]
fn error_bound_cliffs_plateaus_checkerboard_and_extremes() {
    let w = 160u32;
    let h = 144u32;
    let n = (w * h) as usize;
    let spec = base_spec(w, h);

    // 1. Sharp cliff discontinuity (500 m vertical drop along diagonal)
    let mut cliffs = vec![0.0f32; n];
    for y in 0..h as usize {
        for x in 0..w as usize {
            cliffs[y * w as usize + x] = if x + y < 140 {
                120.0 + 0.05 * x as f32
            } else {
                620.0 - 0.03 * y as f32
            };
        }
    }
    let sgp = encode_grid(&spec, &cliffs, ErrorBound::Abs(1e-3), 64).unwrap();
    let dec = decode_frame(&sgp, 0, DecodeLevel::L3Full).unwrap();
    assert_error_bound(&cliffs, &dec.values, 1e-3, None);

    // 2. Constant plateau in both ABS and REL modes
    let plateau = vec![42.125f32; n];
    for bound in [ErrorBound::Abs(1e-4), ErrorBound::Rel(1e-3)] {
        let sgp = encode_grid(&spec, &plateau, bound, 128).unwrap();
        let dec = decode_frame(&sgp, 0, DecodeLevel::L3Full).unwrap();
        assert_error_bound(&plateau, &dec.values, 1e-4, None);
    }

    // 3. High-frequency checkerboard + pseudo-random noise (stresses ext_q and outliers)
    let mut noise = Vec::with_capacity(n);
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    for y in 0..h as usize {
        for x in 0..w as usize {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let r = ((state >> 33) as f32) / (u32::MAX as f32) * 200.0 - 100.0;
            let cb = if (x ^ y) & 1 == 0 { 50.0 } else { -50.0 };
            noise.push(cb + r);
        }
    }
    let sgp = encode_grid(&spec, &noise, ErrorBound::Abs(1e-2), 64).unwrap();
    let dec = decode_frame(&sgp, 0, DecodeLevel::L3Full).unwrap();
    assert_error_bound(&noise, &dec.values, 1e-2, None);

    // 4. Extreme magnitudes where f32 ULP > eb (must trigger exact outlier fallback)
    let mut extremes = vec![0.0f32; n];
    for (i, slot) in extremes.iter_mut().enumerate() {
        *slot = match i % 5 {
            0 => 1.0e8 + (i as f32) * 8.0,
            1 => -2.5e7,
            2 => 1.0e-7 * (i as f32),
            3 => 0.0,
            _ => -1.5e-6,
        };
    }
    let sgp = encode_grid(&spec, &extremes, ErrorBound::Abs(1e-3), 64).unwrap();
    let dec = decode_frame(&sgp, 0, DecodeLevel::L3Full).unwrap();
    assert_error_bound(&extremes, &dec.values, 1e-3, None);
}

#[test]
fn error_bound_rel_mode_and_nodata_masks() {
    let w = 200u32;
    let h = 150u32;
    let mut data = synth_terrain(w as usize, h as usize);

    // Sparse + block + all-NoData corner tiles using both NaN and finite (-9999.0) sentinels.
    for nd_bits in [0x7FC0_0000u32, (-9999.0f32).to_bits()] {
        let nd_val = f32::from_bits(nd_bits);
        let mut masked = data.clone();
        // Border NoData + interior diagonal NoData + one entire 64x64 tile all-NoData
        for y in 0..h as usize {
            for x in 0..w as usize {
                if x < 5
                    || y >= 145
                    || (x == y && x % 3 == 0)
                    || ((128..192).contains(&x) && y < 64)
                {
                    masked[y * w as usize + x] = nd_val;
                }
            }
        }
        let mut spec = base_spec(w, h);
        spec.nodata_bits = Some(nd_bits);

        let sgp = encode_grid(&spec, &masked, ErrorBound::Abs(1e-3), 64).unwrap();
        let dec = decode_frame(&sgp, 0, DecodeLevel::L3Full).unwrap();
        assert_eq!(dec.nodata_bits, Some(nd_bits));
        assert_error_bound(&masked, &dec.values, 1e-3, Some(nd_bits));

        // Verify REL mode error bound against valid value range.
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        let nd_is_nan = f32::from_bits(nd_bits).is_nan();
        for &v in &masked {
            if (nd_is_nan && v.is_nan()) || v.to_bits() == nd_bits {
                continue;
            }
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
        let rel = 1e-4f32;
        let expected_eb = ((f64::from(max_v) - f64::from(min_v)) * f64::from(rel)) as f32;
        let sgp_rel = encode_grid(&spec, &masked, ErrorBound::Rel(rel), 64).unwrap();
        let dec_rel = decode_frame(&sgp_rel, 0, DecodeLevel::L3Full).unwrap();
        assert_error_bound(&masked, &dec_rel.values, expected_eb, Some(nd_bits));

        // Verify ROI with NoData is bit-identical to full decode crop across all 3 levels.
        for (level, roi) in [
            (DecodeLevel::L3Full, Roi { x: 60, y: 50, width: 85, height: 70 }),
            (DecodeLevel::L2Mid, Roi { x: 25, y: 20, width: 50, height: 40 }),
            (DecodeLevel::L1Coarse, Roi { x: 10, y: 8, width: 28, height: 22 }),
        ] {
            let full = decode_frame(&sgp, 0, level).unwrap();
            let sub = decode_roi(&sgp, 0, roi, level).unwrap();
            let cropped = crop_level(&full.values, full.width, roi);
            assert_eq!(sub.values.len(), cropped.len());
            for (i, (&a, &b)) in sub.values.iter().zip(cropped.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "NoData ROI mismatch at {i} ({level:?})");
            }
        }
    }
    data[0] = 0.0;
}

#[test]
fn progressive_roi_equivalence_and_asymmetric_orientation_landmarks() {
    let w = 260u32;
    let h = 200u32;
    let eb = 1e-3f32;

    // 4 asymmetric landmarks at stride-4 coordinates so they are directly testable at L1, L2, L3.
    let landmarks: [(u32, u32, f32); 4] = [
        (12, 8, 912.5),
        (240, 20, -340.25),
        (44, 180, 1520.75),
        (228, 188, 42.125),
    ];

    for &origin_bottom_left in &[false, true] {
        let mut spec = base_spec(w, h);
        spec.origin_bottom_left = origin_bottom_left;
        spec.cell_size_x_m = 2.0;
        spec.cell_size_y_m = 2.5;

        let mut data = synth_terrain(w as usize, h as usize);
        for &(lx, ly, val) in &landmarks {
            data[(ly * w + lx) as usize] = val;
        }

        let sgp = encode_grid(&spec, &data, ErrorBound::Abs(eb), 128).unwrap();
        let hdr = read_header(&sgp).unwrap();
        assert_eq!(hdr.origin_bottom_left(), origin_bottom_left);
        assert_eq!(
            (hdr.flags & FLAG_ORIGIN_BOTTOM_LEFT) != 0,
            origin_bottom_left
        );

        // Verify full decode at all 3 levels preserves every landmark within level bound.
        for level in [DecodeLevel::L1Coarse, DecodeLevel::L2Mid, DecodeLevel::L3Full] {
            let s = level.stride();
            let full = decode_frame(&sgp, 0, level).unwrap();
            assert_eq!(full.origin_bottom_left, origin_bottom_left);
            assert_eq!(full.cell_size_x_m, spec.cell_size_x_m * s as f32);
            assert_eq!(full.cell_size_y_m, spec.cell_size_y_m * s as f32);

            let level_eb = match level {
                DecodeLevel::L1Coarse => eb * 120.0,
                DecodeLevel::L2Mid => eb * 0.75,
                DecodeLevel::L3Full => eb,
            };
            for &(lx, ly, expected) in &landmarks {
                let got = full.values[((ly / s) * full.width + (lx / s)) as usize];
                assert!(
                    (got - expected).abs() <= level_eb,
                    "landmark ({lx},{ly}) mismatch at {level:?} (bottom_left={origin_bottom_left}): got {got}, expected {expected}"
                );
            }

            // Test multiple ROIs: cross-tile interior + right/bottom edges covering landmarks.
            let rois = match level {
                DecodeLevel::L3Full => vec![
                    Roi { x: 8, y: 4, width: 244, height: 192 },
                    Roi { x: 100, y: 90, width: 160, height: 110 },
                    Roi { x: 0, y: 0, width: 60, height: 190 },
                ],
                DecodeLevel::L2Mid => vec![
                    Roi { x: 4, y: 2, width: 122, height: 96 },
                    Roi { x: 50, y: 45, width: 80, height: 55 },
                ],
                DecodeLevel::L1Coarse => vec![
                    Roi { x: 2, y: 1, width: 61, height: 48 },
                    Roi { x: 20, y: 10, width: 45, height: 40 },
                ],
            };

            for roi in rois {
                let sub = decode_roi(&sgp, 0, roi, level).unwrap();
                assert_eq!(sub.width, roi.width);
                assert_eq!(sub.height, roi.height);
                assert_eq!(sub.origin_bottom_left, origin_bottom_left);

                // Check spatial origin shift sign matches orientation contract.
                let expected_ox = spec.origin_x_m + f64::from(roi.x) * f64::from(full.cell_size_x_m);
                let expected_oy = if origin_bottom_left {
                    spec.origin_y_m + f64::from(roi.y) * f64::from(full.cell_size_y_m)
                } else {
                    spec.origin_y_m - f64::from(roi.y) * f64::from(full.cell_size_y_m)
                };
                assert!((sub.origin_x_m - expected_ox).abs() < 1e-6);
                assert!((sub.origin_y_m - expected_oy).abs() < 1e-6);

                // Bit-identical to cropping full decode.
                let cropped = crop_level(&full.values, full.width, roi);
                assert_eq!(sub.values.len(), cropped.len());
                for (i, (&a, &b)) in sub.values.iter().zip(cropped.iter()).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "ROI not bit-identical at idx {i} ({level:?}, {roi:?})"
                    );
                }

                // Verify every landmark inside this ROI directly.
                for &(lx, ly, expected) in &landmarks {
                    let rx = lx / s;
                    let ry = ly / s;
                    if rx >= roi.x
                        && rx < roi.x + roi.width
                        && ry >= roi.y
                        && ry < roi.y + roi.height
                    {
                        let got = sub.values[((ry - roi.y) * sub.width + (rx - roi.x)) as usize];
                        assert!(
                            (got - expected).abs() <= level_eb,
                            "ROI landmark ({lx},{ly}) mismatch: got {got}, expected {expected}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn lossless_bit_exact_including_neg_zero_and_subnormals() {
    let w = 135u32;
    let h = 131u32;
    let mut data = synth_terrain(w as usize, h as usize);
    // Inject special finite IEEE-754 bit patterns across tile boundaries and sub-lattices.
    let specials: [u32; 10] = [
        0x0000_0000, // +0.0
        0x8000_0000, // -0.0
        0x0000_0001, // smallest positive subnormal
        0x8000_0001, // smallest negative subnormal
        0x007F_FFFF, // largest positive subnormal
        0x807F_FFFF, // largest negative subnormal
        f32::MIN_POSITIVE.to_bits(),
        (-f32::MIN_POSITIVE).to_bits(),
        f32::MAX.to_bits(),
        f32::MIN.to_bits(),
    ];
    for (idx, &bits) in specials.iter().enumerate() {
        // Place on L1, L2, L3 positions and across tile boundaries
        data[idx] = f32::from_bits(bits);
        data[127 * w as usize + idx] = f32::from_bits(bits);
        data[128 * w as usize + 128 + (idx % 7)] = f32::from_bits(bits);
    }

    let spec = base_spec(w, h);
    for bound in [
        ErrorBound::Lossless,
        ErrorBound::Abs(0.0),
        ErrorBound::Rel(0.0),
    ] {
        let sgp = encode_grid(&spec, &data, bound, 128).unwrap();
        let hdr = read_header(&sgp).unwrap();
        assert!(hdr.is_lossless());
        assert_eq!(hdr.error_mode, ERROR_MODE_LOSSLESS);

        let dec = decode_frame(&sgp, 0, DecodeLevel::L3Full).unwrap();
        for (i, (&orig, &got)) in data.iter().zip(dec.values.iter()).enumerate() {
            assert_eq!(
                orig.to_bits(),
                got.to_bits(),
                "lossless bit mismatch at {i}: orig=0x{:08x}, got=0x{:08x}",
                orig.to_bits(),
                got.to_bits()
            );
        }

        // ROI bit-identity in lossless mode
        let roi = Roi {
            x: 120,
            y: 120,
            width: 15,
            height: 11,
        };
        let sub = decode_roi(&sgp, 0, roi, DecodeLevel::L3Full).unwrap();
        let cropped = crop_level(&dec.values, dec.width, roi);
        for (i, (&a, &b)) in sub.values.iter().zip(cropped.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "lossless ROI mismatch at {i}");
        }
    }
}

#[test]
fn time_series_i_and_p_frames_drift_free_and_roi() {
    let w = 160u32;
    let h = 140u32;
    let eb = 1e-3f32;
    let nd_bits = 0x7FC0_0000u32;
    let mut spec = base_spec(w, h);
    spec.nodata_bits = Some(nd_bits);

    // 10-frame synthetic evolving depth wave with static NoData border
    let mut owned_frames: Vec<Vec<f32>> = Vec::new();
    for t in 0..10usize {
        let mut frame = vec![0.0f32; (w * h) as usize];
        for y in 0..h as usize {
            for x in 0..w as usize {
                if x < 4 || y < 4 {
                    frame[y * w as usize + x] = f32::from_bits(nd_bits);
                } else {
                    let dx = (x as f64 - (35.0 + t as f64 * 8.0)) / 24.0;
                    let dy = (y as f64 - 70.0) / 28.0;
                    let wave = 2.5 * (-(dx * dx + dy * dy)).exp()
                        + 0.02 * (t as f64) * ((x as f64 * 0.05).sin());
                    frame[y * w as usize + x] = wave.max(0.0) as f32;
                }
            }
        }
        owned_frames.push(frame);
    }
    let refs: Vec<&[f32]> = owned_frames.iter().map(Vec::as_slice).collect();

    let sgp = encode_series(&spec, &refs, ErrorBound::Abs(eb), 64, 4).unwrap();
    let hdr = read_header(&sgp).unwrap();
    assert!(hdr.is_time_series());
    assert_eq!(hdr.frame_count, 10);

    let dir = read_frame_directory(&sgp).unwrap();
    assert_eq!(dir.len(), 10);
    for (i, entry) in dir.iter().enumerate() {
        let expected_kind = if i % 4 == 0 {
            FRAME_KIND_KEYFRAME
        } else {
            FRAME_KIND_DELTA_PREV
        };
        assert_eq!(entry.frame_kind, expected_kind);
    }

    let roi_l3 = Roi {
        x: 50,
        y: 50,
        width: 75,
        height: 60,
    };
    let roi_l1 = Roi {
        x: 10,
        y: 10,
        width: 20,
        height: 18,
    };
    for (f, orig) in owned_frames.iter().enumerate() {
        let full = decode_frame(&sgp, f as u32, DecodeLevel::L3Full).unwrap();
        assert_error_bound(orig, &full.values, eb, Some(nd_bits));

        // ROI bit-identical on both I-frames and P-frames at L3 and L1
        let sub_l3 = decode_roi(&sgp, f as u32, roi_l3, DecodeLevel::L3Full).unwrap();
        let crop_l3 = crop_level(&full.values, full.width, roi_l3);
        for (i, (&a, &b)) in sub_l3.values.iter().zip(crop_l3.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "frame {f} L3 ROI mismatch at {i}");
        }

        let full_l1 = decode_frame(&sgp, f as u32, DecodeLevel::L1Coarse).unwrap();
        let sub_l1 = decode_roi(&sgp, f as u32, roi_l1, DecodeLevel::L1Coarse).unwrap();
        let crop_l1 = crop_level(&full_l1.values, full_l1.width, roi_l1);
        for (i, (&a, &b)) in sub_l1.values.iter().zip(crop_l1.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "frame {f} L1 ROI mismatch at {i}");
        }
    }

    // Also test lossless multi-frame P-frames (keyframe_interval = 0)
    let sgp_ll = encode_series(&spec, &refs[..4], ErrorBound::Lossless, 64, 0).unwrap();
    for (f, orig) in owned_frames[..4].iter().enumerate() {
        let dec = decode_frame(&sgp_ll, f as u32, DecodeLevel::L3Full).unwrap();
        for (i, (&a, &b)) in orig.iter().zip(dec.values.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "lossless series mismatch frame {f} cell {i}");
        }
    }
}

#[test]
fn l1_prefix_ratio_and_compression_on_512_dem() {
    let w = 512u32;
    let h = 512u32;
    let spec = base_spec(w, h);
    // Realistic multi-octave DEM with 1/f^2.2 amplitude decay down to ~18 m wavelength
    let mut data = Vec::with_capacity((w * h) as usize);
    let tau = core::f64::consts::TAU;
    for y in 0..h as usize {
        let yf = y as f64;
        for x in 0..w as usize {
            let xf = x as f64;
            let base = 420.0 + 0.18 * xf - 0.12 * yf;
            let oct1 = 115.0 * (tau * (0.866 * xf + 0.5 * yf) / 720.0).sin()
                * (tau * (-0.5 * xf + 0.866 * yf) / 640.0).cos();
            let oct2 = 48.0 * (tau * (0.707 * xf - 0.707 * yf) / 340.0 + 0.7).sin()
                * (tau * (0.707 * xf + 0.707 * yf) / 310.0 + 0.3).cos();
            let oct3 = 16.5 * (tau * xf / 160.0 + 1.4).sin() + 12.0 * (tau * yf / 145.0).cos();
            let oct4 = 4.2 * (tau * xf / 78.0 + 0.4).sin() * (tau * yf / 72.0 + 1.1).cos();
            let oct5 = 0.95 * (tau * (xf + 0.6 * yf) / 38.0).sin()
                + 0.65 * (tau * (0.4 * xf - yf) / 34.0).cos();
            let oct6 = 0.14 * (tau * (xf - 0.3 * yf) / 18.0).sin();
            data.push((base + oct1 + oct2 + oct3 + oct4 + oct5 + oct6) as f32);
        }
    }
    let sgp = encode_grid(&spec, &data, ErrorBound::Abs(1e-3), 128).unwrap();

    let raw_bytes = (w * h * 4) as f64;
    let ratio = raw_bytes / (sgp.len() as f64);
    let summary = inspect_frame_levels(&sgp, 0).unwrap();
    let l1_prefix_pct = (summary.l1_prefix_end as f64) * 100.0 / (sgp.len() as f64);

    assert!(
        ratio >= 8.0,
        "expected >= 8x compression on 512x512 DEM, got {ratio:.2}x ({} bytes)",
        sgp.len()
    );
    assert!(
        l1_prefix_pct <= 10.0,
        "expected L1 prefix <= 10% of total size, got {l1_prefix_pct:.2}% ({} / {} bytes)",
        summary.l1_prefix_end,
        sgp.len()
    );
}

#[test]
fn adversarial_headers_streams_and_non_finite_rejection() {
    let spec = base_spec(64, 64);
    let mut data = synth_terrain(64, 64);

    // 1. Non-finite inputs without NoData sentinel must fail cleanly
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        data[123] = bad;
        assert_eq!(
            encode_grid(&spec, &data, ErrorBound::Abs(1e-3), 64),
            Err(GridError::NonFiniteInput)
        );
        assert_eq!(
            encode_grid(&spec, &data, ErrorBound::Lossless, 64),
            Err(GridError::NonFiniteInput)
        );
    }
    data[123] = 100.0;

    // 2. Invalid encode parameters
    assert_eq!(
        encode_grid(&spec, &data, ErrorBound::Abs(-1.0), 64),
        Err(GridError::InvalidErrorBound)
    );
    assert_eq!(
        encode_grid(&spec, &data, ErrorBound::Abs(f32::NAN), 64),
        Err(GridError::InvalidErrorBound)
    );
    assert_eq!(
        encode_grid(&spec, &data, ErrorBound::Rel(-0.01), 64),
        Err(GridError::InvalidErrorBound)
    );
    assert_eq!(
        encode_grid(&spec, &data, ErrorBound::Abs(1e-3), 32),
        Err(GridError::InvalidTileSize(32))
    );
    assert_eq!(
        encode_grid(&spec, &data[..10], ErrorBound::Abs(1e-3), 64),
        Err(GridError::InputLengthMismatch {
            expected: 4096,
            actual: 10
        })
    );

    let valid = encode_grid(&spec, &data, ErrorBound::Abs(1e-3), 64).unwrap();

    // 3. Truncated files at every boundary up to valid.len() - 1
    for trunc in [0, 1, 4, 32, 63, 64, 70, 79, 80, 95, valid.len() - 1] {
        assert!(
            decode_frame(&valid[..trunc], 0, DecodeLevel::L3Full).is_err(),
            "expected error for truncated length {trunc}"
        );
    }

    // 4. Bad magic & version
    let mut bad_magic = valid.clone();
    bad_magic[0] = b'X';
    assert_eq!(read_header(&bad_magic), Err(GridError::InvalidMagic));

    let mut bad_ver = valid.clone();
    bad_ver[4] = 99;
    assert_eq!(read_header(&bad_ver), Err(GridError::UnsupportedVersion(99)));

    let mut old_ver2 = valid.clone();
    old_ver2[4] = 2;
    assert_eq!(read_header(&old_ver2), Err(GridError::UnsupportedVersion(2)));

    // 5. Header CRC mismatch on single bit flip
    let mut bad_crc = valid.clone();
    bad_crc[10] ^= 0x01;
    assert!(matches!(
        read_header(&bad_crc),
        Err(GridError::HeaderCrcMismatch { .. })
    ));

    // Helper: mutate header [0..60] and recompute valid CRC32C
    let with_recomputed_crc = |mutate: &dyn Fn(&mut [u8])| {
        let mut buf = valid.clone();
        mutate(&mut buf);
        let crc = crc32c(&buf[0..60]);
        buf[60..64].copy_from_slice(&crc.to_le_bytes());
        buf
    };

    // 6. Allocation bomb: width * height > MAX_CELLS and u32 overflow
    let bomb1 = with_recomputed_crc(&|b| {
        b[8..12].copy_from_slice(&32768u32.to_le_bytes());
        b[12..16].copy_from_slice(&32768u32.to_le_bytes());
    });
    assert_eq!(read_header(&bomb1), Err(GridError::DimensionsOverflow));

    let bomb2 = with_recomputed_crc(&|b| {
        b[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
        b[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
    });
    assert_eq!(read_header(&bomb2), Err(GridError::DimensionsOverflow));

    let zero_dim = with_recomputed_crc(&|b| {
        b[8..12].copy_from_slice(&0u32.to_le_bytes());
    });
    assert!(matches!(
        read_header(&zero_dim),
        Err(GridError::InvalidDimensions { .. })
    ));

    let bad_shift = with_recomputed_crc(&|b| {
        b[7] = 12;
    });
    assert!(matches!(
        read_header(&bad_shift),
        Err(GridError::InvalidTileSize(_))
    ));

    let bad_mode = with_recomputed_crc(&|b| {
        b[6] = 9;
    });
    assert_eq!(read_header(&bad_mode), Err(GridError::InvalidErrorMode(9)));

    let bad_tile_cols = with_recomputed_crc(&|b| {
        b[52..56].copy_from_slice(&999u32.to_le_bytes());
    });
    assert_eq!(read_header(&bad_tile_cols), Err(GridError::InvalidTileTable));

    let bad_cell = with_recomputed_crc(&|b| {
        b[40..44].copy_from_slice(&(-1.0f32).to_le_bytes());
    });
    assert_eq!(read_header(&bad_cell), Err(GridError::InvalidCellSize));

    // 7. Out-of-bounds frame directory & P-frame at frame 0
    let mut bad_dir = valid.clone();
    bad_dir[HEADER_LEN..HEADER_LEN + 8].copy_from_slice(&999_999u64.to_le_bytes());
    assert!(decode_frame(&bad_dir, 0, DecodeLevel::L3Full).is_err());

    let mut bad_kind = valid.clone();
    bad_kind[HEADER_LEN + 12] = FRAME_KIND_DELTA_PREV;
    assert_eq!(
        decode_frame(&bad_kind, 0, DecodeLevel::L3Full),
        Err(GridError::InvalidFrameKind(FRAME_KIND_DELTA_PREV))
    );

    // 8. Corrupted tile offset in Tile Index Table
    let mut bad_tile = valid.clone();
    let frame_start = HEADER_LEN + 16;
    bad_tile[frame_start..frame_start + 4].copy_from_slice(&0xFFFF_0000u32.to_le_bytes());
    assert_eq!(
        decode_frame(&bad_tile, 0, DecodeLevel::L3Full),
        Err(GridError::InvalidTileTable)
    );

    // 9. Invalid ROI bounds & frame out of bounds
    assert_eq!(
        decode_frame(&valid, 1, DecodeLevel::L3Full),
        Err(GridError::FrameOutOfBounds {
            frame_idx: 1,
            frame_count: 1
        })
    );
    for bad_roi in [
        Roi { x: 0, y: 0, width: 0, height: 10 },
        Roi { x: 0, y: 0, width: 10, height: 0 },
        Roi { x: 60, y: 0, width: 10, height: 10 },
        Roi { x: u32::MAX, y: 0, width: 1, height: 1 },
    ] {
        assert_eq!(
            decode_roi(&valid, 0, bad_roi, DecodeLevel::L3Full),
            Err(GridError::InvalidRoi)
        );
    }

    // 10. Systematic byte-corruption sweep over payload (must never panic or OOM)
    for pos in (frame_start + 16)..valid.len() {
        let mut mutated = valid.clone();
        mutated[pos] ^= 0xFF;
        let _ = decode_frame(&mutated, 0, DecodeLevel::L3Full);
    }
}

#[test]
fn scalar_and_parallel_bit_exact_parity_across_modes_and_rois() {
    assert_eq!(VERSION, 3);

    // Multi-tile grids (including non-multiple edge tiles and 256-tile mode).
    for &(w, h, tile_size) in &[(512u32, 384u32, 128u32), (300, 270, 64), (520, 515, 256)] {
        let mut spec = base_spec(w, h);
        let nd_bits = (-9999.0f32).to_bits();
        spec.nodata_bits = Some(nd_bits);

        let mut data = synth_terrain(w as usize, h as usize);
        // Sprinkle NoData border + interior holes so bitmask path is tested under both modes.
        for y in 0..h as usize {
            for x in 0..w as usize {
                if x < 3 || (x == y && x % 7 == 0) {
                    data[y * w as usize + x] = f32::from_bits(nd_bits);
                }
            }
        }

        for bound in [ErrorBound::Abs(1e-3), ErrorBound::Rel(1e-4), ErrorBound::Lossless] {
            let sgp_default = encode_grid(&spec, &data, bound, tile_size).unwrap();
            let sgp_scalar = encode_grid_scalar(&spec, &data, bound, tile_size).unwrap();
            assert_eq!(
                sgp_default, sgp_scalar,
                "encoded bytes mismatch (w={w}, h={h}, t={tile_size}, bound={bound:?})"
            );
            assert_eq!(read_header(&sgp_default).unwrap().version, VERSION);

            for level in [DecodeLevel::L1Coarse, DecodeLevel::L2Mid, DecodeLevel::L3Full] {
                let f_def = decode_frame(&sgp_default, 0, level).unwrap();
                let f_sca = decode_frame_scalar(&sgp_default, 0, level).unwrap();
                assert_eq!(f_def.width, f_sca.width);
                assert_eq!(f_def.height, f_sca.height);
                for (i, (&a, &b)) in f_def.values.iter().zip(f_sca.values.iter()).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "frame decode mismatch at {i} (w={w}, h={h}, t={tile_size}, {bound:?}, {level:?})"
                    );
                }

                let (lw, lh) = (f_def.width, f_def.height);
                let roi = Roi {
                    x: lw / 5,
                    y: lh / 5,
                    width: (lw * 3 / 5).max(1),
                    height: (lh * 3 / 5).max(1),
                };
                let r_def = decode_roi(&sgp_default, 0, roi, level).unwrap();
                let r_sca = decode_roi_scalar(&sgp_default, 0, roi, level).unwrap();
                for (i, (&a, &b)) in r_def.values.iter().zip(r_sca.values.iter()).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "ROI scalar/parallel mismatch at {i}");
                }
                let cropped = crop_level(&f_def.values, f_def.width, roi);
                for (i, (&a, &b)) in r_def.values.iter().zip(cropped.iter()).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "ROI crop mismatch at {i}");
                }
            }
        }
    }

    // Multi-frame P-frame series parity.
    let w = 256u32;
    let h = 192u32;
    let spec = base_spec(w, h);
    let f0 = synth_terrain(w as usize, h as usize);
    let f1: Vec<f32> = f0.iter().enumerate().map(|(i, &v)| v + 0.05 * ((i & 31) as f32)).collect();
    let f2: Vec<f32> = f1.iter().enumerate().map(|(i, &v)| v - 0.03 * ((i & 15) as f32)).collect();
    let frames = [f0.as_slice(), f1.as_slice(), f2.as_slice()];

    let s_def = encode_series(&spec, &frames, ErrorBound::Abs(1e-3), 64, 0).unwrap();
    let s_sca = encode_series_scalar(&spec, &frames, ErrorBound::Abs(1e-3), 64, 0).unwrap();
    assert_eq!(s_def, s_sca);

    for f in 0..3u32 {
        let d_def = decode_frame(&s_def, f, DecodeLevel::L3Full).unwrap();
        let d_sca = decode_frame_scalar(&s_def, f, DecodeLevel::L3Full).unwrap();
        for (i, (&a, &b)) in d_def.values.iter().zip(d_sca.values.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "series frame {f} mismatch at {i}");
        }
    }
}

#[test]
fn pframe_outliers_extq_and_degenerate_tile_shapes() {
    for &(w, h, tile_size, eb) in &[
        (1u32, 1u32, 64u32, 1e-3f32),
        (2, 3, 64, 1e-3),
        (7, 5, 64, 1e-3),
        (1, 128, 128, 1e-3),
        (128, 1, 128, 1e-3),
        (17, 19, 64, 5e-4),
        (135, 131, 128, 1e-3),
        (260, 257, 256, 1e-2),
    ] {
        let spec = base_spec(w, h);
        let n = (w * h) as usize;
        let f0 = synth_terrain(w as usize, h as usize);

        // Frame 1: unchanged plateau delta (stresses SUB_ALL_ZERO_Q in P-frames).
        let f1 = f0.clone();

        // Frame 2: cliffs + high-frequency noise + extreme magnitudes (stresses ext_q and outliers
        // across L1 coarse, L1 fine, L2, and L3 B/C/D sub-lattices).
        let mut f2 = f0.clone();
        let mut state: u64 = 0xD1B5_4A32_D192_ED03 ^ u64::from(w) ^ (u64::from(h) << 16);
        for (i, slot) in f2.iter_mut().enumerate() {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            if i % 41 == 0 {
                // Force exact IEEE-754 outlier (f32 ULP > eb).
                *slot = 1.0e8 + ((i % 17) as f32) * 8.0;
            } else if i % 13 == 0 {
                // Force large delta triggering ext_q.
                *slot += if (i & 1) == 0 { 150.0 } else { -150.0 };
            } else {
                let r = ((state >> 40) as f32) / ((1u32 << 24) as f32) - 0.5;
                *slot += r * 2.0;
            }
        }

        // Frame 3: smooth relaxation back from extreme outliers.
        let f3: Vec<f32> = f0
            .iter()
            .enumerate()
            .map(|(i, &v)| if i % 97 == 0 { -2.5e7 } else { v + 0.25 })
            .collect();

        let frames = [f0.as_slice(), f1.as_slice(), f2.as_slice(), f3.as_slice()];
        let sgp = encode_series(&spec, &frames, ErrorBound::Abs(eb), tile_size, 0).unwrap();

        for (fi, orig) in frames.iter().enumerate() {
            let l3 = decode_frame(&sgp, fi as u32, DecodeLevel::L3Full).unwrap();
            assert_error_bound(orig, &l3.values, eb, None);

            let l2 = decode_frame(&sgp, fi as u32, DecodeLevel::L2Mid).unwrap();
            for ly in 0..l2.height {
                for lx in 0..l2.width {
                    let a = orig[(ly * 2 * w + lx * 2) as usize];
                    let b = l2.values[(ly * l2.width + lx) as usize];
                    let err = (f64::from(a) - f64::from(b)).abs();
                    assert!(
                        err <= f64::from(eb) * 0.75,
                        "P-frame {fi} L2 bound violated at ({lx},{ly}) ({w}x{h}): err={err}"
                    );
                }
            }

            let l1 = decode_frame(&sgp, fi as u32, DecodeLevel::L1Coarse).unwrap();
            for ly in 0..l1.height {
                for lx in 0..l1.width {
                    let a = orig[(ly * 4 * w + lx * 4) as usize];
                    let b = l1.values[(ly * l1.width + lx) as usize];
                    let err = (f64::from(a) - f64::from(b)).abs();
                    assert!(
                        err <= f64::from(eb) * 120.0,
                        "P-frame {fi} L1 bound violated at ({lx},{ly}) ({w}x{h}): err={err}"
                    );
                }
            }

            // ROI bit-identity on P-frames.
            let roi = Roi {
                x: w / 3,
                y: h / 3,
                width: (w - w / 3).clamp(1, 70),
                height: (h - h / 3).clamp(1, 70),
            };
            let sub = decode_roi(&sgp, fi as u32, roi, DecodeLevel::L3Full).unwrap();
            let cropped = crop_level(&l3.values, l3.width, roi);
            for (i, (&a, &b)) in sub.values.iter().zip(cropped.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "P-frame {fi} ROI mismatch at {i} ({w}x{h})"
                );
            }
        }
        assert_eq!(n, f0.len());
    }
}

#[test]
fn dispatch_tile_ops_hooks_and_defensive_bounds() {
    use core::sync::atomic::{AtomicUsize, Ordering};
    use sub_gridpack_core::dispatch::{
        decode_frame_scalar_with_ops, decode_frame_with_ops, decode_roi_scalar_with_ops,
        decode_roi_with_ops, decode_tile_lossless_inline, decode_tile_lossy_inline,
        encode_grid_scalar_with_ops, encode_grid_with_ops, encode_series_scalar_with_ops,
        encode_series_with_ops, encode_tile_lossless_inline, encode_tile_lossy_inline,
        EncodedTileLevels, PortableTileOps, TileOps, TileReconState, TileScratch,
    };

    static CALLS: AtomicUsize = AtomicUsize::new(0);

    struct CountingOps;

    impl TileOps for CountingOps {
        fn encode_tile_lossy(
            prev_state: Option<&TileReconState>,
            has_mask: bool,
            tw: usize,
            th: usize,
            eb: f32,
            write_effective_eb: bool,
            need_recon_state: bool,
            scratch: &mut TileScratch,
        ) -> Result<(EncodedTileLevels, Option<TileReconState>), GridError> {
            CALLS.fetch_add(1, Ordering::Relaxed);
            encode_tile_lossy_inline(
                prev_state,
                has_mask,
                tw,
                th,
                eb,
                write_effective_eb,
                need_recon_state,
                scratch,
            )
        }

        fn encode_tile_lossless(
            prev_state: Option<&TileReconState>,
            has_mask: bool,
            tw: usize,
            th: usize,
            need_recon_state: bool,
            scratch: &mut TileScratch,
        ) -> Result<(EncodedTileLevels, Option<TileReconState>), GridError> {
            CALLS.fetch_add(1, Ordering::Relaxed);
            encode_tile_lossless_inline(prev_state, has_mask, tw, th, need_recon_state, scratch)
        }

        fn decode_tile_lossy(
            l1_slice: &[u8],
            l2_slice: &[u8],
            l3_slice: &[u8],
            has_prev: bool,
            tw: usize,
            th: usize,
            header_eb: f32,
            expect_effective_eb: bool,
            target_level: u8,
            scratch: &mut TileScratch,
        ) -> Result<bool, GridError> {
            CALLS.fetch_add(1, Ordering::Relaxed);
            decode_tile_lossy_inline(
                l1_slice,
                l2_slice,
                l3_slice,
                has_prev,
                tw,
                th,
                header_eb,
                expect_effective_eb,
                target_level,
                scratch,
            )
        }

        fn decode_tile_lossless(
            l1_slice: &[u8],
            l2_slice: &[u8],
            l3_slice: &[u8],
            has_prev: bool,
            tw: usize,
            th: usize,
            target_level: u8,
            scratch: &mut TileScratch,
        ) -> Result<bool, GridError> {
            CALLS.fetch_add(1, Ordering::Relaxed);
            decode_tile_lossless_inline(
                l1_slice,
                l2_slice,
                l3_slice,
                has_prev,
                tw,
                th,
                target_level,
                scratch,
            )
        }
    }

    let spec = base_spec(160, 140);
    let f0 = synth_terrain(160, 140);
    let f1: Vec<f32> = f0.iter().map(|&v| v + 0.125).collect();
    let roi = Roi {
        x: 30,
        y: 20,
        width: 100,
        height: 90,
    };

    for bound in [ErrorBound::Abs(1e-3), ErrorBound::Lossless] {
        let p_grid = encode_grid_with_ops::<PortableTileOps>(&spec, &f0, bound, 64).unwrap();
        let c_grid = encode_grid_with_ops::<CountingOps>(&spec, &f0, bound, 64).unwrap();
        let cs_grid = encode_grid_scalar_with_ops::<CountingOps>(&spec, &f0, bound, 64).unwrap();
        assert_eq!(p_grid, c_grid);
        assert_eq!(p_grid, cs_grid);

        let p_series =
            encode_series_with_ops::<PortableTileOps>(&spec, &[&f0, &f1], bound, 64, 0).unwrap();
        let c_series =
            encode_series_with_ops::<CountingOps>(&spec, &[&f0, &f1], bound, 64, 0).unwrap();
        let cs_series =
            encode_series_scalar_with_ops::<CountingOps>(&spec, &[&f0, &f1], bound, 64, 0).unwrap();
        assert_eq!(p_series, c_series);
        assert_eq!(p_series, cs_series);

        let pf = decode_frame_with_ops::<PortableTileOps>(&p_series, 1, DecodeLevel::L3Full).unwrap();
        let cf = decode_frame_with_ops::<CountingOps>(&p_series, 1, DecodeLevel::L3Full).unwrap();
        let csf =
            decode_frame_scalar_with_ops::<CountingOps>(&p_series, 1, DecodeLevel::L3Full).unwrap();
        for (a, (b, c)) in pf
            .values
            .iter()
            .zip(cf.values.iter().zip(csf.values.iter()))
        {
            assert_eq!(a.to_bits(), b.to_bits());
            assert_eq!(a.to_bits(), c.to_bits());
        }

        let pr = decode_roi_with_ops::<PortableTileOps>(&p_series, 1, roi, DecodeLevel::L3Full)
            .unwrap();
        let cr = decode_roi_with_ops::<CountingOps>(&p_series, 1, roi, DecodeLevel::L3Full).unwrap();
        let csr =
            decode_roi_scalar_with_ops::<CountingOps>(&p_series, 1, roi, DecodeLevel::L3Full)
                .unwrap();
        for (a, (b, c)) in pr
            .values
            .iter()
            .zip(cr.values.iter().zip(csr.values.iter()))
        {
            assert_eq!(a.to_bits(), b.to_bits());
            assert_eq!(a.to_bits(), c.to_bits());
        }
    }

    assert!(CALLS.load(Ordering::Relaxed) > 0);

    // Defensive bounds checks on direct inline entry points.
    let mut scratch = TileScratch::default();
    assert!(matches!(
        encode_tile_lossy_inline(None, false, 0, 64, 1e-3, false, false, &mut scratch),
        Err(GridError::InvalidTileSize(64))
    ));
    assert!(matches!(
        encode_tile_lossy_inline(None, false, 257, 64, 1e-3, false, false, &mut scratch),
        Err(GridError::InvalidTileSize(257))
    ));
    assert!(matches!(
        decode_tile_lossy_inline(&[], &[], &[], false, 0, 64, 1e-3, false, 3, &mut scratch),
        Err(GridError::InvalidTileSize(64))
    ));
    assert!(matches!(
        decode_tile_lossless_inline(&[], &[], &[], false, 257, 64, 3, &mut scratch),
        Err(GridError::InvalidTileSize(257))
    ));
}

#[test]
fn lossless_rejects_non_canonical_nan_payloads() {
    let canonical_qnan = 0x7FC0_0000u32;
    let payload_nan = 0x7FC0_1234u32;
    let mut spec = base_spec(8, 8);
    spec.nodata_bits = Some(canonical_qnan);

    let mut data = synth_terrain(8, 8);
    data[5] = f32::from_bits(payload_nan);

    for bound in [
        ErrorBound::Lossless,
        ErrorBound::Abs(0.0),
        ErrorBound::Rel(0.0),
    ] {
        assert_eq!(
            encode_grid(&spec, &data, bound, 64),
            Err(GridError::NonFiniteInput),
            "expected NonFiniteInput for non-canonical NaN under {bound:?}"
        );
    }

    // Exact canonical sentinel succeeds and round-trips bit-exact.
    data[5] = f32::from_bits(canonical_qnan);
    for bound in [ErrorBound::Lossless, ErrorBound::Abs(0.0)] {
        let sgp = encode_grid(&spec, &data, bound, 64).unwrap();
        let dec = decode_frame(&sgp, 0, DecodeLevel::L3Full).unwrap();
        for (i, (&orig, &got)) in data.iter().zip(dec.values.iter()).enumerate() {
            assert_eq!(orig.to_bits(), got.to_bits(), "bit mismatch at {i} ({bound:?})");
        }
    }
}

#[test]
fn lossy_never_manufactures_finite_nodata_sentinel() {
    // Minimal 2-cell reproducer: [1.92, 0.1] with +0.0 sentinel and Abs(1.0).
    let mut spec2 = base_spec(2, 1);
    let zero_bits = 0.0f32.to_bits();
    spec2.nodata_bits = Some(zero_bits);
    let data2 = [1.92f32, 0.1f32];
    let sgp2 = encode_grid(&spec2, &data2, ErrorBound::Abs(1.0), 64).unwrap();
    let dec2 = decode_frame(&sgp2, 0, DecodeLevel::L3Full).unwrap();
    assert_error_bound(&data2, &dec2.values, 1.0, Some(zero_bits));
    assert_ne!(dec2.values[1].to_bits(), zero_bits);

    // 2D multi-frame I+P grid with valid values hovering near a finite NoData sentinel (+0.0 and -9999.0),
    // plus an all-NoData tile to confirm no bloat/regression.
    let w = 132u32;
    let h = 68u32;
    for sentinel in [0.0f32, -9999.0f32] {
        let nd_bits = sentinel.to_bits();
        let mut spec = base_spec(w, h);
        spec.nodata_bits = Some(nd_bits);

        let mut f0 = vec![0.0f32; (w * h) as usize];
        let mut f1 = vec![0.0f32; (w * h) as usize];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let idx = y * w as usize + x;
                if (64..128).contains(&x) && y < 64 {
                    // Entire 64x64 tile all-NoData.
                    f0[idx] = sentinel;
                    f1[idx] = sentinel;
                } else if x == 0 && y == 0 {
                    f0[idx] = sentinel + 1.92;
                    f1[idx] = sentinel + 1.92;
                } else {
                    f0[idx] = sentinel + 0.05 + ((x + y) % 5) as f32 * 0.02;
                    f1[idx] = sentinel + 0.03 + ((x * 3 + y) % 7) as f32 * 0.01;
                }
            }
        }
        let sgp = encode_series(&spec, &[&f0, &f1], ErrorBound::Abs(1.0), 64, 0).unwrap();
        for (fi, orig) in [&f0, &f1].iter().enumerate() {
            for level in [DecodeLevel::L1Coarse, DecodeLevel::L2Mid, DecodeLevel::L3Full] {
                let dec = decode_frame(&sgp, fi as u32, level).unwrap();
                let s = level.stride();
                for ly in 0..dec.height {
                    for lx in 0..dec.width {
                        let a = orig[(ly * s * w + lx * s) as usize];
                        let b = dec.values[(ly * dec.width + lx) as usize];
                        if a.to_bits() == nd_bits {
                            assert_eq!(b.to_bits(), nd_bits);
                        } else {
                            assert_ne!(
                                b.to_bits(),
                                nd_bits,
                                "valid cell collided with sentinel {sentinel} at frame {fi} {level:?} ({lx},{ly})"
                            );
                        }
                    }
                }
            }
            let full = decode_frame(&sgp, fi as u32, DecodeLevel::L3Full).unwrap();
            assert_error_bound(orig, &full.values, 1.0, Some(nd_bits));
        }
    }
}

#[test]
fn lossless_canonicalizes_non_finite_predictors() {
    // Triggers (+inf) + (-inf) = NaN inside `predict_1d_row_odd` on finite inputs.
    let spec5 = base_spec(5, 1);
    let data5 = [f32::MAX, 0.0f32, -f32::MAX, 0.0f32, 0.0f32];
    let sgp5 = encode_grid(&spec5, &data5, ErrorBound::Lossless, 64).unwrap();
    let dec5 = decode_frame(&sgp5, 0, DecodeLevel::L3Full).unwrap();
    for (i, (&a, &b)) in data5.iter().zip(dec5.values.iter()).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "1D overflow lossless mismatch at {i}");
    }

    // 2D multi-frame lossless I+P series with ±f32::MAX across L1/L2/L3 stencils.
    let w = 17u32;
    let h = 15u32;
    let spec = base_spec(w, h);
    let n = (w * h) as usize;
    let mut f0 = vec![0.0f32; n];
    let mut f1 = vec![0.0f32; n];
    for i in 0..n {
        f0[i] = match i % 5 {
            0 => f32::MAX,
            2 => -f32::MAX,
            _ => 0.0,
        };
        f1[i] = match (i + 1) % 5 {
            0 => -f32::MAX,
            2 => f32::MAX,
            _ => -0.0,
        };
    }
    let sgp = encode_series(&spec, &[&f0, &f1], ErrorBound::Lossless, 64, 0).unwrap();
    for (fi, orig) in [&f0, &f1].iter().enumerate() {
        let dec = decode_frame(&sgp, fi as u32, DecodeLevel::L3Full).unwrap();
        for (i, (&a, &b)) in orig.iter().zip(dec.values.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "2D overflow lossless mismatch frame {fi} cell {i}"
            );
        }
    }
}

#[test]
fn rel_error_bound_rounds_downward_for_subnormal_range() {
    let min_sub = f32::from_bits(1);
    let spec = base_spec(2, 1);
    let data = [0.0f32, min_sub];
    let rel = 0.75f32;
    let exact = (f64::from(min_sub) - 0.0) * f64::from(rel);

    let eb = compute_rel_error_bound(&data, None, rel);
    assert!(
        f64::from(eb) <= exact,
        "compute_rel_error_bound rounded up: eb={eb:e} > exact={exact:e}"
    );
    assert_eq!(eb, 0.0);

    let sgp = encode_grid(&spec, &data, ErrorBound::Rel(rel), 64).unwrap();
    let dec = decode_frame(&sgp, 0, DecodeLevel::L3Full).unwrap();
    for (i, (&a, &b)) in data.iter().zip(dec.values.iter()).enumerate() {
        let err = (f64::from(a) - f64::from(b)).abs();
        assert!(
            err <= exact,
            "subnormal REL bound violated at {i}: err={err:e} > exact={exact:e}"
        );
    }

    // Signed-zero NoData collision under zero effective bound (`Rel(0.5)` on subnormal range):
    // valid `-0.0` must not decode to finite NoData sentinel `+0.0`.
    let mut spec3 = base_spec(3, 1);
    let zero_bits = 0.0f32.to_bits();
    spec3.nodata_bits = Some(zero_bits);
    let f0 = [min_sub, -0.0f32, -0.0f32];
    let f1 = [-0.0f32, -0.0f32, -0.0f32];
    let sgp_z = encode_series(&spec3, &[&f0, &f1], ErrorBound::Rel(0.5), 64, 0).unwrap();
    for (fi, orig) in [&f0, &f1].iter().enumerate() {
        for level in [DecodeLevel::L1Coarse, DecodeLevel::L2Mid, DecodeLevel::L3Full] {
            let d = decode_frame(&sgp_z, fi as u32, level).unwrap();
            for (i, &val) in d.values.iter().enumerate() {
                assert_ne!(
                    val.to_bits(),
                    zero_bits,
                    "signed-zero collision at frame {fi} {level:?} cell {i}"
                );
            }
        }
        let full = decode_frame(&sgp_z, fi as u32, DecodeLevel::L3Full).unwrap();
        assert_error_bound(orig.as_slice(), &full.values, 0.0, Some(zero_bits));
    }

    // L1 coarse bound must round downward so `|orig - l1| <= 120.0 * f64::from(eb)` strictly holds.
    let eb_up = f32::from_bits(0x3f80_0001);
    let spec5 = base_spec(5, 1);
    let huge = (1u64 << 33) as f32;
    let p0 = [huge, huge, huge, huge, huge];
    let p1 = [0.0f32, 0.0f32, 0.0f32, 0.0f32, 120.0f32 + 2.0f32.powi(-16)];
    let sgp_l1 = encode_series(&spec5, &[&p0, &p1], ErrorBound::Abs(eb_up), 64, 0).unwrap();
    let l1_f1 = decode_frame(&sgp_l1, 1, DecodeLevel::L1Coarse).unwrap();
    for lx in 0..l1_f1.width {
        let orig = p1[(lx * 4) as usize];
        let got = l1_f1.values[lx as usize];
        let err = (f64::from(orig) - f64::from(got)).abs();
        assert!(
            err <= 120.0 * f64::from(eb_up),
            "L1 coarse bound violated at lx={lx}: err={err} > {}",
            120.0 * f64::from(eb_up)
        );
    }
}
