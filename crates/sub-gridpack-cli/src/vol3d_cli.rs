//! CLI handlers for additive `SGP1` v5 volumetric 3D commands (`pack3d`, `unpack3d`,
//! `roi3d`, `slice`) plus 3D `info` and `verify` inspection.

use std::fs;

use sub_gridpack_core::{
    compute_rel_error_bound, decode_slice, encode_volume_series, inspect_volume_frame_levels,
    read_volume_header, AxisUnitKind, BrickConfig3D, DecodeLevel, ErrorBound, Roi3D, SliceAxis,
    Vol3DOptions, VolumeSpec, DEFAULT_L1_COARSE_MULT, DEFAULT_NODATA_BITS, FLAG_HAS_NODATA,
};
use sub_gridpack_simd::{decode_roi3d, decode_volume};

use crate::inspect::error_mode_name;
use crate::{
    next_arg, parse_f32, parse_f64, parse_level, parse_nodata, parse_u32, read_raw_f32,
    write_raw_f32,
};

fn parse_brick_size(s: &str, name: &str) -> Result<u32, String> {
    let v = parse_u32(s, name)?;
    if matches!(v, 16 | 32 | 64) {
        Ok(v)
    } else {
        Err(format!("{name} must be 16, 32, or 64"))
    }
}

fn parse_axis_unit(s: &str) -> Result<AxisUnitKind, String> {
    match s.to_ascii_lowercase().as_str() {
        "m" | "meters" => Ok(AxisUnitKind::Meters),
        "1/m" | "reciprocal" | "reciprocal_meter" => Ok(AxisUnitKind::ReciprocalMeter),
        "none" | "dimensionless" => Ok(AxisUnitKind::Dimensionless),
        _ => Err(format!(
            "invalid --axis-unit '{s}' (expected m, 1/m, or none)"
        )),
    }
}

fn synthetic_volume(w: u32, h: u32, d: u32, frame: u32) -> Vec<f32> {
    let mut out = Vec::with_capacity((w as usize) * (h as usize) * (d as usize));
    let phase = frame as f32 * 0.15;
    for z in 0..d {
        let zf = z as f32 / d as f32;
        for y in 0..h {
            let yf = y as f32 / h as f32;
            for x in 0..w {
                let xf = x as f32 / w as f32;
                let v = 120.0
                    + 35.0 * (xf * 5.0 + 0.3 + phase).sin() * (zf * 4.0 + 0.2).cos()
                    + 22.0 * (yf * 4.0 + 0.8).cos()
                    + 10.0 * (zf * 6.0 - phase).sin()
                    + 4.0 * xf * yf * zf;
                out.push(v);
            }
        }
    }
    out
}

pub fn cmd_pack3d(args: &[String]) -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut width: Option<u32> = None;
    let mut height: Option<u32> = None;
    let mut depth: Option<u32> = None;
    let mut frames = 1u32;
    let mut abs_err = 1e-3f32;
    let mut rel_err: Option<f32> = None;
    let mut lossless = false;
    let mut brick_xy = 32u32;
    let mut brick_z = 32u32;
    let mut origin = [0.0f64; 3];
    let mut cell_size = [1.0f32; 3];
    let mut origin_bottom_left = false;
    let mut origin_z_reversed = false;
    let mut axis_unit_kind = AxisUnitKind::Meters;
    let mut nodata_bits: Option<u32> = None;
    let mut hpez_autotune = true;
    let mut bias_neutral_quant = false;
    let mut periodic_xyz = false;
    let mut keyframe_interval = 10u32;
    let mut synthetic = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--width" => width = Some(parse_u32(next_arg(args, &mut i, "--width")?, "--width")?),
            "--height" => {
                height = Some(parse_u32(next_arg(args, &mut i, "--height")?, "--height")?)
            }
            "--depth" => depth = Some(parse_u32(next_arg(args, &mut i, "--depth")?, "--depth")?),
            "--frames" => frames = parse_u32(next_arg(args, &mut i, "--frames")?, "--frames")?,
            "--error-bound" => {
                abs_err = parse_f32(next_arg(args, &mut i, "--error-bound")?, "--error-bound")?
            }
            "--rel-error" => {
                rel_err = Some(parse_f32(
                    next_arg(args, &mut i, "--rel-error")?,
                    "--rel-error",
                )?)
            }
            "--lossless" => lossless = true,
            "--brick-xy" => {
                brick_xy = parse_brick_size(next_arg(args, &mut i, "--brick-xy")?, "--brick-xy")?
            }
            "--brick-z" => {
                brick_z = parse_brick_size(next_arg(args, &mut i, "--brick-z")?, "--brick-z")?
            }
            "--origin-x" => {
                origin[0] = parse_f64(next_arg(args, &mut i, "--origin-x")?, "--origin-x")?
            }
            "--origin-y" => {
                origin[1] = parse_f64(next_arg(args, &mut i, "--origin-y")?, "--origin-y")?
            }
            "--origin-z" => {
                origin[2] = parse_f64(next_arg(args, &mut i, "--origin-z")?, "--origin-z")?
            }
            "--cell-size-x" => {
                cell_size[0] = parse_f32(next_arg(args, &mut i, "--cell-size-x")?, "--cell-size-x")?
            }
            "--cell-size-y" => {
                cell_size[1] = parse_f32(next_arg(args, &mut i, "--cell-size-y")?, "--cell-size-y")?
            }
            "--cell-size-z" => {
                cell_size[2] = parse_f32(next_arg(args, &mut i, "--cell-size-z")?, "--cell-size-z")?
            }
            "--origin-bottom-left" => origin_bottom_left = true,
            "--origin-z-reversed" => origin_z_reversed = true,
            "--axis-unit" => {
                axis_unit_kind = parse_axis_unit(next_arg(args, &mut i, "--axis-unit")?)?
            }
            "--nodata" => nodata_bits = Some(parse_nodata(next_arg(args, &mut i, "--nodata")?)?),
            "--no-autotune" => hpez_autotune = false,
            "--bias-neutral" => bias_neutral_quant = true,
            "--periodic" => periodic_xyz = true,
            "--keyframe-interval" => {
                keyframe_interval = parse_u32(
                    next_arg(args, &mut i, "--keyframe-interval")?,
                    "--keyframe-interval",
                )?;
            }
            "--synthetic" => synthetic = true,
            "-o" | "--output" => output = Some(next_arg(args, &mut i, "-o/--output")?.to_string()),
            other if other.starts_with('-') => {
                return Err(format!("unknown pack3d option '{other}'"))
            }
            pos => {
                if input.is_some() {
                    return Err("pack3d accepts at most one input raw file".into());
                }
                input = Some(pos.to_string());
            }
        }
        i += 1;
    }

    let w = width.ok_or_else(|| "pack3d requires --width".to_string())?;
    let h = height.ok_or_else(|| "pack3d requires --height".to_string())?;
    let d = depth.ok_or_else(|| "pack3d requires --depth".to_string())?;
    let out_path = output.ok_or_else(|| "pack3d requires -o/--output".to_string())?;
    if frames == 0 {
        return Err("--frames must be >= 1".into());
    }
    let voxels = (w as usize)
        .checked_mul(h as usize)
        .and_then(|v| v.checked_mul(d as usize))
        .ok_or_else(|| "3D dimensions overflow".to_string())?;
    let total = voxels
        .checked_mul(frames as usize)
        .ok_or_else(|| "3D total sample count overflow".to_string())?;
    let data = if synthetic {
        let mut buf = Vec::with_capacity(total);
        for f in 0..frames {
            buf.extend_from_slice(&synthetic_volume(w, h, d, f));
        }
        buf
    } else {
        let in_path = input.ok_or_else(|| "pack3d requires IN.raw or --synthetic".to_string())?;
        read_raw_f32(&in_path, total)?
    };
    let frame_refs: Vec<&[f32]> = (0..frames as usize)
        .map(|f| &data[f * voxels..(f + 1) * voxels])
        .collect();
    let bound = if lossless {
        ErrorBound::Lossless
    } else if let Some(rel) = rel_err {
        ErrorBound::Rel(rel)
    } else {
        ErrorBound::Abs(abs_err)
    };
    let spec = VolumeSpec {
        width: w,
        height: h,
        depth: d,
        origin_xyz: origin,
        cell_size_xyz: cell_size,
        origin_bottom_left,
        origin_z_reversed,
        axis_unit_kind,
        nodata_bits,
    };
    let opts = Vol3DOptions {
        bricks: BrickConfig3D { brick_xy, brick_z },
        hpez_autotune,
        bias_neutral_quant,
        periodic_xyz,
        l1_coarse_mult: DEFAULT_L1_COARSE_MULT,
        keyframe_interval,
    };
    let sgp = encode_volume_series(&spec, &frame_refs, bound, &opts)
        .map_err(|e| format!("SGP1 v5 encode failed: {e}"))?;
    fs::write(&out_path, &sgp).map_err(|e| format!("failed to write '{out_path}': {e}"))?;
    let raw_bytes = total * 4;
    let ratio = (raw_bytes as f64) / (sgp.len() as f64);
    println!(
        "packed3d {} -> {}x{}x{}x{} raw_bytes={} sgp_bytes={} ratio={:.2}x bricks={}x{}x{}",
        out_path,
        w,
        h,
        d,
        frames,
        raw_bytes,
        sgp.len(),
        ratio,
        brick_xy,
        brick_xy,
        brick_z
    );
    Ok(())
}

pub fn cmd_unpack3d(args: &[String]) -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut frame_idx = 0u32;
    let mut level = DecodeLevel::L3Full;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => output = Some(next_arg(args, &mut i, "-o/--output")?.to_string()),
            "--frame" => frame_idx = parse_u32(next_arg(args, &mut i, "--frame")?, "--frame")?,
            "--level" => level = parse_level(next_arg(args, &mut i, "--level")?)?,
            other if other.starts_with('-') => {
                return Err(format!("unknown unpack3d option '{other}'"))
            }
            pos => {
                if input.is_some() {
                    return Err("unpack3d accepts a single IN.sgp path".into());
                }
                input = Some(pos.to_string());
            }
        }
        i += 1;
    }
    let in_path = input.ok_or_else(|| "unpack3d requires IN.sgp".to_string())?;
    let out_path = output.ok_or_else(|| "unpack3d requires -o/--output".to_string())?;
    let sgp = fs::read(&in_path).map_err(|e| format!("failed to read '{in_path}': {e}"))?;
    let vol =
        decode_volume(&sgp, frame_idx, level).map_err(|e| format!("SGP1 v5 decode failed: {e}"))?;
    write_raw_f32(&out_path, &vol.values)?;
    println!(
        "unpacked3d {} -> {}x{}x{} frame={} level=l{}",
        out_path,
        vol.width,
        vol.height,
        vol.depth,
        frame_idx,
        level_num(level)
    );
    Ok(())
}

pub fn cmd_roi3d(args: &[String]) -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut x = 0u32;
    let mut y = 0u32;
    let mut z = 0u32;
    let mut width: Option<u32> = None;
    let mut height: Option<u32> = None;
    let mut depth: Option<u32> = None;
    let mut frame_idx = 0u32;
    let mut level = DecodeLevel::L3Full;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => output = Some(next_arg(args, &mut i, "-o/--output")?.to_string()),
            "--x" => x = parse_u32(next_arg(args, &mut i, "--x")?, "--x")?,
            "--y" => y = parse_u32(next_arg(args, &mut i, "--y")?, "--y")?,
            "--z" => z = parse_u32(next_arg(args, &mut i, "--z")?, "--z")?,
            "--width" => width = Some(parse_u32(next_arg(args, &mut i, "--width")?, "--width")?),
            "--height" => {
                height = Some(parse_u32(next_arg(args, &mut i, "--height")?, "--height")?)
            }
            "--depth" => depth = Some(parse_u32(next_arg(args, &mut i, "--depth")?, "--depth")?),
            "--frame" => frame_idx = parse_u32(next_arg(args, &mut i, "--frame")?, "--frame")?,
            "--level" => level = parse_level(next_arg(args, &mut i, "--level")?)?,
            other if other.starts_with('-') => {
                return Err(format!("unknown roi3d option '{other}'"))
            }
            pos => {
                if input.is_some() {
                    return Err("roi3d accepts a single IN.sgp path".into());
                }
                input = Some(pos.to_string());
            }
        }
        i += 1;
    }
    let in_path = input.ok_or_else(|| "roi3d requires IN.sgp".to_string())?;
    let out_path = output.ok_or_else(|| "roi3d requires -o/--output".to_string())?;
    let w = width.ok_or_else(|| "roi3d requires --width".to_string())?;
    let h = height.ok_or_else(|| "roi3d requires --height".to_string())?;
    let d = depth.ok_or_else(|| "roi3d requires --depth".to_string())?;
    let sgp = fs::read(&in_path).map_err(|e| format!("failed to read '{in_path}': {e}"))?;
    let vol = decode_roi3d(
        &sgp,
        frame_idx,
        Roi3D {
            x,
            y,
            z,
            width: w,
            height: h,
            depth: d,
        },
        level,
    )
    .map_err(|e| format!("roi3d decode failed: {e}"))?;
    write_raw_f32(&out_path, &vol.values)?;
    println!(
        "roi3d {} -> ({},{},{}) {}x{}x{} frame={} level=l{}",
        out_path,
        x,
        y,
        z,
        vol.width,
        vol.height,
        vol.depth,
        frame_idx,
        level_num(level)
    );
    Ok(())
}

pub fn cmd_slice(args: &[String]) -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut axis = String::from("xy");
    let mut index = 0u32;
    let mut frame_idx = 0u32;
    let mut level = DecodeLevel::L3Full;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => output = Some(next_arg(args, &mut i, "-o/--output")?.to_string()),
            "--axis" => axis = next_arg(args, &mut i, "--axis")?.to_ascii_lowercase(),
            "--index" => index = parse_u32(next_arg(args, &mut i, "--index")?, "--index")?,
            "--frame" => frame_idx = parse_u32(next_arg(args, &mut i, "--frame")?, "--frame")?,
            "--level" => level = parse_level(next_arg(args, &mut i, "--level")?)?,
            other if other.starts_with('-') => {
                return Err(format!("unknown slice option '{other}'"))
            }
            pos => {
                if input.is_some() {
                    return Err("slice accepts a single IN.sgp path".into());
                }
                input = Some(pos.to_string());
            }
        }
        i += 1;
    }
    let in_path = input.ok_or_else(|| "slice requires IN.sgp".to_string())?;
    let out_path = output.ok_or_else(|| "slice requires -o/--output".to_string())?;
    let slice = match axis.as_str() {
        "xy" => SliceAxis::Xy { z: index },
        "xz" => SliceAxis::Xz { y: index },
        "yz" => SliceAxis::Yz { x: index },
        other => return Err(format!("invalid --axis '{other}' (expected xy, xz, or yz)")),
    };
    let sgp = fs::read(&in_path).map_err(|e| format!("failed to read '{in_path}': {e}"))?;
    let grid = decode_slice(&sgp, frame_idx, slice, level)
        .map_err(|e| format!("slice decode failed: {e}"))?;
    write_raw_f32(&out_path, &grid.values)?;
    println!(
        "slice {} -> axis={} index={} {}x{} frame={} level=l{}",
        out_path,
        axis,
        index,
        grid.width,
        grid.height,
        frame_idx,
        level_num(level)
    );
    Ok(())
}

pub fn print_info_vol3d(path: &str, sgp: &[u8], json: bool) -> Result<(), String> {
    let (h, ext) = read_volume_header(sgp).map_err(|e| format!("{e}"))?;
    let f0 = inspect_volume_frame_levels(sgp, 0).map_err(|e| format!("{e}"))?;
    let raw_bytes = u64::from(h.width)
        * u64::from(h.height)
        * u64::from(ext.depth)
        * u64::from(h.frame_count)
        * 4;
    let ratio = (raw_bytes as f64) / (sgp.len().max(1) as f64);
    if json {
        println!(
            "{{\"version\":{},\"volumetric_3d\":true,\"width\":{},\"height\":{},\"depth\":{},\"frame_count\":{},\"brick_xy\":{},\"brick_z\":{},\"error_mode\":\"{}\",\"error_bound\":{},\"file_bytes\":{},\"raw_f32_bytes\":{},\"ratio\":{:.4},\"l1_prefix_end\":{},\"ext_crc32\":{}}}",
            h.version, h.width, h.height, ext.depth, h.frame_count, h.tile_size(), ext.brick_z(),
            error_mode_name(h.error_mode), h.error_bound, sgp.len(), raw_bytes, ratio, f0.l1_prefix_end, ext.ext_crc32
        );
    } else {
        println!("file {path}");
        println!("sgp_version {} (volumetric_3d=true)", h.version);
        println!(
            "dimensions {}x{}x{} frames={}",
            h.width, h.height, ext.depth, h.frame_count
        );
        println!(
            "bricks {}x{}x{} ({}x{}x{} grid)",
            h.tile_size(),
            ext.brick_z(),
            ext.brick_z(),
            h.tile_cols,
            h.tile_rows,
            ext.brick_cols_z
        );
        println!(
            "error_mode {} error_bound {}",
            error_mode_name(h.error_mode),
            h.error_bound
        );
        println!(
            "size_bytes {} raw_f32_bytes {} ratio={:.2}x",
            sgp.len(),
            raw_bytes,
            ratio
        );
        println!(
            "l1_prefix_end {} ({:.2}% of file)",
            f0.l1_prefix_end,
            (f0.l1_prefix_end as f64) * 100.0 / (sgp.len().max(1) as f64)
        );
        println!(
            "header_crc32 0x{:08x} ext_crc32 0x{:08x}",
            h.header_crc32, ext.ext_crc32
        );
    }
    Ok(())
}

pub fn verify_vol3d(
    path: &str,
    sgp: &[u8],
    reference: Option<&str>,
    single_frame: Option<u32>,
) -> Result<(), String> {
    let (h, ext) = read_volume_header(sgp).map_err(|e| format!("{e}"))?;
    let voxels = (h.width as usize) * (h.height as usize) * (ext.depth as usize);
    let nd_opt = if (h.flags & FLAG_HAS_NODATA) != 0 {
        Some(h.nodata_bits)
    } else {
        None
    };
    let frames: Vec<u32> = match single_frame {
        Some(f) if f < h.frame_count => vec![f],
        Some(f) => {
            return Err(format!(
                "--frame {f} out of range (frame_count={})",
                h.frame_count
            ))
        }
        None => (0..h.frame_count).collect(),
    };
    let ref_data = match reference {
        Some(rp) => Some(read_raw_f32(rp, voxels * frames.len())?),
        None => None,
    };
    let mut worst_err = 0.0f32;
    for (pi, &fi) in frames.iter().enumerate() {
        let _l1 = decode_volume(sgp, fi, DecodeLevel::L1Coarse)
            .map_err(|e| format!("frame {fi} L1 failed: {e}"))?;
        let _l2 = decode_volume(sgp, fi, DecodeLevel::L2Mid)
            .map_err(|e| format!("frame {fi} L2 failed: {e}"))?;
        let l3 = decode_volume(sgp, fi, DecodeLevel::L3Full)
            .map_err(|e| format!("frame {fi} L3 failed: {e}"))?;
        let rx = (h.width / 5).min(h.width.saturating_sub(1));
        let ry = (h.height / 3).min(h.height.saturating_sub(1));
        let rz = (ext.depth / 3).min(ext.depth.saturating_sub(1));
        let rw = (h.width - rx).min((h.width / 2).max(1));
        let rh = (h.height - ry).min((h.height / 2).max(1));
        let rd = (ext.depth - rz).min((ext.depth / 2).max(1));
        let sub = decode_roi3d(
            sgp,
            fi,
            Roi3D {
                x: rx,
                y: ry,
                z: rz,
                width: rw,
                height: rh,
                depth: rd,
            },
            DecodeLevel::L3Full,
        )
        .map_err(|e| format!("frame {fi} roi3d failed: {e}"))?;
        for dz in 0..rd as usize {
            for dy in 0..rh as usize {
                for dx in 0..rw as usize {
                    let fv = l3.values[((rz as usize + dz) * h.height as usize
                        + (ry as usize + dy))
                        * h.width as usize
                        + (rx as usize + dx)];
                    let rv = sub.values[(dz * rh as usize + dy) * rw as usize + dx];
                    if fv.to_bits() != rv.to_bits() {
                        return Err(format!("frame {fi} roi3d mismatch at ({dx},{dy},{dz})"));
                    }
                }
            }
        }
        if let Some(ref all) = ref_data {
            let rslice = &all[pi * voxels..(pi + 1) * voxels];
            if h.error_mode == 2 {
                for (idx, (&a, &b)) in rslice.iter().zip(l3.values.iter()).enumerate() {
                    if a.to_bits() != b.to_bits() {
                        return Err(format!("frame {fi} lossless mismatch at {idx}"));
                    }
                }
            } else {
                let eb = match h.error_mode {
                    0 => h.error_bound,
                    1 => compute_rel_error_bound(rslice, nd_opt, h.error_bound),
                    _ => return Err("unsupported error_mode".into()),
                };
                for (&a, &b) in rslice.iter().zip(l3.values.iter()) {
                    if nd_opt.is_some_and(|nd| a.to_bits() == nd || !a.is_finite()) {
                        if b.to_bits() != nd_opt.unwrap_or(DEFAULT_NODATA_BITS) {
                            return Err("NoData sentinel mismatch".into());
                        }
                    } else {
                        let e = (a - b).abs();
                        if e > eb {
                            return Err(format!("frame {fi} error {e} > {eb}"));
                        }
                        if e > worst_err {
                            worst_err = e;
                        }
                    }
                }
            }
        }
    }
    println!(
        "verify3d path {} ok=true frames={} header_crc32=0x{:08x} ext_crc32=0x{:08x} roi3d_bit_exact=true max_abs_err={:.9}",
        path, frames.len(), h.header_crc32, ext.ext_crc32, worst_err
    );
    Ok(())
}

const fn level_num(lv: DecodeLevel) -> u8 {
    match lv {
        DecodeLevel::L1Coarse => 1,
        DecodeLevel::L2Mid => 2,
        DecodeLevel::L3Full => 3,
    }
}
