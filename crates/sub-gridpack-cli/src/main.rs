//! `sub-gridpack` CLI: pack, unpack, roi, info, verify, measure.

mod inspect;
mod measure;
mod synthetic;
mod vol3d_cli;

use std::env;
use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::process;

use sub_gridpack_core::{compute_rel_error_bound, DecodeLevel, ErrorBound, GridSpec, Roi};
use sub_gridpack_simd::{decode_frame, decode_roi, encode_grid, encode_series};

use crate::inspect::{error_mode_name, inspect_container};
use crate::measure::{compute_max_abs_err, run_measure, verify_roi_crop_exact, MeasureOptions};
use crate::synthetic::{
    generate_synthetic_dem, generate_synthetic_flood_series, DEFAULT_NODATA_BITS,
};

const FLAG_HAS_NODATA: u8 = 1 << 0;
const FLAG_ORIGIN_BOTTOM_LEFT: u8 = 1 << 1;
const FLAG_TIME_SERIES: u8 = 1 << 2;
const FLAG_LOSSLESS: u8 = 1 << 3;

fn main() {
    let mut args = env::args().skip(1);
    let Some(cmd) = args.next() else {
        usage_and_exit();
    };
    let rest: Vec<String> = args.collect();
    let result = match cmd.as_str() {
        "pack" => cmd_pack(&rest),
        "unpack" => cmd_unpack(&rest),
        "roi" => cmd_roi(&rest),
        "pack3d" => vol3d_cli::cmd_pack3d(&rest),
        "unpack3d" => vol3d_cli::cmd_unpack3d(&rest),
        "roi3d" => vol3d_cli::cmd_roi3d(&rest),
        "slice" => vol3d_cli::cmd_slice(&rest),
        "info" => cmd_info(&rest),
        "verify" => cmd_verify(&rest),
        "measure" => cmd_measure(&rest),
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        "-V" | "--version" => {
            println!("sub-gridpack {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        other => Err(format!("unknown command '{other}' (try --help)")),
    };
    if let Err(e) = result {
        let _ = writeln!(io::stderr(), "sub-gridpack: {e}");
        process::exit(1);
    }
}

fn print_usage() {
    println!(
        "sub-gridpack {} — SGP1 progressive 2D scientific raster codec

USAGE:
  sub-gridpack pack [IN.raw] -o OUT.sgp --width W --height H [OPTIONS]
  sub-gridpack unpack IN.sgp -o OUT.raw [--frame N] [--level l1|l2|l3]
  sub-gridpack roi IN.sgp -o OUT.raw --x X --y Y --width W --height H [--frame N] [--level l1|l2|l3]
  sub-gridpack pack3d [IN.raw|--synthetic] -o OUT.sgp --width W --height H --depth D [OPTIONS]
  sub-gridpack unpack3d IN.sgp -o OUT.raw [--frame N] [--level l1|l2|l3]
  sub-gridpack roi3d IN.sgp -o OUT.raw --x X --y Y --z Z --width W --height H --depth D [--frame N] [--level l1|l2|l3]
  sub-gridpack slice IN.sgp -o OUT.raw --axis xy|xz|yz --index N [--frame N] [--level l1|l2|l3]
  sub-gridpack info IN.sgp [--json]
  sub-gridpack verify IN.sgp [--reference REF.raw] [--frame N]
  sub-gridpack measure [--quick] [--check-gates] [--tile-size 64|128|256] [--error-bound F] [--nodata-border N]

PACK OPTIONS:
  --width <W>               Grid width in cells (required)
  --height <H>              Grid height in cells (required)
  --frames <N>              Number of frames in raw stack (default: 1)
  --error-bound <F>         Absolute error bound in metric/SI units (default: 1e-3)
  --rel-error <F>           Relative error bound factor of value range
  --lossless                Exact IEEE-754 f32 bit-preserving mode
  --tile-size <64|128|256>  Macro-tile size in cells (default: 128)
  --origin-x <F64>          Grid X origin in meters (default: 0.0)
  --origin-y <F64>          Grid Y origin in meters (default: 0.0)
  --cell-size-x <F32>       Cell width in meters, > 0 (default: 1.0)
  --cell-size-y <F32>       Cell height in meters, > 0 (default: 1.0)
  --origin-bottom-left      Row 0 is South (default: top-left / North-to-South)
  --nodata <F32|nan|0xHEX>  Optional NoData sentinel preserved bit-exact
  --keyframe-interval <N>   Keyframe cadence for multi-frame stacks (default: 10)
  --synthetic-dem           Generate deterministic synthetic terrain DEM instead of reading IN.raw
  --synthetic-flood         Generate deterministic synthetic flood depth series instead of reading IN.raw
  -o, --output <OUT.sgp>    Output .sgp file path"
        ,
        env!("CARGO_PKG_VERSION")
    );
}

fn usage_and_exit() -> ! {
    print_usage();
    process::exit(2);
}

fn next_arg<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i)
        .map(String::as_str)
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn parse_u32(s: &str, name: &str) -> Result<u32, String> {
    s.parse::<u32>()
        .map_err(|_| format!("invalid unsigned integer for {name}: '{s}'"))
}

fn parse_f32(s: &str, name: &str) -> Result<f32, String> {
    let v = s
        .parse::<f32>()
        .map_err(|_| format!("invalid float for {name}: '{s}'"))?;
    if !v.is_finite() {
        return Err(format!("{name} must be finite"));
    }
    Ok(v)
}

fn parse_f64(s: &str, name: &str) -> Result<f64, String> {
    let v = s
        .parse::<f64>()
        .map_err(|_| format!("invalid float for {name}: '{s}'"))?;
    if !v.is_finite() {
        return Err(format!("{name} must be finite"));
    }
    Ok(v)
}

fn parse_nodata(s: &str) -> Result<u32, String> {
    let lower = s.to_ascii_lowercase();
    if lower == "nan" {
        return Ok(DEFAULT_NODATA_BITS);
    }
    if let Some(hex) = lower.strip_prefix("0x") {
        return u32::from_str_radix(hex, 16)
            .map_err(|_| format!("invalid hex NoData bit pattern: '{s}'"));
    }
    let v = s
        .parse::<f32>()
        .map_err(|_| format!("invalid NoData value '{s}' (use float, 'nan', or 0xHEX)"))?;
    Ok(v.to_bits())
}

fn parse_level(s: &str) -> Result<DecodeLevel, String> {
    match s.to_ascii_lowercase().as_str() {
        "l1" | "1" | "coarse" => Ok(DecodeLevel::L1Coarse),
        "l2" | "2" | "mid" => Ok(DecodeLevel::L2Mid),
        "l3" | "3" | "full" => Ok(DecodeLevel::L3Full),
        _ => Err(format!(
            "invalid decode level '{s}' (expected l1, l2, or l3)"
        )),
    }
}

fn read_raw_f32(path: &str, expected_count: usize) -> Result<Vec<f32>, String> {
    let bytes = fs::read(path).map_err(|e| format!("failed to read '{path}': {e}"))?;
    let expected_bytes = expected_count
        .checked_mul(4)
        .ok_or_else(|| "grid byte size overflow".to_string())?;
    if bytes.len() != expected_bytes {
        return Err(format!(
            "raw f32 input '{path}' has {} bytes, expected {} bytes ({expected_count} f32 samples)",
            bytes.len(),
            expected_bytes
        ));
    }
    let mut values = Vec::with_capacity(expected_count);
    for chunk in bytes.chunks_exact(4) {
        values.push(f32::from_le_bytes(chunk.try_into().unwrap()));
    }
    Ok(values)
}

pub(crate) fn write_bytes_atomic(path: &str, bytes: &[u8]) -> Result<(), String> {
    let target = Path::new(path);
    let parent = match target.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let pid = process::id();
    let mut seq = 0u32;
    let (tmp_path, mut file) = loop {
        let candidate = parent.join(format!(".sgp-{pid}-{seq}.tmp"));
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(f) => break (candidate, f),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists && seq < 1024 => {
                seq += 1;
            }
            Err(e) => {
                return Err(format!(
                    "failed to create temp file '{}' for '{path}': {e}",
                    candidate.display()
                ));
            }
        }
    };
    let res = (|| -> io::Result<()> {
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp_path, target)
    })();
    if let Err(e) = res {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("failed to write '{path}': {e}"));
    }
    Ok(())
}

fn write_raw_f32(path: &str, values: &[f32]) -> Result<(), String> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    write_bytes_atomic(path, &bytes)
}

fn cmd_pack(args: &[String]) -> Result<(), String> {
    let mut positional: Vec<String> = Vec::new();
    let mut output: Option<String> = None;
    let mut width: Option<u32> = None;
    let mut height: Option<u32> = None;
    let mut frames: u32 = 1;
    let mut abs_err: Option<f32> = None;
    let mut rel_err: Option<f32> = None;
    let mut lossless = false;
    let mut tile_size: u32 = 128;
    let mut origin_x_m: f64 = 0.0;
    let mut origin_y_m: f64 = 0.0;
    let mut cell_size_x_m: f32 = 1.0;
    let mut cell_size_y_m: f32 = 1.0;
    let mut origin_bottom_left = false;
    let mut nodata_bits: Option<u32> = None;
    let mut keyframe_interval: u32 = 10;
    let mut synthetic_dem = false;
    let mut synthetic_flood = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--width" => width = Some(parse_u32(next_arg(args, &mut i, "--width")?, "--width")?),
            "--height" => {
                height = Some(parse_u32(next_arg(args, &mut i, "--height")?, "--height")?)
            }
            "--frames" => frames = parse_u32(next_arg(args, &mut i, "--frames")?, "--frames")?,
            "--error-bound" => {
                abs_err = Some(parse_f32(
                    next_arg(args, &mut i, "--error-bound")?,
                    "--error-bound",
                )?)
            }
            "--rel-error" => {
                rel_err = Some(parse_f32(
                    next_arg(args, &mut i, "--rel-error")?,
                    "--rel-error",
                )?)
            }
            "--lossless" => lossless = true,
            "--tile-size" => {
                tile_size = parse_u32(next_arg(args, &mut i, "--tile-size")?, "--tile-size")?
            }
            "--origin-x" => {
                origin_x_m = parse_f64(next_arg(args, &mut i, "--origin-x")?, "--origin-x")?
            }
            "--origin-y" => {
                origin_y_m = parse_f64(next_arg(args, &mut i, "--origin-y")?, "--origin-y")?
            }
            "--cell-size-x" => {
                cell_size_x_m =
                    parse_f32(next_arg(args, &mut i, "--cell-size-x")?, "--cell-size-x")?
            }
            "--cell-size-y" => {
                cell_size_y_m =
                    parse_f32(next_arg(args, &mut i, "--cell-size-y")?, "--cell-size-y")?
            }
            "--origin-bottom-left" => origin_bottom_left = true,
            "--nodata" => {
                nodata_bits = Some(parse_nodata(next_arg(args, &mut i, "--nodata")?)?);
            }
            "--keyframe-interval" => {
                keyframe_interval = parse_u32(
                    next_arg(args, &mut i, "--keyframe-interval")?,
                    "--keyframe-interval",
                )?
            }
            "--synthetic-dem" => synthetic_dem = true,
            "--synthetic-flood" => synthetic_flood = true,
            "-o" | "--output" => output = Some(next_arg(args, &mut i, "--output")?.to_string()),
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown pack option '{other}'"))
            }
            pos => positional.push(pos.to_string()),
        }
        i += 1;
    }

    if synthetic_dem && synthetic_flood {
        return Err("cannot combine --synthetic-dem and --synthetic-flood".into());
    }

    let mode_count =
        usize::from(abs_err.is_some()) + usize::from(rel_err.is_some()) + usize::from(lossless);
    if mode_count > 1 {
        return Err("specify at most one of --error-bound, --rel-error, or --lossless".into());
    }
    let bound = if lossless {
        ErrorBound::Lossless
    } else if let Some(r) = rel_err {
        if r < 0.0 {
            return Err("--rel-error must be >= 0".into());
        }
        ErrorBound::Rel(r)
    } else {
        let eb = abs_err.unwrap_or(1e-3);
        if eb < 0.0 {
            return Err("--error-bound must be >= 0".into());
        }
        ErrorBound::Abs(eb)
    };

    if !matches!(tile_size, 64 | 128 | 256) {
        return Err(format!(
            "--tile-size must be 64, 128, or 256 (got {tile_size})"
        ));
    }
    if frames == 0 {
        return Err("--frames must be >= 1".into());
    }
    if keyframe_interval == 0 {
        return Err("--keyframe-interval must be >= 1".into());
    }

    let width = width.ok_or_else(|| "pack requires --width <W>".to_string())?;
    let height = height.ok_or_else(|| "pack requires --height <H>".to_string())?;

    let (input_path, output_path) = if synthetic_dem || synthetic_flood {
        let out = match (output, positional.as_slice()) {
            (Some(o), []) => o,
            (None, [o]) => o.clone(),
            _ => return Err("synthetic pack requires exactly one output path (-o OUT.sgp)".into()),
        };
        (None, out)
    } else {
        match (output, positional.as_slice()) {
            (Some(o), [inp]) => (Some(inp.clone()), o),
            (None, [inp, o]) => (Some(inp.clone()), o.clone()),
            _ => {
                return Err(
                    "pack requires <IN.raw> and -o <OUT.sgp> (or <IN.raw> <OUT.sgp>)".into(),
                )
            }
        }
    };

    let spec = GridSpec {
        width,
        height,
        origin_x_m,
        origin_y_m,
        cell_size_x_m,
        cell_size_y_m,
        origin_bottom_left,
        nodata_bits,
    };

    let cells = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| "grid dimensions overflow".to_string())?;

    let sgp = if synthetic_dem {
        if frames > 1 {
            return Err(
                "--synthetic-dem generates a single frame (use --synthetic-flood for multi-frame)"
                    .into(),
            );
        }
        let border = if nodata_bits.is_some() { 2 } else { 0 };
        let nd_bits = nodata_bits.unwrap_or(DEFAULT_NODATA_BITS);
        let data = generate_synthetic_dem(width, height, border, nd_bits);
        encode_grid(&spec, &data, bound, tile_size).map_err(|e| format!("{e}"))?
    } else if synthetic_flood {
        let series = generate_synthetic_flood_series(width, height, frames);
        let refs: Vec<&[f32]> = series.iter().map(Vec::as_slice).collect();
        if frames == 1 {
            encode_grid(&spec, refs[0], bound, tile_size).map_err(|e| format!("{e}"))?
        } else {
            encode_series(&spec, &refs, bound, tile_size, keyframe_interval)
                .map_err(|e| format!("{e}"))?
        }
    } else {
        let inp = input_path.unwrap();
        let total_samples = cells
            .checked_mul(frames as usize)
            .ok_or_else(|| "total sample count overflow".to_string())?;
        let all_values = read_raw_f32(&inp, total_samples)?;
        if frames == 1 {
            encode_grid(&spec, &all_values, bound, tile_size).map_err(|e| format!("{e}"))?
        } else {
            let refs: Vec<&[f32]> = all_values.chunks_exact(cells).collect();
            encode_series(&spec, &refs, bound, tile_size, keyframe_interval)
                .map_err(|e| format!("{e}"))?
        }
    };

    write_bytes_atomic(&output_path, &sgp)?;
    let raw_bytes = (cells as u64) * u64::from(frames) * 4;
    let ratio = (raw_bytes as f64) / (sgp.len().max(1) as f64);
    println!(
        "packed {}x{} x {} frame(s) -> {} ({} B -> {} B, {:.2}x)",
        width,
        height,
        frames,
        output_path,
        raw_bytes,
        sgp.len(),
        ratio
    );
    Ok(())
}

fn cmd_unpack(args: &[String]) -> Result<(), String> {
    let mut positional: Vec<String> = Vec::new();
    let mut output: Option<String> = None;
    let mut frame_idx: u32 = 0;
    let mut level = DecodeLevel::L3Full;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--frame" => frame_idx = parse_u32(next_arg(args, &mut i, "--frame")?, "--frame")?,
            "--level" => level = parse_level(next_arg(args, &mut i, "--level")?)?,
            "-o" | "--output" => output = Some(next_arg(args, &mut i, "--output")?.to_string()),
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown unpack option '{other}'"))
            }
            pos => positional.push(pos.to_string()),
        }
        i += 1;
    }

    let (input_path, output_path) = match (output, positional.as_slice()) {
        (Some(o), [inp]) => (inp.clone(), o),
        (None, [inp, o]) => (inp.clone(), o.clone()),
        _ => {
            return Err("unpack requires <IN.sgp> and -o <OUT.raw> (or <IN.sgp> <OUT.raw>)".into())
        }
    };

    let sgp = fs::read(&input_path).map_err(|e| format!("failed to read '{input_path}': {e}"))?;
    let grid = decode_frame(&sgp, frame_idx, level).map_err(|e| format!("{e}"))?;
    write_raw_f32(&output_path, &grid.values)?;
    println!(
        "unpacked frame {} ({:?}) -> {} ({}x{}, {} B)",
        frame_idx,
        level,
        output_path,
        grid.width,
        grid.height,
        grid.values.len() * 4
    );
    Ok(())
}

fn cmd_roi(args: &[String]) -> Result<(), String> {
    let mut positional: Vec<String> = Vec::new();
    let mut output: Option<String> = None;
    let mut x: Option<u32> = None;
    let mut y: Option<u32> = None;
    let mut width: Option<u32> = None;
    let mut height: Option<u32> = None;
    let mut frame_idx: u32 = 0;
    let mut level = DecodeLevel::L3Full;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--x" => x = Some(parse_u32(next_arg(args, &mut i, "--x")?, "--x")?),
            "--y" => y = Some(parse_u32(next_arg(args, &mut i, "--y")?, "--y")?),
            "--width" => width = Some(parse_u32(next_arg(args, &mut i, "--width")?, "--width")?),
            "--height" => {
                height = Some(parse_u32(next_arg(args, &mut i, "--height")?, "--height")?)
            }
            "--frame" => frame_idx = parse_u32(next_arg(args, &mut i, "--frame")?, "--frame")?,
            "--level" => level = parse_level(next_arg(args, &mut i, "--level")?)?,
            "-o" | "--output" => output = Some(next_arg(args, &mut i, "--output")?.to_string()),
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            other if other.starts_with('-') => return Err(format!("unknown roi option '{other}'")),
            pos => positional.push(pos.to_string()),
        }
        i += 1;
    }

    let (input_path, output_path) = match (output, positional.as_slice()) {
        (Some(o), [inp]) => (inp.clone(), o),
        (None, [inp, o]) => (inp.clone(), o.clone()),
        _ => return Err("roi requires <IN.sgp> and -o <OUT.raw> (or <IN.sgp> <OUT.raw>)".into()),
    };

    let roi = Roi {
        x: x.ok_or_else(|| "roi requires --x <X>".to_string())?,
        y: y.ok_or_else(|| "roi requires --y <Y>".to_string())?,
        width: width.ok_or_else(|| "roi requires --width <W>".to_string())?,
        height: height.ok_or_else(|| "roi requires --height <H>".to_string())?,
    };

    let sgp = fs::read(&input_path).map_err(|e| format!("failed to read '{input_path}': {e}"))?;
    let grid = decode_roi(&sgp, frame_idx, roi, level).map_err(|e| format!("{e}"))?;
    write_raw_f32(&output_path, &grid.values)?;
    println!(
        "extracted roi ({}, {}, {}x{}) frame {} ({:?}) -> {} ({}x{}, {} B)",
        roi.x,
        roi.y,
        roi.width,
        roi.height,
        frame_idx,
        level,
        output_path,
        grid.width,
        grid.height,
        grid.values.len() * 4
    );
    Ok(())
}

fn cmd_info(args: &[String]) -> Result<(), String> {
    let mut path: Option<String> = None;
    let mut json = false;

    for arg in args {
        match arg.as_str() {
            "--json" => json = true,
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown info option '{other}'"))
            }
            pos => {
                if path.is_some() {
                    return Err("info accepts a single <IN.sgp> path".into());
                }
                path = Some(pos.to_string());
            }
        }
    }

    let path = path.ok_or_else(|| "info requires <IN.sgp>".to_string())?;
    let sgp = fs::read(&path).map_err(|e| format!("failed to read '{path}': {e}"))?;
    if sub_gridpack_core::read_header(&sgp).is_ok_and(|hdr| hdr.is_volumetric_3d()) {
        return vol3d_cli::print_info_vol3d(&path, &sgp, json);
    }
    let layout = inspect_container(&sgp)?;
    let h = &layout.header;
    let tile_size = 1u32 << h.tile_shift;
    let has_nodata = (h.flags & FLAG_HAS_NODATA) != 0;
    let origin_bottom_left = (h.flags & FLAG_ORIGIN_BOTTOM_LEFT) != 0;
    let is_time_series = (h.flags & FLAG_TIME_SERIES) != 0;
    let is_lossless = (h.flags & FLAG_LOSSLESS) != 0;

    if json {
        let escaped_path = json_escape(&path);
        print!(
            "{{\n\
             \x20 \"path\": \"{escaped_path}\",\n\
             \x20 \"magic\": \"SGP1\",\n\
             \x20 \"version\": {},\n\
             \x20 \"file_bytes\": {},\n\
             \x20 \"raw_f32_bytes\": {},\n\
             \x20 \"compression_ratio\": {:.4},\n\
             \x20 \"width\": {},\n\
             \x20 \"height\": {},\n\
             \x20 \"frame_count\": {},\n\
             \x20 \"tile_size\": {},\n\
             \x20 \"tile_cols\": {},\n\
             \x20 \"tile_rows\": {},\n\
             \x20 \"error_mode\": \"{}\",\n\
             \x20 \"error_bound\": {},\n\
             \x20 \"flags\": {{\n\
             \x20   \"raw\": {},\n\
             \x20   \"has_nodata\": {},\n\
             \x20   \"origin_bottom_left\": {},\n\
             \x20   \"time_series\": {},\n\
             \x20   \"lossless\": {}\n\
             \x20 }},\n\
             \x20 \"spatial\": {{\n\
             \x20   \"origin_x_m\": {},\n\
             \x20   \"origin_y_m\": {},\n\
             \x20   \"cell_size_x_m\": {},\n\
             \x20   \"cell_size_y_m\": {},\n\
             \x20   \"origin\": \"{}\"\n\
             \x20 }},\n\
             \x20 \"nodata_bits\": \"0x{:08x}\",\n\
             \x20 \"header_crc32\": \"0x{:08x}\",\n\
             \x20 \"levels\": {{\n\
             \x20   \"l1_bytes\": {},\n\
             \x20   \"l2_bytes\": {},\n\
             \x20   \"l3_bytes\": {},\n\
             \x20   \"frame0_l1_prefix_bytes\": {},\n\
             \x20   \"l1_preview_pct\": {:.4}\n\
             \x20 }},\n\
             \x20 \"frames\": [\n",
            h.version,
            layout.file_bytes,
            layout.raw_f32_bytes,
            layout.compression_ratio(),
            h.width,
            h.height,
            h.frame_count,
            tile_size,
            h.tile_cols,
            h.tile_rows,
            error_mode_name(h.error_mode),
            h.error_bound,
            h.flags,
            has_nodata,
            origin_bottom_left,
            is_time_series,
            is_lossless,
            h.origin_x_m,
            h.origin_y_m,
            h.cell_size_x_m,
            h.cell_size_y_m,
            if origin_bottom_left {
                "bottom_left"
            } else {
                "top_left"
            },
            h.nodata_bits,
            h.header_crc32,
            layout.total_l1_bytes,
            layout.total_l2_bytes,
            layout.total_l3_bytes,
            layout.frame0_l1_prefix_end,
            layout.l1_preview_pct(),
        );
        for (idx, f) in layout.frames.iter().enumerate() {
            let comma = if idx + 1 == layout.frames.len() {
                ""
            } else {
                ","
            };
            println!(
                "    {{\"index\": {}, \"kind\": \"{}\", \"offset\": {}, \"bytes\": {}, \"tiles\": {}, \"tile_index_bytes\": {}, \"l1_bytes\": {}, \"l2_bytes\": {}, \"l3_bytes\": {}}}{comma}",
                f.index,
                f.kind_name(),
                f.frame_offset,
                f.frame_byte_len,
                f.tile_count,
                f.tile_index_bytes,
                f.l1_bytes,
                f.l2_bytes,
                f.l3_bytes
            );
        }
        println!("  ]\n}}");
        return Ok(());
    }

    println!("path {path}");
    println!("magic SGP1");
    println!("version {}", h.version);
    println!("file_bytes {}", layout.file_bytes);
    println!("raw_f32_bytes {}", layout.raw_f32_bytes);
    println!("compression_ratio {:.2}x", layout.compression_ratio());
    println!("dimensions {}x{}", h.width, h.height);
    println!("frame_count {}", h.frame_count);
    println!(
        "tile_size {} ({}x{} tiles)",
        tile_size, h.tile_cols, h.tile_rows
    );
    println!(
        "error_mode {} error_bound {}",
        error_mode_name(h.error_mode),
        h.error_bound
    );
    println!(
        "flags 0x{:02x} has_nodata={} origin_bottom_left={} time_series={} lossless={}",
        h.flags, has_nodata, origin_bottom_left, is_time_series, is_lossless
    );
    println!(
        "spatial origin_x_m={} origin_y_m={} cell_size_x_m={} cell_size_y_m={} origin={}",
        h.origin_x_m,
        h.origin_y_m,
        h.cell_size_x_m,
        h.cell_size_y_m,
        if origin_bottom_left {
            "bottom_left"
        } else {
            "top_left"
        }
    );
    println!("nodata_bits 0x{:08x}", h.nodata_bits);
    println!("header_crc32 0x{:08x}", h.header_crc32);
    println!(
        "levels l1_bytes={} l2_bytes={} l3_bytes={}",
        layout.total_l1_bytes, layout.total_l2_bytes, layout.total_l3_bytes
    );
    println!(
        "l1_preview_prefix_bytes {} ({:.2}% of file)",
        layout.frame0_l1_prefix_end,
        layout.l1_preview_pct()
    );
    for f in &layout.frames {
        println!(
            "frame[{}] kind={} offset={} bytes={} tiles={} l1={} l2={} l3={}",
            f.index,
            f.kind_name(),
            f.frame_offset,
            f.frame_byte_len,
            f.tile_count,
            f.l1_bytes,
            f.l2_bytes,
            f.l3_bytes
        );
    }
    Ok(())
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn cmd_verify(args: &[String]) -> Result<(), String> {
    let mut path: Option<String> = None;
    let mut reference: Option<String> = None;
    let mut single_frame: Option<u32> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--reference" => {
                reference = Some(next_arg(args, &mut i, "--reference")?.to_string());
            }
            "--frame" => {
                single_frame = Some(parse_u32(next_arg(args, &mut i, "--frame")?, "--frame")?);
            }
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown verify option '{other}'"))
            }
            pos => {
                if path.is_some() {
                    return Err("verify accepts a single <IN.sgp> path".into());
                }
                path = Some(pos.to_string());
            }
        }
        i += 1;
    }

    let path = path.ok_or_else(|| "verify requires <IN.sgp>".to_string())?;
    let sgp = fs::read(&path).map_err(|e| format!("failed to read '{path}': {e}"))?;
    if sub_gridpack_core::read_header(&sgp).is_ok_and(|hdr| hdr.is_volumetric_3d()) {
        return vol3d_cli::verify_vol3d(&path, &sgp, reference.as_deref(), single_frame);
    }
    let layout = inspect_container(&sgp)?;
    let h = &layout.header;
    let has_nodata = (h.flags & FLAG_HAS_NODATA) != 0;
    let nodata_opt = if has_nodata {
        Some(h.nodata_bits)
    } else {
        None
    };
    let cells = (h.width as usize) * (h.height as usize);

    let frame_indices: Vec<u32> = match single_frame {
        Some(f) => {
            if f >= h.frame_count {
                return Err(format!(
                    "--frame {f} out of range (frame_count={})",
                    h.frame_count
                ));
            }
            vec![f]
        }
        None => (0..h.frame_count).collect(),
    };

    let ref_values = match &reference {
        Some(ref_path) => {
            let expected = cells * frame_indices.len();
            Some(read_raw_f32(ref_path, expected)?)
        }
        None => None,
    };

    let mut worst_abs_err = 0.0f32;
    let mut roi_checks = 0usize;

    for (pos_idx, &frame_idx) in frame_indices.iter().enumerate() {
        let l1 = decode_frame(&sgp, frame_idx, DecodeLevel::L1Coarse)
            .map_err(|e| format!("frame {frame_idx} L1 decode failed: {e}"))?;
        let l2 = decode_frame(&sgp, frame_idx, DecodeLevel::L2Mid)
            .map_err(|e| format!("frame {frame_idx} L2 decode failed: {e}"))?;
        let l3 = decode_frame(&sgp, frame_idx, DecodeLevel::L3Full)
            .map_err(|e| format!("frame {frame_idx} L3 decode failed: {e}"))?;

        if l3.width != h.width || l3.height != h.height || l3.values.len() != cells {
            return Err(format!(
                "frame {frame_idx} L3 dimensions mismatch: got {}x{} ({} values), expected {}x{}",
                l3.width,
                l3.height,
                l3.values.len(),
                h.width,
                h.height
            ));
        }
        if l1.values.len() != (l1.width as usize) * (l1.height as usize)
            || l2.values.len() != (l2.width as usize) * (l2.height as usize)
        {
            return Err(format!("frame {frame_idx} L1/L2 buffer length mismatch"));
        }

        // Verify ROI bit-identity against full L3 decode on an asymmetric off-origin window.
        let roi_x = (h.width / 5).min(h.width.saturating_sub(1));
        let roi_y = (h.height / 3).min(h.height.saturating_sub(1));
        let roi_w = (h.width - roi_x).min((h.width / 2).max(1));
        let roi_h = (h.height - roi_y).min((h.height / 2).max(1));
        let roi = Roi {
            x: roi_x,
            y: roi_y,
            width: roi_w,
            height: roi_h,
        };
        let roi_l3 = decode_roi(&sgp, frame_idx, roi, DecodeLevel::L3Full)
            .map_err(|e| format!("frame {frame_idx} ROI L3 decode failed: {e}"))?;
        if !verify_roi_crop_exact(&l3.values, h.width, roi, &roi_l3.values) {
            return Err(format!(
                "frame {frame_idx} ROI ({}, {}, {}x{}) not bit-identical to full L3 decode",
                roi.x, roi.y, roi.width, roi.height
            ));
        }
        roi_checks += 1;

        if let Some(ref all_ref) = ref_values {
            let ref_slice = &all_ref[pos_idx * cells..(pos_idx + 1) * cells];
            if h.error_mode == 2 {
                // Lossless mode: require bit-for-bit IEEE-754 identity.
                for (cell_idx, (&r, &d)) in ref_slice.iter().zip(l3.values.iter()).enumerate() {
                    if r.to_bits() != d.to_bits() {
                        return Err(format!(
                            "frame {frame_idx} lossless bit mismatch at cell {cell_idx}: ref=0x{:08x} dec=0x{:08x}",
                            r.to_bits(),
                            d.to_bits()
                        ));
                    }
                }
            } else {
                let err = compute_max_abs_err(ref_slice, &l3.values, nodata_opt)?;
                let effective_eb = match h.error_mode {
                    0 => h.error_bound,
                    1 => compute_rel_error_bound(ref_slice, nodata_opt, h.error_bound),
                    other => return Err(format!("unsupported error_mode {other}")),
                };
                if err > effective_eb {
                    return Err(format!(
                        "frame {frame_idx} error bound exceeded: max_abs_err={err} > eb={effective_eb}"
                    ));
                }
                if err > worst_abs_err {
                    worst_abs_err = err;
                }
            }
        }
    }

    println!(
        "verify path {} ok=true frames={} crc32=0x{:08x} roi_bit_exact=true roi_checks={} reference_checked={} max_abs_err={:.9}",
        path,
        frame_indices.len(),
        h.header_crc32,
        roi_checks,
        ref_values.is_some(),
        worst_abs_err
    );
    Ok(())
}

fn cmd_measure(args: &[String]) -> Result<(), String> {
    let mut opts = MeasureOptions::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--quick" => opts.quick = true,
            "--check-gates" => opts.check_gates = true,
            "--tile-size" => {
                opts.tile_size = parse_u32(next_arg(args, &mut i, "--tile-size")?, "--tile-size")?;
                if !matches!(opts.tile_size, 64 | 128 | 256) {
                    return Err("--tile-size must be 64, 128, or 256".into());
                }
            }
            "--error-bound" => {
                opts.error_bound =
                    parse_f32(next_arg(args, &mut i, "--error-bound")?, "--error-bound")?;
                if opts.error_bound <= 0.0 {
                    return Err("--error-bound must be > 0".into());
                }
            }
            "--nodata-border" => {
                opts.nodata_border = parse_u32(
                    next_arg(args, &mut i, "--nodata-border")?,
                    "--nodata-border",
                )?;
            }
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            other => return Err(format!("unknown measure option '{other}'")),
        }
        i += 1;
    }

    run_measure(opts)
}
