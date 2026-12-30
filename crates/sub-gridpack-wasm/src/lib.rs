//! Pure-Rust WebAssembly (`wasm-bindgen`) bindings for SubGridPack (`SGP1`).
//!
//! All encoding, progressive decoding, and random-access ROI extraction run on
//! the `#![no_std]` + `alloc` `sub-gridpack-core` crate with zero C code.

#![forbid(unsafe_code)]

use sub_gridpack_core::{
    decode_frame, decode_roi, encode_grid, read_header, DecodeLevel, ErrorBound, GridSpec, Roi,
    SgpHeader,
};
use wasm_bindgen::prelude::*;

fn parse_level(level: u8) -> Result<DecodeLevel, String> {
    match level {
        1 => Ok(DecodeLevel::L1Coarse),
        2 => Ok(DecodeLevel::L2Mid),
        3 => Ok(DecodeLevel::L3Full),
        _ => Err(format!(
            "invalid decode level {level}: expected 1 (L1), 2 (L2), or 3 (L3)"
        )),
    }
}

fn encode_f32_inner(
    w: u32,
    h: u32,
    data: &[f32],
    abs_err: f32,
    tile_size: u32,
) -> Result<Vec<u8>, String> {
    let bound = if abs_err == 0.0 {
        ErrorBound::Lossless
    } else if abs_err > 0.0 && abs_err.is_finite() {
        ErrorBound::Abs(abs_err)
    } else {
        return Err(format!("invalid abs_err {abs_err}: expected >= 0 and finite"));
    };
    let spec = GridSpec {
        width: w,
        height: h,
        origin_x_m: 0.0,
        origin_y_m: 0.0,
        cell_size_x_m: 1.0,
        cell_size_y_m: 1.0,
        origin_bottom_left: false,
        nodata_bits: None,
    };
    encode_grid(&spec, data, bound, tile_size).map_err(|e| e.to_string())
}

fn decode_level_f32_inner(sgp: &[u8], frame_idx: u32, level: u8) -> Result<Vec<f32>, String> {
    let dec_level = parse_level(level)?;
    decode_frame(sgp, frame_idx, dec_level)
        .map(|g| g.values)
        .map_err(|e| e.to_string())
}

fn decode_roi_f32_inner(
    sgp: &[u8],
    frame_idx: u32,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    level: u8,
) -> Result<Vec<f32>, String> {
    let dec_level = parse_level(level)?;
    let roi = Roi {
        x,
        y,
        width: w,
        height: h,
    };
    decode_roi(sgp, frame_idx, roi, dec_level)
        .map(|g| g.values)
        .map_err(|e| e.to_string())
}

fn json_f64(v: f64) -> String {
    if v.is_finite() {
        format!("{v}")
    } else {
        "null".to_string()
    }
}

fn json_f32(v: f32) -> String {
    if v.is_finite() {
        format!("{v}")
    } else {
        "null".to_string()
    }
}

fn header_to_json(h: &SgpHeader) -> String {
    let tile_size = 1u32.checked_shl(u32::from(h.tile_shift)).unwrap_or(0);
    let has_nodata = (h.flags & 1) != 0;
    let origin_bottom_left = (h.flags & 2) != 0;
    let time_series = (h.flags & 4) != 0;
    let lossless = (h.flags & 8) != 0;
    let error_mode_str = match h.error_mode {
        0 => "abs",
        1 => "rel",
        2 => "lossless",
        _ => "unknown",
    };
    format!(
        concat!(
            "{{\"version\":{},\"flags\":{},\"has_nodata\":{},\"origin_bottom_left\":{},",
            "\"time_series\":{},\"lossless\":{},\"error_mode\":\"{}\",\"tile_shift\":{},",
            "\"tile_size\":{},\"width\":{},\"height\":{},\"frame_count\":{},",
            "\"error_bound\":{},\"origin_x_m\":{},\"origin_y_m\":{},",
            "\"cell_size_x_m\":{},\"cell_size_y_m\":{},\"nodata_bits\":{},",
            "\"tile_cols\":{},\"tile_rows\":{},\"header_crc32\":{}}}"
        ),
        h.version,
        h.flags,
        has_nodata,
        origin_bottom_left,
        time_series,
        lossless,
        error_mode_str,
        h.tile_shift,
        tile_size,
        h.width,
        h.height,
        h.frame_count,
        json_f32(h.error_bound),
        json_f64(h.origin_x_m),
        json_f64(h.origin_y_m),
        json_f32(h.cell_size_x_m),
        json_f32(h.cell_size_y_m),
        h.nodata_bits,
        h.tile_cols,
        h.tile_rows,
        h.header_crc32,
    )
}

fn read_header_json_inner(sgp: &[u8]) -> Result<String, String> {
    let hdr = read_header(sgp).map_err(|e| e.to_string())?;
    Ok(header_to_json(&hdr))
}

/// Return the `sub-gridpack-wasm` crate version string.
#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// Encode a row-major `f32` grid of dimensions `w x h` into an `SGP1` byte stream.
///
/// Pass `abs_err == 0.0` for lossless encoding, or a positive metric error bound
/// for error-bounded STZ encoding. Valid `tile_size` values are `64`, `128`, or `256`.
#[wasm_bindgen]
pub fn encode_f32(
    w: u32,
    h: u32,
    data: &[f32],
    abs_err: f32,
    tile_size: u32,
) -> Result<Vec<u8>, JsValue> {
    encode_f32_inner(w, h, data, abs_err, tile_size).map_err(|e| JsValue::from_str(&e))
}

/// Decode frame `frame_idx` at progressive level `level` (`1` = L1 coarse,
/// `2` = L2 mid, `3` = L3 full resolution) into a flat row-major `Float32Array`.
#[wasm_bindgen]
pub fn decode_level_f32(sgp: &[u8], frame_idx: u32, level: u8) -> Result<Vec<f32>, JsValue> {
    decode_level_f32_inner(sgp, frame_idx, level).map_err(|e| JsValue::from_str(&e))
}

/// Decode only the tiles intersecting `[x..x+w, y..y+h]` of frame `frame_idx`
/// at progressive level `level` (`1`, `2`, or `3`) into a flat row-major `Float32Array`.
#[wasm_bindgen]
pub fn decode_roi_f32(
    sgp: &[u8],
    frame_idx: u32,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    level: u8,
) -> Result<Vec<f32>, JsValue> {
    decode_roi_f32_inner(sgp, frame_idx, x, y, w, h, level).map_err(|e| JsValue::from_str(&e))
}

/// Parse and validate the 64-byte `SGP1` container header and return its metadata as JSON.
#[wasm_bindgen]
pub fn read_header_json(sgp: &[u8]) -> Result<String, JsValue> {
    read_header_json_inner(sgp).map_err(|e| JsValue::from_str(&e))
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    fn synthetic_grid(w: u32, h: u32) -> Vec<f32> {
        let mut out = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                let xf = x as f32 / w as f32;
                let yf = y as f32 / h as f32;
                out.push(
                    120.0
                        + 35.0 * (xf * 6.0 + 0.2).sin()
                        + 22.0 * (yf * 5.0 + 0.9).cos()
                        + 8.0 * xf * yf,
                );
            }
        }
        out
    }

    #[test]
    fn wasm_helpers_roundtrip_and_roi() {
        let w = 160u32;
        let h = 144u32;
        let data = synthetic_grid(w, h);
        let eb = 1e-3_f32;
        let sgp = encode_f32_inner(w, h, &data, eb, 128).unwrap();

        let json = read_header_json_inner(&sgp).unwrap();
        assert!(json.contains("\"version\":2"));
        assert!(json.contains("\"width\":160"));
        assert!(json.contains("\"height\":144"));
        assert!(json.contains("\"tile_size\":128"));
        assert!(json.contains("\"error_mode\":\"abs\""));

        let l1 = decode_level_f32_inner(&sgp, 0, 1).unwrap();
        assert_eq!(l1.len(), (w.div_ceil(4) * h.div_ceil(4)) as usize);

        let l2 = decode_level_f32_inner(&sgp, 0, 2).unwrap();
        assert_eq!(l2.len(), (w.div_ceil(2) * h.div_ceil(2)) as usize);

        let l3 = decode_level_f32_inner(&sgp, 0, 3).unwrap();
        assert_eq!(l3.len(), data.len());
        for (&orig, &hat) in data.iter().zip(l3.iter()) {
            assert!((orig - hat).abs() <= eb);
        }

        let roi = decode_roi_f32_inner(&sgp, 0, 64, 48, 80, 80, 3).unwrap();
        assert_eq!(roi.len(), 80 * 80);
        for ry in 0..80u32 {
            for rx in 0..80u32 {
                let full_v = l3[((48 + ry) * w + (64 + rx)) as usize];
                let roi_v = roi[(ry * 80 + rx) as usize];
                assert_eq!(full_v.to_bits(), roi_v.to_bits());
            }
        }

        assert!(decode_level_f32_inner(&sgp, 0, 0).is_err());
        assert!(encode_f32_inner(w, h, &data, -1.0, 128).is_err());
        assert_eq!(version(), env!("CARGO_PKG_VERSION"));
    }

    #[test]
    fn wasm_lossless_zero_abs_err() {
        let w = 64u32;
        let h = 64u32;
        let data = synthetic_grid(w, h);
        let sgp = encode_f32_inner(w, h, &data, 0.0, 64).unwrap();
        let json = read_header_json_inner(&sgp).unwrap();
        assert!(json.contains("\"lossless\":true"));
        let dec = decode_level_f32_inner(&sgp, 0, 3).unwrap();
        for (&a, &b) in data.iter().zip(dec.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}
