//! Panic-safe C99 ABI for SubGridPack (`SGP1`) 2D scientific raster encoding,
//! header inspection, progressive decoding, and random-access ROI extraction.

use std::alloc::{alloc, dealloc, Layout};
use std::cell::RefCell;
use std::ffi::{c_char, c_void, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;

use sub_gridpack_core::{
    decode_slice, encode_volume, read_header, read_volume_header, AxisUnitKind, BrickConfig3D,
    DecodeLevel, ErrorBound, GridSpec, Roi, Roi3D, SgpHeader, SliceAxis, Vol3DOptions, VolumeSpec,
    DEFAULT_L1_COARSE_MULT, VOL_FLAGS_KNOWN_MASK, VOL_FLAG_BIAS_NEUTRAL_QUANT,
    VOL_FLAG_HPEZ_AUTOTUNE, VOL_FLAG_ORIGIN_Z_REVERSED, VOL_FLAG_PERIODIC_XYZ,
};
use sub_gridpack_simd::{
    decode_frame, decode_frame_into, decode_roi, decode_roi3d, decode_roi3d_into, decode_volume,
    encode_grid,
};

pub const SUB_GRIDPACK_OK: i32 = 0;
pub const SUB_GRIDPACK_ERR_NULL: i32 = -1;
pub const SUB_GRIDPACK_ERR_ARG: i32 = -2;
pub const SUB_GRIDPACK_ERR_CODEC: i32 = -3;
pub const SUB_GRIDPACK_ERR_ALLOC: i32 = -4;
pub const SUB_GRIDPACK_ERR_PANIC: i32 = -5;

pub const SUB_GRIDPACK_MODE_ABS: u32 = 0;
pub const SUB_GRIDPACK_MODE_REL: u32 = 1;
pub const SUB_GRIDPACK_MODE_LOSSLESS: u32 = 2;

pub const SUB_GRIDPACK_LEVEL_L1: u32 = 1;
pub const SUB_GRIDPACK_LEVEL_L2: u32 = 2;
pub const SUB_GRIDPACK_LEVEL_L3: u32 = 3;

const VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();
const EMPTY_CSTR: &[u8] = b"\0";
const PANIC_CSTR: &[u8] = b"internal panic\0";

/// Maximum retained thread-local scratch capacity for `sub_gridpack_decode_f32_into`
/// (`16_777_216` f32s = 64 MiB, covering up to `4096x4096` frames hot without page faults).
const MAX_TLS_SCRATCH_ELEMS: usize = 16 * 1024 * 1024;

/// 16-byte aligned allocation header so a single `sub_gridpack_free(void *ptr)`
/// safely releases both `uint8_t*` and `float*` buffers with exact Rust Layout.
const FFI_ALLOC_ALIGN: usize = 16;
const FFI_HEADER_BYTES: usize = 16;
const FFI_ALLOC_MAGIC: u64 = 0x5347_5046_4649_3031; // "SGPFFI01"

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SubGridPackGridSpec {
    pub width: u32,
    pub height: u32,
    pub origin_x_m: f64,
    pub origin_y_m: f64,
    pub cell_size_x_m: f32,
    pub cell_size_y_m: f32,
    pub nodata_bits: u32,
    pub has_nodata: u8,
    pub origin_bottom_left: u8,
    pub _reserved: [u8; 2],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SubGridPackHeaderInfo {
    pub version: u8,
    pub flags: u8,
    pub error_mode: u8,
    pub tile_shift: u8,
    pub tile_size: u32,
    pub width: u32,
    pub height: u32,
    pub frame_count: u32,
    pub error_bound: f32,
    pub nodata_bits: u32,
    pub header_crc32: u32,
    pub origin_x_m: f64,
    pub origin_y_m: f64,
    pub cell_size_x_m: f32,
    pub cell_size_y_m: f32,
    pub tile_cols: u32,
    pub tile_rows: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SubGridPackRoi {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

enum Slot {
    Empty,
    Static(&'static [u8]),
    Owned(CString),
}

thread_local! {
    static LAST_ERROR: RefCell<Slot> = const { RefCell::new(Slot::Empty) };
    static LAST_CODE: RefCell<i32> = const { RefCell::new(0) };
    static DECODE_SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

fn clear_error() {
    let _ = LAST_ERROR.try_with(|slot| {
        if let Ok(mut g) = slot.try_borrow_mut() {
            *g = Slot::Empty;
        }
    });
    set_code(SUB_GRIDPACK_OK);
}

fn set_code(code: i32) {
    let _ = LAST_CODE.try_with(|slot| {
        if let Ok(mut g) = slot.try_borrow_mut() {
            *g = code;
        }
    });
}

fn set_static(msg: &'static [u8]) {
    let _ = LAST_ERROR.try_with(|slot| {
        if let Ok(mut g) = slot.try_borrow_mut() {
            *g = Slot::Static(msg);
        }
    });
}

fn set_error(code: i32, msg: impl Into<String>) {
    set_code(code);
    let mut text = msg.into();
    if text.as_bytes().contains(&0) {
        text = text.replace('\0', " ");
    }
    let slot = match CString::new(text) {
        Ok(c) => Slot::Owned(c),
        Err(_) => Slot::Static(b"codec error\0"),
    };
    let _ = LAST_ERROR.try_with(|cell| {
        if let Ok(mut g) = cell.try_borrow_mut() {
            *g = slot;
        }
    });
}

fn record_panic(payload: Box<dyn std::any::Any + Send>) {
    set_code(SUB_GRIDPACK_ERR_PANIC);
    set_static(PANIC_CSTR);
    let _ = catch_unwind(AssertUnwindSafe(move || {
        let msg = if let Some(s) = payload.downcast_ref::<&str>() {
            format!("internal panic: {s}")
        } else if let Some(s) = payload.downcast_ref::<String>() {
            format!("internal panic: {s}")
        } else {
            "internal panic".to_string()
        };
        set_error(SUB_GRIDPACK_ERR_PANIC, msg);
        drop(payload);
    }));
}

fn alloc_ffi_payload(byte_len: usize) -> Result<*mut u8, (i32, &'static str)> {
    let total = FFI_HEADER_BYTES
        .checked_add(byte_len)
        .ok_or((SUB_GRIDPACK_ERR_ALLOC, "allocation size overflow"))?;
    let layout = Layout::from_size_align(total, FFI_ALLOC_ALIGN)
        .map_err(|_| (SUB_GRIDPACK_ERR_ALLOC, "invalid allocation layout"))?;
    let base = unsafe { alloc(layout) };
    if base.is_null() {
        return Err((SUB_GRIDPACK_ERR_ALLOC, "out of memory"));
    }
    unsafe {
        let hdr = base.cast::<u64>();
        hdr.write(FFI_ALLOC_MAGIC);
        hdr.add(1).write(byte_len as u64);
        Ok(base.add(FFI_HEADER_BYTES))
    }
}

fn alloc_bytes(bytes: &[u8]) -> Result<*mut u8, (i32, &'static str)> {
    let dst = alloc_ffi_payload(bytes.len())?;
    if !bytes.is_empty() {
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
        }
    }
    Ok(dst)
}

fn alloc_f32s(values: &[f32]) -> Result<*mut f32, (i32, &'static str)> {
    let byte_len = values
        .len()
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or((SUB_GRIDPACK_ERR_ALLOC, "allocation size overflow"))?;
    let dst = alloc_ffi_payload(byte_len)?.cast::<f32>();
    if !values.is_empty() {
        unsafe {
            ptr::copy_nonoverlapping(values.as_ptr(), dst, values.len());
        }
    }
    Ok(dst)
}

unsafe fn slice_from_raw_bytes<'a>(
    data: *const u8,
    len: usize,
) -> Result<&'a [u8], (i32, &'static str)> {
    if data.is_null() {
        return Err((SUB_GRIDPACK_ERR_NULL, "null input buffer pointer"));
    }
    if len == 0 {
        return Err((SUB_GRIDPACK_ERR_ARG, "empty input buffer"));
    }
    if len > isize::MAX as usize {
        return Err((SUB_GRIDPACK_ERR_ARG, "input buffer length too large"));
    }
    Ok(unsafe { slice::from_raw_parts(data, len) })
}

fn parse_level(level: u32) -> Result<DecodeLevel, (i32, &'static str)> {
    match level {
        SUB_GRIDPACK_LEVEL_L1 => Ok(DecodeLevel::L1Coarse),
        SUB_GRIDPACK_LEVEL_L2 => Ok(DecodeLevel::L2Mid),
        SUB_GRIDPACK_LEVEL_L3 => Ok(DecodeLevel::L3Full),
        _ => Err((
            SUB_GRIDPACK_ERR_ARG,
            "invalid decode level (expected 1, 2, or 3)",
        )),
    }
}

fn parse_error_bound(mode: u32, bound: f32) -> Result<ErrorBound, (i32, &'static str)> {
    match mode {
        SUB_GRIDPACK_MODE_ABS => Ok(ErrorBound::Abs(bound)),
        SUB_GRIDPACK_MODE_REL => Ok(ErrorBound::Rel(bound)),
        SUB_GRIDPACK_MODE_LOSSLESS => Ok(ErrorBound::Lossless),
        _ => Err((
            SUB_GRIDPACK_ERR_ARG,
            "invalid error mode (expected 0, 1, or 2)",
        )),
    }
}

fn header_to_c(h: &SgpHeader) -> SubGridPackHeaderInfo {
    SubGridPackHeaderInfo {
        version: h.version,
        flags: h.flags,
        error_mode: h.error_mode,
        tile_shift: h.tile_shift,
        tile_size: 1u32.checked_shl(u32::from(h.tile_shift)).unwrap_or(0),
        width: h.width,
        height: h.height,
        frame_count: h.frame_count,
        error_bound: h.error_bound,
        nodata_bits: h.nodata_bits,
        header_crc32: h.header_crc32,
        origin_x_m: h.origin_x_m,
        origin_y_m: h.origin_y_m,
        cell_size_x_m: h.cell_size_x_m,
        cell_size_y_m: h.cell_size_y_m,
        tile_cols: h.tile_cols,
        tile_rows: h.tile_rows,
    }
}

#[no_mangle]
pub extern "C" fn sub_gridpack_version() -> *const c_char {
    VERSION_CSTR.as_ptr().cast::<c_char>()
}

#[no_mangle]
pub extern "C" fn sub_gridpack_error() -> *const c_char {
    let res = catch_unwind(|| {
        LAST_ERROR
            .try_with(|slot| match slot.try_borrow() {
                Ok(g) => match &*g {
                    Slot::Empty => EMPTY_CSTR.as_ptr().cast::<c_char>(),
                    Slot::Static(b) => b.as_ptr().cast::<c_char>(),
                    Slot::Owned(c) => c.as_ptr(),
                },
                Err(_) => EMPTY_CSTR.as_ptr().cast::<c_char>(),
            })
            .unwrap_or_else(|_| EMPTY_CSTR.as_ptr().cast::<c_char>())
    });
    match res {
        Ok(p) => p,
        Err(payload) => {
            record_panic(payload);
            PANIC_CSTR.as_ptr().cast::<c_char>()
        }
    }
}

#[no_mangle]
pub extern "C" fn sub_gridpack_error_code() -> i32 {
    let res = catch_unwind(|| {
        LAST_CODE
            .try_with(|slot| {
                slot.try_borrow()
                    .map(|g| *g)
                    .unwrap_or(SUB_GRIDPACK_ERR_PANIC)
            })
            .unwrap_or(SUB_GRIDPACK_ERR_PANIC)
    });
    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_GRIDPACK_ERR_PANIC
        }
    }
}

/// # Safety
/// `sgp` must be readable for `sgp_len` bytes. `out_info` must be a valid writable pointer.
#[no_mangle]
pub unsafe extern "C" fn sub_gridpack_header_info(
    sgp: *const u8,
    sgp_len: usize,
    out_info: *mut SubGridPackHeaderInfo,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_error();
        if out_info.is_null() {
            set_error(SUB_GRIDPACK_ERR_NULL, "null out_info pointer");
            return SUB_GRIDPACK_ERR_NULL;
        }
        let bytes = match unsafe { slice_from_raw_bytes(sgp, sgp_len) } {
            Ok(s) => s,
            Err((code, msg)) => {
                set_error(code, msg);
                return code;
            }
        };
        match read_header(bytes) {
            Ok(hdr) => {
                unsafe {
                    out_info.write(header_to_c(&hdr));
                }
                clear_error();
                SUB_GRIDPACK_OK
            }
            Err(err) => {
                set_error(SUB_GRIDPACK_ERR_CODEC, err.to_string());
                SUB_GRIDPACK_ERR_CODEC
            }
        }
    }));
    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_GRIDPACK_ERR_PANIC
        }
    }
}

/// # Safety
/// `spec` must be a valid readable pointer. `values` must be readable for `value_count` `f32`
/// elements. `out_buf` and `out_len` must be valid writable pointers.
#[no_mangle]
pub unsafe extern "C" fn sub_gridpack_encode_f32(
    spec: *const SubGridPackGridSpec,
    values: *const f32,
    value_count: usize,
    error_mode: u32,
    error_bound: f32,
    tile_size: u32,
    out_buf: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_error();
        if spec.is_null() || values.is_null() || out_buf.is_null() || out_len.is_null() {
            set_error(SUB_GRIDPACK_ERR_NULL, "null pointer argument");
            return SUB_GRIDPACK_ERR_NULL;
        }
        if value_count == 0 || value_count > (isize::MAX as usize) / std::mem::size_of::<f32>() {
            set_error(SUB_GRIDPACK_ERR_ARG, "invalid value_count");
            return SUB_GRIDPACK_ERR_ARG;
        }
        let bound = match parse_error_bound(error_mode, error_bound) {
            Ok(b) => b,
            Err((code, msg)) => {
                set_error(code, msg);
                return code;
            }
        };
        let c_spec = unsafe { *spec };
        let grid_spec = GridSpec {
            width: c_spec.width,
            height: c_spec.height,
            origin_x_m: c_spec.origin_x_m,
            origin_y_m: c_spec.origin_y_m,
            cell_size_x_m: c_spec.cell_size_x_m,
            cell_size_y_m: c_spec.cell_size_y_m,
            origin_bottom_left: c_spec.origin_bottom_left != 0,
            nodata_bits: if c_spec.has_nodata != 0 {
                Some(c_spec.nodata_bits)
            } else {
                None
            },
        };
        let vals = unsafe { slice::from_raw_parts(values, value_count) };
        match encode_grid(&grid_spec, vals, bound, tile_size) {
            Ok(encoded) => match alloc_bytes(&encoded) {
                Ok(ptr) => {
                    unsafe {
                        out_buf.write(ptr);
                        out_len.write(encoded.len());
                    }
                    clear_error();
                    SUB_GRIDPACK_OK
                }
                Err((code, msg)) => {
                    set_error(code, msg);
                    code
                }
            },
            Err(err) => {
                set_error(SUB_GRIDPACK_ERR_CODEC, err.to_string());
                SUB_GRIDPACK_ERR_CODEC
            }
        }
    }));
    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_GRIDPACK_ERR_PANIC
        }
    }
}

/// # Safety
/// `sgp` must be readable for `sgp_len` bytes. `out_values`, `out_width`, and `out_height`
/// must be valid writable pointers.
#[no_mangle]
pub unsafe extern "C" fn sub_gridpack_decode_f32(
    sgp: *const u8,
    sgp_len: usize,
    frame_idx: u32,
    level: u32,
    out_values: *mut *mut f32,
    out_width: *mut u32,
    out_height: *mut u32,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_error();
        if out_values.is_null() || out_width.is_null() || out_height.is_null() {
            set_error(SUB_GRIDPACK_ERR_NULL, "null output pointer");
            return SUB_GRIDPACK_ERR_NULL;
        }
        let bytes = match unsafe { slice_from_raw_bytes(sgp, sgp_len) } {
            Ok(s) => s,
            Err((code, msg)) => {
                set_error(code, msg);
                return code;
            }
        };
        let dec_level = match parse_level(level) {
            Ok(l) => l,
            Err((code, msg)) => {
                set_error(code, msg);
                return code;
            }
        };
        match decode_frame(bytes, frame_idx, dec_level) {
            Ok(grid) => match alloc_f32s(&grid.values) {
                Ok(ptr) => {
                    unsafe {
                        out_values.write(ptr);
                        out_width.write(grid.width);
                        out_height.write(grid.height);
                    }
                    clear_error();
                    SUB_GRIDPACK_OK
                }
                Err((code, msg)) => {
                    set_error(code, msg);
                    code
                }
            },
            Err(err) => {
                set_error(SUB_GRIDPACK_ERR_CODEC, err.to_string());
                SUB_GRIDPACK_ERR_CODEC
            }
        }
    }));
    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_GRIDPACK_ERR_PANIC
        }
    }
}

/// # Safety
/// `sgp` must be readable for `sgp_len` bytes. `out_buf` must be writable for at least
/// `out_cap` `f32` elements (and must not overlap `sgp`). `out_width` and `out_height`
/// must be valid writable pointers.
#[no_mangle]
pub unsafe extern "C" fn sub_gridpack_decode_f32_into(
    sgp: *const u8,
    sgp_len: usize,
    frame_idx: u32,
    level: u32,
    out_buf: *mut f32,
    out_cap: usize,
    out_width: *mut u32,
    out_height: *mut u32,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_error();
        if out_buf.is_null() || out_width.is_null() || out_height.is_null() {
            set_error(SUB_GRIDPACK_ERR_NULL, "null output pointer");
            return SUB_GRIDPACK_ERR_NULL;
        }
        if out_cap > (isize::MAX as usize) / std::mem::size_of::<f32>() {
            set_error(SUB_GRIDPACK_ERR_ARG, "invalid out_cap");
            return SUB_GRIDPACK_ERR_ARG;
        }
        let bytes = match unsafe { slice_from_raw_bytes(sgp, sgp_len) } {
            Ok(s) => s,
            Err((code, msg)) => {
                set_error(code, msg);
                return code;
            }
        };
        let dec_level = match parse_level(level) {
            Ok(l) => l,
            Err((code, msg)) => {
                set_error(code, msg);
                return code;
            }
        };
        let hdr = match read_header(bytes) {
            Ok(h) => h,
            Err(err) => {
                set_error(SUB_GRIDPACK_ERR_CODEC, err.to_string());
                return SUB_GRIDPACK_ERR_CODEC;
            }
        };
        if frame_idx >= hdr.frame_count {
            set_error(SUB_GRIDPACK_ERR_CODEC, "frame index out of range");
            return SUB_GRIDPACK_ERR_CODEC;
        }
        let stride = match dec_level {
            DecodeLevel::L1Coarse => 4u32,
            DecodeLevel::L2Mid => 2u32,
            DecodeLevel::L3Full => 1u32,
        };
        let expected_w = hdr.width.div_ceil(stride);
        let expected_h = hdr.height.div_ceil(stride);
        let Some(expected_len) = (expected_w as usize).checked_mul(expected_h as usize) else {
            set_error(SUB_GRIDPACK_ERR_CODEC, "decoded grid size overflow");
            return SUB_GRIDPACK_ERR_CODEC;
        };
        if out_cap < expected_len {
            set_error(SUB_GRIDPACK_ERR_ARG, "output buffer capacity too small");
            return SUB_GRIDPACK_ERR_ARG;
        }

        let copy_and_finish = |buf: &mut Vec<f32>, cap_tls: bool| -> i32 {
            match decode_frame_into(bytes, frame_idx, dec_level, buf) {
                Ok(meta) => {
                    let n = buf.len();
                    if n > out_cap {
                        set_error(SUB_GRIDPACK_ERR_ARG, "output buffer capacity too small");
                        return SUB_GRIDPACK_ERR_ARG;
                    }
                    let byte_len = n * std::mem::size_of::<f32>();
                    if byte_len > 0 {
                        // SAFETY: `buf` is a freshly decoded internal Rust Vec (non-overlapping
                        // with caller's `out_buf`), `n <= out_cap`, and `out_buf` is valid for
                        // `out_cap * sizeof(float)` bytes by C API contract.
                        unsafe {
                            ptr::copy_nonoverlapping(
                                buf.as_ptr().cast::<u8>(),
                                out_buf.cast::<u8>(),
                                byte_len,
                            );
                        }
                    }
                    if cap_tls && buf.capacity() > MAX_TLS_SCRATCH_ELEMS {
                        buf.clear();
                        buf.shrink_to_fit();
                    }
                    unsafe {
                        out_width.write(meta.width);
                        out_height.write(meta.height);
                    }
                    clear_error();
                    SUB_GRIDPACK_OK
                }
                Err(err) => {
                    if cap_tls && buf.capacity() > MAX_TLS_SCRATCH_ELEMS {
                        buf.clear();
                        buf.shrink_to_fit();
                    }
                    set_error(SUB_GRIDPACK_ERR_CODEC, err.to_string());
                    SUB_GRIDPACK_ERR_CODEC
                }
            }
        };

        match DECODE_SCRATCH.try_with(|cell| {
            if let Ok(mut buf) = cell.try_borrow_mut() {
                Some(copy_and_finish(&mut buf, true))
            } else {
                None
            }
        }) {
            Ok(Some(code)) => code,
            _ => {
                let mut fallback = Vec::new();
                copy_and_finish(&mut fallback, false)
            }
        }
    }));
    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_GRIDPACK_ERR_PANIC
        }
    }
}

/// # Safety
/// `sgp` must be readable for `sgp_len` bytes. `roi` must be a valid readable pointer.
/// `out_values`, `out_width`, and `out_height` must be valid writable pointers.
#[no_mangle]
pub unsafe extern "C" fn sub_gridpack_decode_roi_f32(
    sgp: *const u8,
    sgp_len: usize,
    frame_idx: u32,
    roi: *const SubGridPackRoi,
    level: u32,
    out_values: *mut *mut f32,
    out_width: *mut u32,
    out_height: *mut u32,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_error();
        if roi.is_null() || out_values.is_null() || out_width.is_null() || out_height.is_null() {
            set_error(SUB_GRIDPACK_ERR_NULL, "null pointer argument");
            return SUB_GRIDPACK_ERR_NULL;
        }
        let bytes = match unsafe { slice_from_raw_bytes(sgp, sgp_len) } {
            Ok(s) => s,
            Err((code, msg)) => {
                set_error(code, msg);
                return code;
            }
        };
        let dec_level = match parse_level(level) {
            Ok(l) => l,
            Err((code, msg)) => {
                set_error(code, msg);
                return code;
            }
        };
        let c_roi = unsafe { *roi };
        let core_roi = Roi {
            x: c_roi.x,
            y: c_roi.y,
            width: c_roi.width,
            height: c_roi.height,
        };
        match decode_roi(bytes, frame_idx, core_roi, dec_level) {
            Ok(grid) => match alloc_f32s(&grid.values) {
                Ok(ptr) => {
                    unsafe {
                        out_values.write(ptr);
                        out_width.write(grid.width);
                        out_height.write(grid.height);
                    }
                    clear_error();
                    SUB_GRIDPACK_OK
                }
                Err((code, msg)) => {
                    set_error(code, msg);
                    code
                }
            },
            Err(err) => {
                set_error(SUB_GRIDPACK_ERR_CODEC, err.to_string());
                SUB_GRIDPACK_ERR_CODEC
            }
        }
    }));
    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_GRIDPACK_ERR_PANIC
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SubGridPackVolumeSpec {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub nodata_bits: u32,
    pub origin_x_m: f64,
    pub origin_y_m: f64,
    pub origin_z_m: f64,
    pub cell_size_x_m: f32,
    pub cell_size_y_m: f32,
    pub cell_size_z_m: f32,
    pub has_nodata: u8,
    pub origin_bottom_left: u8,
    pub origin_z_reversed: u8,
    pub axis_unit_kind: u8,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SubGridPackVol3DHeaderInfo {
    pub base: SubGridPackHeaderInfo,
    pub depth: u32,
    pub brick_z: u32,
    pub brick_cols_z: u32,
    pub brick_shift_z: u8,
    pub vol_flags: u8,
    pub axis_unit_kind: u8,
    pub _reserved: u8,
    pub origin_z_m: f64,
    pub cell_size_z_m: f32,
    pub l1_coarse_mult: f32,
    pub ext_crc32: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SubGridPackRoi3D {
    pub x: u32,
    pub y: u32,
    pub z: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

/// # Safety
/// `sgp` must be readable for `sgp_len` bytes and `out_info` must be a valid writable pointer.
#[no_mangle]
pub unsafe extern "C" fn sub_gridpack_vol3d_header_info(
    sgp: *const u8,
    sgp_len: usize,
    out_info: *mut SubGridPackVol3DHeaderInfo,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_error();
        if out_info.is_null() {
            set_error(SUB_GRIDPACK_ERR_NULL, "null out_info pointer");
            return SUB_GRIDPACK_ERR_NULL;
        }
        let bytes = match unsafe { slice_from_raw_bytes(sgp, sgp_len) } {
            Ok(s) => s,
            Err((code, msg)) => {
                set_error(code, msg);
                return code;
            }
        };
        let (h, ext) = match read_volume_header(bytes) {
            Ok(pair) => pair,
            Err(err) => {
                set_error(SUB_GRIDPACK_ERR_CODEC, err.to_string());
                return SUB_GRIDPACK_ERR_CODEC;
            }
        };
        let info = SubGridPackVol3DHeaderInfo {
            base: SubGridPackHeaderInfo {
                version: h.version,
                flags: h.flags,
                error_mode: h.error_mode,
                tile_shift: h.tile_shift,
                tile_size: h.tile_size(),
                width: h.width,
                height: h.height,
                frame_count: h.frame_count,
                error_bound: h.error_bound,
                nodata_bits: h.nodata_bits,
                header_crc32: h.header_crc32,
                origin_x_m: h.origin_x_m,
                origin_y_m: h.origin_y_m,
                cell_size_x_m: h.cell_size_x_m,
                cell_size_y_m: h.cell_size_y_m,
                tile_cols: h.tile_cols,
                tile_rows: h.tile_rows,
            },
            depth: ext.depth,
            brick_z: ext.brick_z(),
            brick_cols_z: ext.brick_cols_z,
            brick_shift_z: ext.brick_shift_z,
            vol_flags: ext.vol_flags,
            axis_unit_kind: ext.axis_unit_kind as u8,
            _reserved: 0,
            origin_z_m: ext.origin_z_m,
            cell_size_z_m: ext.cell_size_z_m,
            l1_coarse_mult: ext.l1_coarse_mult,
            ext_crc32: ext.ext_crc32,
        };
        unsafe { out_info.write(info) };
        clear_error();
        SUB_GRIDPACK_OK
    }));
    match res {
        Ok(c) => c,
        Err(p) => {
            record_panic(p);
            SUB_GRIDPACK_ERR_PANIC
        }
    }
}

/// # Safety
/// `spec` must be readable, `values` must be readable for `value_count` `f32` elements,
/// and `out_buf` and `out_len` must be valid writable pointers.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn sub_gridpack_encode_vol3d_f32(
    spec: *const SubGridPackVolumeSpec,
    values: *const f32,
    value_count: usize,
    error_mode: u32,
    error_bound: f32,
    brick_xy: u32,
    brick_z: u32,
    vol_flags: u8,
    out_buf: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_error();
        if spec.is_null() || values.is_null() || out_buf.is_null() || out_len.is_null() {
            set_error(SUB_GRIDPACK_ERR_NULL, "null pointer argument");
            return SUB_GRIDPACK_ERR_NULL;
        }
        if (vol_flags & !VOL_FLAGS_KNOWN_MASK) != 0 {
            set_error(SUB_GRIDPACK_ERR_ARG, "unknown vol_flags bits");
            return SUB_GRIDPACK_ERR_ARG;
        }
        if value_count > (isize::MAX as usize) / std::mem::size_of::<f32>() {
            set_error(SUB_GRIDPACK_ERR_ARG, "invalid value_count");
            return SUB_GRIDPACK_ERR_ARG;
        }
        let s = unsafe { *spec };
        let axis_unit_kind = match AxisUnitKind::from_u8(s.axis_unit_kind) {
            Ok(k) => k,
            Err(_) => {
                set_error(SUB_GRIDPACK_ERR_ARG, "invalid axis_unit_kind");
                return SUB_GRIDPACK_ERR_ARG;
            }
        };
        let bound = match error_mode {
            SUB_GRIDPACK_MODE_ABS => ErrorBound::Abs(error_bound),
            SUB_GRIDPACK_MODE_REL => ErrorBound::Rel(error_bound),
            SUB_GRIDPACK_MODE_LOSSLESS => ErrorBound::Lossless,
            _ => {
                set_error(SUB_GRIDPACK_ERR_ARG, "invalid error_mode");
                return SUB_GRIDPACK_ERR_ARG;
            }
        };
        let vspec = VolumeSpec {
            width: s.width,
            height: s.height,
            depth: s.depth,
            origin_xyz: [s.origin_x_m, s.origin_y_m, s.origin_z_m],
            cell_size_xyz: [s.cell_size_x_m, s.cell_size_y_m, s.cell_size_z_m],
            origin_bottom_left: s.origin_bottom_left != 0,
            origin_z_reversed: s.origin_z_reversed != 0
                || (vol_flags & VOL_FLAG_ORIGIN_Z_REVERSED) != 0,
            axis_unit_kind,
            nodata_bits: (s.has_nodata != 0).then_some(s.nodata_bits),
        };
        let opts = Vol3DOptions {
            bricks: BrickConfig3D { brick_xy, brick_z },
            hpez_autotune: (vol_flags & VOL_FLAG_HPEZ_AUTOTUNE) != 0,
            bias_neutral_quant: (vol_flags & VOL_FLAG_BIAS_NEUTRAL_QUANT) != 0,
            periodic_xyz: (vol_flags & VOL_FLAG_PERIODIC_XYZ) != 0,
            l1_coarse_mult: DEFAULT_L1_COARSE_MULT,
            keyframe_interval: 10,
        };
        let vals = unsafe { slice::from_raw_parts(values, value_count) };
        match encode_volume(&vspec, vals, bound, &opts) {
            Ok(encoded) => match alloc_bytes(&encoded) {
                Ok(ptr) => {
                    unsafe {
                        out_buf.write(ptr);
                        out_len.write(encoded.len());
                    }
                    clear_error();
                    SUB_GRIDPACK_OK
                }
                Err((code, msg)) => {
                    set_error(code, msg);
                    code
                }
            },
            Err(err) => {
                set_error(SUB_GRIDPACK_ERR_CODEC, err.to_string());
                SUB_GRIDPACK_ERR_CODEC
            }
        }
    }));
    match res {
        Ok(c) => c,
        Err(p) => {
            record_panic(p);
            SUB_GRIDPACK_ERR_PANIC
        }
    }
}

/// # Safety
/// `sgp` must be readable for `sgp_len` bytes. All output pointers must be valid and writable.
#[no_mangle]
pub unsafe extern "C" fn sub_gridpack_decode_vol3d_f32(
    sgp: *const u8,
    sgp_len: usize,
    frame_idx: u32,
    level: u32,
    out_values: *mut *mut f32,
    out_width: *mut u32,
    out_height: *mut u32,
    out_depth: *mut u32,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_error();
        if out_values.is_null()
            || out_width.is_null()
            || out_height.is_null()
            || out_depth.is_null()
        {
            set_error(SUB_GRIDPACK_ERR_NULL, "null output pointer");
            return SUB_GRIDPACK_ERR_NULL;
        }
        let bytes = match unsafe { slice_from_raw_bytes(sgp, sgp_len) } {
            Ok(s) => s,
            Err((code, msg)) => {
                set_error(code, msg);
                return code;
            }
        };
        let dec_level = match parse_level(level) {
            Ok(l) => l,
            Err((code, msg)) => {
                set_error(code, msg);
                return code;
            }
        };
        match decode_volume(bytes, frame_idx, dec_level) {
            Ok(vol) => match alloc_f32s(&vol.values) {
                Ok(ptr) => {
                    unsafe {
                        out_values.write(ptr);
                        out_width.write(vol.width);
                        out_height.write(vol.height);
                        out_depth.write(vol.depth);
                    }
                    clear_error();
                    SUB_GRIDPACK_OK
                }
                Err((code, msg)) => {
                    set_error(code, msg);
                    code
                }
            },
            Err(err) => {
                set_error(SUB_GRIDPACK_ERR_CODEC, err.to_string());
                SUB_GRIDPACK_ERR_CODEC
            }
        }
    }));
    match res {
        Ok(c) => c,
        Err(p) => {
            record_panic(p);
            SUB_GRIDPACK_ERR_PANIC
        }
    }
}

/// # Safety
/// `sgp` must be readable for `sgp_len` bytes, `roi` must be readable, and all output pointers
/// must be valid and writable.
#[no_mangle]
pub unsafe extern "C" fn sub_gridpack_decode_roi3d_f32(
    sgp: *const u8,
    sgp_len: usize,
    frame_idx: u32,
    roi: *const SubGridPackRoi3D,
    level: u32,
    out_values: *mut *mut f32,
    out_width: *mut u32,
    out_height: *mut u32,
    out_depth: *mut u32,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_error();
        if roi.is_null()
            || out_values.is_null()
            || out_width.is_null()
            || out_height.is_null()
            || out_depth.is_null()
        {
            set_error(SUB_GRIDPACK_ERR_NULL, "null pointer argument");
            return SUB_GRIDPACK_ERR_NULL;
        }
        let bytes = match unsafe { slice_from_raw_bytes(sgp, sgp_len) } {
            Ok(s) => s,
            Err((code, msg)) => {
                set_error(code, msg);
                return code;
            }
        };
        let dec_level = match parse_level(level) {
            Ok(l) => l,
            Err((code, msg)) => {
                set_error(code, msg);
                return code;
            }
        };
        let cr = unsafe { *roi };
        let core_roi = Roi3D {
            x: cr.x,
            y: cr.y,
            z: cr.z,
            width: cr.width,
            height: cr.height,
            depth: cr.depth,
        };
        match decode_roi3d(bytes, frame_idx, core_roi, dec_level) {
            Ok(vol) => match alloc_f32s(&vol.values) {
                Ok(ptr) => {
                    unsafe {
                        out_values.write(ptr);
                        out_width.write(vol.width);
                        out_height.write(vol.height);
                        out_depth.write(vol.depth);
                    }
                    clear_error();
                    SUB_GRIDPACK_OK
                }
                Err((code, msg)) => {
                    set_error(code, msg);
                    code
                }
            },
            Err(err) => {
                set_error(SUB_GRIDPACK_ERR_CODEC, err.to_string());
                SUB_GRIDPACK_ERR_CODEC
            }
        }
    }));
    match res {
        Ok(c) => c,
        Err(p) => {
            record_panic(p);
            SUB_GRIDPACK_ERR_PANIC
        }
    }
}

/// # Safety
/// `sgp` must be readable for `sgp_len` bytes, `roi` must be readable, `out_buf` must be writable
/// for `out_cap` `f32` elements (non-overlapping with `sgp`), and output dimension pointers must
/// be valid and writable.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn sub_gridpack_decode_roi3d_f32_into(
    sgp: *const u8,
    sgp_len: usize,
    frame_idx: u32,
    roi: *const SubGridPackRoi3D,
    level: u32,
    out_buf: *mut f32,
    out_cap: usize,
    out_width: *mut u32,
    out_height: *mut u32,
    out_depth: *mut u32,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_error();
        if roi.is_null()
            || out_buf.is_null()
            || out_width.is_null()
            || out_height.is_null()
            || out_depth.is_null()
        {
            set_error(SUB_GRIDPACK_ERR_NULL, "null pointer argument");
            return SUB_GRIDPACK_ERR_NULL;
        }
        if out_cap > (isize::MAX as usize) / std::mem::size_of::<f32>() {
            set_error(SUB_GRIDPACK_ERR_ARG, "invalid out_cap");
            return SUB_GRIDPACK_ERR_ARG;
        }
        let bytes = match unsafe { slice_from_raw_bytes(sgp, sgp_len) } {
            Ok(s) => s,
            Err((code, msg)) => {
                set_error(code, msg);
                return code;
            }
        };
        let dec_level = match parse_level(level) {
            Ok(l) => l,
            Err((code, msg)) => {
                set_error(code, msg);
                return code;
            }
        };
        let cr = unsafe { *roi };
        let Some(need) = (cr.width as usize)
            .checked_mul(cr.height as usize)
            .and_then(|v| v.checked_mul(cr.depth as usize))
        else {
            set_error(SUB_GRIDPACK_ERR_ARG, "ROI dimensions overflow");
            return SUB_GRIDPACK_ERR_ARG;
        };
        if out_cap < need {
            set_error(SUB_GRIDPACK_ERR_ARG, "output buffer capacity too small");
            return SUB_GRIDPACK_ERR_ARG;
        }
        let core_roi = Roi3D {
            x: cr.x,
            y: cr.y,
            z: cr.z,
            width: cr.width,
            height: cr.height,
            depth: cr.depth,
        };
        let mut buf = Vec::new();
        match decode_roi3d_into(bytes, frame_idx, core_roi, dec_level, &mut buf) {
            Ok(meta) => {
                if buf.len() > out_cap {
                    set_error(SUB_GRIDPACK_ERR_ARG, "output buffer capacity too small");
                    return SUB_GRIDPACK_ERR_ARG;
                }
                if !buf.is_empty() {
                    unsafe {
                        ptr::copy_nonoverlapping(
                            buf.as_ptr().cast::<u8>(),
                            out_buf.cast::<u8>(),
                            buf.len() * std::mem::size_of::<f32>(),
                        );
                    }
                }
                unsafe {
                    out_width.write(meta.width);
                    out_height.write(meta.height);
                    out_depth.write(meta.depth);
                }
                clear_error();
                SUB_GRIDPACK_OK
            }
            Err(err) => {
                set_error(SUB_GRIDPACK_ERR_CODEC, err.to_string());
                SUB_GRIDPACK_ERR_CODEC
            }
        }
    }));
    match res {
        Ok(c) => c,
        Err(p) => {
            record_panic(p);
            SUB_GRIDPACK_ERR_PANIC
        }
    }
}

/// # Safety
/// `sgp` must be readable for `sgp_len` bytes and all output pointers must be valid and writable.
#[no_mangle]
pub unsafe extern "C" fn sub_gridpack_decode_slice_f32(
    sgp: *const u8,
    sgp_len: usize,
    frame_idx: u32,
    slice_axis: u32,
    slice_index: u32,
    level: u32,
    out_values: *mut *mut f32,
    out_width: *mut u32,
    out_height: *mut u32,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_error();
        if out_values.is_null() || out_width.is_null() || out_height.is_null() {
            set_error(SUB_GRIDPACK_ERR_NULL, "null output pointer");
            return SUB_GRIDPACK_ERR_NULL;
        }
        let bytes = match unsafe { slice_from_raw_bytes(sgp, sgp_len) } {
            Ok(s) => s,
            Err((code, msg)) => {
                set_error(code, msg);
                return code;
            }
        };
        let dec_level = match parse_level(level) {
            Ok(l) => l,
            Err((code, msg)) => {
                set_error(code, msg);
                return code;
            }
        };
        let axis = match slice_axis {
            0 => SliceAxis::Xy { z: slice_index },
            1 => SliceAxis::Xz { y: slice_index },
            2 => SliceAxis::Yz { x: slice_index },
            _ => {
                set_error(SUB_GRIDPACK_ERR_ARG, "invalid slice_axis");
                return SUB_GRIDPACK_ERR_ARG;
            }
        };
        match decode_slice(bytes, frame_idx, axis, dec_level) {
            Ok(grid) => match alloc_f32s(&grid.values) {
                Ok(ptr) => {
                    unsafe {
                        out_values.write(ptr);
                        out_width.write(grid.width);
                        out_height.write(grid.height);
                    }
                    clear_error();
                    SUB_GRIDPACK_OK
                }
                Err((code, msg)) => {
                    set_error(code, msg);
                    code
                }
            },
            Err(err) => {
                set_error(SUB_GRIDPACK_ERR_CODEC, err.to_string());
                SUB_GRIDPACK_ERR_CODEC
            }
        }
    }));
    match res {
        Ok(c) => c,
        Err(p) => {
            record_panic(p);
            SUB_GRIDPACK_ERR_PANIC
        }
    }
}

/// # Safety
/// If `ptr` is non-null, it must be a pointer returned by `sub_gridpack_encode_f32`,
/// `sub_gridpack_decode_f32`, or `sub_gridpack_decode_roi_f32`, and must not be freed
/// twice or accessed after this call.
#[no_mangle]
pub unsafe extern "C" fn sub_gridpack_free(ptr: *mut c_void) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if ptr.is_null() {
            return;
        }
        if !(ptr as usize).is_multiple_of(FFI_ALLOC_ALIGN) {
            return;
        }
        unsafe {
            let base = ptr.cast::<u8>().sub(FFI_HEADER_BYTES);
            let hdr = base.cast::<u64>();
            let magic = hdr.read();
            if magic != FFI_ALLOC_MAGIC {
                return;
            }
            let payload_len = hdr.add(1).read() as usize;
            hdr.write(0);
            if let Some(total) = FFI_HEADER_BYTES.checked_add(payload_len) {
                if let Ok(layout) = Layout::from_size_align(total, FFI_ALLOC_ALIGN) {
                    dealloc(base, layout);
                }
            }
        }
    }));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;
    use sub_gridpack_core::dispatch::{
        decode_frame_with_ops, decode_roi_with_ops, encode_grid_with_ops, PortableTileOps,
    };

    fn synthetic_terrain(w: u32, h: u32) -> Vec<f32> {
        let mut out = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                let xf = x as f32 / w as f32;
                let yf = y as f32 / h as f32;
                let val = 250.0
                    + 80.0 * (xf * 5.0 + 0.3).sin()
                    + 45.0 * (yf * 4.0 + 0.7).cos()
                    + 12.0 * xf * yf
                    + 3.5 * xf;
                out.push(val);
            }
        }
        out
    }

    #[test]
    fn null_pointer_and_error_state() {
        unsafe {
            let mut out_buf: *mut u8 = ptr::null_mut();
            let mut out_len: usize = 0;
            let rc = sub_gridpack_encode_f32(
                ptr::null(),
                ptr::null(),
                0,
                SUB_GRIDPACK_MODE_ABS,
                1e-3,
                128,
                &mut out_buf,
                &mut out_len,
            );
            assert_eq!(rc, SUB_GRIDPACK_ERR_NULL);
            assert_eq!(sub_gridpack_error_code(), SUB_GRIDPACK_ERR_NULL);
            let msg = CStr::from_ptr(sub_gridpack_error()).to_str().unwrap();
            assert!(!msg.is_empty());

            // Freeing NULL preserves error state and does not crash.
            sub_gridpack_free(ptr::null_mut());
            assert_eq!(sub_gridpack_error_code(), SUB_GRIDPACK_ERR_NULL);

            let mut info = std::mem::zeroed::<SubGridPackHeaderInfo>();
            assert_eq!(
                sub_gridpack_header_info(ptr::null(), 64, &mut info),
                SUB_GRIDPACK_ERR_NULL
            );
            assert_eq!(
                sub_gridpack_header_info(b"SGP1".as_ptr(), 4, ptr::null_mut()),
                SUB_GRIDPACK_ERR_NULL
            );
        }
    }

    #[test]
    fn roundtrip_header_decode_and_roi() {
        let w = 192u32;
        let h = 160u32;
        let mut grid = synthetic_terrain(w, h);
        // Inject NoData NaN cells.
        grid[0] = f32::NAN;
        grid[(h as usize - 1) * w as usize + (w as usize - 1)] = f32::NAN;

        for &bottom_left in &[0u8, 1u8] {
            let spec = SubGridPackGridSpec {
                width: w,
                height: h,
                origin_x_m: 500_000.0,
                origin_y_m: 5_200_000.0,
                cell_size_x_m: 1.0,
                cell_size_y_m: 1.0,
                nodata_bits: 0x7FC0_0000,
                has_nodata: 1,
                origin_bottom_left: bottom_left,
                _reserved: [0; 2],
            };
            let eb = 1e-3_f32;
            let mut sgp_ptr: *mut u8 = ptr::null_mut();
            let mut sgp_len: usize = 0;

            unsafe {
                let rc = sub_gridpack_encode_f32(
                    &spec,
                    grid.as_ptr(),
                    grid.len(),
                    SUB_GRIDPACK_MODE_ABS,
                    eb,
                    128,
                    &mut sgp_ptr,
                    &mut sgp_len,
                );
                assert_eq!(
                    rc,
                    SUB_GRIDPACK_OK,
                    "{}",
                    CStr::from_ptr(sub_gridpack_error()).to_string_lossy()
                );
                assert!(!sgp_ptr.is_null());
                assert!(sgp_len > 64);

                let mut info = std::mem::zeroed::<SubGridPackHeaderInfo>();
                assert_eq!(
                    sub_gridpack_header_info(sgp_ptr, sgp_len, &mut info),
                    SUB_GRIDPACK_OK
                );
                assert_eq!(info.version, sub_gridpack_core::VERSION);
                assert_eq!(info.version, 4);
                assert_eq!(info.width, w);
                assert_eq!(info.height, h);
                assert_eq!(info.frame_count, 1);
                assert_eq!(info.tile_size, 128);
                assert_eq!(info.origin_x_m, 500_000.0);
                assert_eq!(info.origin_y_m, 5_200_000.0);
                assert!((info.flags & 1) != 0);
                assert_eq!((info.flags & 2) != 0, bottom_left != 0);

                // Full L3 decode
                let mut dec_ptr: *mut f32 = ptr::null_mut();
                let mut dec_w = 0u32;
                let mut dec_h = 0u32;
                assert_eq!(
                    sub_gridpack_decode_f32(
                        sgp_ptr,
                        sgp_len,
                        0,
                        SUB_GRIDPACK_LEVEL_L3,
                        &mut dec_ptr,
                        &mut dec_w,
                        &mut dec_h,
                    ),
                    SUB_GRIDPACK_OK
                );
                assert_eq!((dec_w, dec_h), (w, h));
                let full = slice::from_raw_parts(dec_ptr, (dec_w * dec_h) as usize);
                for (i, (&orig, &hat)) in grid.iter().zip(full.iter()).enumerate() {
                    if orig.is_nan() {
                        assert!(hat.is_nan(), "cell {i} should stay NaN");
                    } else {
                        assert!(
                            (orig - hat).abs() <= eb,
                            "cell {i} exceeded error bound: orig={orig} hat={hat}"
                        );
                    }
                }

                // Cross-tile ROI decode
                let roi = SubGridPackRoi {
                    x: 80,
                    y: 64,
                    width: 96,
                    height: 80,
                };
                let mut roi_ptr: *mut f32 = ptr::null_mut();
                let mut roi_w = 0u32;
                let mut roi_h = 0u32;
                assert_eq!(
                    sub_gridpack_decode_roi_f32(
                        sgp_ptr,
                        sgp_len,
                        0,
                        &roi,
                        SUB_GRIDPACK_LEVEL_L3,
                        &mut roi_ptr,
                        &mut roi_w,
                        &mut roi_h,
                    ),
                    SUB_GRIDPACK_OK
                );
                assert_eq!((roi_w, roi_h), (roi.width, roi.height));
                let roi_vals = slice::from_raw_parts(roi_ptr, (roi_w * roi_h) as usize);
                for ry in 0..roi.height {
                    for rx in 0..roi.width {
                        let full_v = full[((roi.y + ry) * w + (roi.x + rx)) as usize];
                        let roi_v = roi_vals[(ry * roi.width + rx) as usize];
                        assert_eq!(full_v.to_bits(), roi_v.to_bits());
                    }
                }

                // Hot-buffer caller-owned decode_f32_into parity + bounds checks
                let mut into_buf = vec![0.0f32; (w * h) as usize];
                let mut into_w = 12345u32;
                let mut into_h = 54321u32;
                assert_eq!(
                    sub_gridpack_decode_f32_into(
                        sgp_ptr,
                        sgp_len,
                        0,
                        SUB_GRIDPACK_LEVEL_L3,
                        into_buf.as_mut_ptr(),
                        into_buf.len() - 1,
                        &mut into_w,
                        &mut into_h,
                    ),
                    SUB_GRIDPACK_ERR_ARG
                );
                assert_eq!((into_w, into_h), (12345, 54321));
                assert_eq!(
                    sub_gridpack_decode_f32_into(
                        sgp_ptr,
                        sgp_len,
                        0,
                        SUB_GRIDPACK_LEVEL_L3,
                        into_buf.as_mut_ptr(),
                        into_buf.len(),
                        &mut into_w,
                        &mut into_h,
                    ),
                    SUB_GRIDPACK_OK
                );
                assert_eq!((into_w, into_h), (w, h));
                for (i, (&a, &b)) in full.iter().zip(into_buf.iter()).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "decode_f32_into mismatch at {i}");
                }
                // Reuse the same caller buffer for L1 coarse preview
                assert_eq!(
                    sub_gridpack_decode_f32_into(
                        sgp_ptr,
                        sgp_len,
                        0,
                        SUB_GRIDPACK_LEVEL_L1,
                        into_buf.as_mut_ptr(),
                        into_buf.len(),
                        &mut into_w,
                        &mut into_h,
                    ),
                    SUB_GRIDPACK_OK
                );
                assert_eq!((into_w, into_h), (w.div_ceil(4), h.div_ceil(4)));
                // Out-of-range frame index returns ERR_CODEC
                assert_eq!(
                    sub_gridpack_decode_f32_into(
                        sgp_ptr,
                        sgp_len,
                        5,
                        SUB_GRIDPACK_LEVEL_L3,
                        into_buf.as_mut_ptr(),
                        into_buf.len(),
                        &mut into_w,
                        &mut into_h,
                    ),
                    SUB_GRIDPACK_ERR_CODEC
                );

                // Invalid level returns ERR_ARG
                let mut bad_ptr: *mut f32 = ptr::null_mut();
                assert_eq!(
                    sub_gridpack_decode_f32(
                        sgp_ptr,
                        sgp_len,
                        0,
                        99,
                        &mut bad_ptr,
                        &mut dec_w,
                        &mut dec_h,
                    ),
                    SUB_GRIDPACK_ERR_ARG
                );

                sub_gridpack_free(roi_ptr.cast());
                sub_gridpack_free(dec_ptr.cast());
                sub_gridpack_free(sgp_ptr.cast());
            }
        }
    }

    #[test]
    fn ffi_dispatched_vs_portable_bit_exact_parity() {
        use sub_gridpack_core::dispatch::encode_series_with_ops;

        let w = 192u32;
        let h = 160u32;
        let mut grid_nodata = synthetic_terrain(w, h);
        grid_nodata[0] = f32::from_bits(0x7FC0_0000);
        let mut grid_finite = synthetic_terrain(w, h);
        grid_finite[17] = -0.0f32;
        grid_finite[29] = f32::from_bits(1);

        let roi = SubGridPackRoi {
            x: 47,
            y: 35,
            width: 99,
            height: 83,
        };
        let core_roi = Roi {
            x: roi.x,
            y: roi.y,
            width: roi.width,
            height: roi.height,
        };

        let cases = [
            (
                grid_nodata.as_slice(),
                SUB_GRIDPACK_MODE_ABS,
                1e-3f32,
                ErrorBound::Abs(1e-3),
                1u8,
            ),
            (
                grid_finite.as_slice(),
                SUB_GRIDPACK_MODE_LOSSLESS,
                0.0f32,
                ErrorBound::Lossless,
                0u8,
            ),
        ];

        for (grid, mode, eb, core_bound, has_nd) in cases {
            let c_spec = SubGridPackGridSpec {
                width: w,
                height: h,
                origin_x_m: 500_000.0,
                origin_y_m: 5_200_000.0,
                cell_size_x_m: 1.0,
                cell_size_y_m: 1.0,
                nodata_bits: 0x7FC0_0000,
                has_nodata: has_nd,
                origin_bottom_left: 0,
                _reserved: [0; 2],
            };
            let core_spec = GridSpec {
                width: w,
                height: h,
                origin_x_m: 500_000.0,
                origin_y_m: 5_200_000.0,
                cell_size_x_m: 1.0,
                cell_size_y_m: 1.0,
                origin_bottom_left: false,
                nodata_bits: if has_nd != 0 { Some(0x7FC0_0000) } else { None },
            };

            let port_sgp =
                encode_grid_with_ops::<PortableTileOps>(&core_spec, grid, core_bound, 128).unwrap();

            unsafe {
                let mut sgp_ptr: *mut u8 = ptr::null_mut();
                let mut sgp_len: usize = 0;
                assert_eq!(
                    sub_gridpack_encode_f32(
                        &c_spec,
                        grid.as_ptr(),
                        grid.len(),
                        mode,
                        eb,
                        128,
                        &mut sgp_ptr,
                        &mut sgp_len,
                    ),
                    SUB_GRIDPACK_OK
                );
                let ffi_sgp = slice::from_raw_parts(sgp_ptr, sgp_len);
                assert_eq!(
                    ffi_sgp,
                    port_sgp.as_slice(),
                    "FFI encode differs from portable"
                );

                for (c_lvl, core_lvl) in [
                    (SUB_GRIDPACK_LEVEL_L1, DecodeLevel::L1Coarse),
                    (SUB_GRIDPACK_LEVEL_L2, DecodeLevel::L2Mid),
                    (SUB_GRIDPACK_LEVEL_L3, DecodeLevel::L3Full),
                ] {
                    let port_dec =
                        decode_frame_with_ops::<PortableTileOps>(&port_sgp, 0, core_lvl).unwrap();
                    let mut dec_ptr: *mut f32 = ptr::null_mut();
                    let mut dec_w = 0u32;
                    let mut dec_h = 0u32;
                    assert_eq!(
                        sub_gridpack_decode_f32(
                            sgp_ptr,
                            sgp_len,
                            0,
                            c_lvl,
                            &mut dec_ptr,
                            &mut dec_w,
                            &mut dec_h,
                        ),
                        SUB_GRIDPACK_OK
                    );
                    assert_eq!((dec_w, dec_h), (port_dec.width, port_dec.height));
                    let ffi_dec = slice::from_raw_parts(dec_ptr, (dec_w * dec_h) as usize);
                    for (i, (&a, &b)) in ffi_dec.iter().zip(port_dec.values.iter()).enumerate() {
                        assert_eq!(a.to_bits(), b.to_bits(), "frame bit mismatch at {i}");
                    }
                    sub_gridpack_free(dec_ptr.cast());

                    let lvl_roi = SubGridPackRoi {
                        x: (port_dec.width / 4).max(1),
                        y: (port_dec.height / 5).max(1),
                        width: (port_dec.width / 2).max(1),
                        height: (port_dec.height / 2).max(1),
                    };
                    let lvl_core_roi = Roi {
                        x: lvl_roi.x,
                        y: lvl_roi.y,
                        width: lvl_roi.width,
                        height: lvl_roi.height,
                    };
                    let port_roi = decode_roi_with_ops::<PortableTileOps>(
                        &port_sgp,
                        0,
                        lvl_core_roi,
                        core_lvl,
                    )
                    .unwrap();
                    let mut roi_ptr: *mut f32 = ptr::null_mut();
                    let mut roi_w = 0u32;
                    let mut roi_h = 0u32;
                    assert_eq!(
                        sub_gridpack_decode_roi_f32(
                            sgp_ptr,
                            sgp_len,
                            0,
                            &lvl_roi,
                            c_lvl,
                            &mut roi_ptr,
                            &mut roi_w,
                            &mut roi_h,
                        ),
                        SUB_GRIDPACK_OK
                    );
                    assert_eq!((roi_w, roi_h), (port_roi.width, port_roi.height));
                    let ffi_roi = slice::from_raw_parts(roi_ptr, (roi_w * roi_h) as usize);
                    for (i, (&a, &b)) in ffi_roi.iter().zip(port_roi.values.iter()).enumerate() {
                        assert_eq!(a.to_bits(), b.to_bits(), "roi bit mismatch at {i}");
                    }
                    sub_gridpack_free(roi_ptr.cast());
                }

                sub_gridpack_free(sgp_ptr.cast());
            }
        }

        // Also verify P-frame decode & ROI decode parity through FFI.
        let frame0 = synthetic_terrain(w, h);
        let frame1: Vec<f32> = frame0
            .iter()
            .enumerate()
            .map(|(i, &v)| v + (i % 7) as f32 * 0.02)
            .collect();
        let frame2: Vec<f32> = frame1
            .iter()
            .enumerate()
            .map(|(i, &v)| v - (i % 5) as f32 * 0.015)
            .collect();
        let series_spec = GridSpec {
            width: w,
            height: h,
            origin_x_m: 0.0,
            origin_y_m: 0.0,
            cell_size_x_m: 1.0,
            cell_size_y_m: 1.0,
            origin_bottom_left: false,
            nodata_bits: None,
        };
        let series_sgp = encode_series_with_ops::<PortableTileOps>(
            &series_spec,
            &[&frame0, &frame1, &frame2],
            ErrorBound::Abs(1e-3),
            64,
            3,
        )
        .unwrap();
        let port_p =
            decode_frame_with_ops::<PortableTileOps>(&series_sgp, 2, DecodeLevel::L3Full).unwrap();
        let port_p_roi =
            decode_roi_with_ops::<PortableTileOps>(&series_sgp, 2, core_roi, DecodeLevel::L3Full)
                .unwrap();

        unsafe {
            let mut dec_ptr: *mut f32 = ptr::null_mut();
            let mut dec_w = 0u32;
            let mut dec_h = 0u32;
            assert_eq!(
                sub_gridpack_decode_f32(
                    series_sgp.as_ptr(),
                    series_sgp.len(),
                    2,
                    SUB_GRIDPACK_LEVEL_L3,
                    &mut dec_ptr,
                    &mut dec_w,
                    &mut dec_h,
                ),
                SUB_GRIDPACK_OK
            );
            let ffi_p = slice::from_raw_parts(dec_ptr, (dec_w * dec_h) as usize);
            for (i, (&a, &b)) in ffi_p.iter().zip(port_p.values.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "P-frame bit mismatch at {i}");
            }
            sub_gridpack_free(dec_ptr.cast());

            let mut roi_ptr: *mut f32 = ptr::null_mut();
            let mut roi_w = 0u32;
            let mut roi_h = 0u32;
            assert_eq!(
                sub_gridpack_decode_roi_f32(
                    series_sgp.as_ptr(),
                    series_sgp.len(),
                    2,
                    &roi,
                    SUB_GRIDPACK_LEVEL_L3,
                    &mut roi_ptr,
                    &mut roi_w,
                    &mut roi_h,
                ),
                SUB_GRIDPACK_OK
            );
            let ffi_p_roi = slice::from_raw_parts(roi_ptr, (roi_w * roi_h) as usize);
            for (i, (&a, &b)) in ffi_p_roi.iter().zip(port_p_roi.values.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "P-frame ROI bit mismatch at {i}");
            }
            sub_gridpack_free(roi_ptr.cast());
        }
    }
}
