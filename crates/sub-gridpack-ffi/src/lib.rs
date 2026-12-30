//! Panic-safe C99 ABI for SubGridPack (`SGP1`) 2D scientific raster encoding,
//! header inspection, progressive decoding, and random-access ROI extraction.

use std::alloc::{alloc, dealloc, Layout};
use std::cell::RefCell;
use std::ffi::{c_char, c_void, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;

#[cfg(target_arch = "x86_64")]
use sub_gridpack_core::dispatch::{
    decode_tile_lossless_inline, decode_tile_lossy_inline, encode_tile_lossless_inline,
    encode_tile_lossy_inline, EncodedTileLevels, TileOps, TileReconState, TileScratch,
};
use sub_gridpack_core::dispatch::{
    decode_frame_with_ops, decode_roi_with_ops, encode_grid_with_ops, PortableTileOps,
};
use sub_gridpack_core::{
    read_header, DecodeLevel, DecodedGrid, ErrorBound, GridError, GridSpec, Roi, SgpHeader,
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

#[inline]
fn has_avx2_fma_bmi2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("bmi1")
            && std::arch::is_x86_feature_detected!("bmi2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
struct Avx2TileOps;

#[cfg(target_arch = "x86_64")]
impl Avx2TileOps {
    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn encode_tile_lossy_avx2(
        prev_state: Option<&TileReconState>,
        has_mask: bool,
        tw: usize,
        th: usize,
        eb: f32,
        write_effective_eb: bool,
        need_recon_state: bool,
        scratch: &mut TileScratch,
    ) -> Result<(EncodedTileLevels, Option<TileReconState>), GridError> {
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

    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    #[inline(never)]
    unsafe fn encode_tile_lossless_avx2(
        prev_state: Option<&TileReconState>,
        has_mask: bool,
        tw: usize,
        th: usize,
        need_recon_state: bool,
        scratch: &mut TileScratch,
    ) -> Result<(EncodedTileLevels, Option<TileReconState>), GridError> {
        encode_tile_lossless_inline(
            prev_state,
            has_mask,
            tw,
            th,
            need_recon_state,
            scratch,
        )
    }

    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn decode_tile_lossy_avx2(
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

    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn decode_tile_lossless_avx2(
        l1_slice: &[u8],
        l2_slice: &[u8],
        l3_slice: &[u8],
        has_prev: bool,
        tw: usize,
        th: usize,
        target_level: u8,
        scratch: &mut TileScratch,
    ) -> Result<bool, GridError> {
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

#[cfg(target_arch = "x86_64")]
impl TileOps for Avx2TileOps {
    #[inline]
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
        if has_avx2_fma_bmi2() {
            // SAFETY: `has_avx2_fma_bmi2()` verified runtime CPU support for
            // `avx2`, `fma`, `bmi1`, and `bmi2`.
            unsafe {
                Self::encode_tile_lossy_avx2(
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
        } else {
            PortableTileOps::encode_tile_lossy(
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
    }

    #[inline]
    fn encode_tile_lossless(
        prev_state: Option<&TileReconState>,
        has_mask: bool,
        tw: usize,
        th: usize,
        need_recon_state: bool,
        scratch: &mut TileScratch,
    ) -> Result<(EncodedTileLevels, Option<TileReconState>), GridError> {
        if has_avx2_fma_bmi2() {
            // SAFETY: `has_avx2_fma_bmi2()` verified runtime CPU support for
            // `avx2`, `fma`, `bmi1`, and `bmi2`.
            unsafe {
                Self::encode_tile_lossless_avx2(
                    prev_state,
                    has_mask,
                    tw,
                    th,
                    need_recon_state,
                    scratch,
                )
            }
        } else {
            PortableTileOps::encode_tile_lossless(
                prev_state,
                has_mask,
                tw,
                th,
                need_recon_state,
                scratch,
            )
        }
    }

    #[inline]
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
        if has_avx2_fma_bmi2() {
            // SAFETY: `has_avx2_fma_bmi2()` verified runtime CPU support for
            // `avx2`, `fma`, `bmi1`, and `bmi2`.
            unsafe {
                Self::decode_tile_lossy_avx2(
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
        } else {
            PortableTileOps::decode_tile_lossy(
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
    }

    #[inline]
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
        if has_avx2_fma_bmi2() {
            // SAFETY: `has_avx2_fma_bmi2()` verified runtime CPU support for
            // `avx2`, `fma`, `bmi1`, and `bmi2`.
            unsafe {
                Self::decode_tile_lossless_avx2(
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
        } else {
            PortableTileOps::decode_tile_lossless(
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
}

fn dispatch_encode_grid(
    spec: &GridSpec,
    values: &[f32],
    bound: ErrorBound,
    tile_size: u32,
) -> Result<Vec<u8>, GridError> {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_bmi2() {
        return encode_grid_with_ops::<Avx2TileOps>(spec, values, bound, tile_size);
    }
    encode_grid_with_ops::<PortableTileOps>(spec, values, bound, tile_size)
}

fn dispatch_decode_frame(
    data: &[u8],
    frame_idx: u32,
    level: DecodeLevel,
) -> Result<DecodedGrid, GridError> {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_bmi2() {
        return decode_frame_with_ops::<Avx2TileOps>(data, frame_idx, level);
    }
    decode_frame_with_ops::<PortableTileOps>(data, frame_idx, level)
}

fn dispatch_decode_roi(
    data: &[u8],
    frame_idx: u32,
    roi: Roi,
    level: DecodeLevel,
) -> Result<DecodedGrid, GridError> {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_bmi2() {
        return decode_roi_with_ops::<Avx2TileOps>(data, frame_idx, roi, level);
    }
    decode_roi_with_ops::<PortableTileOps>(data, frame_idx, roi, level)
}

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
        _ => Err((SUB_GRIDPACK_ERR_ARG, "invalid decode level (expected 1, 2, or 3)")),
    }
}

fn parse_error_bound(mode: u32, bound: f32) -> Result<ErrorBound, (i32, &'static str)> {
    match mode {
        SUB_GRIDPACK_MODE_ABS => Ok(ErrorBound::Abs(bound)),
        SUB_GRIDPACK_MODE_REL => Ok(ErrorBound::Rel(bound)),
        SUB_GRIDPACK_MODE_LOSSLESS => Ok(ErrorBound::Lossless),
        _ => Err((SUB_GRIDPACK_ERR_ARG, "invalid error mode (expected 0, 1, or 2)")),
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
        if value_count == 0
            || value_count > (isize::MAX as usize) / std::mem::size_of::<f32>()
        {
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
        match dispatch_encode_grid(&grid_spec, vals, bound, tile_size) {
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
        match dispatch_decode_frame(bytes, frame_idx, dec_level) {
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
        match dispatch_decode_roi(bytes, frame_idx, core_roi, dec_level) {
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
                assert_eq!(rc, SUB_GRIDPACK_OK, "{}", CStr::from_ptr(sub_gridpack_error()).to_string_lossy());
                assert!(!sgp_ptr.is_null());
                assert!(sgp_len > 64);

                let mut info = std::mem::zeroed::<SubGridPackHeaderInfo>();
                assert_eq!(
                    sub_gridpack_header_info(sgp_ptr, sgp_len, &mut info),
                    SUB_GRIDPACK_OK
                );
                assert_eq!(info.version, sub_gridpack_core::VERSION);
                assert_eq!(info.version, 3);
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
                encode_grid_with_ops::<PortableTileOps>(&core_spec, grid, core_bound, 128)
                    .unwrap();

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
                assert_eq!(ffi_sgp, port_sgp.as_slice(), "FFI encode differs from portable");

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
        let frame1: Vec<f32> = frame0.iter().enumerate().map(|(i, &v)| v + (i % 7) as f32 * 0.02).collect();
        let frame2: Vec<f32> = frame1.iter().enumerate().map(|(i, &v)| v - (i % 5) as f32 * 0.015).collect();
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
