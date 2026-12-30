//! SubGridPack (`SGP1`): `#![no_std]` + `alloc` progressive and random-access ROI
//! error-bounded 2D scientific raster codec.
//!
//! Combines a 3-level STZ stride-4 / stride-2 directional cubic-spline predictor
//! (`arxiv:2509.01626`), uniform error-bounded quantization (and exact IEEE-754 XOR
//! lossless mode), per-tile `NoData` bitmask separation, drift-free temporal P-frame
//! coding, and an 8-way 16-bit-renorm Recoil interleaved rANS entropy backend
//! (`arxiv:2306.12141`, `arxiv:1402.3392`).
//!
//! Default features are empty (`#![no_std]` + `alloc`, zero external dependencies).
//! Enable the optional `parallel` feature (`rayon`) for multi-threaded tile encoding
//! and decoding while retaining bit-identical `*_scalar` entry points.

#![cfg_attr(not(feature = "parallel"), no_std)]
#![forbid(unsafe_code)]
extern crate alloc;

pub mod bitmask;
pub mod codec;
pub mod crc32c;
pub mod error;
pub mod format;
pub mod rans;
pub mod stz;

pub use codec::{
    decode_frame, decode_frame_scalar, decode_roi, decode_roi_scalar, encode_grid,
    encode_grid_scalar, encode_series, encode_series_scalar, read_header, DecodeLevel,
    DecodedGrid, ErrorBound, GridSpec, Roi,
};
pub use error::GridError;
pub use format::{
    inspect_frame_levels, read_frame_directory, FrameDirEntry, FrameLevelSummary, SgpHeader,
    TileIndexEntry, DEFAULT_NODATA_BITS, ERROR_MODE_ABS, ERROR_MODE_LOSSLESS, ERROR_MODE_REL,
    FLAG_HAS_NODATA, FLAG_LOSSLESS, FLAG_ORIGIN_BOTTOM_LEFT, FLAG_TIME_SERIES, FRAME_DIR_ENTRY_LEN,
    FRAME_KIND_DELTA_PREV, FRAME_KIND_KEYFRAME, HEADER_LEN, MAGIC, MAX_CELLS, MAX_FRAMES,
    TILE_INDEX_ENTRY_LEN, VERSION,
};
pub use rans::RansError;
