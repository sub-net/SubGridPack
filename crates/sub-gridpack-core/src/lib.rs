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
pub mod dispatch;
pub mod error;
pub mod format;
pub mod rans;
pub mod stz;

pub use codec::{
    compute_rel_error_bound, decode_frame, decode_frame_into, decode_frame_scalar,
    decode_frame_scalar_into, decode_frame_scalar_with_ops, decode_frame_scalar_with_ops_into,
    decode_frame_with_ops, decode_frame_with_ops_into, decode_roi, decode_roi_into,
    decode_roi_scalar, decode_roi_scalar_into, decode_roi_scalar_with_ops,
    decode_roi_scalar_with_ops_into, decode_roi_with_ops, decode_roi_with_ops_into, encode_grid,
    encode_grid_scalar, encode_grid_scalar_with_ops, encode_grid_with_ops, encode_series,
    encode_series_scalar, encode_series_scalar_with_ops, encode_series_with_ops, read_header,
    DecodeLevel, DecodedGrid, DecodedGridMeta, ErrorBound, GridSpec, Roi,
};
pub use dispatch::{
    KernelTileOps, PortableStzKernels, PortableTileOps, RansDecoder, ScalarRansDecoder, StzKernels,
    TileOps,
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
