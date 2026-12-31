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
pub mod vol3d;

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
    FLAGS_KNOWN_MASK_V5, FLAG_HAS_NODATA, FLAG_LOSSLESS, FLAG_ORIGIN_BOTTOM_LEFT, FLAG_TIME_SERIES,
    FLAG_VOLUMETRIC_3D, FRAME_DIR_ENTRY_LEN, FRAME_KIND_DELTA_PREV, FRAME_KIND_KEYFRAME,
    HEADER_LEN, MAGIC, MAX_BRICK_SHIFT, MAX_CELLS, MAX_FRAMES, MIN_BRICK_SHIFT,
    TILE_INDEX_ENTRY_LEN, VERSION, VERSION_VOLUMETRIC, VOL3D_EXT_LEN,
};
pub use rans::RansError;
pub use vol3d::{
    decode_roi3d, decode_roi3d_into, decode_roi3d_into_with_rans, decode_roi3d_scalar,
    decode_roi3d_scalar_into, decode_slice, decode_volume, decode_volume_into,
    decode_volume_into_with_rans, decode_volume_scalar, decode_volume_scalar_into, encode_volume,
    encode_volume_scalar, encode_volume_series, encode_volume_series_scalar,
    inspect_volume_frame_levels, read_volume_header, AxisUnitKind, BrickConfig3D, BrickIndexEntry,
    DecodedVolume, DecodedVolumeMeta, Roi3D, SliceAxis, Vol3DFrameLevelSummary, Vol3DHeaderExt,
    Vol3DOptions, VolumeSpec, BRICK_INDEX_ENTRY_LEN, DEFAULT_L1_COARSE_MULT, MAX_BRICKS_PER_FRAME,
    MAX_VOXELS, PRED_3D_CUBIC_DIR, PRED_3D_LINEAR_DIR, PRED_3D_LORENZO, PRED_3D_NATURAL_CUBIC,
    VOL_FLAGS_KNOWN_MASK, VOL_FLAG_BIAS_NEUTRAL_QUANT, VOL_FLAG_HPEZ_AUTOTUNE,
    VOL_FLAG_ORIGIN_Z_REVERSED, VOL_FLAG_PERIODIC_XYZ,
};
