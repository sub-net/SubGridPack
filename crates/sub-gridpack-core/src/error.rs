//! Error types for `sub-gridpack-core`.

use crate::rans::RansError;
use core::fmt;

/// Errors returned by `SGP1` encoding, header parsing, and decoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GridError {
    /// File does not begin with the `SGP1` magic bytes.
    InvalidMagic,
    /// Container format version is not supported.
    UnsupportedVersion(u8),
    /// Header CRC32C check failed.
    HeaderCrcMismatch { expected: u32, actual: u32 },
    /// Input byte slice ended before the expected section completed.
    TruncatedInput,
    /// Width or height is zero or exceeds container limits.
    InvalidDimensions { width: u32, height: u32 },
    /// Grid cell count (`width * height`) exceeds `MAX_CELLS` or overflows arithmetic.
    DimensionsOverflow,
    /// Frame count is zero or exceeds `MAX_FRAMES`.
    InvalidFrameCount(u32),
    /// Tile size is not one of `64`, `128`, or `256` (shift `6..=8`).
    InvalidTileSize(u32),
    /// Header `error_mode` byte is unknown.
    InvalidErrorMode(u8),
    /// Error bound is negative, NaN, infinite, or incompatible with error mode.
    InvalidErrorBound,
    /// Cell spacing (`cell_size_x_m`, `cell_size_y_m`) is not strictly positive and finite,
    /// or origin coordinates are non-finite.
    InvalidCellSize,
    /// Header contains unknown reserved flag bits.
    InvalidFlags(u8),
    /// Input sample slice length does not equal `width * height`.
    InputLengthMismatch { expected: usize, actual: usize },
    /// Input contains `NaN` or `±Inf` without a `NoData` sentinel configured.
    NonFiniteInput,
    /// Requested frame index is outside `0..frame_count`.
    FrameOutOfBounds { frame_idx: u32, frame_count: u32 },
    /// Requested ROI has zero area or extends past level dimensions.
    InvalidRoi,
    /// Frame directory entry has out-of-bounds or invalid offset/length.
    InvalidFrameDirectory,
    /// Tile index table is malformed, out-of-bounds, or inconsistent with frame size.
    InvalidTileTable,
    /// Frame directory specifies an unknown frame kind or P-frame at frame 0.
    InvalidFrameKind(u8),
    /// Tile payload is structurally corrupt or truncated.
    CorruptTilePayload(&'static str),
    /// Underlying Recoil rANS or bitmask entropy coder returned an error.
    EntropyError(RansError),
}

impl From<RansError> for GridError {
    #[inline]
    fn from(err: RansError) -> Self {
        Self::EntropyError(err)
    }
}

impl fmt::Display for GridError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMagic => write!(f, "invalid SGP1 magic"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported SGP1 version: {v}"),
            Self::HeaderCrcMismatch { expected, actual } => {
                write!(
                    f,
                    "header CRC32C mismatch: expected 0x{expected:08x}, got 0x{actual:08x}"
                )
            }
            Self::TruncatedInput => write!(f, "truncated SGP1 input"),
            Self::InvalidDimensions { width, height } => {
                write!(f, "invalid grid dimensions: {width}x{height}")
            }
            Self::DimensionsOverflow => write!(f, "grid dimensions exceed MAX_CELLS or overflow"),
            Self::InvalidFrameCount(n) => write!(f, "invalid frame count: {n}"),
            Self::InvalidTileSize(t) => write!(f, "invalid tile size: {t} (expected 64, 128, 256)"),
            Self::InvalidErrorMode(m) => write!(f, "invalid error mode: {m}"),
            Self::InvalidErrorBound => write!(f, "invalid error bound"),
            Self::InvalidCellSize => write!(f, "invalid cell size or origin"),
            Self::InvalidFlags(fl) => write!(f, "invalid header flags: 0x{fl:02x}"),
            Self::InputLengthMismatch { expected, actual } => {
                write!(
                    f,
                    "input length mismatch: expected {expected}, got {actual}"
                )
            }
            Self::NonFiniteInput => write!(f, "non-finite sample without NoData sentinel"),
            Self::FrameOutOfBounds {
                frame_idx,
                frame_count,
            } => write!(
                f,
                "frame {frame_idx} out of bounds (frame_count={frame_count})"
            ),
            Self::InvalidRoi => write!(f, "invalid region of interest"),
            Self::InvalidFrameDirectory => write!(f, "invalid frame directory"),
            Self::InvalidTileTable => write!(f, "invalid tile index table"),
            Self::InvalidFrameKind(k) => write!(f, "invalid frame kind: {k}"),
            Self::CorruptTilePayload(msg) => write!(f, "corrupt tile payload: {msg}"),
            Self::EntropyError(e) => write!(f, "entropy error: {e:?}"),
        }
    }
}

impl core::error::Error for GridError {}
