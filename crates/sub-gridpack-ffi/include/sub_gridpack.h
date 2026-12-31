/*
 * SubGridPack C99 API
 * Copyright (c) 2026 Sub-Net e.U. and SubGridPack contributors
 * SPDX-License-Identifier: LicenseRef-MITNC-1.1
 */

#ifndef SUB_GRIDPACK_H
#define SUB_GRIDPACK_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SUB_GRIDPACK_VERSION_MAJOR 0
#define SUB_GRIDPACK_VERSION_MINOR 4
#define SUB_GRIDPACK_VERSION_PATCH 1
#define SUB_GRIDPACK_VERSION_STRING "0.4.1"

/* Return codes for functions returning int32_t. */
#define SUB_GRIDPACK_OK 0
#define SUB_GRIDPACK_ERR_NULL -1
#define SUB_GRIDPACK_ERR_ARG -2
#define SUB_GRIDPACK_ERR_CODEC -3
#define SUB_GRIDPACK_ERR_ALLOC -4
#define SUB_GRIDPACK_ERR_PANIC -5

/* Error-bound modes. */
#define SUB_GRIDPACK_MODE_ABS 0u
#define SUB_GRIDPACK_MODE_REL 1u
#define SUB_GRIDPACK_MODE_LOSSLESS 2u

/* Progressive decode refinement levels. */
#define SUB_GRIDPACK_LEVEL_L1 1u
#define SUB_GRIDPACK_LEVEL_L2 2u
#define SUB_GRIDPACK_LEVEL_L3 3u

/* SGP1 container header flag bits. */
#define SUB_GRIDPACK_FLAG_HAS_NODATA (1u << 0)
#define SUB_GRIDPACK_FLAG_ORIGIN_BOTTOM_LEFT (1u << 1)
#define SUB_GRIDPACK_FLAG_TIME_SERIES (1u << 2)
#define SUB_GRIDPACK_FLAG_LOSSLESS (1u << 3)
#define SUB_GRIDPACK_FLAG_VOLUMETRIC_3D (1u << 4)

/* Volumetric 3D extension flags (vol_flags byte in Vol3DHeaderExt). */
#define SUB_GRIDPACK_VOL_FLAG_HPEZ_AUTOTUNE (1u << 0)
#define SUB_GRIDPACK_VOL_FLAG_BIAS_NEUTRAL_QUANT (1u << 1)
#define SUB_GRIDPACK_VOL_FLAG_ORIGIN_Z_REVERSED (1u << 2)
#define SUB_GRIDPACK_VOL_FLAG_PERIODIC_XYZ (1u << 3)

/* Axis unit tags for 3D volumetric grids. */
#define SUB_GRIDPACK_AXIS_METERS 0u
#define SUB_GRIDPACK_AXIS_RECIPROCAL_METER 1u
#define SUB_GRIDPACK_AXIS_DIMENSIONLESS 2u

/* Orthogonal 2D slice axes for 3D volumetric containers. */
#define SUB_GRIDPACK_SLICE_XY 0u
#define SUB_GRIDPACK_SLICE_XZ 1u
#define SUB_GRIDPACK_SLICE_YZ 2u

/**
 * Spatial metadata describing a 2D row-major grid (`values[y * width + x]`).
 *
 * `x` increases East (+X). When `origin_bottom_left == 0`, `y` increases
 * North-to-South (top-left origin); when non-zero, `y` increases
 * South-to-North (bottom-left origin).
 */
typedef struct SubGridPackGridSpec {
    uint32_t width;              /**< Grid width in cells (> 0). */
    uint32_t height;             /**< Grid height in cells (> 0). */
    double   origin_x_m;         /**< Grid origin X coordinate in metres. */
    double   origin_y_m;         /**< Grid origin Y coordinate in metres. */
    float    cell_size_x_m;      /**< Cell spacing along X in metres (> 0). */
    float    cell_size_y_m;      /**< Cell spacing along Y in metres (> 0). */
    uint32_t nodata_bits;        /**< IEEE-754 f32 bit pattern for NoData when has_nodata != 0. */
    uint8_t  has_nodata;         /**< Non-zero to enable NoData mask preservation. */
    uint8_t  origin_bottom_left; /**< 0 = top-left origin, non-zero = bottom-left origin. */
    uint8_t  _reserved[2];       /**< Reserved padding; set to 0. */
} SubGridPackGridSpec;

/**
 * Parsed metadata from the 64-byte SGP1 container header.
 */
typedef struct SubGridPackHeaderInfo {
    uint8_t  version;       /**< Container format version (4). */
    uint8_t  flags;         /**< Bitmask of SUB_GRIDPACK_FLAG_* bits. */
    uint8_t  error_mode;    /**< SUB_GRIDPACK_MODE_ABS, _REL, or _LOSSLESS. */
    uint8_t  tile_shift;    /**< Log2 of tile dimension (6..=8 -> 64, 128, 256). */
    uint32_t tile_size;     /**< Macro-tile side length in cells (1 << tile_shift). */
    uint32_t width;         /**< Full-resolution grid width in cells. */
    uint32_t height;        /**< Full-resolution grid height in cells. */
    uint32_t frame_count;   /**< Number of frames stored in the container (>= 1). */
    float    error_bound;   /**< Absolute metric bound or relative factor (0 for lossless). */
    uint32_t nodata_bits;   /**< IEEE-754 f32 NoData bit pattern. */
    uint32_t header_crc32;  /**< CRC32C checksum over header bytes [0..60]. */
    double   origin_x_m;    /**< Grid origin X coordinate in metres. */
    double   origin_y_m;    /**< Grid origin Y coordinate in metres. */
    float    cell_size_x_m; /**< Cell spacing along X in metres. */
    float    cell_size_y_m; /**< Cell spacing along Y in metres. */
    uint32_t tile_cols;     /**< Number of macro-tile columns. */
    uint32_t tile_rows;     /**< Number of macro-tile rows. */
} SubGridPackHeaderInfo;

/**
 * Axis-aligned region of interest in requested-level grid coordinates.
 *
 * Level dimensions are `ceil(width / stride) x ceil(height / stride)`, where
 * `stride` is `4` for `SUB_GRIDPACK_LEVEL_L1`, `2` for `SUB_GRIDPACK_LEVEL_L2`,
 * and `1` for `SUB_GRIDPACK_LEVEL_L3` (full resolution).
 *
 * Example: for a `1024 x 1024` container decoded at `SUB_GRIDPACK_LEVEL_L1`
 * (level dimensions `256 x 256`), `{ .x = 64, .y = 64, .width = 64, .height = 64 }`
 * selects the coarse quadrant corresponding to full-resolution `[256..512, 256..512]`.
 */
typedef struct SubGridPackRoi {
    uint32_t x;      /**< Leftmost column index at the requested level (inclusive). */
    uint32_t y;      /**< First row index at the requested level (inclusive). */
    uint32_t width;  /**< ROI width in cells at the requested level (> 0). */
    uint32_t height; /**< ROI height in cells at the requested level (> 0). */
} SubGridPackRoi;

/**
 * Return the static NUL-terminated library version string.
 * Does not modify the thread-local error state.
 */
const char *sub_gridpack_version(void);

/**
 * Return a thread-local NUL-terminated error message from the last failed
 * call on this thread, or "" if the most recent fallible call succeeded.
 *
 * The returned pointer remains valid until the next fallible call on the
 * same thread.
 */
const char *sub_gridpack_error(void);

/**
 * Return the last integer status code from a fallible call on this thread.
 */
int32_t sub_gridpack_error_code(void);

/**
 * Parse and validate the 64-byte SGP1 header without decoding payloads.
 *
 * `sgp` must point to at least `sgp_len` readable bytes; `out_info` must be a
 * valid non-null writable pointer. On failure, `*out_info` is left unmodified.
 * Returns SUB_GRIDPACK_OK on success or a negative SUB_GRIDPACK_ERR_* code.
 */
int32_t sub_gridpack_header_info(
    const uint8_t *sgp,
    size_t sgp_len,
    SubGridPackHeaderInfo *out_info
);

/**
 * Encode a 2D row-major float32 grid into a newly allocated SGP1 buffer.
 *
 * `spec`, `values` (`value_count` elements), `out_buf`, and `out_len` must be
 * valid non-null pointers. On success, `*out_buf` and `*out_len` describe a
 * library-owned buffer that the caller must release with sub_gridpack_free().
 * On failure, `*out_buf` and `*out_len` are left unmodified. Returns
 * SUB_GRIDPACK_OK or a negative SUB_GRIDPACK_ERR_* code.
 */
int32_t sub_gridpack_encode_f32(
    const SubGridPackGridSpec *spec,
    const float *values,
    size_t value_count,
    uint32_t error_mode,
    float error_bound,
    uint32_t tile_size,
    uint8_t **out_buf,
    size_t *out_len
);

/**
 * Decode frame `frame_idx` at progressive level `level` (SUB_GRIDPACK_LEVEL_L1,
 * _L2, or _L3) into a newly allocated row-major float32 buffer.
 *
 * `sgp` (`sgp_len` bytes), `out_values`, `out_width`, and `out_height` must be
 * valid non-null pointers. On success, `*out_values` holds
 * `(*out_width) * (*out_height)` float32 values and must be released with
 * sub_gridpack_free(). On failure, output pointers are left unmodified.
 * Returns SUB_GRIDPACK_OK or a negative SUB_GRIDPACK_ERR_* code.
 */
int32_t sub_gridpack_decode_f32(
    const uint8_t *sgp,
    size_t sgp_len,
    uint32_t frame_idx,
    uint32_t level,
    float **out_values,
    uint32_t *out_width,
    uint32_t *out_height
);

/**
 * Decode frame `frame_idx` at progressive level `level` (SUB_GRIDPACK_LEVEL_L1,
 * _L2, or _L3) into a caller-owned float32 buffer `out_buf` with capacity
 * `out_cap` elements, avoiding per-call output allocation.
 *
 * `sgp` (`sgp_len` bytes), `out_buf`, `out_width`, and `out_height` must be
 * valid non-null pointers. `out_buf` must not overlap `sgp`, and `out_width`
 * and `out_height` must be independent non-overlapping writable pointers.
 * `out_cap` must be at least `ceil(width / stride) * ceil(height / stride)`
 * elements (where `stride` is `4` for L1, `2` for L2, `1` for L3). On failure
 * (including insufficient `out_cap`, which returns SUB_GRIDPACK_ERR_ARG),
 * `*out_width` and `*out_height` are left unmodified. Returns SUB_GRIDPACK_OK
 * or a negative SUB_GRIDPACK_ERR_* code.
 */
int32_t sub_gridpack_decode_f32_into(
    const uint8_t *sgp,
    size_t sgp_len,
    uint32_t frame_idx,
    uint32_t level,
    float *out_buf,
    size_t out_cap,
    uint32_t *out_width,
    uint32_t *out_height
);

/**
 * Decode only the tiles intersecting `roi` (in requested-level coordinates; see
 * `SubGridPackRoi`) for frame `frame_idx` at progressive level `level` into a
 * newly allocated row-major float32 buffer.
 *
 * `sgp` (`sgp_len` bytes), `roi`, `out_values`, `out_width`, and `out_height`
 * must be valid non-null pointers. On success, `*out_values` holds
 * `(*out_width) * (*out_height)` float32 values and must be released with
 * sub_gridpack_free(). On failure, output pointers are left unmodified.
 * Returns SUB_GRIDPACK_OK or a negative SUB_GRIDPACK_ERR_* code.
 */
int32_t sub_gridpack_decode_roi_f32(
    const uint8_t *sgp,
    size_t sgp_len,
    uint32_t frame_idx,
    const SubGridPackRoi *roi,
    uint32_t level,
    float **out_values,
    uint32_t *out_width,
    uint32_t *out_height
);

/**
 * Release any buffer returned by sub_gridpack_encode_f32(),
 * sub_gridpack_decode_f32(), or sub_gridpack_decode_roi_f32().
 *
 * Passing NULL is a safe no-op. Do not free a pointer more than once or pass
 * pointers not allocated by this library. Preserves the thread-local error state.
 */
void sub_gridpack_free(void *ptr);

/**
 * Spatial metadata describing a 3D row-major volumetric grid
 * indexed as `values[(z * height + y) * width + x]`.
 */
typedef struct SubGridPackVolumeSpec {
    uint32_t width;              /**< Grid width in voxels (> 0). */
    uint32_t height;             /**< Grid height in voxels (> 0). */
    uint32_t depth;              /**< Grid depth in voxels (>= 2). */
    uint32_t nodata_bits;        /**< IEEE-754 f32 NoData bit pattern when has_nodata != 0. */
    double   origin_x_m;         /**< Origin X coordinate. */
    double   origin_y_m;         /**< Origin Y coordinate. */
    double   origin_z_m;         /**< Origin Z coordinate. */
    float    cell_size_x_m;      /**< Spacing along X (> 0). */
    float    cell_size_y_m;      /**< Spacing along Y (> 0). */
    float    cell_size_z_m;      /**< Spacing along Z (> 0). */
    uint8_t  has_nodata;         /**< Non-zero to enable NoData mask preservation. */
    uint8_t  origin_bottom_left; /**< 0 = top-left Y, non-zero = bottom-left Y. */
    uint8_t  origin_z_reversed;  /**< 0 = +Z slices, non-zero = -Z slices. */
    uint8_t  axis_unit_kind;     /**< SUB_GRIDPACK_AXIS_* value. */
} SubGridPackVolumeSpec;

/**
 * Parsed metadata from the 64-byte base header and 32-byte 3D volumetric
 * extension header (`SGP1` v5 with `SUB_GRIDPACK_FLAG_VOLUMETRIC_3D`).
 */
typedef struct SubGridPackVol3DHeaderInfo {
    SubGridPackHeaderInfo base;           /**< Parsed 64-byte base header. */
    uint32_t depth;                       /**< Full-resolution depth in voxels. */
    uint32_t brick_z;                     /**< Brick size along Z (16, 32, or 64). */
    uint32_t brick_cols_z;                /**< Number of bricks along Z. */
    uint8_t  brick_shift_z;               /**< Log2 of brick depth (4..=6). */
    uint8_t  vol_flags;                   /**< SUB_GRIDPACK_VOL_FLAG_* bitmask. */
    uint8_t  axis_unit_kind;              /**< SUB_GRIDPACK_AXIS_* tag. */
    uint8_t  _reserved;                   /**< Reserved (0). */
    double   origin_z_m;                  /**< Origin Z coordinate. */
    float    cell_size_z_m;               /**< Spacing along Z (> 0). */
    float    l1_coarse_mult;              /**< Coarse L1 preview multiplier (>= 1.0). */
    uint32_t ext_crc32;                   /**< CRC32C checksum over extension bytes [0..28]. */
} SubGridPackVol3DHeaderInfo;

/**
 * Axis-aligned 3D region of interest in requested-level voxel coordinates.
 */
typedef struct SubGridPackRoi3D {
    uint32_t x;      /**< Starting X index at requested level. */
    uint32_t y;      /**< Starting Y index at requested level. */
    uint32_t z;      /**< Starting Z index at requested level. */
    uint32_t width;  /**< ROI width in voxels (> 0). */
    uint32_t height; /**< ROI height in voxels (> 0). */
    uint32_t depth;  /**< ROI depth in voxels (> 0). */
} SubGridPackRoi3D;

int32_t sub_gridpack_vol3d_header_info(
    const uint8_t *sgp,
    size_t sgp_len,
    SubGridPackVol3DHeaderInfo *out_info
);

int32_t sub_gridpack_encode_vol3d_f32(
    const SubGridPackVolumeSpec *spec,
    const float *values,
    size_t value_count,
    uint32_t error_mode,
    float error_bound,
    uint32_t brick_xy,
    uint32_t brick_z,
    uint8_t vol_flags,
    uint8_t **out_buf,
    size_t *out_len
);

int32_t sub_gridpack_decode_vol3d_f32(
    const uint8_t *sgp,
    size_t sgp_len,
    uint32_t frame_idx,
    uint32_t level,
    float **out_values,
    uint32_t *out_width,
    uint32_t *out_height,
    uint32_t *out_depth
);

int32_t sub_gridpack_decode_roi3d_f32(
    const uint8_t *sgp,
    size_t sgp_len,
    uint32_t frame_idx,
    const SubGridPackRoi3D *roi,
    uint32_t level,
    float **out_values,
    uint32_t *out_width,
    uint32_t *out_height,
    uint32_t *out_depth
);

int32_t sub_gridpack_decode_roi3d_f32_into(
    const uint8_t *sgp,
    size_t sgp_len,
    uint32_t frame_idx,
    const SubGridPackRoi3D *roi,
    uint32_t level,
    float *out_buf,
    size_t out_cap,
    uint32_t *out_width,
    uint32_t *out_height,
    uint32_t *out_depth
);

int32_t sub_gridpack_decode_slice_f32(
    const uint8_t *sgp,
    size_t sgp_len,
    uint32_t frame_idx,
    uint32_t slice_axis,
    uint32_t slice_index,
    uint32_t level,
    float **out_values,
    uint32_t *out_width,
    uint32_t *out_height
);

#ifdef __cplusplus
}
#endif

#endif /* SUB_GRIDPACK_H */
