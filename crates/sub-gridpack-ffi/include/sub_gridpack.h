/*
 * SubGridPack C99 API
 * Copyright (c) 2026 Sub-Net e.U. and SubGridPack contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef SUB_GRIDPACK_H
#define SUB_GRIDPACK_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SUB_GRIDPACK_VERSION_MAJOR 0
#define SUB_GRIDPACK_VERSION_MINOR 2
#define SUB_GRIDPACK_VERSION_PATCH 0
#define SUB_GRIDPACK_VERSION_STRING "0.2.0"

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
    uint8_t  version;       /**< Container format version (2). */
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
 * Axis-aligned region of interest in full-resolution grid coordinates.
 */
typedef struct SubGridPackRoi {
    uint32_t x;      /**< Leftmost column index (inclusive). */
    uint32_t y;      /**< First row index (inclusive). */
    uint32_t width;  /**< ROI width in cells (> 0). */
    uint32_t height; /**< ROI height in cells (> 0). */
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
 * On success, `*out_buf` and `*out_len` describe a buffer that the caller
 * must release with sub_gridpack_free(). Returns SUB_GRIDPACK_OK or a
 * negative SUB_GRIDPACK_ERR_* code.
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
 * On success, `*out_values` holds `(*out_width) * (*out_height)` float32 values
 * and must be released with sub_gridpack_free(). Returns SUB_GRIDPACK_OK or a
 * negative SUB_GRIDPACK_ERR_* code.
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
 * Decode only the tiles intersecting `roi` for frame `frame_idx` at progressive
 * level `level` into a newly allocated row-major float32 buffer.
 *
 * On success, `*out_values` holds `(*out_width) * (*out_height)` float32 values
 * and must be released with sub_gridpack_free(). Returns SUB_GRIDPACK_OK or a
 * negative SUB_GRIDPACK_ERR_* code.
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
 * Passing NULL is a safe no-op. Preserves the thread-local error state.
 */
void sub_gridpack_free(void *ptr);

#ifdef __cplusplus
}
#endif

#endif /* SUB_GRIDPACK_H */
