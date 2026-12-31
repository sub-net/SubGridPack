/*
 * C99 smoke test for libsub_gridpack.
 *
 * cc -std=c99 -Wall -Wextra -Werror -pedantic packaging/smoke_c_ffi.c \
 *    -Icrates/sub-gridpack-ffi/include -L<libdir> -Wl,-rpath,<libdir> \
 *    -lsub_gridpack -lm -o smoke_c_ffi
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sub_gridpack.h"

static float make_sample(uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
    double xf = (double)x / (double)w;
    double yf = (double)y / (double)h;
    double v = 320.0
        + 95.0 * sin(xf * 6.283185307179586 * 1.3 + 0.4)
        + 60.0 * cos(yf * 6.283185307179586 * 0.9 + 1.1)
        + 25.0 * xf * yf
        + 14.0 * xf
        - 7.5 * yf;
    return (float)v;
}

static uint32_t f32_to_bits(float v) {
    uint32_t bits = 0;
    memcpy(&bits, &v, sizeof(bits));
    return bits;
}

static float bits_to_f32(uint32_t bits) {
    float v = 0.0f;
    memcpy(&v, &bits, sizeof(v));
    return v;
}

static int run_orientation_case(uint8_t origin_bottom_left) {
    const uint32_t width = 256u;
    const uint32_t height = 256u;
    const size_t total = (size_t)width * (size_t)height;
    const float abs_err = 1e-3f;
    const uint32_t nodata_bits = 0x7FC00000u;
    float *input = NULL;
    uint8_t *sgp = NULL;
    size_t sgp_len = 0;
    SubGridPackGridSpec spec;
    SubGridPackHeaderInfo info;
    float *l1 = NULL;
    float *l2 = NULL;
    float *l3 = NULL;
    float *roi_vals = NULL;
    uint32_t dw = 0, dh = 0;
    uint32_t rw = 0, rh = 0;
    SubGridPackRoi roi;
    uint32_t x, y;
    int32_t rc;
    int ok = 0;

    /* Four asymmetric spatial landmarks verified in full decode. */
    const uint32_t lm_x[4] = { 5u, 241u, 19u, 173u };
    const uint32_t lm_y[4] = { 3u, 17u, 237u, 149u };
    /* Three asymmetric landmarks inside the cross-tile ROI [96..208, 80..208]. */
    const uint32_t rlm_x[3] = { 7u, 99u, 23u };
    const uint32_t rlm_y[3] = { 5u, 13u, 115u };

    input = (float *)malloc(total * sizeof(float));
    if (!input) {
        fprintf(stderr, "smoke: malloc failed\n");
        return 1;
    }

    for (y = 0; y < height; ++y) {
        for (x = 0; x < width; ++x) {
            input[(size_t)y * width + x] = make_sample(x, y, width, height);
        }
    }
    /* Sparse NoData cells. */
    input[0] = bits_to_f32(nodata_bits);
    input[(size_t)127u * width + 129u] = bits_to_f32(nodata_bits);
    input[total - 1u] = bits_to_f32(nodata_bits);

    memset(&spec, 0, sizeof(spec));
    spec.width = width;
    spec.height = height;
    spec.origin_x_m = 450000.0;
    spec.origin_y_m = 5180000.0;
    spec.cell_size_x_m = 1.0f;
    spec.cell_size_y_m = 1.0f;
    spec.nodata_bits = nodata_bits;
    spec.has_nodata = 1u;
    spec.origin_bottom_left = origin_bottom_left;

    rc = sub_gridpack_encode_f32(
        &spec,
        input,
        total,
        SUB_GRIDPACK_MODE_ABS,
        abs_err,
        128u,
        &sgp,
        &sgp_len
    );
    if (rc != SUB_GRIDPACK_OK || !sgp || sgp_len < 64u) {
        fprintf(stderr, "smoke: encode failed (rc=%d): %s\n", rc, sub_gridpack_error());
        goto cleanup;
    }
    if (memcmp(sgp, "SGP1", 4) != 0) {
        fprintf(stderr, "smoke: encoded magic is not SGP1\n");
        goto cleanup;
    }

    memset(&info, 0, sizeof(info));
    rc = sub_gridpack_header_info(sgp, sgp_len, &info);
    if (rc != SUB_GRIDPACK_OK) {
        fprintf(stderr, "smoke: header_info failed (rc=%d): %s\n", rc, sub_gridpack_error());
        goto cleanup;
    }
    if (info.version != 4u || info.width != width || info.height != height ||
        info.frame_count != 1u || info.tile_size != 128u ||
        info.tile_cols != 2u || info.tile_rows != 2u ||
        (info.flags & SUB_GRIDPACK_FLAG_HAS_NODATA) == 0u ||
        (((info.flags & SUB_GRIDPACK_FLAG_ORIGIN_BOTTOM_LEFT) != 0u) != (origin_bottom_left != 0u))) {
        fprintf(stderr, "smoke: header_info field mismatch\n");
        goto cleanup;
    }

    /* Progressive L1 and L2 decodes. */
    rc = sub_gridpack_decode_f32(sgp, sgp_len, 0u, SUB_GRIDPACK_LEVEL_L1, &l1, &dw, &dh);
    if (rc != SUB_GRIDPACK_OK || !l1 || dw != 64u || dh != 64u) {
        fprintf(stderr, "smoke: L1 decode failed: %s\n", sub_gridpack_error());
        goto cleanup;
    }
    rc = sub_gridpack_decode_f32(sgp, sgp_len, 0u, SUB_GRIDPACK_LEVEL_L2, &l2, &dw, &dh);
    if (rc != SUB_GRIDPACK_OK || !l2 || dw != 128u || dh != 128u) {
        fprintf(stderr, "smoke: L2 decode failed: %s\n", sub_gridpack_error());
        goto cleanup;
    }

    /* Full L3 decode. */
    rc = sub_gridpack_decode_f32(sgp, sgp_len, 0u, SUB_GRIDPACK_LEVEL_L3, &l3, &dw, &dh);
    if (rc != SUB_GRIDPACK_OK || !l3 || dw != width || dh != height) {
        fprintf(stderr, "smoke: L3 decode failed: %s\n", sub_gridpack_error());
        goto cleanup;
    }

    /* Hot-buffer caller-owned decode_f32_into: undersized check + bit-exact match. */
    {
        float *l3_into = (float *)malloc(total * sizeof(float));
        uint32_t iw = 999u, ih = 999u;
        if (!l3_into) {
            fprintf(stderr, "smoke: malloc l3_into failed\n");
            goto cleanup;
        }
        rc = sub_gridpack_decode_f32_into(
            sgp, sgp_len, 0u, SUB_GRIDPACK_LEVEL_L3, l3_into, total - 1u, &iw, &ih
        );
        if (rc != SUB_GRIDPACK_ERR_ARG || iw != 999u || ih != 999u) {
            fprintf(stderr, "smoke: expected ERR_ARG for undersized decode_f32_into (rc=%d)\n", rc);
            free(l3_into);
            goto cleanup;
        }
        rc = sub_gridpack_decode_f32_into(
            sgp, sgp_len, 0u, SUB_GRIDPACK_LEVEL_L3, l3_into, total, &iw, &ih
        );
        if (rc != SUB_GRIDPACK_OK || iw != width || ih != height) {
            fprintf(stderr, "smoke: decode_f32_into failed: %s\n", sub_gridpack_error());
            free(l3_into);
            goto cleanup;
        }
        for (size_t i = 0; i < total; ++i) {
            if (f32_to_bits(l3[i]) != f32_to_bits(l3_into[i])) {
                fprintf(stderr, "smoke: decode_f32_into bit mismatch at cell %zu\n", i);
                free(l3_into);
                goto cleanup;
            }
        }
        free(l3_into);
    }

    for (size_t i = 0; i < total; ++i) {
        if (isnan(input[i])) {
            if (!isnan(l3[i])) {
                fprintf(stderr, "smoke: NoData cell %zu not preserved as NaN\n", i);
                goto cleanup;
            }
        } else {
            float diff = fabsf(input[i] - l3[i]);
            if (diff > abs_err) {
                fprintf(stderr, "smoke: cell %zu exceeded error bound: %g > %g\n",
                        i, (double)diff, (double)abs_err);
                goto cleanup;
            }
        }
    }

    /* Verify >= 3 asymmetric orientation landmarks in full decode. */
    for (size_t k = 0; k < 4u; ++k) {
        size_t idx = (size_t)lm_y[k] * width + lm_x[k];
        float diff = fabsf(input[idx] - l3[idx]);
        if (diff > abs_err) {
            fprintf(stderr, "smoke: landmark (%u,%u) mismatch\n", lm_x[k], lm_y[k]);
            goto cleanup;
        }
    }

    /* Cross-tile ROI decode. */
    roi.x = 96u;
    roi.y = 80u;
    roi.width = 112u;
    roi.height = 128u;
    rc = sub_gridpack_decode_roi_f32(
        sgp,
        sgp_len,
        0u,
        &roi,
        SUB_GRIDPACK_LEVEL_L3,
        &roi_vals,
        &rw,
        &rh
    );
    if (rc != SUB_GRIDPACK_OK || !roi_vals || rw != roi.width || rh != roi.height) {
        fprintf(stderr, "smoke: ROI decode failed: %s\n", sub_gridpack_error());
        goto cleanup;
    }

    /* Assert bit-identical ROI vs cropped full decode. */
    for (y = 0; y < roi.height; ++y) {
        for (x = 0; x < roi.width; ++x) {
            float full_v = l3[(size_t)(roi.y + y) * width + (roi.x + x)];
            float roi_v = roi_vals[(size_t)y * roi.width + x];
            if (f32_to_bits(full_v) != f32_to_bits(roi_v)) {
                fprintf(stderr, "smoke: ROI bit mismatch at (%u,%u)\n", x, y);
                goto cleanup;
            }
        }
    }

    /* Verify >= 3 asymmetric orientation landmarks inside ROI against input. */
    for (size_t k = 0; k < 3u; ++k) {
        size_t src_idx = (size_t)(roi.y + rlm_y[k]) * width + (roi.x + rlm_x[k]);
        size_t roi_idx = (size_t)rlm_y[k] * roi.width + rlm_x[k];
        float diff = fabsf(input[src_idx] - roi_vals[roi_idx]);
        if (diff > abs_err) {
            fprintf(stderr, "smoke: ROI landmark (%u,%u) mismatch\n", rlm_x[k], rlm_y[k]);
            goto cleanup;
        }
    }

    printf("orientation bottom_left=%u: encoded %zu bytes (%.2fx)\n",
           (unsigned)origin_bottom_left, sgp_len,
           (double)(total * sizeof(float)) / (double)sgp_len);
    ok = 1;

cleanup:
    sub_gridpack_free(roi_vals);
    sub_gridpack_free(l3);
    sub_gridpack_free(l2);
    sub_gridpack_free(l1);
    sub_gridpack_free(sgp);
    free(input);
    return ok ? 0 : 1;
}

int main(void) {
    const char *ver = sub_gridpack_version();
    uint8_t *buf = NULL;
    size_t len = 0;
    int32_t rc;

    if (!ver || strcmp(ver, SUB_GRIDPACK_VERSION_STRING) != 0) {
        fprintf(stderr, "smoke: version mismatch\n");
        return 1;
    }
    printf("version %s\n", ver);

    /* Null pointer error handling. */
    rc = sub_gridpack_encode_f32(
        NULL,
        NULL,
        0u,
        SUB_GRIDPACK_MODE_ABS,
        1e-3f,
        128u,
        &buf,
        &len
    );
    if (rc != SUB_GRIDPACK_ERR_NULL || sub_gridpack_error_code() != SUB_GRIDPACK_ERR_NULL) {
        fprintf(stderr, "smoke: expected SUB_GRIDPACK_ERR_NULL, got %d\n", rc);
        return 1;
    }
    if (!sub_gridpack_error() || sub_gridpack_error()[0] == '\0') {
        fprintf(stderr, "smoke: expected non-empty error string\n");
        return 1;
    }

    /* Freeing NULL must be a safe no-op. */
    sub_gridpack_free(NULL);

    if (run_orientation_case(0u) != 0) {
        return 1;
    }
    if (run_orientation_case(1u) != 0) {
        return 1;
    }

    printf("smoke_c_ffi: PASS\n");
    return 0;
}
