//! NoData validity bitmask extraction, scanline hole filling, application, and
//! RLE + Recoil rANS compression (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`).
//!
//! Bit convention: LSB-first packed bytes where bit `i` (`mask[i >> 3] & (1 << (i & 7))`)
//! is `1` for a valid finite sample and `0` for NoData / NaN / infinite values.

use alloc::vec;
use alloc::vec::Vec;

use crate::dispatch::{PortableStzKernels, RansDecoder, ScalarRansDecoder, StzKernels};
use crate::rans::{
    decode_rans_into, read_u32_varint, write_u32_varint, RansEncScratch, RansError, RansScratch,
    MAX_DECODE_LEN,
};

const MODE_ALL_ZERO: u8 = 0x00;
const MODE_ALL_ONE: u8 = 0x01;
const MODE_RLE_RANS: u8 = 0x02;
const MODE_PACKED_RANS: u8 = 0x03;
const BITMASK_SLICE_DECODE_CAP: usize = 1 << 20;

/// Extract a packed LSB-first validity bitmask from `values` into `out`,
/// reusing `out`'s existing capacity.
///
/// Bit `i` is `1` when `values[i]` is finite and does not match `nodata_bits`
/// (if provided), and `0` otherwise. Trailing padding bits in the final byte
/// are cleared to `0`. Returns `has_any_nodata`.
pub fn extract_nodata_mask_into(
    values: &[f32],
    nodata_bits: Option<u32>,
    out: &mut Vec<u8>,
) -> bool {
    let n = values.len();
    if n == 0 {
        out.clear();
        return false;
    }

    let byte_len = n.div_ceil(8);
    if out.len() < byte_len {
        out.resize(byte_len, 0);
    } else {
        out.truncate(byte_len);
    }

    let mut has_any_nodata = false;
    for (dst, chunk) in out.iter_mut().zip(values.chunks(8)) {
        let mut byte = 0u8;
        for (bit, &v) in chunk.iter().enumerate() {
            let is_nodata = !v.is_finite() || nodata_bits.is_some_and(|nd| v.to_bits() == nd);
            if is_nodata {
                has_any_nodata = true;
            } else {
                byte |= 1u8 << bit;
            }
        }
        *dst = byte;
    }

    has_any_nodata
}

/// Extract a packed LSB-first validity bitmask from `values`.
///
/// Bit `i` is `1` when `values[i]` is finite and does not match `nodata_bits`
/// (if provided), and `0` otherwise. Trailing padding bits in the final byte
/// are cleared to `0`. Returns `(packed_lsb_bytes, has_any_nodata)`.
#[must_use]
pub fn extract_nodata_mask(values: &[f32], nodata_bits: Option<u32>) -> (Vec<u8>, bool) {
    let mut mask = Vec::new();
    let has_any = extract_nodata_mask_into(values, nodata_bits, &mut mask);
    (mask, has_any)
}

#[inline(always)]
fn mask_bit_is_valid(mask_bytes: &[u8], idx: usize) -> bool {
    (mask_bytes[idx >> 3] & (1u8 << (idx & 7))) != 0
}

/// Fill NoData holes (`mask` bit `0`) transiently with the nearest valid neighbor
/// along the horizontal scanline, falling back to the nearest valid row or `0.0`
/// if all cells are NoData.
///
/// Valid cells (`mask` bit `1`) are left unmodified. Ties break deterministically
/// toward the smaller index (`x` left, then `y` up) so encode and decode match.
pub fn fill_nodata_scanline(values: &mut [f32], width: usize, height: usize, mask_bytes: &[u8]) {
    if width == 0 || height == 0 {
        return;
    }
    let Some(total) = width.checked_mul(height) else {
        return;
    };
    if values.len() < total || mask_bytes.len() < total.div_ceil(8) {
        return;
    }

    let mut row_valid = vec![false; height];
    let mut any_valid_row = false;

    for (y, valid_flag) in row_valid.iter_mut().enumerate() {
        let row_base = y * width;
        let mut first_valid = None;
        for x in 0..width {
            if mask_bit_is_valid(mask_bytes, row_base + x) {
                first_valid = Some(x);
                break;
            }
        }
        let Some(x_first) = first_valid else {
            continue;
        };

        *valid_flag = true;
        any_valid_row = true;

        // Fill leading invalid cells in this row with the first valid sample.
        let first_val = values[row_base + x_first];
        values[row_base..row_base + x_first].fill(first_val);

        let mut prev_valid = x_first;
        for x in (x_first + 1)..width {
            if mask_bit_is_valid(mask_bytes, row_base + x) {
                if x > prev_valid + 1 {
                    let mid = prev_valid + (x - prev_valid) / 2;
                    let left_val = values[row_base + prev_valid];
                    let right_val = values[row_base + x];
                    values[row_base + prev_valid + 1..=row_base + mid].fill(left_val);
                    values[row_base + mid + 1..row_base + x].fill(right_val);
                }
                prev_valid = x;
            }
        }

        // Fill trailing invalid cells in this row with the last valid sample.
        let last_val = values[row_base + prev_valid];
        values[row_base + prev_valid + 1..row_base + width].fill(last_val);
    }

    if !any_valid_row {
        values[..total].fill(0.0);
        return;
    }

    // Fill any all-invalid rows from the nearest valid row (ties break upward).
    let Some(y_first) = row_valid.iter().position(|&v| v) else {
        values[..total].fill(0.0);
        return;
    };

    for y in 0..y_first {
        copy_row(values, width, y_first, y);
    }

    let mut prev_valid_row = y_first;
    for (y, &is_valid) in row_valid.iter().enumerate().skip(y_first + 1) {
        if is_valid {
            if y > prev_valid_row + 1 {
                let mid = prev_valid_row + (y - prev_valid_row) / 2;
                for dst_y in (prev_valid_row + 1)..=mid {
                    copy_row(values, width, prev_valid_row, dst_y);
                }
                for dst_y in (mid + 1)..y {
                    copy_row(values, width, y, dst_y);
                }
            }
            prev_valid_row = y;
        }
    }

    for y in (prev_valid_row + 1)..height {
        copy_row(values, width, prev_valid_row, y);
    }
}

#[inline]
fn copy_row(values: &mut [f32], width: usize, src_y: usize, dst_y: usize) {
    let src_start = src_y * width;
    let dst_start = dst_y * width;
    values.copy_within(src_start..src_start + width, dst_start);
}

/// Write `f32::from_bits(nodata_bits)` into every cell whose mask bit is `0`.
pub fn apply_nodata_mask(values: &mut [f32], mask_bytes: &[u8], nodata_bits: u32) {
    let nodata_val = f32::from_bits(nodata_bits);
    for (byte_idx, chunk) in values.chunks_mut(8).enumerate() {
        let m = mask_bytes.get(byte_idx).copied().unwrap_or(0);
        if m == 0xFF {
            continue;
        }
        if m == 0x00 {
            chunk.fill(nodata_val);
            continue;
        }
        for (bit, slot) in chunk.iter_mut().enumerate() {
            if (m & (1u8 << bit)) == 0 {
                *slot = nodata_val;
            }
        }
    }
}

/// Encode a packed LSB-first bitmask of `num_cells` bits into `out` (cleared
/// first) using RLE + Recoil rANS, reusing `scratch` and `out`.
///
/// Automatically selects the most compact representation among constant all-0,
/// constant all-1, RLE + Recoil rANS, and direct packed Recoil rANS. Constant
/// all-valid and all-NoData masks hit a zero-allocation 1-byte fast path.
pub fn encode_bitmask_with_scratch(
    mask_bytes: &[u8],
    num_cells: usize,
    scratch: &mut RansEncScratch,
    out: &mut Vec<u8>,
) -> Result<(), RansError> {
    encode_bitmask_with_kernels::<PortableStzKernels>(mask_bytes, num_cells, scratch, out)
}

pub(crate) fn encode_bitmask_with_kernels<K: StzKernels>(
    mask_bytes: &[u8],
    num_cells: usize,
    scratch: &mut RansEncScratch,
    out: &mut Vec<u8>,
) -> Result<(), RansError> {
    out.clear();
    if num_cells > MAX_DECODE_LEN {
        return Err(RansError::LengthMismatch);
    }
    let expected_bytes = num_cells.div_ceil(8);
    if mask_bytes.len() < expected_bytes {
        return Err(RansError::LengthMismatch);
    }
    if num_cells == 0 {
        return Ok(());
    }

    let rem_bits = num_cells & 7;
    let last_mask = if rem_bits == 0 {
        0xFFu8
    } else {
        (1u8 << rem_bits) - 1
    };

    // Fast scan for all-zero or all-one bitmasks.
    let full_bytes = num_cells >> 3;
    let mut all_zero = true;
    let mut all_one = true;
    for &b in &mask_bytes[..full_bytes] {
        if b != 0x00 {
            all_zero = false;
        }
        if b != 0xFF {
            all_one = false;
        }
        if !all_zero && !all_one {
            break;
        }
    }
    if rem_bits != 0 && (all_zero || all_one) {
        let last = mask_bytes[full_bytes] & last_mask;
        if last != 0 {
            all_zero = false;
        }
        if last != last_mask {
            all_one = false;
        }
    }

    if all_zero {
        out.push(MODE_ALL_ZERO);
        return Ok(());
    }
    if all_one {
        out.push(MODE_ALL_ONE);
        return Ok(());
    }

    // Extract alternating bit runs as varint(run_len - 1) byte stream.
    let initial_bit = mask_bytes[0] & 1;
    let mut rle_stream = Vec::with_capacity(expected_bytes.min(4096));
    let mut cur_bit = initial_bit;
    let mut idx = 0usize;

    while idx < num_cells {
        let mut run = 0usize;
        let full_target = if cur_bit != 0 { 0xFFu8 } else { 0x00u8 };

        while idx < num_cells {
            if (idx & 7) == 0 && idx + 8 <= num_cells && mask_bytes[idx >> 3] == full_target {
                run += 8;
                idx += 8;
            } else {
                let bit = (mask_bytes[idx >> 3] >> (idx & 7)) & 1;
                if bit == cur_bit {
                    run += 1;
                    idx += 1;
                } else {
                    break;
                }
            }
        }
        write_u32_varint(&mut rle_stream, (run - 1) as u32);
        cur_bit ^= 1;
    }

    let rle_splits: u16 = if rle_stream.len() >= 16_384 { 16 } else { 1 };
    let mut rans_buf = Vec::new();
    K::encode_rans_with_scratch(&rle_stream, rle_splits, scratch, &mut rans_buf)?;
    out.reserve(2 + 5 + rans_buf.len());
    out.push(MODE_RLE_RANS);
    out.push(initial_bit);
    write_u32_varint(out, rle_stream.len() as u32);
    out.extend_from_slice(&rans_buf);

    // For dense random masks where RLE expands beyond packed bytes, compare against
    // direct Recoil rANS over the masked packed byte slice and pick the smaller one.
    if rle_stream.len() > expected_bytes {
        let mut clean = mask_bytes[..expected_bytes].to_vec();
        if rem_bits != 0 {
            if let Some(last) = clean.last_mut() {
                *last &= last_mask;
            }
        }
        let packed_splits: u16 = if clean.len() >= 16_384 { 16 } else { 1 };
        K::encode_rans_with_scratch(&clean, packed_splits, scratch, &mut rans_buf)?;
        if 1 + rans_buf.len() < out.len() {
            out.clear();
            out.reserve(1 + rans_buf.len());
            out.push(MODE_PACKED_RANS);
            out.extend_from_slice(&rans_buf);
        }
    }

    Ok(())
}

/// Encode a packed LSB-first bitmask of `num_cells` bits using RLE + Recoil rANS.
///
/// Convenience wrapper around [`encode_bitmask_with_scratch`].
pub fn encode_bitmask(mask_bytes: &[u8], num_cells: usize) -> Result<Vec<u8>, RansError> {
    let mut scratch = RansEncScratch::new();
    let mut out = Vec::new();
    encode_bitmask_with_scratch(mask_bytes, num_cells, &mut scratch, &mut out)?;
    Ok(out)
}

/// Decode a bitmask encoded with [`encode_bitmask`] directly into `out`,
/// reusing `scratch` and `out`'s existing allocation.
///
/// Constant all-0 / all-1 masks avoid rANS decoding completely.
pub fn decode_bitmask_into(
    encoded: &[u8],
    num_cells: usize,
    scratch: &mut RansScratch,
    out: &mut Vec<u8>,
) -> Result<(), RansError> {
    decode_bitmask_into_with_rans::<ScalarRansDecoder>(encoded, num_cells, scratch, out)
}

pub(crate) fn decode_bitmask_into_with_rans<R: RansDecoder>(
    encoded: &[u8],
    num_cells: usize,
    scratch: &mut RansScratch,
    out: &mut Vec<u8>,
) -> Result<(), RansError> {
    if num_cells > MAX_DECODE_LEN {
        return Err(RansError::LengthMismatch);
    }
    if num_cells == 0 {
        if !encoded.is_empty() {
            return Err(RansError::LengthMismatch);
        }
        out.clear();
        return Ok(());
    }
    let expected_bytes = num_cells.div_ceil(8);
    let rem_bits = num_cells & 7;
    let last_mask = if rem_bits == 0 {
        0xFFu8
    } else {
        (1u8 << rem_bits) - 1
    };

    let mode = *encoded.first().ok_or(RansError::TruncatedStream)?;
    match mode {
        MODE_ALL_ZERO => {
            if encoded.len() != 1 {
                return Err(RansError::CorruptStream);
            }
            if out.len() >= expected_bytes {
                out.truncate(expected_bytes);
                out.fill(0);
            } else {
                out.clear();
                out.resize(expected_bytes, 0);
            }
            Ok(())
        }
        MODE_ALL_ONE => {
            if encoded.len() != 1 {
                return Err(RansError::CorruptStream);
            }
            if out.len() >= expected_bytes {
                out.truncate(expected_bytes);
                out.fill(0xFF);
            } else {
                out.clear();
                out.resize(expected_bytes, 0xFF);
            }
            if rem_bits != 0 {
                if let Some(last) = out.last_mut() {
                    *last = last_mask;
                }
            }
            Ok(())
        }
        MODE_RLE_RANS => {
            let initial_bit = *encoded.get(1).ok_or(RansError::TruncatedStream)?;
            if initial_bit > 1 {
                return Err(RansError::CorruptStream);
            }
            let mut pos = 2usize;
            let rle_len = read_u32_varint(encoded, &mut pos)? as usize;
            // Every run emits >= 1 cell; a single run takes <= 5 varint bytes.
            if rle_len == 0 || rle_len > num_cells.saturating_add(4) {
                return Err(RansError::CorruptStream);
            }
            let mut rle_bytes = Vec::new();
            if rle_len <= BITMASK_SLICE_DECODE_CAP {
                rle_bytes.resize(rle_len, 0);
                R::decode_u8_into_slice(&encoded[pos..], &mut rle_bytes, scratch)?;
            } else {
                decode_rans_into(&encoded[pos..], rle_len, scratch, &mut rle_bytes)?;
            }

            if out.len() >= expected_bytes {
                out.truncate(expected_bytes);
                out.fill(0);
            } else {
                out.clear();
                out.resize(expected_bytes, 0);
            }

            let mut rpos = 0usize;
            let mut bit_idx = 0usize;
            let mut cur_bit = initial_bit;

            while rpos < rle_bytes.len() {
                let run_minus_one = read_u32_varint(&rle_bytes, &mut rpos)? as usize;
                let run_len = run_minus_one
                    .checked_add(1)
                    .ok_or(RansError::CorruptStream)?;
                let next_idx = bit_idx
                    .checked_add(run_len)
                    .ok_or(RansError::CorruptStream)?;
                if next_idx > num_cells {
                    return Err(RansError::CorruptStream);
                }

                if cur_bit != 0 {
                    set_bit_range(out, bit_idx, run_len);
                }
                bit_idx = next_idx;
                cur_bit ^= 1;
            }

            if bit_idx != num_cells {
                return Err(RansError::CorruptStream);
            }
            Ok(())
        }
        MODE_PACKED_RANS => {
            if expected_bytes <= BITMASK_SLICE_DECODE_CAP {
                if out.len() < expected_bytes {
                    out.resize(expected_bytes, 0);
                } else {
                    out.truncate(expected_bytes);
                }
                R::decode_u8_into_slice(&encoded[1..], out, scratch)?;
            } else {
                decode_rans_into(&encoded[1..], expected_bytes, scratch, out)?;
            }
            if rem_bits != 0 {
                if let Some(&last) = out.last() {
                    if (last & !last_mask) != 0 {
                        return Err(RansError::CorruptStream);
                    }
                }
            }
            Ok(())
        }
        _ => Err(RansError::CorruptStream),
    }
}

/// Decode a bitmask encoded with [`encode_bitmask`] back into packed LSB-first bytes
/// of length `num_cells.div_ceil(8)`, with trailing padding bits cleared to `0`.
pub fn decode_bitmask(encoded: &[u8], num_cells: usize) -> Result<Vec<u8>, RansError> {
    let mut scratch = RansScratch::new();
    let mut out = Vec::new();
    decode_bitmask_into(encoded, num_cells, &mut scratch, &mut out)?;
    Ok(out)
}

/// Set `len` consecutive bits starting at `start` to `1` in `out`.
fn set_bit_range(out: &mut [u8], mut start: usize, mut len: usize) {
    if len == 0 {
        return;
    }
    let bit_off = start & 7;
    if bit_off != 0 {
        let take = len.min(8 - bit_off);
        let mask = (((1u16 << take) - 1) << bit_off) as u8;
        out[start >> 3] |= mask;
        start += take;
        len -= take;
    }
    let full_bytes = len >> 3;
    if full_bytes > 0 {
        let byte_start = start >> 3;
        out[byte_start..byte_start + full_bytes].fill(0xFF);
        start += full_bytes << 3;
        len &= 7;
    }
    if len > 0 {
        let mask = ((1u16 << len) - 1) as u8;
        out[start >> 3] |= mask;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_and_apply_nodata_mask_nan_and_sentinel() {
        let sentinel = (-9999.0f32).to_bits();
        let input = [
            1.0f32,
            f32::NAN,
            -9999.0,
            2.5,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.0,
            4.25,
            -9999.0,
            7.5,
        ];
        let (mask, has_nodata) = extract_nodata_mask(&input, Some(sentinel));
        assert!(has_nodata);
        assert_eq!(mask.len(), 2);
        // Valid indices: 0, 3, 6, 7, 9
        assert_eq!(mask[0], (1 << 0) | (1 << 3) | (1 << 6) | (1 << 7));
        assert_eq!(mask[1], 1 << 1);

        let mut restored = [100.0f32; 10];
        apply_nodata_mask(&mut restored, &mask, sentinel);
        assert_eq!(restored[0], 100.0);
        assert_eq!(restored[1].to_bits(), sentinel);
        assert_eq!(restored[2].to_bits(), sentinel);
        assert_eq!(restored[3], 100.0);
        assert_eq!(restored[4].to_bits(), sentinel);
        assert_eq!(restored[5].to_bits(), sentinel);
        assert_eq!(restored[6], 100.0);
        assert_eq!(restored[7], 100.0);
        assert_eq!(restored[8].to_bits(), sentinel);
        assert_eq!(restored[9], 100.0);
    }

    #[test]
    fn scanline_fill_handles_interior_edges_empty_rows_and_all_nodata() {
        // 5x4 grid:
        // row 0: all NoData -> copies row 1
        // row 1: [ND, 10, ND, ND, 20] -> [10, 10, 10, 20, 20]
        // row 2: all NoData -> equidistant to row 1 and row 3 -> ties break upward (row 1)
        // row 3: [ND, ND, 30, ND, ND] -> [30, 30, 30, 30, 30]
        let nd = f32::NAN;
        let mut grid = vec![
            nd, nd, nd, nd, nd,
            nd, 10.0, nd, nd, 20.0,
            nd, nd, nd, nd, nd,
            nd, nd, 30.0, nd, nd,
        ];
        let (mask, has_nd) = extract_nodata_mask(&grid, None);
        assert!(has_nd);

        fill_nodata_scanline(&mut grid, 5, 4, &mask);
        let expected = vec![
            10.0, 10.0, 10.0, 20.0, 20.0,
            10.0, 10.0, 10.0, 20.0, 20.0,
            10.0, 10.0, 10.0, 20.0, 20.0,
            30.0, 30.0, 30.0, 30.0, 30.0,
        ];
        assert_eq!(grid, expected);

        // All NoData falls back deterministically to 0.0.
        let mut all_nd = vec![f32::NAN; 12];
        let (nd_mask, has_any) = extract_nodata_mask(&all_nd, None);
        assert!(has_any);
        fill_nodata_scanline(&mut all_nd, 4, 3, &nd_mask);
        assert_eq!(all_nd, vec![0.0; 12]);
    }

    #[test]
    fn encode_decode_bitmask_all_patterns_and_non_byte_aligned() {
        // Empty.
        assert_eq!(encode_bitmask(&[], 0).unwrap(), Vec::<u8>::new());
        assert_eq!(decode_bitmask(&[], 0).unwrap(), Vec::<u8>::new());

        let mut enc_scratch = RansEncScratch::new();
        let mut dec_scratch = RansScratch::new();
        let mut enc_buf = Vec::new();
        let mut dec_buf = Vec::new();

        for num_cells in [1usize, 7, 8, 9, 13, 63, 64, 65, 1023, 16_384] {
            let byte_len = num_cells.div_ceil(8);
            let rem = num_cells & 7;
            let last_mask = if rem == 0 { 0xFF } else { (1u8 << rem) - 1 };

            // All valid.
            let mut all_one = vec![0xFFu8; byte_len];
            *all_one.last_mut().unwrap() = last_mask;
            encode_bitmask_with_scratch(&all_one, num_cells, &mut enc_scratch, &mut enc_buf)
                .unwrap();
            assert_eq!(enc_buf, vec![MODE_ALL_ONE]);
            decode_bitmask_into(&enc_buf, num_cells, &mut dec_scratch, &mut dec_buf).unwrap();
            assert_eq!(dec_buf, all_one);

            // All NoData.
            let all_zero = vec![0u8; byte_len];
            encode_bitmask_with_scratch(&all_zero, num_cells, &mut enc_scratch, &mut enc_buf)
                .unwrap();
            assert_eq!(enc_buf, vec![MODE_ALL_ZERO]);
            decode_bitmask_into(&enc_buf, num_cells, &mut dec_scratch, &mut dec_buf).unwrap();
            assert_eq!(dec_buf, all_zero);

            // Sparse NoData holes.
            let mut sparse = all_one.clone();
            for i in (0..num_cells).step_by(37) {
                sparse[i >> 3] &= !(1u8 << (i & 7));
            }
            encode_bitmask_with_scratch(&sparse, num_cells, &mut enc_scratch, &mut enc_buf)
                .unwrap();
            decode_bitmask_into(&enc_buf, num_cells, &mut dec_scratch, &mut dec_buf).unwrap();
            assert_eq!(dec_buf, sparse);

            // Dense pseudo-random mask.
            let mut dense = vec![0u8; byte_len];
            let mut st = 0xCAFE_BABEu32;
            for b in &mut dense {
                st = st.wrapping_mul(1664525).wrapping_add(1013904223);
                *b = (st >> 24) as u8;
            }
            *dense.last_mut().unwrap() &= last_mask;
            encode_bitmask_with_scratch(&dense, num_cells, &mut enc_scratch, &mut enc_buf)
                .unwrap();
            decode_bitmask_into(&enc_buf, num_cells, &mut dec_scratch, &mut dec_buf).unwrap();
            assert_eq!(dec_buf, dense);
        }
    }

    #[test]
    fn rejects_corrupt_bitmask_streams() {
        assert_eq!(decode_bitmask(&[], 8), Err(RansError::TruncatedStream));
        assert_eq!(decode_bitmask(&[0x00], 0), Err(RansError::LengthMismatch));
        assert_eq!(
            decode_bitmask(&[0x00, 0x00], 8),
            Err(RansError::CorruptStream)
        );
        assert_eq!(
            decode_bitmask(&[0x01, 0x00], 8),
            Err(RansError::CorruptStream)
        );
        assert_eq!(decode_bitmask(&[0xFF], 8), Err(RansError::CorruptStream));
        // Invalid initial_bit = 2.
        assert_eq!(
            decode_bitmask(&[MODE_RLE_RANS, 2, 1, 0], 8),
            Err(RansError::CorruptStream)
        );
        // Truncated RLE stream.
        assert_eq!(
            decode_bitmask(&[MODE_RLE_RANS, 1], 8),
            Err(RansError::TruncatedStream)
        );

        // Corrupt a real encoded sparse mask -> must error.
        let mut sparse = vec![0xFFu8; 128];
        sparse[10] = 0x0F;
        sparse[50] = 0x00;
        let enc = encode_bitmask(&sparse, 1024).unwrap();
        assert!(decode_bitmask(&enc, 1023).is_err());
        assert!(decode_bitmask(&enc, 1025).is_err());
        assert!(decode_bitmask(&enc[..enc.len() - 1], 1024).is_err());
    }
}
