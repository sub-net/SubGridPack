//! Standard Castagnoli CRC32C checksum (`#![no_std]`, `#![forbid(unsafe_code)]`).
//!
//! Uses the reflected Castagnoli polynomial `0x82F6_3B78` with a compile-time
//! slice-by-8 lookup table for fast pure-Rust hashing without unsafe code.

/// Reflected Castagnoli CRC32C polynomial (`x^32 + x^28 + ... + 1`).
const POLY: u32 = 0x82F6_3B78;

/// Precomputed 8x256 slice-by-8 Castagnoli CRC32C tables (8 KiB total).
static TABLES: [[u32; 256]; 8] = {
    let mut tables = [[0u32; 256]; 8];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ POLY;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        tables[0][i] = crc;
        i += 1;
    }

    let mut t = 1usize;
    while t < 8 {
        let mut j = 0usize;
        while j < 256 {
            let prev = tables[t - 1][j];
            tables[t][j] = (prev >> 8) ^ tables[0][(prev & 0xFF) as usize];
            j += 1;
        }
        t += 1;
    }
    tables
};

/// Incrementally feed `data` into an in-progress raw Castagnoli CRC32C state.
///
/// Pass `0xFFFF_FFFF` initially and bitwise-invert (`!state`) when finished.
#[must_use]
pub fn crc32c_update(mut crc: u32, data: &[u8]) -> u32 {
    let mut chunks = data.chunks_exact(8);
    for chunk in chunks.by_ref() {
        let lo = crc ^ u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let hi = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        crc = TABLES[7][(lo & 0xFF) as usize]
            ^ TABLES[6][((lo >> 8) & 0xFF) as usize]
            ^ TABLES[5][((lo >> 16) & 0xFF) as usize]
            ^ TABLES[4][(lo >> 24) as usize]
            ^ TABLES[3][(hi & 0xFF) as usize]
            ^ TABLES[2][((hi >> 8) & 0xFF) as usize]
            ^ TABLES[1][((hi >> 16) & 0xFF) as usize]
            ^ TABLES[0][(hi >> 24) as usize];
    }
    let rem = chunks.remainder();
    let mut tail = rem.chunks_exact(4);
    for chunk in tail.by_ref() {
        let word = crc ^ u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        crc = TABLES[3][(word & 0xFF) as usize]
            ^ TABLES[2][((word >> 8) & 0xFF) as usize]
            ^ TABLES[1][((word >> 16) & 0xFF) as usize]
            ^ TABLES[0][(word >> 24) as usize];
    }
    for &b in tail.remainder() {
        crc = (crc >> 8) ^ TABLES[0][((crc ^ u32::from(b)) & 0xFF) as usize];
    }
    crc
}

/// Compute the standard Castagnoli CRC32C checksum of `data`.
#[must_use]
pub fn crc32c(data: &[u8]) -> u32 {
    !crc32c_update(0xFFFF_FFFFu32, data)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn crc32c_bitwise(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in data {
            crc ^= u32::from(b);
            for _ in 0..8 {
                if (crc & 1) != 0 {
                    crc = (crc >> 1) ^ POLY;
                } else {
                    crc >>= 1;
                }
            }
        }
        !crc
    }

    #[test]
    fn rfc3720_standard_vectors() {
        assert_eq!(crc32c(b""), 0x0000_0000);
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
        assert_eq!(crc32c(&[0u8; 32]), 0x8A91_36AA);
        assert_eq!(crc32c(&[0xFFu8; 32]), 0x62A8_AB43);

        let mut asc = [0u8; 32];
        let mut desc = [0u8; 32];
        for i in 0..32 {
            asc[i] = i as u8;
            desc[i] = (31 - i) as u8;
        }
        assert_eq!(crc32c(&asc), 0x46DD_794E);
        assert_eq!(crc32c(&desc), 0x113F_DB5C);
    }

    #[test]
    fn matches_bitwise_reference_across_lengths_and_flips() {
        let mut buf = [0u8; 67];
        for (i, slot) in buf.iter_mut().enumerate() {
            *slot = ((i * 37 + 11) & 0xFF) as u8;
        }
        for len in 0..=buf.len() {
            assert_eq!(
                crc32c(&buf[..len]),
                crc32c_bitwise(&buf[..len]),
                "len={len}"
            );
        }

        // Single-bit flip in a 60-byte header must alter the checksum.
        let base = crc32c(&buf[..60]);
        for byte_idx in 0..60 {
            buf[byte_idx] ^= 0x01;
            assert_ne!(crc32c(&buf[..60]), base, "byte_idx={byte_idx}");
            buf[byte_idx] ^= 0x01;
        }
    }

    #[test]
    fn slice_by_8_matches_bitwise_for_long_and_unaligned_windows() {
        let mut buf = [0u8; 1024];
        for (i, slot) in buf.iter_mut().enumerate() {
            *slot = ((i * 91 + 17) & 0xFF) as u8;
        }
        for len in [8usize, 9, 15, 16, 31, 64, 255, 256, 1023, 1024] {
            assert_eq!(
                crc32c(&buf[..len]),
                crc32c_bitwise(&buf[..len]),
                "len={len}"
            );
        }
        assert_eq!(crc32c(&buf[1..1000]), crc32c_bitwise(&buf[1..1000]));
    }
}
