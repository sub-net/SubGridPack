//! Read-only SGP1 container structural inspector for `info`, `verify`, and `measure`.

use sub_gridpack_core::{read_frame_directory, read_header, SgpHeader};

/// Fixed 64-byte SGP1 file header size.
pub const HEADER_SIZE: usize = 64;
/// Fixed 16-byte frame directory entry size.
pub const FRAME_ENTRY_SIZE: usize = 16;
/// Fixed 16-byte tile index entry size.
pub const TILE_ENTRY_SIZE: usize = 16;

/// Per-frame directory and level-grouped payload summary.
#[derive(Debug, Clone)]
pub struct FrameLayout {
    pub index: u32,
    pub frame_offset: u64,
    pub frame_byte_len: u32,
    pub frame_kind: u8,
    pub tile_count: usize,
    pub tile_index_bytes: usize,
    pub l1_bytes: u64,
    pub l2_bytes: u64,
    pub l3_bytes: u64,
    /// Contiguous byte range from the start of the frame covering the tile index + all L1 blocks.
    pub l1_prefix_bytes: u64,
}

impl FrameLayout {
    pub fn kind_name(&self) -> &'static str {
        match self.frame_kind {
            0 => "I",
            1 => "P",
            _ => "UNKNOWN",
        }
    }
}

/// Complete SGP1 container inspection report.
#[derive(Debug, Clone)]
pub struct ContainerLayout {
    pub header: SgpHeader,
    pub file_bytes: usize,
    pub raw_f32_bytes: u64,
    pub frames: Vec<FrameLayout>,
    pub total_l1_bytes: u64,
    pub total_l2_bytes: u64,
    pub total_l3_bytes: u64,
    /// Byte prefix from file offset 0 required to fetch header + frame directory + frame 0 tile index + all frame 0 L1 payloads.
    pub frame0_l1_prefix_end: u64,
}

impl ContainerLayout {
    pub fn l1_preview_pct(&self) -> f64 {
        if self.file_bytes == 0 {
            return 0.0;
        }
        (self.frame0_l1_prefix_end as f64) * 100.0 / (self.file_bytes as f64)
    }

    pub fn compression_ratio(&self) -> f64 {
        if self.file_bytes == 0 {
            return 0.0;
        }
        (self.raw_f32_bytes as f64) / (self.file_bytes as f64)
    }
}

/// Parses and validates the SGP1 header, frame directory, and per-frame tile index tables.
pub fn inspect_container(sgp: &[u8]) -> Result<ContainerLayout, String> {
    let header = read_header(sgp).map_err(|e| format!("{e}"))?;
    if header.is_volumetric_3d() {
        return Err("volumetric 3D SGP1 container is not supported by 2D inspector".into());
    }
    let dir = read_frame_directory(sgp).map_err(|e| format!("{e}"))?;
    let frame_count = header.frame_count as usize;
    let tile_count = (header.tile_cols as usize)
        .checked_mul(header.tile_rows as usize)
        .ok_or_else(|| "tile count overflow".to_string())?;
    let tile_index_bytes = tile_count
        .checked_mul(TILE_ENTRY_SIZE)
        .ok_or_else(|| "tile index size overflow".to_string())?;

    let dir_end = HEADER_SIZE
        .checked_add(
            frame_count
                .checked_mul(FRAME_ENTRY_SIZE)
                .ok_or_else(|| "frame directory size overflow".to_string())?,
        )
        .ok_or_else(|| "frame directory offset overflow".to_string())?;

    let mut frames = Vec::with_capacity(frame_count);
    let mut total_l1_bytes = 0u64;
    let mut total_l2_bytes = 0u64;
    let mut total_l3_bytes = 0u64;

    for (idx, entry) in dir.iter().enumerate() {
        let frame_offset = entry.frame_offset;
        let frame_byte_len = entry.frame_byte_len;
        let frame_kind = entry.frame_kind;

        let start = usize::try_from(frame_offset)
            .map_err(|_| format!("frame {idx} offset out of range"))?;
        let end = start
            .checked_add(frame_byte_len as usize)
            .ok_or_else(|| format!("frame {idx} length overflow"))?;
        if end > sgp.len() || (frame_byte_len as usize) < tile_index_bytes {
            return Err(format!("frame {idx} payload out of bounds"));
        }

        let mut l1_bytes = 0u64;
        let mut l2_bytes = 0u64;
        let mut l3_bytes = 0u64;
        for t in 0..tile_count {
            let tb = start + t * TILE_ENTRY_SIZE;
            let tile_offset = u32::from_le_bytes(sgp[tb..tb + 4].try_into().unwrap());
            let l1_len = u32::from_le_bytes(sgp[tb + 4..tb + 8].try_into().unwrap()) as u64;
            let l2_len = u32::from_le_bytes(sgp[tb + 8..tb + 12].try_into().unwrap()) as u64;
            let l3_len = u32::from_le_bytes(sgp[tb + 12..tb + 16].try_into().unwrap()) as u64;
            let expected_offset = (tile_index_bytes as u64)
                .checked_add(l1_bytes)
                .ok_or_else(|| format!("frame {idx} tile {t} offset overflow"))?;
            if u64::from(tile_offset) != expected_offset {
                return Err(format!(
                    "frame {idx} tile {t} offset mismatch: got {tile_offset}, expected {expected_offset}"
                ));
            }
            l1_bytes = l1_bytes
                .checked_add(l1_len)
                .ok_or_else(|| format!("frame {idx} L1 byte count overflow"))?;
            l2_bytes = l2_bytes
                .checked_add(l2_len)
                .ok_or_else(|| format!("frame {idx} L2 byte count overflow"))?;
            l3_bytes = l3_bytes
                .checked_add(l3_len)
                .ok_or_else(|| format!("frame {idx} L3 byte count overflow"))?;
        }
        let payload_total = (tile_index_bytes as u64)
            .checked_add(l1_bytes)
            .and_then(|v| v.checked_add(l2_bytes))
            .and_then(|v| v.checked_add(l3_bytes))
            .ok_or_else(|| format!("frame {idx} payload size overflow"))?;
        if payload_total > u64::from(frame_byte_len) {
            return Err(format!("frame {idx} tile payloads exceed frame_byte_len"));
        }

        total_l1_bytes += l1_bytes;
        total_l2_bytes += l2_bytes;
        total_l3_bytes += l3_bytes;

        frames.push(FrameLayout {
            index: idx as u32,
            frame_offset,
            frame_byte_len,
            frame_kind,
            tile_count,
            tile_index_bytes,
            l1_bytes,
            l2_bytes,
            l3_bytes,
            l1_prefix_bytes: (tile_index_bytes as u64) + l1_bytes,
        });
    }

    let frame0_l1_prefix_end = frames
        .first()
        .map(|f| f.frame_offset + f.l1_prefix_bytes)
        .unwrap_or(dir_end as u64);

    let cells = u64::from(header.width) * u64::from(header.height);
    let raw_f32_bytes = cells * u64::from(header.frame_count) * 4;

    Ok(ContainerLayout {
        header,
        file_bytes: sgp.len(),
        raw_f32_bytes,
        frames,
        total_l1_bytes,
        total_l2_bytes,
        total_l3_bytes,
        frame0_l1_prefix_end,
    })
}

pub fn error_mode_name(mode: u8) -> &'static str {
    match mode {
        0 => "ABS",
        1 => "REL",
        2 => "LOSSLESS",
        _ => "UNKNOWN",
    }
}
