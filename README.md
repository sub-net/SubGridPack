# SubGridPack

SubGridPack (`SGP1`) is a pure-Rust (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`) error-bounded codec for 2D scientific rasters, digital elevation models (DEMs), and time-series physical fields with progressive tiled decode and random-access region-of-interest (ROI) extraction.

- **Canonical repository:** <https://git.exil.es/algo/SubGridPack>
- **GitHub mirror:** <https://github.com/sub-net/SubGridPack> · **All Sub-Net OSS:** <https://github.com/sub-net>

## Crates

- **`sub-gridpack-core`** (`sub_gridpack_core`): `#![no_std]` + `alloc` library with `#![forbid(unsafe_code)]` and zero default external dependencies. Implements the `SGP1` v3 container, 3-level STZ hierarchical cubic-spline predictor with reusable per-tile `TileScratch` buffers, branchless auto-vectorizable interior kernels, vectorized temporal `P`-frame delta kernels, error-bounded uniform quantization with exact NoData bitmask separation, lossless IEEE-754 fallback, 8-way interleaved Recoil rANS entropy coding, an extensible `TileOps` dispatch seam, and an opt-in `parallel` (`rayon`) feature for multi-threaded tile execution alongside bit-identical `*_scalar` entry points.
- **`sub-gridpack-cli`** (`sub-gridpack`): command-line tool (`pack`, `unpack`, `roi`, `info`, `verify`, `measure`) with the `parallel` feature enabled and runtime `x86_64` AVX2+FMA+BMI1+BMI2 multiversioning (with automatic portable fallback).
- **`sub-gridpack-ffi`** (`libsub_gridpack`): panic-safe C99 FFI shared and static libraries (`cdylib` + `staticlib` + `rlib`) with the `parallel` feature enabled, runtime `x86_64` AVX2+FMA+BMI1+BMI2 multiversioning (with automatic portable fallback), `include/sub_gridpack.h`, ELF SONAME `libsub_gridpack.so.0`, and `sub-gridpack.pc` pkg-config metadata.
- **`sub-gridpack-wasm`** (`sub_gridpack_wasm`): `wasm-bindgen` progressive and ROI encoder/decoder for `wasm32-unknown-unknown` backed by the default `#![no_std]` core (zero `rayon`, zero `unsafe`).

SubGridPack is an original Rust implementation. It does not wrap SZ3, SPERR, ZFP, GDAL, or zstd as the codec.

## Runtime ISA Dispatch (`v0.3.0`)

`sub-gridpack-core` remains strictly `#![no_std]` and `#![forbid(unsafe_code)]`, exporting a safe `TileOps` dispatch trait and `#[inline(always)]` kernel entry points. Standard portable `x86_64` builds of `sub-gridpack-cli` and `sub-gridpack-ffi` perform runtime CPU feature detection (`avx2`, `fma`, `bmi1`, `bmi2`) and automatically dispatch into AVX2+FMA+BMI1+BMI2 specialized tile kernels (without `avx512f`, avoiding short-loop vector-width overhead), falling back transparently to `PortableTileOps` on CPUs without those extensions and on non-`x86_64` architectures (such as `aarch64` and `wasm32`). All dispatch paths—AVX2 vs. portable, parallel vs. scalar, and ROI vs. full-frame—are verified bit-identical.

## Architecture & Wire Format (`SGP1`)

SubGridPack combines three published techniques in one streaming container:

1. **3-Level STZ Hierarchical Decomposition** ([arXiv:2509.01626](https://arxiv.org/abs/2509.01626)): partitions each macro-tile (`64×64`, `128×128`, or `256×256` cells) into stride-4 (`L1`), stride-2 (`L2`), and stride-1 (`L3`) sub-lattices. `L1` uses 2D Lorenzo prediction quantized at a coarse preview bound (`120× eb`) to keep the `L1` preview prefix compact (`<= 10%`); `L2` refines `L1` points to `0.5× eb` and predicts stride-2 sub-lattices at `0.75× eb`, and `L3` refines to full resolution at `1.0× eb` using directional 1D cubic-spline interpolation (`[-1, 9, 9, -1] / 16` interior stencil, quadratic boundary stencil) with exact linear quantization and an outlier escape stream guaranteeing `|x - x_hat| <= eb` at full resolution.
2. **Recoil Decoder-Adaptive 8-Way Interleaved rANS** ([arXiv:2306.12141](https://arxiv.org/abs/2306.12141), [arXiv:1402.3392](https://arxiv.org/abs/1402.3392)): encodes quantization residuals with 8-way 16-bit-renormalized branchless interleaved rANS (`LANES = 8`, `PROB_BITS = 12`, `PROB_SCALE = 4096`), pre-subtracted 32-bit decode LUTs, compact state serialization, and lightweight intermediate-state split points at 8-symbol renormalization boundaries so single-threaded WASM and multi-core decoders consume the exact same bitstream without re-encoding.
3. **NoData Bitmask & Temporal `I`/`P` Frames**: separates invalid/NaN cells into a compressed bitmask so `NoData` cells never pollute spline stencils and round-trip bit-exact. Multi-frame stacks support temporal delta `P`-frames predicted from the reconstructed previous frame so error never drifts beyond `eb`.

### Container Layout

All wire integers are little-endian. Maximum raster dimensions are guarded against allocation bombs (`MAX_CELLS = 268_435_456`, i.e., `16384 × 16384`).

```text
Header (64 bytes fixed):
  [0..4]   magic:          "SGP1"
  [4]      version:        u8 = 3
  [5]      flags:          u8   // bit0=HAS_NODATA, bit1=ORIGIN_BOTTOM_LEFT, bit2=TIME_SERIES, bit3=LOSSLESS
  [6]      error_mode:     u8   // 0=ABS, 1=REL, 2=LOSSLESS
  [7]      tile_shift:     u8   // tile_size = 1 << tile_shift (6..=8 -> 64, 128, 256)
  [8..12]  width:          u32
  [12..16] height:         u32
  [16..20] frame_count:    u32
  [20..24] error_bound:    f32
  [24..32] origin_x_m:     f64
  [32..40] origin_y_m:     f64
  [40..44] cell_size_x_m:  f32
  [44..48] cell_size_y_m:  f32
  [48..52] nodata_bits:    u32
  [52..56] tile_cols:      u32
  [56..60] tile_rows:      u32
  [60..64] header_crc32:   u32  // CRC32C over bytes [0..60]

Frame Directory (frame_count * 16 bytes):
  u64 frame_offset | u32 frame_byte_len | u8 frame_kind (0=I, 1=P) | u8 reserved[3]

Per Frame:
  Tile Index Table (tile_cols * tile_rows * 16 bytes):
    u32 tile_offset | u32 l1_len | u32 l2_len | u32 l3_len
  Level-Grouped Tile Payloads:
    [All tiles' L1 payloads contiguous]  <- single HTTP Range read for instant coarse preview
    [All tiles' L2 payloads contiguous]  <- progressive refinement pass 2
    [All tiles' L3 payloads contiguous]  <- full resolution pass 3
```

Grouping all `L1` blocks contiguously at the front of each frame allows streaming clients to fetch a compact prefix (typically `< 10%` of file size) for an immediate `1/4`-linear coarse overview, then decode only visible tiles via `decode_roi`.

## Spatial Orientation Contract

Every `SGP1` container carries explicit spatial georeference and row-order metadata in the 64-byte header:

- **Memory layout:** Row-major `[y * width + x]`, where `x` (`0..width`) increases East (`+X`).
- **Row orientation:** Explicit via `ORIGIN_BOTTOM_LEFT` (`flags & 0x02`):
  - `false` (`0`, default): `y` increases North-to-South (top-left origin, standard raster/GeoTIFF convention).
  - `true` (`1`): `y` increases South-to-North (bottom-left origin, OpenGL/heightfield convention).
- **Metric basis:** `origin_x_m` (`f64`), `origin_y_m` (`f64`), `cell_size_x_m` (`f32 > 0`), and `cell_size_y_m` (`f32 > 0`), all in SI meters.
- **NoData preservation:** Optional `nodata_bits` (`u32`, default `0x7FC0_0000` NaN) round-trips bit-exact in both full-frame and ROI decodes.

## Rust API (`sub-gridpack-core`)

```rust
use sub_gridpack_core::{
    decode_frame, decode_roi, encode_grid, read_header,
    DecodeLevel, ErrorBound, GridSpec, Roi,
};

let spec = GridSpec {
    width: 1024,
    height: 1024,
    origin_x_m: 500_000.0,
    origin_y_m: 5_200_000.0,
    cell_size_x_m: 1.0,
    cell_size_y_m: 1.0,
    origin_bottom_left: false,
    nodata_bits: None,
};

// Encode with 1 mm absolute error bound and 128x128 tiles.
let sgp = encode_grid(&spec, &elevation_m, ErrorBound::Abs(1e-3), 128)?;
let hdr = read_header(&sgp)?;

// Decode 1/4-linear coarse preview, full frame, or a random-access ROI.
let preview = decode_frame(&sgp, 0, DecodeLevel::L1Coarse)?;
let full = decode_frame(&sgp, 0, DecodeLevel::L3Full)?;
let patch = decode_roi(
    &sgp,
    0,
    Roi { x: 256, y: 256, width: 256, height: 256 },
    DecodeLevel::L3Full,
)?;
```

`sub-gridpack-core` compiles with default `#![no_std]` + `alloc` (zero external dependencies) on `wasm32-unknown-unknown` and bare-metal `x86_64-unknown-none`.

Enable the optional `parallel` Cargo feature (`rayon`) to parallelize multi-tile encode/decode across CPU cores with per-thread scratch reuse; explicit scalar entry points (`encode_grid_scalar`, `encode_series_scalar`, `decode_frame_scalar`, `decode_roi_scalar`) remain always available and produce bit-identical output.

## CLI Quick Start (`sub-gridpack`)

```bash
cargo build --release -p sub-gridpack-cli
```

```bash
# Pack a raw little-endian f32 elevation grid at 1 mm absolute error bound
sub-gridpack pack dem.raw -o dem.sgp --width 1024 --height 1024 --error-bound 1e-3 --tile-size 128

# Inspect header, spatial metadata, frame directory, and L1 preview ratio
sub-gridpack info dem.sgp
sub-gridpack info dem.sgp --json

# Unpack coarse L1 overview or full L3 raster
sub-gridpack unpack dem.sgp -o dem_l1.raw --level l1
sub-gridpack unpack dem.sgp -o dem_l3.raw --level l3

# Extract a 256x256 random-access ROI without decoding outside tiles
sub-gridpack roi dem.sgp -o patch.raw --x 256 --y 256 --width 256 --height 256 --level l3

# Verify CRC32C, all frames, ROI bit-identity, and max absolute error against raw reference
sub-gridpack verify dem.sgp --reference dem.raw

# Run deterministic synthetic DEM (scalar + parallel, tile sizes 128 and 256),
# flood time-series, and Recoil 16-split overhead benchmarks (prints active isa_dispatch)
sub-gridpack measure --quick
sub-gridpack measure --check-gates
```

## Benchmarks (`v0.3.0`)

`sub-gridpack measure --check-gates` benchmarks standard portable release binaries (no custom `RUSTFLAGS`) across deterministic synthetic DEM rasters (`1024×1024` and `2048×2048`, tile sizes `128` and `256`), a 10-frame `512×512` `I`+`P` flood time-series, and Recoil 16-split overhead, printing the active runtime `isa_dispatch` (`x86_64-avx2-fma-bmi2` or `portable`) and enforcing all compression, throughput, ROI speedup, and bit-exactness gates.

Key `v0.3.0` improvements over `v0.2.0`:

- Automatic runtime `x86_64` AVX2+FMA+BMI1+BMI2 multiversioning in portable CLI and C99 FFI binaries (matching manual `x86-64-v3` builds without requiring CPU-specific binaries)
- Vectorized temporal `P`-frame delta accumulation and subtraction kernels
- Reusable per-tile `TileScratch` buffers (eliminating per-tile heap reallocations inside hot tile loops), 8-way interleaved Recoil rANS, and bit-identical parallel (`rayon`) + scalar paths
- Clean `SGP1` format version `3` bump (eliminating silent divergence on P-frame outlier and lossless non-finite predictor edge cases)

## C99 FFI (`libsub_gridpack`)

Build the shared and static libraries:

```bash
cargo build --release -p sub-gridpack-ffi
```

Link against `libsub_gridpack` via `pkg-config`:

```bash
cc -std=c99 -Wall -Wextra -Werror -pedantic my_app.c $(pkg-config --cflags --libs sub-gridpack) -o my_app
```

All FFI entry points (`sub_gridpack_encode_f32`, `sub_gridpack_decode_f32`, `sub_gridpack_decode_roi_f32`, `sub_gridpack_header_info`, `sub_gridpack_free`, `sub_gridpack_error`, `sub_gridpack_error_code`) are panic-safe (`catch_unwind`). Release heap buffers returned by the library with `sub_gridpack_free`. See `packaging/smoke_c_ffi.c` for a complete C99 round-trip example.

## WebAssembly (`sub-gridpack-wasm`)

```bash
cargo check -p sub-gridpack-wasm --target wasm32-unknown-unknown
```

```js
import init, {
  encode_f32,
  decode_level_f32,
  decode_roi_f32,
  read_header_json,
} from "./pkg/sub_gridpack_wasm.js";

await init();
const sgp = encode_f32(1024, 1024, elevationFloat32Array, 1e-3, 128);
const header = JSON.parse(read_header_json(sgp));
const coarse = decode_level_f32(sgp, 0, 1);
const patch = decode_roi_f32(sgp, 0, 256, 256, 256, 256, 3);
```

## Debian Packages

`packaging/build-debs.sh` builds three `amd64` Debian packages and a `SHA256SUMS` manifest:

- **`sub-gridpack`**: `/usr/bin/sub-gridpack`
- **`libsubgridpack0`**: shared library `libsub_gridpack.so.0` (`Multi-Arch: same`)
- **`libsubgridpack-dev`**: `/usr/include/sub_gridpack.h`, `libsub_gridpack.a`, development symlink, and `sub-gridpack.pc`

## References

- **STZ (2025):** *STZ: A High Quality and High Speed Streaming Lossy Compression Framework for Scientific Data* — [arXiv:2509.01626](https://arxiv.org/abs/2509.01626)
- **Recoil (2023):** *Recoil: Parallel rANS Decoding with Decoder-Adaptive Scalability* — [arXiv:2306.12141](https://arxiv.org/abs/2306.12141)
- **Interleaved rANS (2014):** Fabian Giesen, *Interleaved entropy coders* — [arXiv:1402.3392](https://arxiv.org/abs/1402.3392)

## License

MITNC-1.1 — see [LICENSE](LICENSE).
