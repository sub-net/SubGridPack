# SubGridPack

SubGridPack (`SGP1`) is a pure-Rust (`#![no_std]` + `alloc` by default, `#![forbid(unsafe_code)]` in core) error-bounded codec for 2D scientific rasters, digital elevation models (DEMs), and time-series physical fields with progressive tiled decode and random-access region-of-interest (ROI) extraction.

- **Canonical repository:** <https://git.exil.es/algo/SubGridPack>
- **GitHub mirror:** <https://github.com/sub-net/SubGridPack> · **All Sub-Net OSS:** <https://github.com/sub-net>

## Crates

- **`sub-gridpack-core`** (`sub_gridpack_core`): `#![no_std]` + `alloc` by default with `#![forbid(unsafe_code)]` and zero default external dependencies (enabling the optional `parallel` feature pulls in `std` and `rayon`). Implements the `SGP1` v4 container, 3-level STZ hierarchical cubic-spline predictor with reusable per-tile `TileScratch` buffers, branchless auto-vectorizable interior kernels, vectorized temporal `P`-frame delta kernels, error-bounded uniform quantization with exact NoData bitmask separation, lossless IEEE-754 fallback, adaptive `PROB_BITS = 10/12` 8-way interleaved Recoil rANS entropy coding, composable `RansDecoder` / `StzKernels` / `TileOps` dispatch traits, caller output-buffer reuse APIs (`decode_frame_into` / `decode_roi_into`), and parallel tile scatter without per-tile sample copies alongside bit-identical `*_scalar` entry points.
- **`sub-gridpack-simd`** (`sub_gridpack_simd`): runtime-dispatched SIMD kernel crate shared by the CLI and C99 FFI. Implements an explicit AVX2 8-lane `vpshufb` Recoil rANS decoder (`Avx2RansDecoder`) for both `PROB_BITS = 10` and `PROB_BITS = 12` (including fused `f32` dequantization) plus compact `#[target_feature(enable = "avx2,fma,bmi1,bmi2")]` STZ leaf kernels (`Avx2StzKernels` / `Avx2TileOps`), with transparent fallback to `PortableTileOps` on older CPUs and non-`x86_64` targets.
- **`sub-gridpack-cli`** (`sub-gridpack`): command-line tool (`pack`, `unpack`, `roi`, `info`, `verify`, `measure`) built on `sub-gridpack-simd` (`parallel` enabled).
- **`sub-gridpack-ffi`** (`libsub_gridpack`): panic-safe C99 FFI shared and static libraries (`cdylib` + `staticlib` + `rlib`) built on `sub-gridpack-simd` (`parallel` enabled), including caller-buffer `sub_gridpack_decode_f32_into`, `include/sub_gridpack.h`, ELF SONAME `libsub_gridpack.so.0`, and `sub-gridpack.pc` pkg-config metadata.
- **`sub-gridpack-wasm`** (`sub_gridpack_wasm`): `wasm-bindgen` progressive and ROI encoder/decoder for `wasm32-unknown-unknown` backed by the default `#![no_std]` core (zero `sub-gridpack-simd`, zero `rayon`, zero `unsafe`).

SubGridPack is an original Rust implementation. It does not wrap SZ3, SPERR, ZFP, GDAL, or zstd as the codec.

## Runtime ISA Dispatch (`v0.4.0`)

`sub-gridpack-core` remains `#![no_std]` + `alloc` by default (with `std`/`rayon` gated strictly behind the optional `parallel` feature) and `#![forbid(unsafe_code)]`, exporting composable `RansDecoder`, `StzKernels`, and `TileOps` traits. The shared `sub-gridpack-simd` crate implements an explicit AVX2 8-lane `vpshufb` rANS decoder alongside compact `#[inline(never)]` AVX2+FMA+BMI1+BMI2 STZ leaf kernels (never enabling `avx512f`, avoiding short-loop vector-width overhead and keeping L1i footprint tight). Standard portable `x86_64` builds of `sub-gridpack-cli` and `sub-gridpack-ffi` detect `avx2 + fma + bmi1 + bmi2` at runtime and fall back transparently to `PortableTileOps` on CPUs without those extensions and on non-`x86_64` architectures (such as `aarch64` and `wasm32`). All dispatch paths—AVX2 vs. portable, parallel vs. scalar, `decode_frame_into` vs. fresh-alloc, and ROI vs. full-frame—are verified bit-identical.

## Architecture & Wire Format (`SGP1`)

SubGridPack combines three published techniques in one streaming container:

1. **3-Level STZ Hierarchical Decomposition** ([arXiv:2509.01626](https://arxiv.org/abs/2509.01626)): partitions each macro-tile (`64×64`, `128×128`, or `256×256` cells) into stride-4 (`L1`), stride-2 (`L2`), and stride-1 (`L3`) sub-lattices. `L1` uses 2D Lorenzo prediction quantized at a coarse preview bound (`120× eb`) to keep the `L1` preview prefix compact (`<= 10%`); `L2` refines `L1` points to `0.5× eb` and predicts stride-2 sub-lattices at `0.75× eb`, and `L3` refines to full resolution at `1.0× eb` using directional 1D cubic-spline interpolation (`[-1, 9, 9, -1] / 16` interior stencil, quadratic boundary stencil) with exact linear quantization and an outlier escape stream guaranteeing `|x - x_hat| <= eb` at full resolution.
2. **Recoil Decoder-Adaptive 8-Way Interleaved rANS** ([arXiv:2306.12141](https://arxiv.org/abs/2306.12141), [arXiv:1402.3392](https://arxiv.org/abs/1402.3392)): encodes quantization residuals with 8-way 16-bit-renormalized branchless interleaved rANS (`LANES = 8`) using adaptive frequency precision—`PROB_BITS = 10` (`PROB_SCALE = 1024`, 4 KiB L1d LUT) for streams `<= 16_384` symbols and `PROB_BITS = 12` (`PROB_SCALE = 4096`, 16 KiB LUT) for larger streams—with identical pre-subtracted 32-bit LUT packing, explicit AVX2 `vpshufb` 8-lane SIMD refill in `sub-gridpack-simd`, compact state serialization, and lightweight intermediate-state split points (up to 64 splits) at 8-symbol renormalization boundaries so single-threaded WASM and multi-core decoders consume the exact same bitstream without re-encoding.
3. **NoData Bitmask & Temporal `I`/`P` Frames**: separates invalid/NaN cells into a compressed bitmask so `NoData` cells never pollute spline stencils and round-trip bit-exact. Multi-frame stacks support temporal delta `P`-frames predicted from the reconstructed previous frame so error never drifts beyond `eb`.

### Container Layout

All wire integers are little-endian. Maximum raster dimensions are guarded against allocation bombs (`MAX_CELLS = 268_435_456`, i.e., `16384 × 16384`).

```text
Header (64 bytes fixed):
  [0..4]   magic:          "SGP1"
  [4]      version:        u8 = 4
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
    decode_frame, decode_frame_into, decode_roi, encode_grid, read_header,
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

// Decode 1/4-linear coarse preview, full frame, hot-buffer reuse, or a random-access ROI.
let preview = decode_frame(&sgp, 0, DecodeLevel::L1Coarse)?;
let full = decode_frame(&sgp, 0, DecodeLevel::L3Full)?;
let mut reused_buf = Vec::new();
let meta = decode_frame_into(&sgp, 0, DecodeLevel::L3Full, &mut reused_buf)?;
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

## Benchmarks (`v0.4.0`)

`sub-gridpack measure --check-gates` benchmarks standard portable release binaries (no custom `RUSTFLAGS`) across deterministic synthetic DEM rasters (`1024×1024` and `2048×2048`, tile sizes `128` and `256`), a 10-frame `512×512` `I`+`P` flood time-series, and Recoil 16-split overhead. It prints the active runtime `isa_dispatch` (`x86_64-avx2-fma-bmi2` or `portable`), reports both fresh-allocation (`decode_*_mb_s`) and hot-reused-buffer (`decode_into_*_mb_s`) throughput, and enforces all compression, fresh-alloc scalar throughput, ROI speedup, Recoil overhead, and bit-exactness gates.

Key `v0.4.0` improvements over `v0.3.0`:

- Shared `sub-gridpack-simd` crate deduplicating CLI and C99 FFI runtime dispatch with an explicit AVX2 8-lane `vpshufb` Recoil rANS decoder (`PROB_BITS = 10` & `12`, including fused `f32` dequantization)
- Compact `#[inline(never)]` AVX2+FMA+BMI1+BMI2 STZ leaf kernels cutting L1i instruction bloat by ~10× vs. `v0.3.0` (`total_zmm == 0`)
- Adaptive `PROB_BITS = 10` (4 KiB L1d LUT for streams `<= 16_384` symbols) / `PROB_BITS = 12` (16 KiB LUT for larger streams) in `SGP1` format version `4`
- Caller output-buffer reuse APIs (`decode_frame_into` / `decode_roi_into`, plus C99 `sub_gridpack_decode_f32_into`) avoiding per-call output-buffer allocations and page faults on reuse, alongside parallel tile scatter without per-tile sample copies

Representative `sub-gridpack measure --check-gates` results (`v0.4.0`, portable `x86_64` release build with runtime `x86_64-avx2-fma-bmi2` dispatch, 16-core Zen 4, `eb = 0.001 m`):

| Workload | Ratio vs. Raw | Ratio vs. `zstd -19` | L1 Prefix | Decode Scalar (fresh / `into`) | Decode Parallel (fresh / `into`) |
|----------|--------------:|---------------------:|----------:|-------------------------------:|---------------------------------:|
| `dem_1024x1024` (`t=128`) | `13.66×` | `11.31×` | `9.03%` | `1954` / `1942 MB/s` | `6617` / `12,601–17,857 MB/s` |
| `dem_2048x2048` (`t=128`) | `13.62×` | `11.24×` | `9.03%` | `1930` / `1948 MB/s` | `8472` / `22,871–24,136 MB/s` |
| `dem_2048x2048_t256` (`t=256`) | `15.73×` | `12.97×` | `8.11%` | `2194` / `2239 MB/s` | `8176` / `19,777 MB/s` |
| `flood_series` (`512×512×10` `I+P`) | `101.26×` | `21.29×` | — | `4.16 ms` (last frame) | `0.55 ms` (`into`, last frame) |

- Random-access `256×256` ROI on `dem_2048x2048` (`t=128`): `0.274 ms` scalar (`31.7×` vs. full-frame), `0.124 ms` parallel (`15.9×` vs. full-frame), bit-identical to full-frame crop.
- Recoil 16-split overhead on a 1 MiB residual stream: `0.2185%` (`<= 0.25%` gate), bit-exact across 4 workers.

## C99 FFI (`libsub_gridpack`)

Build the shared and static libraries:

```bash
cargo build --release -p sub-gridpack-ffi
```

Link against `libsub_gridpack` via `pkg-config`:

```bash
cc -std=c99 -Wall -Wextra -Werror -pedantic my_app.c $(pkg-config --cflags --libs sub-gridpack) -o my_app
```

All FFI entry points (`sub_gridpack_encode_f32`, `sub_gridpack_decode_f32`, `sub_gridpack_decode_f32_into`, `sub_gridpack_decode_roi_f32`, `sub_gridpack_header_info`, `sub_gridpack_free`, `sub_gridpack_error`, `sub_gridpack_error_code`) are panic-safe (`catch_unwind`). Release heap buffers returned by the library with `sub_gridpack_free`. See `packaging/smoke_c_ffi.c` for a complete C99 round-trip example.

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
