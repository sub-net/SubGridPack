# SubGridPack

**SubGridPack** is a pure-Rust `#![no_std]` + `alloc` error-bounded codec for 2D scientific rasters and terrain elevation fields with progressive tiled decode for native SIMD and WebAssembly targets.

- **Canonical repository:** <https://git.exil.es/algo/SubGridPack>

## Overview

Scientific grids, digital elevation models (DEMs), and gridded physical fields are typically stored as dense 32-bit or 64-bit floating-point arrays that are expensive to store and stream to browsers or edge devices. SubGridPack combines:

- **Tiled 2D spatial prediction and multiresolution transforms** to exploit local smoothness while enabling independent tile access.
- **Explicit error-bounded quantization** (absolute and relative error tolerances) so callers control maximum reconstruction error per sample.
- **Progressive decode** from coarse overview levels to full-resolution tiles without decompressing the entire raster.
- **SIMD and WASM-friendly decode kernels** built on a zero-C `#![no_std]` + `alloc` core.

## Target Crate Structure

- **`sub-gridpack-core`** (`sub_gridpack_core`): `#![no_std]` + `alloc` codec core implementing tiled 2D encoding, error-bounded quantization, progressive multiresolution decode, and portable SIMD kernels.
- **`sub-gridpack-cli`** (`sub-gridpack`): command-line tool for encoding, decoding, inspection, error-bound verification, and benchmarking.
- **`sub-gridpack-ffi`** (`libsub_gridpack`): panic-safe C99 FFI (`cdylib` + `staticlib` + `rlib`) with C header and `pkg-config` metadata.
- **`sub-gridpack-wasm`** (`sub_gridpack_wasm`): `wasm-bindgen` progressive tiled decoder and encoder backed by the `#![no_std]` core.

## Status

Initial repository bootstrap. Codec specification and crate implementation are in progress.

## License

MIT — see [LICENSE](LICENSE).
