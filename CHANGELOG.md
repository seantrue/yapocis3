# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `yapocis.lib.colorspace.ColorSpace` and the `colorspace` interface: HLS, CIE L\*a\*b\*, CIE L\*u\*v\* and YCrCb to and from sRGB-encoded RGB, on separate planes or interleaved images, and the sRGB transfer curve (`srgb_decode`, `srgb_encode`), on every backend. Lab and Luv use colormath's `srgb_d65` matrix and the CIE's exact constants; HLS hue is in turns, running the standard way round the wheel

### Changed

- Graphics: `lines`, `triangles` and `mesh_triangles` (`Graphics1`, `Graphics4`, and the `KernelDraw` display lists) draw from 64 shapes over a screen-tile index (`yapocis.lib.kernel_tiling`), so each pixel loops over only the shapes whose box reaches its 16-pixel tile, and in chunks of 16,384 shapes a dispatch, the image staying on the device between chunks. The `_tiled` kernels (and their `_res` aliases) are the plain kernels' source with only the loop header changed, derived at render time by Mako block filters; every pixel meets the same shapes in the same order, so the pixels are unchanged, bit for bit (tested on OpenCL, Metal and numbax; numbax already draws per shape and ignores the index). A Pointillism painting's 394,448 triangles on a 2436×2424 picture: 12.4 s → 0.48 s on OpenCL, 13.3 s → 0.46 s on Metal (M4 Max).
- Graphics: the OpenCL, Metal and CUDA `lines`, `triangles` and `mesh_triangles` kernels skip a shape when the pixel is outside its bounding box, widened by its reach. No other pixel changes; on 10,000 small shapes they run 1.4-3.8x faster on Metal and OpenCL (M4 Max), and triangles 1.4-3.6x faster on CUDA (RTX 3080), where lines gain nothing.
- The default backend on a machine whose only OpenCL device is PoCL's (OpenCL on the CPU): with `YAPOCIS_BACKEND` unset, yapocis now uses `rustcpu` there when the `yapocis_rs` package is installed, otherwise `numbax`, where it used PoCL. `YAPOCIS_BACKEND=ocl`, or `YAPOCIS_DEVICE` naming the device, still selects PoCL. Beside another OpenCL device, PoCL is no longer the default device (it could win over a vendor's CPU runtime).

### Fixed

- `yapocis-tools devices` reports a missing OpenCL platform on standard error without a traceback. The exit status remains 1 (#108).
- Interface types `float2` and `float4` work: a `(..., 2)` or `(..., 4)` float32 array in Python, one vector per element in the kernel, on OpenCL, Metal, CUDA and numbax. `float4` used to fail at call time (`module 'numpy' has no attribute 'float4'`), and `float2` did not parse. Sizes (`size_of` and the other dimension hints), `out_like` shapes and the default dispatch count vectors. `float3` is no longer documented: OpenCL and Metal store it in 16 bytes, CUDA in 12. The bundle records each vector parameter's `lanes` (left out when 1, so existing bundles are unchanged), which yapocis-rs reads from `0e66266` (its #38) on. Vector arrays can't be `resident`.
- `get_backends()` and `get_test_backends()` listed OpenCL, Metal or CUDA whenever its Python package imported, so on a machine with pyopencl but no OpenCL driver the `[ocl]` test cases failed with `PLATFORM_NOT_FOUND_KHR` instead of being left out. A GPU backend is now listed only when it has a device; choosing one that has none (`YAPOCIS_BACKEND=ocl`) says it is not available (#119).
- Graphics: the OpenCL, Metal and CUDA `triangles` kernels (`Graphics1`, `Graphics4`) drew a zero-area triangle (collinear corners, or two equal corners) as a line across the whole image; they now draw nothing, as numbax and `mesh_triangles` already did.
- 3-D simplex noise on NVIDIA OpenCL was a different field from every other backend's (off by up to 0.19): NVIDIA's compiler mis-indexes a `constant float3` array. The gradient table is now `float4`. Other backends' output is unchanged.
- FFTs of sizes that take the direct DFT path (above 256 samples in a batch, or any size the radix-2 path does not take) were off by up to 0.12 on values near 500, differently on each device: the angle was a float32 product that reached thousands of radians. It is now reduced exactly in integers, and every backend is within 0.0004 of float64. Spectrograms with windows above 256 samples change by up to 0.05.
- The CUDA `filterImage3` kernel read 12 bytes a pixel where OpenCL and Metal read 16, so one buffer gave different results there. It now reads 16. `Anisodiff` never called it (it pads to four planes), so its results are unchanged.
- `show_array` failed with `OSError: cannot write mode I as PNG` for 32-bit integer arrays under Pillow 13, which 1.2.0 requires: Pillow 13 refuses to save mode "I" as PNG where 12.x silently clipped it to 16 bits. The image is now converted to "I;16" before saving, the same clipped PNG as before.

## [1.2.0] - 2026-11-12

### Added

- CI: GitHub Actions runs the test suite on yapocis-rs's CPU backend (`rustcpu`) on Linux with Python 3.13, building the `yapocis_rs` wheel from a pinned yapocis-rs commit ; OpenCL tests skip when no OpenCL platform exists (#102)

### Changed

- Dependencies: pymetallic 0.2.3 → 0.3.1 in `uv.lock`. yapocis still writes Metal buffers with the synchronous `Buffer.from_numpy`, not 0.3's async blit writes (#90)
- Python 3.11 or later is required; Python 3.10 users stay on yapocis 1.1.0 (#87)
- The published Pillow floor is `Pillow>=13.0.0`, the first release outside all 41 Pillow security advisories (#87)
- Dependencies: Pillow 13.0.0, starlette 1.10.0, filelock 4.2.10, wheel 0.48.0, pytest 9.2.0, idna 3.20, requests 2.34.2, fonttools 4.68.0 and Pygments 2.21.0 in `uv.lock`, which closes all 56 Dependabot alerts (#87)
- Dependencies: pytest-benchmark 5.1.0 → 5.3.1 (which replaces py-cpuinfo with py-cpuinfo2) in `uv.lock`, because pytest 9 removed `Node._nodeid`, which 5.1.0 reads (#87)
- A device buffer is released at the next device-manager call after its array dies; `purge()` is no longer needed to free memory, and is kept. Async calls hold the buffers they used until `wait_all()`. `KernelManager.purge()` now waits for pending async work first (#100)
- `DeviceManager.arrays` and `DeviceManager.buffers` are now read-only views of one internal table. Reading them works as before; writing to them raises. `stats()` reports a new `released` count of buffers freed without a purge, and `purged` counts only explicit purges (#100)

### Fixed

- Docs: the `trace_segments` and `trace_regions` docstrings and the truetrace library page had the iso direction backwards. A positive iso moves the contour inward, into the mask, and a negative one outward; the code is unchanged (#81)
- Metal: non-C-contiguous arrays (strided views, Fortran order, transposes) as kernel arguments. The device manager registered the buffer under a temporary contiguous copy, so strided inputs leaked their buffers until a purge, and strided `out` and `inout` arguments, and F-ordered inputs with an `out_like` result, failed with "not in yapocis management". It now registers under the caller's array (#89)
- Tests: #89's `test_strided_in_leaves_no_orphan_buffer` failed in full-suite runs, counting buffers that earlier tests had left as leaks. Its fixture purged the Metal device manager before `gc.collect()`, so arrays that earlier tests had left in reference cycles died after the purge; it now collects first. No library change
- `Convolve1D`'s `<name>_fast` kernels on OpenCL, Metal and CUDA gave partial output: each work item left `len(conv)` of its `chunk` outputs unwritten (all of them when `chunk <= len(conv)`), and the rest were computed from the wrong samples (OpenCL, CUDA) or a racy threadgroup buffer (Metal). Each work item now computes its `chunk` outputs exactly as `<name>` does, for any global size of at least `ceil(len(a) / chunk)`; a `chunk` below 1 counts as 1. rustcpu gets the same fix with a `yapocis_rs` wheel built from yapocis-rs `556ef5c` (PR #23) or later (#80)
- Kernels no longer keep their last call's arguments, and async calls no longer keep their `out_like` and `inout` arrays until the kernel's next call (#100)
- CUDA: `close()` left the device manager holding arrays strongly, so their buffers were never purged (#100)

### Known issues

- `yapocis-report`, `yapocis-imagewatcher` and `yapocis-performance` fail after a plain `pip install yapocis`: they need duckdb, pygame and watchdog, or matplotlib and seaborn, which are only in the `dev` extras. 1.1.0 was the same. To be fixed in 1.2.1 (#107)
- `yapocis-tools devices` raises `LogicError` (`PLATFORM_NOT_FOUND_KHR`) on a machine with no OpenCL platform (#108)
- On Apple M4, GPU results can still differ from run to run when several processes use the GPU at once (#88, as in 1.1.0)

## [1.1.0] - 2026-11-11

Backfilled on 2026-11-11 from the history since 1.0.0 (19 pull requests, #51 to #79; four direct commits on main, `cca8f8a`, `a42bfab`, `80884c3` and `6a90822`; and the `2c7c9b5` merge of main into dev).

### Added

- The `rustcpu` backend: `YAPOCIS_BACKEND=rustcpu` runs yapocis-rs's CPU ports of the OpenCL kernels from Python through the `yapocis_rs` wheel, with one device, `cpu`, and `make test-rustcpu`. Without the wheel the backend is simply unavailable; an explicit `backend="rustcpu"` raises an `ImportError` naming the wheel. Interfaces without a CPU port fail to load with "has no CPU port" (#77)
- `yapocis-tools bundle`: renders every interface for OpenCL, Metal and CUDA without a device and writes `manifest.json` and the sources, for the Rust port (yapocis-rs), with derivation (`--fixtures`), kernel parity (`--parity`) and library parity (`--parity-lib`) fixtures (#54)
- `yapocis-tools bundle --host-fixtures`: numpy results for yapocis-rs's npexact to replay bit for bit (elementwise, extrema, order, fft and complex64 multiply sections), and `bundle --project-only` (`cca8f8a`, #72, #74)
- truetrace: `trace_mask`, and `trace_regions` and `regions_svg`, which return the traced shapes and write them as vector SVG, as polygons or cubics (`cca8f8a`, #68)
- Parity fixtures: `regions_svg` documents in the truetrace cases (#69); `extent_freetype` cases, and the HSI plane kernels at their real shape (#71)
- `gaussian_ladder`: the convolvesep weight ladder for the default `GaussianWeights` as float64 literals, so every host computes the same weights (`cca8f8a`)
- `corgi_rgba.png`, an RGBA test image (#53)

### Changed

- truetrace fills traced regions with an even-odd scanline fill (`fill_polygons`, `fill_regions`) in place of earcut and the graphics kernel, and chains segment endpoints exactly (`cca8f8a`)
- numbax: project `convolve.py` and `convolvesep.py` overrides no longer apply to the `convolve` and `convolvesep` interfaces, whose kernels are built from the context (#64)
- The simplex `tileable` docs say what it does: it wraps the gradient lattice with a period of `max(1, int(N / frequency))` cells; the output is not seamless along x or y (#65; seamless tiling is #83)
- Dependencies: Dependabot's eight bumps as one lock update (#79)
- Docs: the 1.0 history page, the missing FFT images, and a xelatex PDF with a makeindex index (#51, #52)

### Fixed

- FFT gave wrong results wherever a work-group does not run in lockstep. Two work-items ran each radix-2 butterfly, racing on shared memory. This fixes the 1.0.0 known issue (OpenCL FFT on the Tesla P40) and CPU OpenCL (PoCL); now one work-item runs each butterfly, on every backend
- FFT used the radix-2 path for sizes that are not a power of two when the work-group happened to equal the size (PoCL picks a 1000-wide group for n = 1000); those sizes now take the DFT path
- `rgb2hsi3` and `hsi2rgb3` called without `global_size` launched one work-item per float instead of per pixel, and wrote past the output buffer; the interface now declares a per-pixel `dispatch_size`
- `dispatch_size` expressions resolve every dimension reference, not only the first (`dim_0_of rgb * dim_1_of rgb`)
- OpenCL `window` and `power_spectrum` no longer call `get_global_size()`, which PoCL 7.2 on Windows cannot link in programs built with `-cl-opt-disable`
- Text files are read and written as UTF-8 on every platform. On Windows the default encoding (cp1252) made `yapocis-tools bundle` fail on kernel sources with non-ASCII characters (`∂`), and the bundle, fixture and parity writers now also write `\n` line endings, so an export is byte-identical on Windows, Linux and macOS
- numbax: a second `Convolve1D` (or convolvesep set) with the same name ran the first one's weights; a kernel named like a module global (`np`) broke `convolve.py`; threads building same-name kernels raced (#64)
- rustcpu: kernels whose weights differed past the 8th decimal place, in the middle of an array over 1000 elements, or under a lowered `np.set_printoptions` precision shared one cached program
- `xyz2xyY` of black (X + Y + Z == 0) gives x = y = 0 on OpenCL, Metal, CUDA and numbax, instead of NaN on the GPUs and an epsilon-shifted value on numbax (#66)
- rustcpu: `xyz2xyY` of black gives x = y = 0 with a `yapocis_rs` wheel built from yapocis-rs `9ebcac9` or later (yapocis-rs #22); the temporary rustcpu xfail on the #66 tests is removed (#66)
- numbax `xyY2xyz` with y == 0 gives (0, 0, 0), as the other backends do, instead of about 1.5e19
- numbax truetrace: the jump-flood kernels were stubs, so `iso` had no effect on numbax; they are now a port of the OpenCL jump flood (#67)
- truetrace on CUDA: every traced shape was transposed (`a42bfab`)
- truetrace: an `iso` above 0.5 fused the two outlines of 1 px strokes into black wedges (`cca8f8a`)
- Metal truetrace: `marching_squares` used a lambda, which older Metal SDKs reject (#63)
- `write_svg_regions` with `curve="cubic"` overwrote each outer ring with its polygon, and with `curve="none"` raised `UnboundLocalError` (#70)
- The device kernels and the numba port agree: histogram bins with a non-zero `low`, Mandelbrot's first escape, the numba simplex hash (32-bit, as on the devices) and its non-square layout, and the numba stretch's clamp (#75)
- CUDA `simplex2d` gave the other backends' field transposed (#76)
- Tests: `YAPOCIS_BACKEND` set by one test leaked into later ones, so unparametrized tests ran on the last backend set (#82)

### Known issues

- On Apple M4, GPU results can differ from run to run when several processes use the GPU at once, on OpenCL and on Metal, in sync and in async mode. With 4 processes at once, ResNet50 outputs diverged (in the release gate, 57 of 1000 outputs were off by up to 0.0217); one process on a quiet GPU gave no divergence. Whether the cause is yapocis or Apple's GPU stack under multi-process load is still open. `test_resnet50_resident_async_vs_sync` can fail while other GPU work is running (#88)

## [1.0.0] - 2026-10-17

### Changed

- **Breaking:** the graphics API uses one coordinate convention, x = column and y = row, for shapes and `Graphics4` compositing on every backend, matching text and the docs. Code that swapped coordinates per backend should drop the swap.
- **Breaking:** `histeq` moved from `yapocis.lib.channels` to the `Imageops` class (`Imageops().histeq(...)`)
- `YAPOCIS_BACKEND` accepts the same aliases as `get_manager()`: `numba`, `opencl`, `metallic` and `mtl`
- `core.get_manager(backend)` and `load_program(..., backend=...)` honour the backend argument instead of always using `YAPOCIS_BACKEND`
- Kernel, interface and asset search order is `$YAPOCIS_PROJECT`, then the current directory, then the package, as documented, so a project can override a built-in kernel
- pymetallic is installed by default on macOS, so the Metal backend works after `pip install yapocis`
- `split_channels` returns a tuple, as annotated
- Compiled Mako modules are keyed by template content, so an edited template is never served from a stale cache
- Built-in Numba kernels load by package name; existing Numba caches still load

### Added

- Extension projects: multi-directory kernel and template search through `YAPOCIS_PROJECT`, and a scaffold command for new projects
- `Imageops` methods `histmatch`, `clamp_pixels`, `stretch` and `binarize`
- `.pyi` stub generation for interfaces (`--stubs`, `--write-lib`)
- FP16 image I/O: `imread(..., dtype=np.float16)` converts in slabs, at about a quarter of the peak memory; `byte_scale` and `array_to_image` accept float16
- `yapocis-cuda-cards`: per-card CUDA benchmark across GPUs and CUDA toolkits
- `canonical_backend()` and `BACKEND_ALIASES` in `yapocis.core`
- `src/yapocis/images/CREDITS.md` records where each demo image came from

### Fixed

- Colour-space transform matrices were applied transposed on every backend. `xyz2xyY` returned Z instead of Y as its third channel, and `xyY2xyz` swapped its Y and Z outputs.
- CUDA: shared helper functions were defined twice, so the HSI kernel failed to compile and left the CUDA context unusable
- CUDA: bounds guards for out-of-range threads, plus blending and multi-GPU fixes
- CUDA: the gradient angle was computed with swapped axes, mirroring the other backends' angle across the diagonal
- `Anisodiff.anisodiff_n(img, n)` ran n-1 iterations; RGB anisotropic diffusion returned garbage on CUDA and was wrong on OpenCL and Metal
- Zero-length lines were skipped on Metal, OpenCL and CUDA; they are now drawn as dots, as on Numba
- The Numba gradient fallback (used without numba) used one-sided differences, giving half-strength gradients and wrong angles
- `imwrite` was broken for every dtype; it now saves [0, 1] data, mapping NaN to 0 and clipping out-of-range values
- `ctype_to_nptype` maps `f16` to float16
- `yapocis-cuda-cards --help` gave the wrong separator for cards in `--matrix` (`+`, not `,`)
- `yapocis-doctest --help` examples pointed at a `newdocs/` directory that doesn't exist

### Documentation

- README examples rewritten so they run on every backend. The broken code fence is fixed, CUDA is correctly described as PyCUDA, and links are absolute so they work on PyPI.
- Fixed `get_backends` imports on five pages, the `channels` examples, and references to APIs that don't exist (`yapocis.assets.add_asset_path`, `parse_interface_file`, `yapocis.numba`)
- Documented `yapocis-cuda-cards` and the real `yapocis-doctest` options
- Read the Docs builds on Python 3.13 and installs the package, so the API pages have content. The docs build with no Sphinx warnings.
- Corrected the Perona–Malik attribution in the anisodiff kernels (Pietro Perona and Jitendra Malik, 1990)

### Licensing

- The 13 classifier demo photos are replaced with CC0 images
- `lib/typeset.py` carries freetype-py's BSD notice
- Copyright is "Sean D. True and Swapwizard LLC", 2011–2026

### Build

- The `dev` extra includes the docs tooling; twine 7 is required for publishing (it accepts Metadata-Version 2.5)
- `make test-smoke` runs the smoke-marked tests; stale Makefile targets fixed

### Known issues

- OpenCL FFT gives wrong results on the NVIDIA Tesla P40 (Pascal). All 8 OpenCL tests in `tests/lib/fft` fail there: 127 of 128 output values are wrong. The same tests pass with CUDA on the P40 and with OpenCL on an RTX 3080. The bug predates 1.0.0: it reproduces on the P40 at `8b049af`. Until it is fixed, use the CUDA backend for FFT on Pascal-generation cards. Other Pascal cards are untested.

## [0.3.8] - 2025-12-03

### Documentation

- Complete documentation rewrite with executable examples
- Add `yapocis-doctest` for validating documentation examples
- Update AI.md with documentation rewrite contribution

### Added

- Tests for `median3x3`

## [0.3.7] - 2025-12-01

### Added

- Add multi-backend CNN kernel support with dispatch traits
- Add multiscale zero-crossing benchmark and improve median performance
- Add unified yapocis-performance tool for async benchmarking
- Add model download command to yapocis-tools
- Add graphics4 performance benchmark to yapocis-performance
- Add async_write support with three-level resolution across all backends
- Add anti-aliasing support for line primitives
- Complete anti-aliasing support for all graphics primitives
- Add CNN dimension specifiers and fix coordinate handling
- Add Simplex noise generation (2D/3D) across all backends

### Documentation

- Add Cython optimization analysis and results

### Fixed

- Correct dimension ordering in OpenCL stride-2 convolution kernels
- Suppress CUDA warning #177 for unreferenced functions
- Suppress CUDA warning #68 for integer sign conversions
- Suppress CUDA warning #550 for unused variables
- Correct bounds checking in CUDA convolvesep kernels
- Correct bounds checking in Metal and OpenCL convolvesep kernels
- Correct coordinate calculation in CUDA ZCS kernels
- Matplotlib backend coordinate system and DPI handling
- Add line width support to matplotlib backend
- Add antialiasing helper functions for CUDA graphics kernels
- Resolve CUDA context stack cleanup error and pytest deprecation warning
- Matplotlib backend - dashed lines, image orientation, and rendering
- Correct alpha blending in graphics4 kernels
- *(numbax)* Correct composite function bounds checking for text rendering

### Miscellaneous Tasks

- Remove standalone model download scripts
- Bump version to 0.3.7

### Refactored

- Extract identical kernel methods to KernelBase (Phase 1)
- Unify dimension handlers with _package_dimension hook (Phase 2)
- Phase 3 - template method pattern for kernel execution

### Testing

- Add comprehensive async modes validation and performance tests
- Parametrize compute tests by backend
- Parametrize processing tests by backend using monkeypatch
- Convert backend parameterized tests to use monkeypatch fixture

## [0.3.6] - 2025-10-31

### Miscellaneous Tasks

- Bump version to 0.3.6

## [0.3.5] - 2025-10-31

### Miscellaneous Tasks

- Bump version to 0.3.5

## [0.3.4] - 2025-10-31

### Miscellaneous Tasks

- Bump version to 0.3.4

## [0.3.3] - 2025-10-31

### Added

- Modernize package infrastructure with hatchling and enhanced tooling
- Add automated changelog generation with git-cliff
- Fix CUDA backend kernel compilation and backend isolation
- Add argparse to yapocis-imagewatcher with --queue option
- Add comprehensive library performance tests with device tracking
- Enhance performance reports with device info and millisecond timing
- Add ABC classes for BufferManager and DeviceManager
- Add performance marker to skip slow tests by default
- Add Metal kernel packages and enhanced performance reporting
- Add kernel package support to high-level library classes
- Add CUDA kernel packages for zero-overhead GPU calls
- Implement yapocis-package code generator for kernel packages
- Add kernel package support to all library classes
- Add unified yapocis-tools CLI
- Add convolves interface with 58 signal processing kernels
- Add complete FFT implementation with high-level library API
- Add complete audio processing pipeline with GPU-accelerated FFT and VAD
- Add VGG16 neural network support with Metal and OpenCL backends
- Add ResNet50 support and fix critical CNN kernel dispatch bugs
- Add asynchronous kernel execution support across all backends
- Add async API compatibility to Numba backend
- Add async execution support to image processing pipelines
- Optimize VGG16Resident with pre-written weights for 3x speedup
- Add ResNet50Resident with pre-written weights optimization

### Documentation

- Update README, CONTRIBUTORS, and AI contribution tracking
- Rewrite README with current goals and HISTORY reference
- Update AI.md with recent bug fixes
- Document compiled kernel packages in CLAUDE.md
- Document path discovery for src layout compatibility
- Add RetinaNet example with torchvision comparison and performance analysis

### Fixed

- Let cuda be an install target
- CUDA backend row-major addressing and truetrace kernel port
- Remove duplicate URL keys in pyproject.toml
- Update repository URLs from yapocis to yapocis3
- Prevent YAPOCIS_DEVICE environment pollution between tests
- Re-enable CUDA device manager caching to prevent context invalidation
- Handle alpha channel in HSI color space conversion kernels
- Use 2D coordinate bounds for separable convolution margins
- Remove CUDA context cleanup to prevent resource access errors
- Implement CUDA resource management to prevent buffer leaks
- Implement fft1d_batch for Numbax backend to fix test failures
- Resolve FFT kernel compilation and runtime errors across all backends
- Resolve FFT kernel compilation and runtime errors across all backends

### Miscellaneous Tasks

- Update CHANGELOG with latest commits
- Restore code_cache/README.md
- Bump version to 0.3.3

### Performance

- Add kernel instance caching to OpenCL kernel manager

### Refactored

- Rename YAPOCIS_ENGINE to YAPOCIS_DEVICE and enhance backend listing
- Migrate scripts to yapocis.scripts with CLI entry points
- Relocate infer_wh_from_args and enhance core API
- Modernize type annotations to Python 3.9+ native types
- Simplify CLI script names for better usability
- Extract common KernelManager functionality into base class
- Consolidate OpenCL managers using DeviceManagerBase ABC
- Consolidate Metal and CUDA managers using DeviceManagerBase ABC
- Centralize data directory path discovery
- Implement YAML-based context generators and backend demo
- Consolidate kernel directories under unified src/yapocis/kernels/ structure
- Remove deprecated backend-specific kernel directories
- [**breaking**] Remove kernelpack infrastructure for simplified codebase

### Testing

- Add comprehensive tests for operators interface
- Enumerate and test all available devices for each backend

## [0.3.1] - 2025-10-05

### Added

- Add enhanced test infrastructure from main branch
- Complete SDFPath and Mandelbrot kernel support
- Enhance StopWatcher with context manager checkpoints and auto-logging
- Add comprehensive performance tracking system
- Enhance performance tracking for reproducibility

### Documentation

- Remove legacy requirements.txt files and update installation instructions

### Fixed

- Complete numba HSI backend and validation framework test
- Normalize npz filename to lowercase in imagewatcher
- Resolve validation promotion filename mismatch
- Prevent environment variable leakage between tests

### Refactored

- Standardize StopWatcher pattern and enable validation framework
- Migrate performance tracking from JSON to DuckDB
- Standardize StopWatcher pattern in test_graphics4.py
- Extend StopWatcher pattern to kerneldraw tests
- Complete StopWatcher pattern audit and refactoring
- Centralize random test data generation with reproducible seeding
- Complete StopWatcher pattern refactoring across remaining test files

### Build

- Remove obsolete setup.py in favor of pyproject.toml

<!-- generated by git-cliff -->
