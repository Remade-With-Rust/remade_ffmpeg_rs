# NVENC ABI census (brick B0 of `nvenc-enc.md`)

Status: done, 2026-12-02; one CUDA struct added for brick B3 the same day. This is the list of everything `crates/rusty_nvenc/src/abi/`
defines by hand, with the numbers the C compiler reports for each.

The tables in sections 3 and 4 are the output of `tools/nvenc/census.py`, which reads the two
committed layout dumps (`crates/rusty_nvenc/src/abi/layout/*.in`). The build asserts the Rust
definitions against those same dumps, so this document cannot drift from the code.

## 1. Target

| | |
|---|---|
| NVENC API version | **12.1** (`NVENCAPI_MAJOR_VERSION` 12, `NVENCAPI_MINOR_VERSION` 1) |
| Header | `include/ffnvcodec/nvEncodeAPI.h` from FFmpeg's `nv-codec-headers` |
| Tag and commit | `n12.1.14.1`, commit `7c8e7fc751f803c672b42c37d9199c8a4f98b327` |
| Header SHA-256 | `ffd219487aba9f2318989eb62657aae2f7ee984dfea6d245f81ae4f29d21c153` |
| Header licence | MIT (text in the header; copyright 2010-2023 NVIDIA Corporation; recorded in `crates/rusty_nvenc/NOTICE.md`) |
| Minimum driver, Linux | **530.41.03** |
| Minimum driver, Windows | **531.61** |

Notes on the target:

- `nvEncodeAPI.h` is byte-identical at tags `n12.1.14.0` and `n12.1.14.1`; the later tag only
  adds CUDA loader entries. Either pins the same ABI.
- The minimum driver versions come from the `README` of `nv-codec-headers` at the 12.1 tags.
  They move with the API version from tag to tag, which is what makes them credible:
  12.0 needs 520.56.06 / 522.25, 12.1 needs 530.41.03 / 531.61, 12.2 needs 550.54.14 / 551.76
  (Linux / Windows). NVIDIA's own documentation pages for SDK 12.1 returned 404 when this was
  written, so the numbers were not checked against NVIDIA directly.
- A trap in that `README`: its first line says "Corresponds to Video Codec SDK version
  12.0.16" at every 12.x tag. Only the driver lines and the header's version macros are kept
  current. Trust the macros.
- Measured on the dev machine: driver 616.64 reports a maximum supported API version of
  **13.1**, so 12.1 is well inside what it accepts.

## 2. Two version encodings

Two different encodings of an API version cross the driver boundary. Mixing them up produces
a plausible number, not an error, so they are separate functions in the code
(`ApiVersion::from_driver` and `ApiVersion::to_client`).

| Written by | Encoding | 12.1 |
|---|---|---|
| The driver, from `NvEncodeAPIGetMaxSupportedVersion` | `(major << 4) \| minor` | `0xC1` |
| The client, in `apiVersion` and in every struct version (`NVENCAPI_VERSION`) | `major \| (minor << 24)` | `0x0100000C` |

A struct version is `NVENCAPI_VERSION | (revision << 16) | (0x7 << 28)`, and six of the seventeen
also set bit 31. In Rust every one is built from the single pair of API version constants by
that formula (`abi::struct_version`); only the per-struct revision number is stated, and it
is checked against the header's value.

## 3. Structs and unions defined in Rust

Sizes and alignments are in bytes, for x86-64. "Fields" counts named fields (members, for a
union). "Bitfields" counts C bitfields, which Rust stores as one `u32` per run. "Padding" is
the number of bytes no listed field covers: alignment gaps, not forgotten fields (a field
missing from the Rust definition changes the size, which is asserted).

| Name | Kind | Size | Align | Fields | Bitfields | Padding | Version constant |
|---|---|---:|---:|---:|---:|---:|---|
| `GUID` | struct | 16 | 4 | 4 | 0 | 0 | none |
| `NV_ENC_CAPS_PARAM` | struct | 256 | 4 | 3 | 0 | 0 | `0x7101000c` (rev 1) |
| `NV_ENC_CREATE_INPUT_BUFFER` | struct | 776 | 8 | 10 | 0 | 4 | `0x7101000c` (rev 1) |
| `NV_ENC_CREATE_BITSTREAM_BUFFER` | struct | 776 | 8 | 8 | 0 | 0 | `0x7101000c` (rev 1) |
| `NV_ENC_QP` | struct | 12 | 4 | 3 | 0 | 0 | none |
| `NV_ENC_RC_PARAMS` | struct | 128 | 4 | 26 | 15 | 0 | `0x7101000c` (rev 1) |
| `NV_ENC_CLOCK_TIMESTAMP_SET` | struct | 8 | 4 | 1 | 8 | 0 | none |
| `NV_ENC_TIME_CODE` | struct | 28 | 4 | 2 | 0 | 0 | none |
| `NV_ENC_CONFIG_H264_VUI_PARAMETERS` | struct | 112 | 4 | 17 | 0 | 0 | none |
| `NVENC_EXTERNAL_ME_HINT_COUNTS_PER_BLOCKTYPE` | struct | 16 | 4 | 1 | 6 | 0 | none |
| `NV_ENC_CONFIG_H264` | struct | 1792 | 8 | 27 | 23 | 0 | none |
| `NV_ENC_CONFIG_HEVC` | struct | 1560 | 8 | 22 | 18 | 0 | none |
| `NV_ENC_FILM_GRAIN_PARAMS_AV1` | struct | 156 | 4 | 16 | 12 | 0 | none |
| `NV_ENC_CONFIG_AV1` | struct | 1552 | 8 | 24 | 14 | 12 | none |
| `NV_ENC_CONFIG_H264_MEONLY` | struct | 1536 | 8 | 2 | 7 | 0 | none |
| `NV_ENC_CONFIG_HEVC_MEONLY` | struct | 1536 | 8 | 2 | 0 | 0 | none |
| `NV_ENC_CODEC_CONFIG` | union | 1792 | 8 | 6 | 0 | 0 | none |
| `NV_ENC_CONFIG` | struct | 3584 | 8 | 11 | 0 | 0 | `0xf108000c` (rev 8, bit 31) |
| `NV_ENC_INITIALIZE_PARAMS` | struct | 1808 | 8 | 23 | 10 | 8 | `0xf106000c` (rev 6, bit 31) |
| `NV_ENC_RECONFIGURE_PARAMS` | struct | 1824 | 8 | 2 | 3 | 8 | `0xf101000c` (rev 1, bit 31) |
| `NV_ENC_PRESET_CONFIG` | struct | 5128 | 8 | 4 | 0 | 8 | `0xf104000c` (rev 4, bit 31) |
| `NV_ENC_PIC_PARAMS_MVC` | struct | 128 | 8 | 6 | 0 | 0 | `0x7101000c` (rev 1) |
| `NV_ENC_PIC_PARAMS_H264_EXT` | union | 128 | 8 | 2 | 0 | 0 | none |
| `NV_ENC_SEI_PAYLOAD` | struct | 16 | 8 | 3 | 0 | 0 | none |
| `NV_ENC_PIC_PARAMS_H264` | struct | 1536 | 8 | 20 | 5 | 0 | none |
| `NV_ENC_PIC_PARAMS_HEVC` | struct | 1536 | 8 | 17 | 5 | 4 | none |
| `NV_ENC_PIC_PARAMS_AV1` | struct | 1552 | 8 | 14 | 11 | 8 | none |
| `NV_ENC_CODEC_PIC_PARAMS` | union | 1552 | 8 | 4 | 0 | 0 | none |
| `NV_ENC_PIC_PARAMS` | struct | 3360 | 8 | 30 | 0 | 8 | `0xf106000c` (rev 6, bit 31) |
| `NV_ENC_LOCK_BITSTREAM` | struct | 1552 | 8 | 28 | 4 | 8 | `0xf101000c` (rev 1, bit 31) |
| `NV_ENC_LOCK_INPUT_BUFFER` | struct | 1544 | 8 | 6 | 2 | 0 | `0x7101000c` (rev 1) |
| `NV_ENC_MAP_INPUT_RESOURCE` | struct | 1544 | 8 | 8 | 0 | 0 | `0x7104000c` (rev 4) |
| `NV_ENC_REGISTER_RESOURCE` | struct | 1536 | 8 | 14 | 0 | 4 | `0x7104000c` (rev 4) |
| `NV_ENC_SEQUENCE_PARAM_PAYLOAD` | struct | 1544 | 8 | 8 | 0 | 0 | `0x7101000c` (rev 1) |
| `NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS` | struct | 1552 | 8 | 7 | 0 | 0 | `0x7101000c` (rev 1) |
| `NV_ENCODE_API_FUNCTION_LIST` | struct | 2552 | 8 | 46 | 0 | 0 | `0x7102000c` (rev 2) |
| `CUDA_MEMCPY2D` | struct | 128 | 8 | 16 | 0 | 8 | none |

Totals: **37** types (34 structs, 3 unions), 443 fields, 143 bitfields, 17 struct version
constants. 36 of the types are NVENC's; the last row is CUDA's.

`CUDA_MEMCPY2D` is not in `nvEncodeAPI.h`. It is the one struct `rusty_nvenc` passes to the
CUDA driver library (`cuMemcpy2D`, the frame upload of brick B3), and it comes from
`dynlink_cuda.h` of the same pinned `nv-codec-headers` checkout (SHA-256
`d8cfab3f51c765ef93772d37fe50c2c71d39d88c9ff878daf1a15a82f650adf1`, checked by both dump
scripts). The dump also records the width of `CUdeviceptr` (8 bytes) and the three
`CU_MEMORYTYPE_*` values. Every other CUDA call passes scalars and pointers to scalars.

What each group is for:

- **Open a session:** `NV_ENCODE_API_FUNCTION_LIST`, `NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS`.
- **Capability queries:** `GUID`, `NV_ENC_CAPS_PARAM`.
- **Presets and configuration:** `NV_ENC_PRESET_CONFIG`, `NV_ENC_CONFIG`, `NV_ENC_RC_PARAMS`,
  `NV_ENC_QP`, `NV_ENC_CODEC_CONFIG` and its members `NV_ENC_CONFIG_H264`,
  `NV_ENC_CONFIG_HEVC`, `NV_ENC_CONFIG_AV1` (plus the two motion-estimation-only members,
  defined only so the union has every member the header gives it),
  `NV_ENC_CONFIG_H264_VUI_PARAMETERS` (shared with HEVC), `NV_ENC_FILM_GRAIN_PARAMS_AV1`.
- **Initialize and reconfigure:** `NV_ENC_INITIALIZE_PARAMS`, `NV_ENC_RECONFIGURE_PARAMS`,
  `NVENC_EXTERNAL_ME_HINT_COUNTS_PER_BLOCKTYPE` (embedded by value).
- **Frame upload (CUDA):** `CUDA_MEMCPY2D`.
- **Buffers and resources:** `NV_ENC_CREATE_BITSTREAM_BUFFER`, `NV_ENC_REGISTER_RESOURCE`,
  `NV_ENC_MAP_INPUT_RESOURCE`, and the system-memory input path `NV_ENC_CREATE_INPUT_BUFFER`,
  `NV_ENC_LOCK_INPUT_BUFFER`.
- **Encode a picture:** `NV_ENC_PIC_PARAMS`, `NV_ENC_CODEC_PIC_PARAMS` and its members
  `NV_ENC_PIC_PARAMS_H264`, `NV_ENC_PIC_PARAMS_HEVC`, `NV_ENC_PIC_PARAMS_AV1`,
  `NV_ENC_PIC_PARAMS_H264_EXT`, `NV_ENC_PIC_PARAMS_MVC`, `NV_ENC_SEI_PAYLOAD`,
  `NV_ENC_TIME_CODE`, `NV_ENC_CLOCK_TIMESTAMP_SET`.
- **Read the bitstream:** `NV_ENC_LOCK_BITSTREAM`, `NV_ENC_SEQUENCE_PARAM_PAYLOAD`.
- **Destroy:** takes handles only, no struct.

## 4. Structs left for later bricks

In the header, not needed by the first release, and not defined in Rust yet. Bricks B3 to B5
(device memory, capabilities, first H.264 frames) needed none of them: every struct those
bricks pass to the encode driver was already in section 3. The function
table and two parameter structs refer to some of them through pointers; those pointers are
untyped (`*mut c_void`) until the struct is defined. Their sizes are recorded so the census
covers the whole header.

| Deferred struct | Size | Align |
|---|---:|---:|
| `NVENC_RECT` | 16 | 4 |
| `NV_ENC_RESTORE_ENCODER_STATE_PARAMS` | 800 | 8 |
| `NV_ENC_OUTPUT_STATS_BLOCK` | 64 | 4 |
| `NV_ENC_OUTPUT_STATS_ROW` | 64 | 4 |
| `NV_ENC_ENCODE_OUT_PARAMS` | 256 | 4 |
| `NV_ENC_LOOKAHEAD_PIC_PARAMS` | 792 | 8 |
| `NV_ENC_MVECTOR` | 4 | 2 |
| `NV_ENC_H264_MV_DATA` | 24 | 4 |
| `NV_ENC_HEVC_MV_DATA` | 20 | 2 |
| `NV_ENC_CREATE_MV_BUFFER` | 1544 | 8 |
| `NVENC_EXTERNAL_ME_HINT` | 4 | 4 |
| `NVENC_EXTERNAL_ME_SB_HINT` | 6 | 2 |
| `NV_ENC_MEONLY_PARAMS` | 1552 | 8 |
| `NV_ENC_INPUT_RESOURCE_OPENGL_TEX` | 8 | 4 |
| `NV_ENC_FENCE_POINT_D3D12` | 64 | 8 |
| `NV_ENC_INPUT_RESOURCE_D3D12` | 272 | 8 |
| `NV_ENC_OUTPUT_RESOURCE_D3D12` | 272 | 8 |
| `NV_ENC_STAT` | 1544 | 8 |
| `NV_ENC_EVENT_PARAMS` | 1544 | 8 |

They belong to: motion-estimation-only mode and external motion hints, per-block and per-row
statistics, encoder-state restore, lookahead pictures, asynchronous events (Windows only),
OpenGL and Direct3D 12 inputs, and `NVENC_RECT` (declared by the header, used by none of its
structs).

## 5. Enums, GUIDs and constants

- **35 enums, 330 constants.** Every enum in the header is defined: status codes
  (`NVENCSTATUS`, 27 values), capabilities (`NV_ENC_CAPS`, 55 values plus the count), buffer
  formats, picture types and flags, rate-control modes, tuning, levels and tiers, VUI colour
  values, and the per-codec mode enums. In Rust each is a transparent `u32` newtype with one
  constant per enumerator, not a Rust `enum`, because the driver also writes these fields and
  may write a value this header does not know.
- **22 GUIDs:** 3 codecs (H.264, HEVC, AV1), 12 profiles (autoselect; H.264 baseline, main,
  high, high 4:4:4, stereo, progressive high, constrained high; HEVC main, main10, FRExt;
  AV1 main), 7 presets (P1 to P7). API 12.1 has no other presets.
- **8 other constants:** `NVENCAPI_MAJOR_VERSION`, `NVENCAPI_MINOR_VERSION`,
  `NVENCAPI_VERSION`, `NVENC_INFINITE_GOPLENGTH`, `NV_MAX_SEQ_HDR_LEN`, `MAX_NUM_CLOCK_TS`,
  `NV_MAX_TILE_COLS_AV1`, `NV_MAX_TILE_ROWS_AV1`.
- **2 exported functions:** `NvEncodeAPIGetMaxSupportedVersion` and
  `NvEncodeAPICreateInstance`. Everything else is reached through the 42 function pointers
  of `NV_ENCODE_API_FUNCTION_LIST`.

Two facts about API 12.1 that bear on the plan's scope:

- Rate control has three modes only: constant QP, VBR and CBR. The "constant quality" target
  is VBR with `targetQuality` set, not a mode of its own.
- Tuning has four values: high quality, low latency, ultra low latency, lossless. The "ultra
  high quality" tuning is not in 12.1.

## 6. Platform differences

**None in layout on x86-64.** The Linux dump (clang 21.1.8, cross-checked against gcc) and
the Windows dump (MSVC cl 19.44) agree on every size, alignment, field offset, bitfield
position and constant: the two files differ only in the line naming the compiler. A unit test
(`linux_and_windows_layouts_are_identical`) keeps that true.

What does differ between the platforms, none of it layout:

- **Calling convention.** `NVENCAPI` is `__stdcall` on Windows, which on x86-64 is the
  ordinary convention. Rust's `extern "system"` expresses exactly this.
- **`GUID` and `NVENC_RECT`.** On Windows the header takes them from `<windows.h>`; on Linux
  it defines them itself. `GUID` has the same layout either way. `NVENC_RECT` has signed
  fields on Windows and unsigned ones on Linux, at the same size, and no struct uses it.
- **Enum signedness.** A C enum is `int` under MSVC and `unsigned int` under GCC and clang for
  these value ranges. Both are 4 bytes and are passed identically.

Limits of the proof:

- It covers **x86-64 only**. The Rust definitions compile on every target, but on any other
  architecture the layout assertions are off and the loader reports `Unsupported`. The
  constants (versions, enum values, GUIDs) are asserted on every target.
- On a 32-bit target the structs are different sizes altogether (the pointer arrays halve),
  to the point that a different member of each union becomes the largest. Nothing is claimed
  there.

## 7. How the proof is wired

1. `tools/nvenc/gen_enums.py` reads the header as text and writes the Rust enum constants
   (`src/abi/enums.rs`) and a C list of every enumerator.
2. `tools/nvenc/layout_dump.c` includes the real header and prints one line per fact: struct
   size and alignment, field offset and size, bitfield position and width, version constant,
   enum value, GUID. Bitfield positions are measured, by setting the field to all ones in a
   zeroed struct and finding the set bits.
3. The output is committed as `src/abi/layout/linux_x86_64.in` and `windows_x86_64.in`. Each
   line is a Rust macro call, and `src/abi/layout.rs` includes the file for the target being
   built, where every line becomes a `const` assertion.

So a wrong field type, a missing field, a mistyped GUID byte or a wrong enum value is a
compile error on Linux and Windows x86-64. The C program and the Python scripts are developer
tools: cargo never runs them, and the build needs no C compiler.

Each kind of assertion was poisoned once, one at a time, to confirm it fails the build: a
field's type (wider, and narrower with the struct size unchanged), two same-typed fields
swapped, a reserved array one element short, a bitfield's width, a struct revision, the
bit-31 flag, the API minor version, the version formula, two GUID fields, an explicit and an
implicit enum value, and a line of the dump itself. All fourteen failed as they should, on
Linux; the field-type and dump-line poisons were repeated for the Windows target.
