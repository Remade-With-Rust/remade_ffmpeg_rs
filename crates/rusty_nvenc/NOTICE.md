# rusty_nvenc: attribution

`rusty_nvenc` is licensed under Apache-2.0 (see `LICENSE`).

## NVIDIA Video Codec SDK header (`nvEncodeAPI.h`)

The types, constants and GUIDs in `src/abi/` describe the binary interface of NVIDIA's NVENC
driver. They were written in Rust from `nvEncodeAPI.h`, NVENC API version 12.1, as
distributed in FFmpeg's `nv-codec-headers`:

- Repository: <https://github.com/FFmpeg/nv-codec-headers>
- Tag `n12.1.14.1`, commit `7c8e7fc751f803c672b42c37d9199c8a4f98b327`
- File `include/ffnvcodec/nvEncodeAPI.h`, SHA-256
  `ffd219487aba9f2318989eb62657aae2f7ee984dfea6d245f81ae4f29d21c153`

What `src/abi/newer.rs`, `src/abi/layout/v12_2.in` and `src/abi/layout/v13_0.in` add for NVENC
API 12.2 and 13.0 was written the same way from two later versions of the same file, which
carry the same notice with the years 2010-2024:

- Tag `n12.2.72.0`, commit `c69278340ab1d5559c7d7bf0edf615dc33ddbba7`, SHA-256
  `9425f03bc0357c9dcd3bdc6fcbce5c3401899a843b5ac6f9a8faa5cf561c9327`
- Tag `n13.0.19.0`, commit `e844e5b26f46bb77479f063029595293aa8f812d`, SHA-256
  `6cca5db41ba7a3120de9987f9ce5c54ac9089da97a7faa6a3a81fae62b9c4269`

The header itself is not included in this crate or this repository. Its names (struct, field,
enum and constant names) and its values are reproduced. The files
`src/abi/layout/linux_x86_64.in` and `src/abi/layout/windows_x86_64.in` are the output of a
program compiled against the header: they record its sizes, offsets and constant values.

The header carries this notice, reproduced as its licence requires:

```
This copyright notice applies to this header file only:

Copyright (c) 2010-2023 NVIDIA Corporation

Permission is hereby granted, free of charge, to any person
obtaining a copy of this software and associated documentation
files (the "Software"), to deal in the Software without
restriction, including without limitation the rights to use,
copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the software, and to permit persons to whom the
software is furnished to do so, subject to the following
conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES
OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
OTHER DEALINGS IN THE SOFTWARE.
```

## CUDA driver API subset (`dynlink_cuda.h`)

One CUDA struct, `CUDA_MEMCPY2D`, the type `CUdeviceptr` and the three `CU_MEMORYTYPE_*`
values in `src/abi/cuda.rs` were written in Rust from `include/ffnvcodec/dynlink_cuda.h` of
the same `nv-codec-headers` checkout (SHA-256
`d8cfab3f51c765ef93772d37fe50c2c71d39d88c9ff878daf1a15a82f650adf1`), and the layout files
above record that struct's sizes and offsets too. The header is not included here. It
carries the same permission notice as the one reproduced above, under the line
`Copyright (c) 2016`.

## What is not here

- **The NVIDIA driver.** `rusty_nvenc` loads the driver libraries the user has installed
  (`libnvidia-encode.so.1`, `libcuda.so.1`, `nvEncodeAPI64.dll`) at run time. It contains no
  NVIDIA code and redistributes none. Use of the driver is under NVIDIA's own licence.
- **NVIDIA's CUDA toolkit headers.** The CUDA driver API functions called in
  `src/device/cuda.rs` are declared by hand from their documented signatures.

NVIDIA, NVENC and CUDA are trademarks of NVIDIA Corporation. This project is not affiliated
with or endorsed by NVIDIA.
