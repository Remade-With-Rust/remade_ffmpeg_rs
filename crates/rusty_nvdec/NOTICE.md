# rusty_nvdec: attribution

`rusty_nvdec` is licensed under Apache-2.0 (see `LICENSE`).

## NVIDIA Video Codec SDK headers (`cuviddec.h`, `nvcuvid.h`)

The types and constants in `src/abi/` describe the binary interface of NVIDIA's NVDEC driver
library. They were written in Rust from the two headers of the Video Codec SDK, version 12.1, as
distributed in FFmpeg's `nv-codec-headers`:

- Repository: <https://github.com/FFmpeg/nv-codec-headers>
- Tag `n12.1.14.1`, commit `7c8e7fc751f803c672b42c37d9199c8a4f98b327`
- File `include/ffnvcodec/dynlink_cuviddec.h`, SHA-256
  `3a0e292708037cc5adeff656aeb42e0bda08d0ba1a39848a40ab6a48b079dc89`
- File `include/ffnvcodec/dynlink_nvcuvid.h`, SHA-256
  `12d37365b9b1860b07a5e4173e040b6a731a97e169ed883027e5123f760c3003`

The headers themselves are not included in this crate or this repository. Their names (struct,
field, enum and constant names) and their values are reproduced. The files
`src/abi/layout/linux_x86_64.in` and `src/abi/layout/windows_x86_64.in` are the output of a
program compiled against the headers: they record sizes, offsets and constant values.

Both headers carry this notice, reproduced as its licence requires:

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

One CUDA struct, `CUDA_MEMCPY2D`, the type `CUdeviceptr` and the `CU_MEMORYTYPE_*` values in
`src/abi/cuda.rs` were written in Rust from `include/ffnvcodec/dynlink_cuda.h` of the same
checkout (SHA-256 `d8cfab3f51c765ef93772d37fe50c2c71d39d88c9ff878daf1a15a82f650adf1`). It carries
the same permission notice as the one reproduced above, under the line `Copyright (c) 2016`.

## Test clips (`tests/data`)

`vp9_resize.ivf` is `vp90-2-05-resize.ivf` from the test vectors of libvpx
(<https://chromium.googlesource.com/webm/libvpx>), unchanged. libvpx carries this licence:

```
Copyright (c) 2010, The WebM Project authors. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

  * Redistributions of source code must retain the above copyright
    notice, this list of conditions and the following disclaimer.

  * Redistributions in binary form must reproduce the above copyright
    notice, this list of conditions and the following disclaimer in
    the documentation and/or other materials provided with the
    distribution.

  * Neither the name of Google, nor the WebM Project, nor the names
    of its contributors may be used to endorse or promote products
    derived from this software without specific prior written
    permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

The others were made for this crate with FFmpeg 9.1 from its synthetic `testsrc2` picture; they
hold no third-party content. `SRC` is `-f lavfi -i testsrc2=s=178x146:r=25 -frames:v 8`, and
`SMALL` is `-f lavfi -i testsrc2=s=98x66:r=25 -frames:v 12`:

```sh
ffmpeg -f lavfi -i testsrc2=s=98x66:r=25 -frames:v 12 -pix_fmt yuv420p -c:v libx264 -bf 2 \
    -b_strategy 0 -x264-params "keyint=6:min-keyint=6:scenecut=0" \
    -bsf:v "filter_units=remove_types=6" -f h264 clip.264
X265="-c:v libx265 -preset fast -x265-params bframes=2:b-adapt=0:pools=2:info=0 -crf 34"
ffmpeg $SRC -pix_fmt yuv420p $X265 main.265
ffmpeg $SRC -pix_fmt yuv420p10le $X265 main10.265
ffmpeg -f lavfi -i testsrc2=s=210x162:r=25 -frames:v 6 -pix_fmt yuv420p -c:v libx265 \
    -x265-params pools=2:frame-threads=1:bframes=2 -bsf:v filter_units=remove_types=39 other.265
ffmpeg $SRC -pix_fmt yuv420p -c:v libvpx-vp9 -b:v 0 -crf 45 -auto-alt-ref 0 -lag-in-frames 0 vp9.ivf
ffmpeg $SRC -frames:v 18 -pix_fmt yuv420p -c:v libsvtav1 -preset 10 -crf 50 av1.ivf
ffmpeg $SRC -frames:v 6 -pix_fmt yuv444p $X265 yuv444.265
ffmpeg $SRC -frames:v 6 -pix_fmt yuv444p12le $X265 yuv444p12.265
ffmpeg $SMALL -pix_fmt yuv420p -c:v libvpx -b:v 200k -auto-alt-ref 1 -lag-in-frames 5 vp8.ivf
ffmpeg $SMALL -pix_fmt yuv420p -c:v mpeg1video -qscale:v 8 -bf 2 -g 9 mpeg1.m1v
ffmpeg $SMALL -pix_fmt yuv420p -c:v mpeg2video -qscale:v 8 -bf 2 -g 9 mpeg2.m2v
ffmpeg $SMALL -pix_fmt yuv420p -c:v mpeg4 -qscale:v 6 -bf 2 -g 9 -f m4v mpeg4.m4v
ffmpeg $SMALL -vf tinterlace=interleave_top,fieldorder=tff -pix_fmt yuv420p -c:v mpeg2video \
    -flags +ildct+ilme -alternate_scan 1 -qscale:v 8 -bf 2 -g 9 interlaced.m2v
```

`intra.vc1` was written by hand, bit by bit, since FFmpeg has no VC-1 encoder: five intra pictures
that hold nothing but DC coefficients.

## What is not here

- **The NVIDIA driver.** `rusty_nvdec` loads the driver libraries the user has installed
  (`libnvcuvid.so.1` and `libcuda.so.1`, or `nvcuvid.dll` and `nvcuda.dll`) at run time. It
  contains no NVIDIA code and redistributes none. Use of the driver is under NVIDIA's own licence.
- **NVIDIA's CUDA toolkit headers.** The CUDA driver API functions called in `src/cuda.rs` are
  declared by hand from their documented signatures.
- **FFmpeg.** Its programs are used as a reference when testing; none of its code is here.

NVIDIA, NVDEC and CUDA are trademarks of NVIDIA Corporation. This project is not affiliated
with or endorsed by NVIDIA.
