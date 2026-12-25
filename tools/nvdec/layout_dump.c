/*
 * layout_dump.c: the layout proof for crates/rusty_nvdec.
 *
 * A DEVELOPER TOOL. It is never part of the cargo build. It includes the real
 * cuviddec.h and nvcuvid.h (FFmpeg nv-codec-headers, tag n12.1.14.1, their
 * dynlink_ copies) and prints what the C compiler believes about every
 * struct, union, bitfield and constant that rusty_nvdec defines in Rust.
 *
 * The output is a list of Rust macro invocations. It is committed as
 *   crates/rusty_nvdec/src/abi/layout/linux_x86_64.in     (clang, Linux)
 *   crates/rusty_nvdec/src/abi/layout/windows_x86_64.in   (MSVC cl, Windows)
 * and `include!`d by src/abi/layout.rs, where each macro expands to `const`
 * assertions.
 *
 *   s!(T, size, align)                 struct
 *   n!(T, size)                        member type that has no name in C
 *   f!(T, field, offset, size)         struct field
 *   m!(T, path, offset, size)          union member (path as Rust spells it)
 *   b!(T, field, bit_offset, width)    bitfield, bit offset from struct start
 *   k!(NAME, value)                    integer constant
 *   e!(NAME, value)                    enum constant
 *   // pad T n                         bytes of T no listed field covers
 */
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#include <ffnvcodec/dynlink_cuda.h>
#include <ffnvcodec/dynlink_cuviddec.h>
#include <ffnvcodec/dynlink_nvcuvid.h>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define ALIGNOF(T) __alignof(T)
#pragma warning(disable : 4127 4244 4245 4309)
#else
#define ALIGNOF(T) _Alignof(T)
#endif

static unsigned char g_cover[1 << 16];
static size_t g_size;
static const char *g_name;

static void begin(const char *name, size_t size)
{
    g_name = name;
    g_size = size;
    memset(g_cover, 0, sizeof g_cover);
}

static void cover(size_t off, size_t n)
{
    size_t i;
    for (i = 0; i < n && off + i < sizeof g_cover; i++)
        g_cover[off + i] = 1;
}

static void end(void)
{
    size_t i, pad = 0;
    for (i = 0; i < g_size; i++)
        pad += !g_cover[i];
    printf("// pad %s %lu\n", g_name, (unsigned long)pad);
}

static void field(const char *macro, const char *t, const char *f, size_t off, size_t size)
{
    printf("%s!(%s, %s, %lu, %lu);\n", macro, t, f, (unsigned long)off, (unsigned long)size);
    cover(off, size);
}

/* Where a bitfield lives: set it to all ones in a zeroed struct, then find the
 * first set bit and count the set bits. Little-endian only, which both
 * supported targets are. */
static void bits(const char *t, const char *f, const unsigned char *p, size_t n)
{
    size_t i, first = (size_t)-1, count = 0;
    for (i = 0; i < n * 8; i++) {
        if (p[i / 8] >> (i % 8) & 1) {
            if (first == (size_t)-1)
                first = i;
            count++;
            cover(i / 8, 1);
        }
    }
    printf("b!(%s, %s, %lu, %lu);\n", t, f, (unsigned long)first, (unsigned long)count);
}

#define SIZE(T, f) sizeof(((T *)0)->f)
#define S(T)                                                                         \
    do {                                                                             \
        begin(#T, sizeof(T));                                                        \
        printf("s!(%s, %lu, %lu);\n", #T, (unsigned long)sizeof(T),                  \
               (unsigned long)ALIGNOF(T));                                           \
    } while (0)
#define F(T, f) field("f", #T, #f, offsetof(T, f), SIZE(T, f))
#define M(T, f, path) field("m", #T, #path, offsetof(T, f), SIZE(T, f))
#define B(T, path, f)                                                                \
    do {                                                                             \
        static T x;                                                                  \
        memset(&x, 0, sizeof x);                                                     \
        x.path = -1;                                                                 \
        bits(#T, #f, (const unsigned char *)&x, sizeof x);                           \
    } while (0)
/* A member of T whose type has no name in C: R is its name in Rust. */
#define N(R, T, at)                                                                  \
    do {                                                                             \
        begin(#R, SIZE(T, at));                                                      \
        printf("n!(%s, %lu);\n", #R, (unsigned long)SIZE(T, at));                    \
    } while (0)
#define NF(R, T, at, f) field("f", #R, #f, offsetof(T, at.f) - offsetof(T, at), SIZE(T, at.f))
#define NM(R, T, at, f) field("m", #R, #f, offsetof(T, at.f) - offsetof(T, at), SIZE(T, at.f))
#define NB(R, T, at, f)                                                              \
    do {                                                                             \
        static T x;                                                                  \
        memset(&x, 0, sizeof x);                                                     \
        x.at.f = -1;                                                                 \
        bits(#R, #f, (const unsigned char *)&x + offsetof(T, at), SIZE(T, at));      \
    } while (0)
#define END() end()
#define K(N) printf("k!(%s, %lu);\n", #N, (unsigned long)(N))
#define E(N) printf("e!(%s, %ld);\n", #N, (long)(N))

#include "fields.inc.c"

static void constants(void)
{
    K(NVDECAPI_MAJOR_VERSION);
    K(NVDECAPI_MINOR_VERSION);
    K(NVDECAPI_VERSION);
    K(MAX_CLOCK_TS);
    K(CUDA_SUCCESS);
    K(CU_MEMORYTYPE_HOST);
    K(CU_MEMORYTYPE_DEVICE);
    K(CUVID_PKT_ENDOFSTREAM);
    K(CUVID_PKT_TIMESTAMP);
    K(CUVID_PKT_DISCONTINUITY);
    K(CUVID_PKT_ENDOFPICTURE);
    K(CUVID_PKT_NOTIFY_EOS);
    K(cudaVideoCreate_Default);
    K(cudaVideoCreate_PreferCUDA);
    K(cudaVideoCreate_PreferDXVA);
    K(cudaVideoCreate_PreferCUVID);
    printf("k!(CUDEVICEPTR_SIZE, %lu);\n", (unsigned long)sizeof(CUdeviceptr));

    E(cudaVideoCodec_MPEG1);
    E(cudaVideoCodec_MPEG2);
    E(cudaVideoCodec_MPEG4);
    E(cudaVideoCodec_VC1);
    E(cudaVideoCodec_H264);
    E(cudaVideoCodec_JPEG);
    E(cudaVideoCodec_H264_SVC);
    E(cudaVideoCodec_H264_MVC);
    E(cudaVideoCodec_HEVC);
    E(cudaVideoCodec_VP8);
    E(cudaVideoCodec_VP9);
    E(cudaVideoCodec_AV1);
    E(cudaVideoCodec_NumCodecs);
    E(cudaVideoSurfaceFormat_NV12);
    E(cudaVideoSurfaceFormat_P016);
    E(cudaVideoSurfaceFormat_YUV444);
    E(cudaVideoSurfaceFormat_YUV444_16Bit);
    E(cudaVideoDeinterlaceMode_Weave);
    E(cudaVideoDeinterlaceMode_Bob);
    E(cudaVideoDeinterlaceMode_Adaptive);
    E(cudaVideoChromaFormat_Monochrome);
    E(cudaVideoChromaFormat_420);
    E(cudaVideoChromaFormat_422);
    E(cudaVideoChromaFormat_444);
    E(cuvidDecodeStatus_Invalid);
    E(cuvidDecodeStatus_InProgress);
    E(cuvidDecodeStatus_Success);
    E(cuvidDecodeStatus_Error);
    E(cuvidDecodeStatus_Error_Concealed);
}

int main(void)
{
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY); /* LF line ends, as on Linux */
#endif
    printf("// Generated by tools/nvdec/layout_dump.c. Do not edit; rerun the tool.\n");
    printf("// headers: nv-codec-headers n12.1.14.1, cuviddec.h + nvcuvid.h, NVDECAPI %d.%d\n",
           NVDECAPI_MAJOR_VERSION, NVDECAPI_MINOR_VERSION);
#if defined(_MSC_VER) && !defined(__clang__)
    printf("// compiler: MSVC cl %d, target x86_64-pc-windows-msvc\n", _MSC_FULL_VER);
#elif defined(__clang__)
    printf("// compiler: clang %d.%d.%d, pointer %lu bytes\n", __clang_major__, __clang_minor__,
           __clang_patchlevel__, (unsigned long)sizeof(void *));
#elif defined(__GNUC__)
    printf("// compiler: gcc %d.%d.%d, pointer %lu bytes\n", __GNUC__, __GNUC_MINOR__,
           __GNUC_PATCHLEVEL__, (unsigned long)sizeof(void *));
#endif
    constants();
    structs();
    /* dynlink_cuda.h: the 2D copy descriptor. */
    S(CUDA_MEMCPY2D);
    F(CUDA_MEMCPY2D, srcXInBytes);
    F(CUDA_MEMCPY2D, srcY);
    F(CUDA_MEMCPY2D, srcMemoryType);
    F(CUDA_MEMCPY2D, srcHost);
    F(CUDA_MEMCPY2D, srcDevice);
    F(CUDA_MEMCPY2D, srcArray);
    F(CUDA_MEMCPY2D, srcPitch);
    F(CUDA_MEMCPY2D, dstXInBytes);
    F(CUDA_MEMCPY2D, dstY);
    F(CUDA_MEMCPY2D, dstMemoryType);
    F(CUDA_MEMCPY2D, dstHost);
    F(CUDA_MEMCPY2D, dstDevice);
    F(CUDA_MEMCPY2D, dstArray);
    F(CUDA_MEMCPY2D, dstPitch);
    F(CUDA_MEMCPY2D, WidthInBytes);
    F(CUDA_MEMCPY2D, Height);
    END();
    return 0;
}
