/*
 * layout_dump.c: the layout proof for crates/rusty_nvenc.
 *
 * A DEVELOPER TOOL. It is never part of the cargo build. It includes the real
 * nvEncodeAPI.h (FFmpeg nv-codec-headers, tag n12.1.14.1) and prints what the
 * C compiler believes about every struct, bitfield, version constant, enum
 * constant and GUID that rusty_nvenc defines by hand in Rust.
 *
 * The output is a list of Rust macro invocations. It is committed as
 *   crates/rusty_nvenc/src/abi/layout/linux_x86_64.in     (clang, Linux)
 *   crates/rusty_nvenc/src/abi/layout/windows_x86_64.in   (MSVC cl, Windows)
 * and `include!`d by src/abi/layout.rs, where each macro expands to a
 * `const` assertion. So the compiler's answer is checked against the Rust
 * definitions at every build, with nothing copied by hand in between.
 *
 *   s!(T, size, align)                 struct or union
 *   f!(T, field, offset, size)         struct field
 *   m!(T, member, offset, size)        union member
 *   b!(T, field, bit_offset, width)    bitfield, bit offset from struct start
 *   v!(NAME, value)                    struct version constant (u32)
 *   k!(NAME, value)                    other integer constant
 *   e!(NAME, value)                    enum constant
 *   g!(NAME, d1, d2, d3, [d4; 8])      GUID
 *   // pad T n                         bytes of T no listed field covers
 *   // deferred T size align           struct in the header, not yet in Rust
 *
 * Build and run: see README.md in this directory.
 */
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#include <ffnvcodec/nvEncodeAPI.h>
/* The CUDA driver API subset from the same pinned checkout: the one CUDA
 * struct rusty_nvenc passes to libcuda (the 2D copy descriptor). */
#include <ffnvcodec/dynlink_cuda.h>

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

/* Byte coverage of the struct being dumped: a field the list forgot shows up
 * as uncovered bytes in the "// pad" line. */
static unsigned char g_cover[1 << 16];
static size_t g_size;
static const char *g_name;

static void begin(const char *name, size_t size, size_t align)
{
    g_name = name;
    g_size = size;
    memset(g_cover, 0, sizeof g_cover);
    printf("s!(%s, %lu, %lu);\n", name, (unsigned long)size, (unsigned long)align);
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

#define S(T) begin(#T, sizeof(T), ALIGNOF(T))
#define F(T, f)                                                                      \
    do {                                                                             \
        printf("f!(%s, %s, %lu, %lu);\n", #T, #f, (unsigned long)offsetof(T, f),     \
               (unsigned long)sizeof(((T *)0)->f));                                  \
        cover(offsetof(T, f), sizeof(((T *)0)->f));                                  \
    } while (0)
#define M(T, f)                                                                      \
    do {                                                                             \
        printf("m!(%s, %s, %lu, %lu);\n", #T, #f, (unsigned long)offsetof(T, f),     \
               (unsigned long)sizeof(((T *)0)->f));                                  \
        cover(offsetof(T, f), sizeof(((T *)0)->f));                                  \
    } while (0)
#define B(T, f)                                                                      \
    do {                                                                             \
        static T x;                                                                  \
        memset(&x, 0, sizeof x);                                                     \
        x.f = -1;                                                                    \
        bits(#T, #f, (const unsigned char *)&x, sizeof x);                           \
    } while (0)
#define END() end()
#define DEFERRED(T) \
    printf("// deferred %s %lu %lu\n", #T, (unsigned long)sizeof(T), (unsigned long)ALIGNOF(T))
#define V(N) printf("v!(%s, 0x%08lx);\n", #N, (unsigned long)(N))
#define K(N) printf("k!(%s, %lu);\n", #N, (unsigned long)(N))
#define E(N) printf("e!(%s, %ld);\n", #N, (long)(N))
#define G(N)                                                                         \
    printf("g!(%s, 0x%08lx, 0x%04x, 0x%04x, [0x%02x, 0x%02x, 0x%02x, 0x%02x, "       \
           "0x%02x, 0x%02x, 0x%02x, 0x%02x]);\n",                                    \
           #N, (unsigned long)N.Data1, (unsigned)N.Data2, (unsigned)N.Data3,         \
           (unsigned)N.Data4[0], (unsigned)N.Data4[1], (unsigned)N.Data4[2],         \
           (unsigned)N.Data4[3], (unsigned)N.Data4[4], (unsigned)N.Data4[5],         \
           (unsigned)N.Data4[6], (unsigned)N.Data4[7])

static void structs(void);
static void constants(void);
void enums(void); /* enums.inc.c, generated from the header by gen_enums.py */

int main(void)
{
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY); /* LF line ends, as on Linux */
#endif
    printf("// Generated by tools/nvenc/layout_dump.c. Do not edit; rerun the tool.\n");
    printf("// header: nv-codec-headers n12.1.14.1, nvEncodeAPI.h, NVENCAPI %d.%d\n",
           NVENCAPI_MAJOR_VERSION, NVENCAPI_MINOR_VERSION);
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
    enums();
    return 0;
}

static void constants(void)
{
    K(NVENCAPI_MAJOR_VERSION);
    K(NVENCAPI_MINOR_VERSION);
    K(NVENCAPI_VERSION);
    K(NVENC_INFINITE_GOPLENGTH);
    K(NV_MAX_SEQ_HDR_LEN);
    K(MAX_NUM_CLOCK_TS);
    K(NV_MAX_TILE_COLS_AV1);
    K(NV_MAX_TILE_ROWS_AV1);
    K(CUDA_SUCCESS);
    K(CU_MEMORYTYPE_HOST);
    K(CU_MEMORYTYPE_DEVICE);
    K(CU_MEMORYTYPE_ARRAY);

    V(NV_ENC_CAPS_PARAM_VER);
    V(NV_ENC_CREATE_INPUT_BUFFER_VER);
    V(NV_ENC_CREATE_BITSTREAM_BUFFER_VER);
    V(NV_ENC_RC_PARAMS_VER);
    V(NV_ENC_CONFIG_VER);
    V(NV_ENC_INITIALIZE_PARAMS_VER);
    V(NV_ENC_RECONFIGURE_PARAMS_VER);
    V(NV_ENC_PRESET_CONFIG_VER);
    V(NV_ENC_PIC_PARAMS_MVC_VER);
    V(NV_ENC_PIC_PARAMS_VER);
    V(NV_ENC_LOCK_BITSTREAM_VER);
    V(NV_ENC_LOCK_INPUT_BUFFER_VER);
    V(NV_ENC_MAP_INPUT_RESOURCE_VER);
    V(NV_ENC_REGISTER_RESOURCE_VER);
    V(NV_ENC_SEQUENCE_PARAM_PAYLOAD_VER);
    V(NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER);
    V(NV_ENCODE_API_FUNCTION_LIST_VER);

    G(NV_ENC_CODEC_H264_GUID);
    G(NV_ENC_CODEC_HEVC_GUID);
    G(NV_ENC_CODEC_AV1_GUID);
    G(NV_ENC_CODEC_PROFILE_AUTOSELECT_GUID);
    G(NV_ENC_H264_PROFILE_BASELINE_GUID);
    G(NV_ENC_H264_PROFILE_MAIN_GUID);
    G(NV_ENC_H264_PROFILE_HIGH_GUID);
    G(NV_ENC_H264_PROFILE_HIGH_444_GUID);
    G(NV_ENC_H264_PROFILE_STEREO_GUID);
    G(NV_ENC_H264_PROFILE_PROGRESSIVE_HIGH_GUID);
    G(NV_ENC_H264_PROFILE_CONSTRAINED_HIGH_GUID);
    G(NV_ENC_HEVC_PROFILE_MAIN_GUID);
    G(NV_ENC_HEVC_PROFILE_MAIN10_GUID);
    G(NV_ENC_HEVC_PROFILE_FREXT_GUID);
    G(NV_ENC_AV1_PROFILE_MAIN_GUID);
    G(NV_ENC_PRESET_P1_GUID);
    G(NV_ENC_PRESET_P2_GUID);
    G(NV_ENC_PRESET_P3_GUID);
    G(NV_ENC_PRESET_P4_GUID);
    G(NV_ENC_PRESET_P5_GUID);
    G(NV_ENC_PRESET_P6_GUID);
    G(NV_ENC_PRESET_P7_GUID);
}

static void structs(void)
{
    S(GUID);
    F(GUID, Data1);
    F(GUID, Data2);
    F(GUID, Data3);
    F(GUID, Data4);
    END();

    S(NV_ENC_CAPS_PARAM);
    F(NV_ENC_CAPS_PARAM, version);
    F(NV_ENC_CAPS_PARAM, capsToQuery);
    F(NV_ENC_CAPS_PARAM, reserved);
    END();

    S(NV_ENC_CREATE_INPUT_BUFFER);
    F(NV_ENC_CREATE_INPUT_BUFFER, version);
    F(NV_ENC_CREATE_INPUT_BUFFER, width);
    F(NV_ENC_CREATE_INPUT_BUFFER, height);
    F(NV_ENC_CREATE_INPUT_BUFFER, memoryHeap);
    F(NV_ENC_CREATE_INPUT_BUFFER, bufferFmt);
    F(NV_ENC_CREATE_INPUT_BUFFER, reserved);
    F(NV_ENC_CREATE_INPUT_BUFFER, inputBuffer);
    F(NV_ENC_CREATE_INPUT_BUFFER, pSysMemBuffer);
    F(NV_ENC_CREATE_INPUT_BUFFER, reserved1);
    F(NV_ENC_CREATE_INPUT_BUFFER, reserved2);
    END();

    S(NV_ENC_CREATE_BITSTREAM_BUFFER);
    F(NV_ENC_CREATE_BITSTREAM_BUFFER, version);
    F(NV_ENC_CREATE_BITSTREAM_BUFFER, size);
    F(NV_ENC_CREATE_BITSTREAM_BUFFER, memoryHeap);
    F(NV_ENC_CREATE_BITSTREAM_BUFFER, reserved);
    F(NV_ENC_CREATE_BITSTREAM_BUFFER, bitstreamBuffer);
    F(NV_ENC_CREATE_BITSTREAM_BUFFER, bitstreamBufferPtr);
    F(NV_ENC_CREATE_BITSTREAM_BUFFER, reserved1);
    F(NV_ENC_CREATE_BITSTREAM_BUFFER, reserved2);
    END();

    S(NV_ENC_QP);
    F(NV_ENC_QP, qpInterP);
    F(NV_ENC_QP, qpInterB);
    F(NV_ENC_QP, qpIntra);
    END();

    S(NV_ENC_RC_PARAMS);
    F(NV_ENC_RC_PARAMS, version);
    F(NV_ENC_RC_PARAMS, rateControlMode);
    F(NV_ENC_RC_PARAMS, constQP);
    F(NV_ENC_RC_PARAMS, averageBitRate);
    F(NV_ENC_RC_PARAMS, maxBitRate);
    F(NV_ENC_RC_PARAMS, vbvBufferSize);
    F(NV_ENC_RC_PARAMS, vbvInitialDelay);
    B(NV_ENC_RC_PARAMS, enableMinQP);
    B(NV_ENC_RC_PARAMS, enableMaxQP);
    B(NV_ENC_RC_PARAMS, enableInitialRCQP);
    B(NV_ENC_RC_PARAMS, enableAQ);
    B(NV_ENC_RC_PARAMS, reservedBitField1);
    B(NV_ENC_RC_PARAMS, enableLookahead);
    B(NV_ENC_RC_PARAMS, disableIadapt);
    B(NV_ENC_RC_PARAMS, disableBadapt);
    B(NV_ENC_RC_PARAMS, enableTemporalAQ);
    B(NV_ENC_RC_PARAMS, zeroReorderDelay);
    B(NV_ENC_RC_PARAMS, enableNonRefP);
    B(NV_ENC_RC_PARAMS, strictGOPTarget);
    B(NV_ENC_RC_PARAMS, aqStrength);
    B(NV_ENC_RC_PARAMS, enableExtLookahead);
    B(NV_ENC_RC_PARAMS, reservedBitFields);
    F(NV_ENC_RC_PARAMS, minQP);
    F(NV_ENC_RC_PARAMS, maxQP);
    F(NV_ENC_RC_PARAMS, initialRCQP);
    F(NV_ENC_RC_PARAMS, temporallayerIdxMask);
    F(NV_ENC_RC_PARAMS, temporalLayerQP);
    F(NV_ENC_RC_PARAMS, targetQuality);
    F(NV_ENC_RC_PARAMS, targetQualityLSB);
    F(NV_ENC_RC_PARAMS, lookaheadDepth);
    F(NV_ENC_RC_PARAMS, lowDelayKeyFrameScale);
    F(NV_ENC_RC_PARAMS, yDcQPIndexOffset);
    F(NV_ENC_RC_PARAMS, uDcQPIndexOffset);
    F(NV_ENC_RC_PARAMS, vDcQPIndexOffset);
    F(NV_ENC_RC_PARAMS, qpMapMode);
    F(NV_ENC_RC_PARAMS, multiPass);
    F(NV_ENC_RC_PARAMS, alphaLayerBitrateRatio);
    F(NV_ENC_RC_PARAMS, cbQPIndexOffset);
    F(NV_ENC_RC_PARAMS, crQPIndexOffset);
    F(NV_ENC_RC_PARAMS, reserved2);
    F(NV_ENC_RC_PARAMS, reserved);
    END();

    S(NV_ENC_CLOCK_TIMESTAMP_SET);
    B(NV_ENC_CLOCK_TIMESTAMP_SET, countingType);
    B(NV_ENC_CLOCK_TIMESTAMP_SET, discontinuityFlag);
    B(NV_ENC_CLOCK_TIMESTAMP_SET, cntDroppedFrames);
    B(NV_ENC_CLOCK_TIMESTAMP_SET, nFrames);
    B(NV_ENC_CLOCK_TIMESTAMP_SET, secondsValue);
    B(NV_ENC_CLOCK_TIMESTAMP_SET, minutesValue);
    B(NV_ENC_CLOCK_TIMESTAMP_SET, hoursValue);
    B(NV_ENC_CLOCK_TIMESTAMP_SET, reserved2);
    F(NV_ENC_CLOCK_TIMESTAMP_SET, timeOffset);
    END();

    S(NV_ENC_TIME_CODE);
    F(NV_ENC_TIME_CODE, displayPicStruct);
    F(NV_ENC_TIME_CODE, clockTimestamp);
    END();

    S(NV_ENC_CONFIG_H264_VUI_PARAMETERS);
    F(NV_ENC_CONFIG_H264_VUI_PARAMETERS, overscanInfoPresentFlag);
    F(NV_ENC_CONFIG_H264_VUI_PARAMETERS, overscanInfo);
    F(NV_ENC_CONFIG_H264_VUI_PARAMETERS, videoSignalTypePresentFlag);
    F(NV_ENC_CONFIG_H264_VUI_PARAMETERS, videoFormat);
    F(NV_ENC_CONFIG_H264_VUI_PARAMETERS, videoFullRangeFlag);
    F(NV_ENC_CONFIG_H264_VUI_PARAMETERS, colourDescriptionPresentFlag);
    F(NV_ENC_CONFIG_H264_VUI_PARAMETERS, colourPrimaries);
    F(NV_ENC_CONFIG_H264_VUI_PARAMETERS, transferCharacteristics);
    F(NV_ENC_CONFIG_H264_VUI_PARAMETERS, colourMatrix);
    F(NV_ENC_CONFIG_H264_VUI_PARAMETERS, chromaSampleLocationFlag);
    F(NV_ENC_CONFIG_H264_VUI_PARAMETERS, chromaSampleLocationTop);
    F(NV_ENC_CONFIG_H264_VUI_PARAMETERS, chromaSampleLocationBot);
    F(NV_ENC_CONFIG_H264_VUI_PARAMETERS, bitstreamRestrictionFlag);
    F(NV_ENC_CONFIG_H264_VUI_PARAMETERS, timingInfoPresentFlag);
    F(NV_ENC_CONFIG_H264_VUI_PARAMETERS, numUnitInTicks);
    F(NV_ENC_CONFIG_H264_VUI_PARAMETERS, timeScale);
    F(NV_ENC_CONFIG_H264_VUI_PARAMETERS, reserved);
    END();

    S(NVENC_EXTERNAL_ME_HINT_COUNTS_PER_BLOCKTYPE);
    B(NVENC_EXTERNAL_ME_HINT_COUNTS_PER_BLOCKTYPE, numCandsPerBlk16x16);
    B(NVENC_EXTERNAL_ME_HINT_COUNTS_PER_BLOCKTYPE, numCandsPerBlk16x8);
    B(NVENC_EXTERNAL_ME_HINT_COUNTS_PER_BLOCKTYPE, numCandsPerBlk8x16);
    B(NVENC_EXTERNAL_ME_HINT_COUNTS_PER_BLOCKTYPE, numCandsPerBlk8x8);
    B(NVENC_EXTERNAL_ME_HINT_COUNTS_PER_BLOCKTYPE, numCandsPerSb);
    B(NVENC_EXTERNAL_ME_HINT_COUNTS_PER_BLOCKTYPE, reserved);
    F(NVENC_EXTERNAL_ME_HINT_COUNTS_PER_BLOCKTYPE, reserved1);
    END();

    S(NV_ENC_CONFIG_H264);
    B(NV_ENC_CONFIG_H264, enableTemporalSVC);
    B(NV_ENC_CONFIG_H264, enableStereoMVC);
    B(NV_ENC_CONFIG_H264, hierarchicalPFrames);
    B(NV_ENC_CONFIG_H264, hierarchicalBFrames);
    B(NV_ENC_CONFIG_H264, outputBufferingPeriodSEI);
    B(NV_ENC_CONFIG_H264, outputPictureTimingSEI);
    B(NV_ENC_CONFIG_H264, outputAUD);
    B(NV_ENC_CONFIG_H264, disableSPSPPS);
    B(NV_ENC_CONFIG_H264, outputFramePackingSEI);
    B(NV_ENC_CONFIG_H264, outputRecoveryPointSEI);
    B(NV_ENC_CONFIG_H264, enableIntraRefresh);
    B(NV_ENC_CONFIG_H264, enableConstrainedEncoding);
    B(NV_ENC_CONFIG_H264, repeatSPSPPS);
    B(NV_ENC_CONFIG_H264, enableVFR);
    B(NV_ENC_CONFIG_H264, enableLTR);
    B(NV_ENC_CONFIG_H264, qpPrimeYZeroTransformBypassFlag);
    B(NV_ENC_CONFIG_H264, useConstrainedIntraPred);
    B(NV_ENC_CONFIG_H264, enableFillerDataInsertion);
    B(NV_ENC_CONFIG_H264, disableSVCPrefixNalu);
    B(NV_ENC_CONFIG_H264, enableScalabilityInfoSEI);
    B(NV_ENC_CONFIG_H264, singleSliceIntraRefresh);
    B(NV_ENC_CONFIG_H264, enableTimeCode);
    B(NV_ENC_CONFIG_H264, reservedBitFields);
    F(NV_ENC_CONFIG_H264, level);
    F(NV_ENC_CONFIG_H264, idrPeriod);
    F(NV_ENC_CONFIG_H264, separateColourPlaneFlag);
    F(NV_ENC_CONFIG_H264, disableDeblockingFilterIDC);
    F(NV_ENC_CONFIG_H264, numTemporalLayers);
    F(NV_ENC_CONFIG_H264, spsId);
    F(NV_ENC_CONFIG_H264, ppsId);
    F(NV_ENC_CONFIG_H264, adaptiveTransformMode);
    F(NV_ENC_CONFIG_H264, fmoMode);
    F(NV_ENC_CONFIG_H264, bdirectMode);
    F(NV_ENC_CONFIG_H264, entropyCodingMode);
    F(NV_ENC_CONFIG_H264, stereoMode);
    F(NV_ENC_CONFIG_H264, intraRefreshPeriod);
    F(NV_ENC_CONFIG_H264, intraRefreshCnt);
    F(NV_ENC_CONFIG_H264, maxNumRefFrames);
    F(NV_ENC_CONFIG_H264, sliceMode);
    F(NV_ENC_CONFIG_H264, sliceModeData);
    F(NV_ENC_CONFIG_H264, h264VUIParameters);
    F(NV_ENC_CONFIG_H264, ltrNumFrames);
    F(NV_ENC_CONFIG_H264, ltrTrustMode);
    F(NV_ENC_CONFIG_H264, chromaFormatIDC);
    F(NV_ENC_CONFIG_H264, maxTemporalLayers);
    F(NV_ENC_CONFIG_H264, useBFramesAsRef);
    F(NV_ENC_CONFIG_H264, numRefL0);
    F(NV_ENC_CONFIG_H264, numRefL1);
    F(NV_ENC_CONFIG_H264, reserved1);
    F(NV_ENC_CONFIG_H264, reserved2);
    END();

    S(NV_ENC_CONFIG_HEVC);
    F(NV_ENC_CONFIG_HEVC, level);
    F(NV_ENC_CONFIG_HEVC, tier);
    F(NV_ENC_CONFIG_HEVC, minCUSize);
    F(NV_ENC_CONFIG_HEVC, maxCUSize);
    B(NV_ENC_CONFIG_HEVC, useConstrainedIntraPred);
    B(NV_ENC_CONFIG_HEVC, disableDeblockAcrossSliceBoundary);
    B(NV_ENC_CONFIG_HEVC, outputBufferingPeriodSEI);
    B(NV_ENC_CONFIG_HEVC, outputPictureTimingSEI);
    B(NV_ENC_CONFIG_HEVC, outputAUD);
    B(NV_ENC_CONFIG_HEVC, enableLTR);
    B(NV_ENC_CONFIG_HEVC, disableSPSPPS);
    B(NV_ENC_CONFIG_HEVC, repeatSPSPPS);
    B(NV_ENC_CONFIG_HEVC, enableIntraRefresh);
    B(NV_ENC_CONFIG_HEVC, chromaFormatIDC);
    B(NV_ENC_CONFIG_HEVC, pixelBitDepthMinus8);
    B(NV_ENC_CONFIG_HEVC, enableFillerDataInsertion);
    B(NV_ENC_CONFIG_HEVC, enableConstrainedEncoding);
    B(NV_ENC_CONFIG_HEVC, enableAlphaLayerEncoding);
    B(NV_ENC_CONFIG_HEVC, singleSliceIntraRefresh);
    B(NV_ENC_CONFIG_HEVC, outputRecoveryPointSEI);
    B(NV_ENC_CONFIG_HEVC, outputTimeCodeSEI);
    B(NV_ENC_CONFIG_HEVC, reserved);
    F(NV_ENC_CONFIG_HEVC, idrPeriod);
    F(NV_ENC_CONFIG_HEVC, intraRefreshPeriod);
    F(NV_ENC_CONFIG_HEVC, intraRefreshCnt);
    F(NV_ENC_CONFIG_HEVC, maxNumRefFramesInDPB);
    F(NV_ENC_CONFIG_HEVC, ltrNumFrames);
    F(NV_ENC_CONFIG_HEVC, vpsId);
    F(NV_ENC_CONFIG_HEVC, spsId);
    F(NV_ENC_CONFIG_HEVC, ppsId);
    F(NV_ENC_CONFIG_HEVC, sliceMode);
    F(NV_ENC_CONFIG_HEVC, sliceModeData);
    F(NV_ENC_CONFIG_HEVC, maxTemporalLayersMinus1);
    F(NV_ENC_CONFIG_HEVC, hevcVUIParameters);
    F(NV_ENC_CONFIG_HEVC, ltrTrustMode);
    F(NV_ENC_CONFIG_HEVC, useBFramesAsRef);
    F(NV_ENC_CONFIG_HEVC, numRefL0);
    F(NV_ENC_CONFIG_HEVC, numRefL1);
    F(NV_ENC_CONFIG_HEVC, reserved1);
    F(NV_ENC_CONFIG_HEVC, reserved2);
    END();

    S(NV_ENC_FILM_GRAIN_PARAMS_AV1);
    B(NV_ENC_FILM_GRAIN_PARAMS_AV1, applyGrain);
    B(NV_ENC_FILM_GRAIN_PARAMS_AV1, chromaScalingFromLuma);
    B(NV_ENC_FILM_GRAIN_PARAMS_AV1, overlapFlag);
    B(NV_ENC_FILM_GRAIN_PARAMS_AV1, clipToRestrictedRange);
    B(NV_ENC_FILM_GRAIN_PARAMS_AV1, grainScalingMinus8);
    B(NV_ENC_FILM_GRAIN_PARAMS_AV1, arCoeffLag);
    B(NV_ENC_FILM_GRAIN_PARAMS_AV1, numYPoints);
    B(NV_ENC_FILM_GRAIN_PARAMS_AV1, numCbPoints);
    B(NV_ENC_FILM_GRAIN_PARAMS_AV1, numCrPoints);
    B(NV_ENC_FILM_GRAIN_PARAMS_AV1, arCoeffShiftMinus6);
    B(NV_ENC_FILM_GRAIN_PARAMS_AV1, grainScaleShift);
    B(NV_ENC_FILM_GRAIN_PARAMS_AV1, reserved1);
    F(NV_ENC_FILM_GRAIN_PARAMS_AV1, pointYValue);
    F(NV_ENC_FILM_GRAIN_PARAMS_AV1, pointYScaling);
    F(NV_ENC_FILM_GRAIN_PARAMS_AV1, pointCbValue);
    F(NV_ENC_FILM_GRAIN_PARAMS_AV1, pointCbScaling);
    F(NV_ENC_FILM_GRAIN_PARAMS_AV1, pointCrValue);
    F(NV_ENC_FILM_GRAIN_PARAMS_AV1, pointCrScaling);
    F(NV_ENC_FILM_GRAIN_PARAMS_AV1, arCoeffsYPlus128);
    F(NV_ENC_FILM_GRAIN_PARAMS_AV1, arCoeffsCbPlus128);
    F(NV_ENC_FILM_GRAIN_PARAMS_AV1, arCoeffsCrPlus128);
    F(NV_ENC_FILM_GRAIN_PARAMS_AV1, reserved2);
    F(NV_ENC_FILM_GRAIN_PARAMS_AV1, cbMult);
    F(NV_ENC_FILM_GRAIN_PARAMS_AV1, cbLumaMult);
    F(NV_ENC_FILM_GRAIN_PARAMS_AV1, cbOffset);
    F(NV_ENC_FILM_GRAIN_PARAMS_AV1, crMult);
    F(NV_ENC_FILM_GRAIN_PARAMS_AV1, crLumaMult);
    F(NV_ENC_FILM_GRAIN_PARAMS_AV1, crOffset);
    END();

    S(NV_ENC_CONFIG_AV1);
    F(NV_ENC_CONFIG_AV1, level);
    F(NV_ENC_CONFIG_AV1, tier);
    F(NV_ENC_CONFIG_AV1, minPartSize);
    F(NV_ENC_CONFIG_AV1, maxPartSize);
    B(NV_ENC_CONFIG_AV1, outputAnnexBFormat);
    B(NV_ENC_CONFIG_AV1, enableTimingInfo);
    B(NV_ENC_CONFIG_AV1, enableDecoderModelInfo);
    B(NV_ENC_CONFIG_AV1, enableFrameIdNumbers);
    B(NV_ENC_CONFIG_AV1, disableSeqHdr);
    B(NV_ENC_CONFIG_AV1, repeatSeqHdr);
    B(NV_ENC_CONFIG_AV1, enableIntraRefresh);
    B(NV_ENC_CONFIG_AV1, chromaFormatIDC);
    B(NV_ENC_CONFIG_AV1, enableBitstreamPadding);
    B(NV_ENC_CONFIG_AV1, enableCustomTileConfig);
    B(NV_ENC_CONFIG_AV1, enableFilmGrainParams);
    B(NV_ENC_CONFIG_AV1, inputPixelBitDepthMinus8);
    B(NV_ENC_CONFIG_AV1, pixelBitDepthMinus8);
    B(NV_ENC_CONFIG_AV1, reserved);
    F(NV_ENC_CONFIG_AV1, idrPeriod);
    F(NV_ENC_CONFIG_AV1, intraRefreshPeriod);
    F(NV_ENC_CONFIG_AV1, intraRefreshCnt);
    F(NV_ENC_CONFIG_AV1, maxNumRefFramesInDPB);
    F(NV_ENC_CONFIG_AV1, numTileColumns);
    F(NV_ENC_CONFIG_AV1, numTileRows);
    F(NV_ENC_CONFIG_AV1, tileWidths);
    F(NV_ENC_CONFIG_AV1, tileHeights);
    F(NV_ENC_CONFIG_AV1, maxTemporalLayersMinus1);
    F(NV_ENC_CONFIG_AV1, colorPrimaries);
    F(NV_ENC_CONFIG_AV1, transferCharacteristics);
    F(NV_ENC_CONFIG_AV1, matrixCoefficients);
    F(NV_ENC_CONFIG_AV1, colorRange);
    F(NV_ENC_CONFIG_AV1, chromaSamplePosition);
    F(NV_ENC_CONFIG_AV1, useBFramesAsRef);
    F(NV_ENC_CONFIG_AV1, filmGrainParams);
    F(NV_ENC_CONFIG_AV1, numFwdRefs);
    F(NV_ENC_CONFIG_AV1, numBwdRefs);
    F(NV_ENC_CONFIG_AV1, reserved1);
    F(NV_ENC_CONFIG_AV1, reserved2);
    END();

    S(NV_ENC_CONFIG_H264_MEONLY);
    B(NV_ENC_CONFIG_H264_MEONLY, disablePartition16x16);
    B(NV_ENC_CONFIG_H264_MEONLY, disablePartition8x16);
    B(NV_ENC_CONFIG_H264_MEONLY, disablePartition16x8);
    B(NV_ENC_CONFIG_H264_MEONLY, disablePartition8x8);
    B(NV_ENC_CONFIG_H264_MEONLY, disableIntraSearch);
    B(NV_ENC_CONFIG_H264_MEONLY, bStereoEnable);
    B(NV_ENC_CONFIG_H264_MEONLY, reserved);
    F(NV_ENC_CONFIG_H264_MEONLY, reserved1);
    F(NV_ENC_CONFIG_H264_MEONLY, reserved2);
    END();

    S(NV_ENC_CONFIG_HEVC_MEONLY);
    F(NV_ENC_CONFIG_HEVC_MEONLY, reserved);
    F(NV_ENC_CONFIG_HEVC_MEONLY, reserved1);
    END();

    S(NV_ENC_CODEC_CONFIG);
    M(NV_ENC_CODEC_CONFIG, h264Config);
    M(NV_ENC_CODEC_CONFIG, hevcConfig);
    M(NV_ENC_CODEC_CONFIG, av1Config);
    M(NV_ENC_CODEC_CONFIG, h264MeOnlyConfig);
    M(NV_ENC_CODEC_CONFIG, hevcMeOnlyConfig);
    M(NV_ENC_CODEC_CONFIG, reserved);
    END();

    S(NV_ENC_CONFIG);
    F(NV_ENC_CONFIG, version);
    F(NV_ENC_CONFIG, profileGUID);
    F(NV_ENC_CONFIG, gopLength);
    F(NV_ENC_CONFIG, frameIntervalP);
    F(NV_ENC_CONFIG, monoChromeEncoding);
    F(NV_ENC_CONFIG, frameFieldMode);
    F(NV_ENC_CONFIG, mvPrecision);
    F(NV_ENC_CONFIG, rcParams);
    F(NV_ENC_CONFIG, encodeCodecConfig);
    F(NV_ENC_CONFIG, reserved);
    F(NV_ENC_CONFIG, reserved2);
    END();

    S(NV_ENC_INITIALIZE_PARAMS);
    F(NV_ENC_INITIALIZE_PARAMS, version);
    F(NV_ENC_INITIALIZE_PARAMS, encodeGUID);
    F(NV_ENC_INITIALIZE_PARAMS, presetGUID);
    F(NV_ENC_INITIALIZE_PARAMS, encodeWidth);
    F(NV_ENC_INITIALIZE_PARAMS, encodeHeight);
    F(NV_ENC_INITIALIZE_PARAMS, darWidth);
    F(NV_ENC_INITIALIZE_PARAMS, darHeight);
    F(NV_ENC_INITIALIZE_PARAMS, frameRateNum);
    F(NV_ENC_INITIALIZE_PARAMS, frameRateDen);
    F(NV_ENC_INITIALIZE_PARAMS, enableEncodeAsync);
    F(NV_ENC_INITIALIZE_PARAMS, enablePTD);
    B(NV_ENC_INITIALIZE_PARAMS, reportSliceOffsets);
    B(NV_ENC_INITIALIZE_PARAMS, enableSubFrameWrite);
    B(NV_ENC_INITIALIZE_PARAMS, enableExternalMEHints);
    B(NV_ENC_INITIALIZE_PARAMS, enableMEOnlyMode);
    B(NV_ENC_INITIALIZE_PARAMS, enableWeightedPrediction);
    B(NV_ENC_INITIALIZE_PARAMS, splitEncodeMode);
    B(NV_ENC_INITIALIZE_PARAMS, enableOutputInVidmem);
    B(NV_ENC_INITIALIZE_PARAMS, enableReconFrameOutput);
    B(NV_ENC_INITIALIZE_PARAMS, enableOutputStats);
    B(NV_ENC_INITIALIZE_PARAMS, reservedBitFields);
    F(NV_ENC_INITIALIZE_PARAMS, privDataSize);
    F(NV_ENC_INITIALIZE_PARAMS, privData);
    F(NV_ENC_INITIALIZE_PARAMS, encodeConfig);
    F(NV_ENC_INITIALIZE_PARAMS, maxEncodeWidth);
    F(NV_ENC_INITIALIZE_PARAMS, maxEncodeHeight);
    F(NV_ENC_INITIALIZE_PARAMS, maxMEHintCountsPerBlock);
    F(NV_ENC_INITIALIZE_PARAMS, tuningInfo);
    F(NV_ENC_INITIALIZE_PARAMS, bufferFormat);
    F(NV_ENC_INITIALIZE_PARAMS, numStateBuffers);
    F(NV_ENC_INITIALIZE_PARAMS, outputStatsLevel);
    F(NV_ENC_INITIALIZE_PARAMS, reserved);
    F(NV_ENC_INITIALIZE_PARAMS, reserved2);
    END();

    S(NV_ENC_RECONFIGURE_PARAMS);
    F(NV_ENC_RECONFIGURE_PARAMS, version);
    F(NV_ENC_RECONFIGURE_PARAMS, reInitEncodeParams);
    B(NV_ENC_RECONFIGURE_PARAMS, resetEncoder);
    B(NV_ENC_RECONFIGURE_PARAMS, forceIDR);
    B(NV_ENC_RECONFIGURE_PARAMS, reserved);
    END();

    S(NV_ENC_PRESET_CONFIG);
    F(NV_ENC_PRESET_CONFIG, version);
    F(NV_ENC_PRESET_CONFIG, presetCfg);
    F(NV_ENC_PRESET_CONFIG, reserved1);
    F(NV_ENC_PRESET_CONFIG, reserved2);
    END();

    S(NV_ENC_PIC_PARAMS_MVC);
    F(NV_ENC_PIC_PARAMS_MVC, version);
    F(NV_ENC_PIC_PARAMS_MVC, viewID);
    F(NV_ENC_PIC_PARAMS_MVC, temporalID);
    F(NV_ENC_PIC_PARAMS_MVC, priorityID);
    F(NV_ENC_PIC_PARAMS_MVC, reserved1);
    F(NV_ENC_PIC_PARAMS_MVC, reserved2);
    END();

    S(NV_ENC_PIC_PARAMS_H264_EXT);
    M(NV_ENC_PIC_PARAMS_H264_EXT, mvcPicParams);
    M(NV_ENC_PIC_PARAMS_H264_EXT, reserved1);
    END();

    S(NV_ENC_SEI_PAYLOAD);
    F(NV_ENC_SEI_PAYLOAD, payloadSize);
    F(NV_ENC_SEI_PAYLOAD, payloadType);
    F(NV_ENC_SEI_PAYLOAD, payload);
    END();

    S(NV_ENC_PIC_PARAMS_H264);
    F(NV_ENC_PIC_PARAMS_H264, displayPOCSyntax);
    F(NV_ENC_PIC_PARAMS_H264, reserved3);
    F(NV_ENC_PIC_PARAMS_H264, refPicFlag);
    F(NV_ENC_PIC_PARAMS_H264, colourPlaneId);
    F(NV_ENC_PIC_PARAMS_H264, forceIntraRefreshWithFrameCnt);
    B(NV_ENC_PIC_PARAMS_H264, constrainedFrame);
    B(NV_ENC_PIC_PARAMS_H264, sliceModeDataUpdate);
    B(NV_ENC_PIC_PARAMS_H264, ltrMarkFrame);
    B(NV_ENC_PIC_PARAMS_H264, ltrUseFrames);
    B(NV_ENC_PIC_PARAMS_H264, reservedBitFields);
    F(NV_ENC_PIC_PARAMS_H264, sliceTypeData);
    F(NV_ENC_PIC_PARAMS_H264, sliceTypeArrayCnt);
    F(NV_ENC_PIC_PARAMS_H264, seiPayloadArrayCnt);
    F(NV_ENC_PIC_PARAMS_H264, seiPayloadArray);
    F(NV_ENC_PIC_PARAMS_H264, sliceMode);
    F(NV_ENC_PIC_PARAMS_H264, sliceModeData);
    F(NV_ENC_PIC_PARAMS_H264, ltrMarkFrameIdx);
    F(NV_ENC_PIC_PARAMS_H264, ltrUseFrameBitmap);
    F(NV_ENC_PIC_PARAMS_H264, ltrUsageMode);
    F(NV_ENC_PIC_PARAMS_H264, forceIntraSliceCount);
    F(NV_ENC_PIC_PARAMS_H264, forceIntraSliceIdx);
    F(NV_ENC_PIC_PARAMS_H264, h264ExtPicParams);
    F(NV_ENC_PIC_PARAMS_H264, timeCode);
    F(NV_ENC_PIC_PARAMS_H264, reserved);
    F(NV_ENC_PIC_PARAMS_H264, reserved2);
    END();

    S(NV_ENC_PIC_PARAMS_HEVC);
    F(NV_ENC_PIC_PARAMS_HEVC, displayPOCSyntax);
    F(NV_ENC_PIC_PARAMS_HEVC, refPicFlag);
    F(NV_ENC_PIC_PARAMS_HEVC, temporalId);
    F(NV_ENC_PIC_PARAMS_HEVC, forceIntraRefreshWithFrameCnt);
    B(NV_ENC_PIC_PARAMS_HEVC, constrainedFrame);
    B(NV_ENC_PIC_PARAMS_HEVC, sliceModeDataUpdate);
    B(NV_ENC_PIC_PARAMS_HEVC, ltrMarkFrame);
    B(NV_ENC_PIC_PARAMS_HEVC, ltrUseFrames);
    B(NV_ENC_PIC_PARAMS_HEVC, reservedBitFields);
    F(NV_ENC_PIC_PARAMS_HEVC, sliceTypeData);
    F(NV_ENC_PIC_PARAMS_HEVC, sliceTypeArrayCnt);
    F(NV_ENC_PIC_PARAMS_HEVC, sliceMode);
    F(NV_ENC_PIC_PARAMS_HEVC, sliceModeData);
    F(NV_ENC_PIC_PARAMS_HEVC, ltrMarkFrameIdx);
    F(NV_ENC_PIC_PARAMS_HEVC, ltrUseFrameBitmap);
    F(NV_ENC_PIC_PARAMS_HEVC, ltrUsageMode);
    F(NV_ENC_PIC_PARAMS_HEVC, seiPayloadArrayCnt);
    F(NV_ENC_PIC_PARAMS_HEVC, reserved);
    F(NV_ENC_PIC_PARAMS_HEVC, seiPayloadArray);
    F(NV_ENC_PIC_PARAMS_HEVC, timeCode);
    F(NV_ENC_PIC_PARAMS_HEVC, reserved2);
    F(NV_ENC_PIC_PARAMS_HEVC, reserved3);
    END();

    S(NV_ENC_PIC_PARAMS_AV1);
    F(NV_ENC_PIC_PARAMS_AV1, displayPOCSyntax);
    F(NV_ENC_PIC_PARAMS_AV1, refPicFlag);
    F(NV_ENC_PIC_PARAMS_AV1, temporalId);
    F(NV_ENC_PIC_PARAMS_AV1, forceIntraRefreshWithFrameCnt);
    B(NV_ENC_PIC_PARAMS_AV1, goldenFrameFlag);
    B(NV_ENC_PIC_PARAMS_AV1, arfFrameFlag);
    B(NV_ENC_PIC_PARAMS_AV1, arf2FrameFlag);
    B(NV_ENC_PIC_PARAMS_AV1, bwdFrameFlag);
    B(NV_ENC_PIC_PARAMS_AV1, overlayFrameFlag);
    B(NV_ENC_PIC_PARAMS_AV1, showExistingFrameFlag);
    B(NV_ENC_PIC_PARAMS_AV1, errorResilientModeFlag);
    B(NV_ENC_PIC_PARAMS_AV1, tileConfigUpdate);
    B(NV_ENC_PIC_PARAMS_AV1, enableCustomTileConfig);
    B(NV_ENC_PIC_PARAMS_AV1, filmGrainParamsUpdate);
    B(NV_ENC_PIC_PARAMS_AV1, reservedBitFields);
    F(NV_ENC_PIC_PARAMS_AV1, numTileColumns);
    F(NV_ENC_PIC_PARAMS_AV1, numTileRows);
    F(NV_ENC_PIC_PARAMS_AV1, tileWidths);
    F(NV_ENC_PIC_PARAMS_AV1, tileHeights);
    F(NV_ENC_PIC_PARAMS_AV1, obuPayloadArrayCnt);
    F(NV_ENC_PIC_PARAMS_AV1, reserved);
    F(NV_ENC_PIC_PARAMS_AV1, obuPayloadArray);
    F(NV_ENC_PIC_PARAMS_AV1, filmGrainParams);
    F(NV_ENC_PIC_PARAMS_AV1, reserved2);
    F(NV_ENC_PIC_PARAMS_AV1, reserved3);
    END();

    S(NV_ENC_CODEC_PIC_PARAMS);
    M(NV_ENC_CODEC_PIC_PARAMS, h264PicParams);
    M(NV_ENC_CODEC_PIC_PARAMS, hevcPicParams);
    M(NV_ENC_CODEC_PIC_PARAMS, av1PicParams);
    M(NV_ENC_CODEC_PIC_PARAMS, reserved);
    END();

    S(NV_ENC_PIC_PARAMS);
    F(NV_ENC_PIC_PARAMS, version);
    F(NV_ENC_PIC_PARAMS, inputWidth);
    F(NV_ENC_PIC_PARAMS, inputHeight);
    F(NV_ENC_PIC_PARAMS, inputPitch);
    F(NV_ENC_PIC_PARAMS, encodePicFlags);
    F(NV_ENC_PIC_PARAMS, frameIdx);
    F(NV_ENC_PIC_PARAMS, inputTimeStamp);
    F(NV_ENC_PIC_PARAMS, inputDuration);
    F(NV_ENC_PIC_PARAMS, inputBuffer);
    F(NV_ENC_PIC_PARAMS, outputBitstream);
    F(NV_ENC_PIC_PARAMS, completionEvent);
    F(NV_ENC_PIC_PARAMS, bufferFmt);
    F(NV_ENC_PIC_PARAMS, pictureStruct);
    F(NV_ENC_PIC_PARAMS, pictureType);
    F(NV_ENC_PIC_PARAMS, codecPicParams);
    F(NV_ENC_PIC_PARAMS, meHintCountsPerBlock);
    F(NV_ENC_PIC_PARAMS, meExternalHints);
    F(NV_ENC_PIC_PARAMS, reserved1);
    F(NV_ENC_PIC_PARAMS, reserved2);
    F(NV_ENC_PIC_PARAMS, qpDeltaMap);
    F(NV_ENC_PIC_PARAMS, qpDeltaMapSize);
    F(NV_ENC_PIC_PARAMS, reservedBitFields);
    F(NV_ENC_PIC_PARAMS, meHintRefPicDist);
    F(NV_ENC_PIC_PARAMS, alphaBuffer);
    F(NV_ENC_PIC_PARAMS, meExternalSbHints);
    F(NV_ENC_PIC_PARAMS, meSbHintsCount);
    F(NV_ENC_PIC_PARAMS, stateBufferIdx);
    F(NV_ENC_PIC_PARAMS, outputReconBuffer);
    F(NV_ENC_PIC_PARAMS, reserved3);
    F(NV_ENC_PIC_PARAMS, reserved4);
    END();

    S(NV_ENC_LOCK_BITSTREAM);
    F(NV_ENC_LOCK_BITSTREAM, version);
    B(NV_ENC_LOCK_BITSTREAM, doNotWait);
    B(NV_ENC_LOCK_BITSTREAM, ltrFrame);
    B(NV_ENC_LOCK_BITSTREAM, getRCStats);
    B(NV_ENC_LOCK_BITSTREAM, reservedBitFields);
    F(NV_ENC_LOCK_BITSTREAM, outputBitstream);
    F(NV_ENC_LOCK_BITSTREAM, sliceOffsets);
    F(NV_ENC_LOCK_BITSTREAM, frameIdx);
    F(NV_ENC_LOCK_BITSTREAM, hwEncodeStatus);
    F(NV_ENC_LOCK_BITSTREAM, numSlices);
    F(NV_ENC_LOCK_BITSTREAM, bitstreamSizeInBytes);
    F(NV_ENC_LOCK_BITSTREAM, outputTimeStamp);
    F(NV_ENC_LOCK_BITSTREAM, outputDuration);
    F(NV_ENC_LOCK_BITSTREAM, bitstreamBufferPtr);
    F(NV_ENC_LOCK_BITSTREAM, pictureType);
    F(NV_ENC_LOCK_BITSTREAM, pictureStruct);
    F(NV_ENC_LOCK_BITSTREAM, frameAvgQP);
    F(NV_ENC_LOCK_BITSTREAM, frameSatd);
    F(NV_ENC_LOCK_BITSTREAM, ltrFrameIdx);
    F(NV_ENC_LOCK_BITSTREAM, ltrFrameBitmap);
    F(NV_ENC_LOCK_BITSTREAM, temporalId);
    F(NV_ENC_LOCK_BITSTREAM, intraMBCount);
    F(NV_ENC_LOCK_BITSTREAM, interMBCount);
    F(NV_ENC_LOCK_BITSTREAM, averageMVX);
    F(NV_ENC_LOCK_BITSTREAM, averageMVY);
    F(NV_ENC_LOCK_BITSTREAM, alphaLayerSizeInBytes);
    F(NV_ENC_LOCK_BITSTREAM, outputStatsPtrSize);
    F(NV_ENC_LOCK_BITSTREAM, outputStatsPtr);
    F(NV_ENC_LOCK_BITSTREAM, frameIdxDisplay);
    F(NV_ENC_LOCK_BITSTREAM, reserved1);
    F(NV_ENC_LOCK_BITSTREAM, reserved2);
    F(NV_ENC_LOCK_BITSTREAM, reservedInternal);
    END();

    S(NV_ENC_LOCK_INPUT_BUFFER);
    F(NV_ENC_LOCK_INPUT_BUFFER, version);
    B(NV_ENC_LOCK_INPUT_BUFFER, doNotWait);
    B(NV_ENC_LOCK_INPUT_BUFFER, reservedBitFields);
    F(NV_ENC_LOCK_INPUT_BUFFER, inputBuffer);
    F(NV_ENC_LOCK_INPUT_BUFFER, bufferDataPtr);
    F(NV_ENC_LOCK_INPUT_BUFFER, pitch);
    F(NV_ENC_LOCK_INPUT_BUFFER, reserved1);
    F(NV_ENC_LOCK_INPUT_BUFFER, reserved2);
    END();

    S(NV_ENC_MAP_INPUT_RESOURCE);
    F(NV_ENC_MAP_INPUT_RESOURCE, version);
    F(NV_ENC_MAP_INPUT_RESOURCE, subResourceIndex);
    F(NV_ENC_MAP_INPUT_RESOURCE, inputResource);
    F(NV_ENC_MAP_INPUT_RESOURCE, registeredResource);
    F(NV_ENC_MAP_INPUT_RESOURCE, mappedResource);
    F(NV_ENC_MAP_INPUT_RESOURCE, mappedBufferFmt);
    F(NV_ENC_MAP_INPUT_RESOURCE, reserved1);
    F(NV_ENC_MAP_INPUT_RESOURCE, reserved2);
    END();

    S(NV_ENC_REGISTER_RESOURCE);
    F(NV_ENC_REGISTER_RESOURCE, version);
    F(NV_ENC_REGISTER_RESOURCE, resourceType);
    F(NV_ENC_REGISTER_RESOURCE, width);
    F(NV_ENC_REGISTER_RESOURCE, height);
    F(NV_ENC_REGISTER_RESOURCE, pitch);
    F(NV_ENC_REGISTER_RESOURCE, subResourceIndex);
    F(NV_ENC_REGISTER_RESOURCE, resourceToRegister);
    F(NV_ENC_REGISTER_RESOURCE, registeredResource);
    F(NV_ENC_REGISTER_RESOURCE, bufferFormat);
    F(NV_ENC_REGISTER_RESOURCE, bufferUsage);
    F(NV_ENC_REGISTER_RESOURCE, pInputFencePoint);
    F(NV_ENC_REGISTER_RESOURCE, chromaOffset);
    F(NV_ENC_REGISTER_RESOURCE, reserved1);
    F(NV_ENC_REGISTER_RESOURCE, reserved2);
    END();

    S(NV_ENC_SEQUENCE_PARAM_PAYLOAD);
    F(NV_ENC_SEQUENCE_PARAM_PAYLOAD, version);
    F(NV_ENC_SEQUENCE_PARAM_PAYLOAD, inBufferSize);
    F(NV_ENC_SEQUENCE_PARAM_PAYLOAD, spsId);
    F(NV_ENC_SEQUENCE_PARAM_PAYLOAD, ppsId);
    F(NV_ENC_SEQUENCE_PARAM_PAYLOAD, spsppsBuffer);
    F(NV_ENC_SEQUENCE_PARAM_PAYLOAD, outSPSPPSPayloadSize);
    F(NV_ENC_SEQUENCE_PARAM_PAYLOAD, reserved);
    F(NV_ENC_SEQUENCE_PARAM_PAYLOAD, reserved2);
    END();

    S(NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS);
    F(NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS, version);
    F(NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS, deviceType);
    F(NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS, device);
    F(NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS, reserved);
    F(NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS, apiVersion);
    F(NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS, reserved1);
    F(NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS, reserved2);
    END();

    S(NV_ENCODE_API_FUNCTION_LIST);
    F(NV_ENCODE_API_FUNCTION_LIST, version);
    F(NV_ENCODE_API_FUNCTION_LIST, reserved);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncOpenEncodeSession);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncGetEncodeGUIDCount);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncGetEncodeProfileGUIDCount);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncGetEncodeProfileGUIDs);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncGetEncodeGUIDs);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncGetInputFormatCount);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncGetInputFormats);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncGetEncodeCaps);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncGetEncodePresetCount);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncGetEncodePresetGUIDs);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncGetEncodePresetConfig);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncInitializeEncoder);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncCreateInputBuffer);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncDestroyInputBuffer);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncCreateBitstreamBuffer);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncDestroyBitstreamBuffer);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncEncodePicture);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncLockBitstream);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncUnlockBitstream);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncLockInputBuffer);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncUnlockInputBuffer);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncGetEncodeStats);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncGetSequenceParams);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncRegisterAsyncEvent);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncUnregisterAsyncEvent);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncMapInputResource);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncUnmapInputResource);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncDestroyEncoder);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncInvalidateRefFrames);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncOpenEncodeSessionEx);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncRegisterResource);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncUnregisterResource);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncReconfigureEncoder);
    F(NV_ENCODE_API_FUNCTION_LIST, reserved1);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncCreateMVBuffer);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncDestroyMVBuffer);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncRunMotionEstimationOnly);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncGetLastErrorString);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncSetIOCudaStreams);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncGetEncodePresetConfigEx);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncGetSequenceParamEx);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncRestoreEncoderState);
    F(NV_ENCODE_API_FUNCTION_LIST, nvEncLookaheadPicture);
    F(NV_ENCODE_API_FUNCTION_LIST, reserved2);
    END();

    /* dynlink_cuda.h: the width of a device pointer, then the 2D copy
     * descriptor. */
    printf("k!(CUDEVICEPTR_SIZE, %lu);\n", (unsigned long)sizeof(CUdeviceptr));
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

    /* In the header, not yet defined in Rust: not needed by the first
     * release. Their sizes are recorded so the census is complete. */
    DEFERRED(NVENC_RECT);
    DEFERRED(NV_ENC_RESTORE_ENCODER_STATE_PARAMS);
    DEFERRED(NV_ENC_OUTPUT_STATS_BLOCK);
    DEFERRED(NV_ENC_OUTPUT_STATS_ROW);
    DEFERRED(NV_ENC_ENCODE_OUT_PARAMS);
    DEFERRED(NV_ENC_LOOKAHEAD_PIC_PARAMS);
    DEFERRED(NV_ENC_MVECTOR);
    DEFERRED(NV_ENC_H264_MV_DATA);
    DEFERRED(NV_ENC_HEVC_MV_DATA);
    DEFERRED(NV_ENC_CREATE_MV_BUFFER);
    DEFERRED(NVENC_EXTERNAL_ME_HINT);
    DEFERRED(NVENC_EXTERNAL_ME_SB_HINT);
    DEFERRED(NV_ENC_MEONLY_PARAMS);
    DEFERRED(NV_ENC_INPUT_RESOURCE_OPENGL_TEX);
    DEFERRED(NV_ENC_FENCE_POINT_D3D12);
    DEFERRED(NV_ENC_INPUT_RESOURCE_D3D12);
    DEFERRED(NV_ENC_OUTPUT_RESOURCE_D3D12);
    DEFERRED(NV_ENC_STAT);
    DEFERRED(NV_ENC_EVENT_PARAMS);
}

#include "enums.inc.c"
