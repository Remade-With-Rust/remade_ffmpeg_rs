//! The enums and flag constants of `cuviddec.h` and `nvcuvid.h`.

use super::c_enum;

c_enum! {
    /// `cudaVideoCodec`, without its uncompressed (YUV) codes.
    cudaVideoCodec {
        cudaVideoCodec_MPEG1 = 0,
        cudaVideoCodec_MPEG2 = 1,
        cudaVideoCodec_MPEG4 = 2,
        cudaVideoCodec_VC1 = 3,
        cudaVideoCodec_H264 = 4,
        cudaVideoCodec_JPEG = 5,
        cudaVideoCodec_H264_SVC = 6,
        cudaVideoCodec_H264_MVC = 7,
        cudaVideoCodec_HEVC = 8,
        cudaVideoCodec_VP8 = 9,
        cudaVideoCodec_VP9 = 10,
        cudaVideoCodec_AV1 = 11,
        cudaVideoCodec_NumCodecs = 12,
    }
}

c_enum! {
    /// `cudaVideoSurfaceFormat`: the layout of a mapped output frame.
    cudaVideoSurfaceFormat {
        cudaVideoSurfaceFormat_NV12 = 0,
        cudaVideoSurfaceFormat_P016 = 1,
        cudaVideoSurfaceFormat_YUV444 = 2,
        cudaVideoSurfaceFormat_YUV444_16Bit = 3,
    }
}

c_enum! {
    /// `cudaVideoDeinterlaceMode`.
    cudaVideoDeinterlaceMode {
        cudaVideoDeinterlaceMode_Weave = 0,
        cudaVideoDeinterlaceMode_Bob = 1,
        cudaVideoDeinterlaceMode_Adaptive = 2,
    }
}

c_enum! {
    /// `cudaVideoChromaFormat`.
    cudaVideoChromaFormat {
        cudaVideoChromaFormat_Monochrome = 0,
        cudaVideoChromaFormat_420 = 1,
        cudaVideoChromaFormat_422 = 2,
        cudaVideoChromaFormat_444 = 3,
    }
}

c_enum! {
    /// `cuvidDecodeStatus`.
    cuvidDecodeStatus {
        cuvidDecodeStatus_Invalid = 0,
        cuvidDecodeStatus_InProgress = 1,
        cuvidDecodeStatus_Success = 2,
        cuvidDecodeStatus_Error = 8,
        cuvidDecodeStatus_Error_Concealed = 9,
    }
}

/// `cudaVideoCreate_Default`.
pub const cudaVideoCreate_Default: u32 = 0;
/// `cudaVideoCreate_PreferCUDA`.
pub const cudaVideoCreate_PreferCUDA: u32 = 1;
/// `cudaVideoCreate_PreferDXVA`.
pub const cudaVideoCreate_PreferDXVA: u32 = 2;
/// `cudaVideoCreate_PreferCUVID`: use the video engine directly.
pub const cudaVideoCreate_PreferCUVID: u32 = 4;

/// `CUVID_PKT_ENDOFSTREAM`: the last packet of the stream.
pub const CUVID_PKT_ENDOFSTREAM: u32 = 0x01;
/// `CUVID_PKT_TIMESTAMP`: the packet's timestamp is valid.
pub const CUVID_PKT_TIMESTAMP: u32 = 0x02;
/// `CUVID_PKT_DISCONTINUITY`: data is missing before this packet.
pub const CUVID_PKT_DISCONTINUITY: u32 = 0x04;
/// `CUVID_PKT_ENDOFPICTURE`: the packet holds exactly one frame or field.
pub const CUVID_PKT_ENDOFPICTURE: u32 = 0x08;
/// `CUVID_PKT_NOTIFY_EOS`: with end-of-stream, ask for a last display
/// callback with a null argument.
pub const CUVID_PKT_NOTIFY_EOS: u32 = 0x10;
