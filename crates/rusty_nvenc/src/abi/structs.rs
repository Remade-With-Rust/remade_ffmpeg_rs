//! The parameter structs of `nvEncodeAPI.h` (NVENC API 12.1) and their
//! version constants.
//!
//! Field order, names and types follow the header. Each struct, field and
//! bitfield is asserted in `layout.rs` against the C compiler's layout.

use core::ffi::c_void;

use super::{
    bits, c_struct, c_union, struct_version, MAX_NUM_CLOCK_TS, NV_ENC_AV1_PART_SIZE,
    NV_ENC_BFRAME_REF_MODE, NV_ENC_BUFFER_FORMAT, NV_ENC_BUFFER_USAGE, NV_ENC_CAPS,
    NV_ENC_DEVICE_TYPE, NV_ENC_DISPLAY_PIC_STRUCT, NV_ENC_H264_ADAPTIVE_TRANSFORM_MODE,
    NV_ENC_H264_BDIRECT_MODE, NV_ENC_H264_ENTROPY_CODING_MODE, NV_ENC_H264_FMO_MODE,
    NV_ENC_HEVC_CUSIZE, NV_ENC_INPUT_RESOURCE_TYPE, NV_ENC_MEMORY_HEAP, NV_ENC_MULTI_PASS,
    NV_ENC_MV_PRECISION, NV_ENC_NUM_REF_FRAMES, NV_ENC_OUTPUT_STATS_LEVEL,
    NV_ENC_PARAMS_FRAME_FIELD_MODE, NV_ENC_PARAMS_RC_MODE, NV_ENC_PIC_STRUCT, NV_ENC_PIC_TYPE,
    NV_ENC_QP_MAP_MODE, NV_ENC_STEREO_PACKING_MODE, NV_ENC_TUNING_INFO, NV_ENC_VUI_COLOR_PRIMARIES,
    NV_ENC_VUI_MATRIX_COEFFS, NV_ENC_VUI_TRANSFER_CHARACTERISTIC, NV_ENC_VUI_VIDEO_FORMAT,
    VERSION_HIGH_BIT,
};

/// `NV_ENC_INPUT_PTR`: an input buffer or mapped resource, owned by the driver.
pub type NV_ENC_INPUT_PTR = *mut c_void;
/// `NV_ENC_OUTPUT_PTR`: an output bitstream buffer, owned by the driver.
pub type NV_ENC_OUTPUT_PTR = *mut c_void;
/// `NV_ENC_REGISTERED_PTR`: a registered resource, owned by the driver.
pub type NV_ENC_REGISTERED_PTR = *mut c_void;
/// `NV_ENC_CUSTREAM_PTR`: a pointer to a CUDA stream handle.
pub type NV_ENC_CUSTREAM_PTR = *mut c_void;

c_struct! {
    /// `GUID`: the Windows GUID layout, which the header reuses on Linux.
    #[derive(PartialEq, Eq, Hash, Debug)]
    pub struct GUID {
        pub Data1: u32,
        pub Data2: u16,
        pub Data3: u16,
        pub Data4: [u8; 8],
    }
}

c_struct! {
    /// `NV_ENC_CAPS_PARAM`: input to `nvEncGetEncodeCaps`.
    pub struct NV_ENC_CAPS_PARAM {
        pub version: u32,
        pub capsToQuery: NV_ENC_CAPS,
        pub reserved: [u32; 62],
    }
}
/// `NV_ENC_CAPS_PARAM_VER`.
pub const NV_ENC_CAPS_PARAM_VER: u32 = struct_version(1);

c_struct! {
    /// `NV_ENC_CREATE_INPUT_BUFFER`: a system-memory input buffer.
    pub struct NV_ENC_CREATE_INPUT_BUFFER {
        pub version: u32,
        pub width: u32,
        pub height: u32,
        pub memoryHeap: NV_ENC_MEMORY_HEAP,
        pub bufferFmt: NV_ENC_BUFFER_FORMAT,
        pub reserved: u32,
        pub inputBuffer: NV_ENC_INPUT_PTR,
        pub pSysMemBuffer: *mut c_void,
        pub reserved1: [u32; 57],
        pub reserved2: [*mut c_void; 63],
    }
}
/// `NV_ENC_CREATE_INPUT_BUFFER_VER`.
pub const NV_ENC_CREATE_INPUT_BUFFER_VER: u32 = struct_version(1);

c_struct! {
    /// `NV_ENC_CREATE_BITSTREAM_BUFFER`: an output bitstream buffer.
    pub struct NV_ENC_CREATE_BITSTREAM_BUFFER {
        pub version: u32,
        pub size: u32,
        pub memoryHeap: NV_ENC_MEMORY_HEAP,
        pub reserved: u32,
        pub bitstreamBuffer: NV_ENC_OUTPUT_PTR,
        pub bitstreamBufferPtr: *mut c_void,
        pub reserved1: [u32; 58],
        pub reserved2: [*mut c_void; 64],
    }
}
/// `NV_ENC_CREATE_BITSTREAM_BUFFER_VER`.
pub const NV_ENC_CREATE_BITSTREAM_BUFFER_VER: u32 = struct_version(1);

c_struct! {
    /// `NV_ENC_QP`: one QP per picture type.
    pub struct NV_ENC_QP {
        pub qpInterP: u32,
        pub qpInterB: u32,
        pub qpIntra: u32,
    }
}

c_struct! {
    /// `NV_ENC_RC_PARAMS`: rate control.
    pub struct NV_ENC_RC_PARAMS {
        pub version: u32,
        pub rateControlMode: NV_ENC_PARAMS_RC_MODE,
        pub constQP: NV_ENC_QP,
        pub averageBitRate: u32,
        pub maxBitRate: u32,
        pub vbvBufferSize: u32,
        pub vbvInitialDelay: u32,
        pub bitfields: u32,
        pub minQP: NV_ENC_QP,
        pub maxQP: NV_ENC_QP,
        pub initialRCQP: NV_ENC_QP,
        pub temporallayerIdxMask: u32,
        pub temporalLayerQP: [u8; 8],
        pub targetQuality: u8,
        pub targetQualityLSB: u8,
        pub lookaheadDepth: u16,
        pub lowDelayKeyFrameScale: u8,
        pub yDcQPIndexOffset: i8,
        pub uDcQPIndexOffset: i8,
        pub vDcQPIndexOffset: i8,
        pub qpMapMode: NV_ENC_QP_MAP_MODE,
        pub multiPass: NV_ENC_MULTI_PASS,
        pub alphaLayerBitrateRatio: u32,
        pub cbQPIndexOffset: i8,
        pub crQPIndexOffset: i8,
        pub reserved2: u16,
        pub reserved: [u32; 4],
    }
}
bits! { NV_ENC_RC_PARAMS.bitfields {
    enableMinQP: 1,
    enableMaxQP: 1,
    enableInitialRCQP: 1,
    enableAQ: 1,
    reservedBitField1: 1,
    enableLookahead: 1,
    disableIadapt: 1,
    disableBadapt: 1,
    enableTemporalAQ: 1,
    zeroReorderDelay: 1,
    enableNonRefP: 1,
    strictGOPTarget: 1,
    aqStrength: 4,
    enableExtLookahead: 1,
    reservedBitFields: 15,
} }
/// `NV_ENC_RC_PARAMS_VER`.
pub const NV_ENC_RC_PARAMS_VER: u32 = struct_version(1);

c_struct! {
    /// `NV_ENC_CLOCK_TIMESTAMP_SET`: one clock timestamp of a time code.
    pub struct NV_ENC_CLOCK_TIMESTAMP_SET {
        pub bitfields: u32,
        pub timeOffset: u32,
    }
}
bits! { NV_ENC_CLOCK_TIMESTAMP_SET.bitfields {
    countingType: 1,
    discontinuityFlag: 1,
    cntDroppedFrames: 1,
    nFrames: 8,
    secondsValue: 6,
    minutesValue: 6,
    hoursValue: 5,
    reserved2: 4,
} }

c_struct! {
    /// `NV_ENC_TIME_CODE`.
    pub struct NV_ENC_TIME_CODE {
        pub displayPicStruct: NV_ENC_DISPLAY_PIC_STRUCT,
        pub clockTimestamp: [NV_ENC_CLOCK_TIMESTAMP_SET; MAX_NUM_CLOCK_TS],
    }
}

c_struct! {
    /// `NV_ENC_CONFIG_H264_VUI_PARAMETERS`: VUI for H.264 and HEVC.
    pub struct NV_ENC_CONFIG_H264_VUI_PARAMETERS {
        pub overscanInfoPresentFlag: u32,
        pub overscanInfo: u32,
        pub videoSignalTypePresentFlag: u32,
        pub videoFormat: NV_ENC_VUI_VIDEO_FORMAT,
        pub videoFullRangeFlag: u32,
        pub colourDescriptionPresentFlag: u32,
        pub colourPrimaries: NV_ENC_VUI_COLOR_PRIMARIES,
        pub transferCharacteristics: NV_ENC_VUI_TRANSFER_CHARACTERISTIC,
        pub colourMatrix: NV_ENC_VUI_MATRIX_COEFFS,
        pub chromaSampleLocationFlag: u32,
        pub chromaSampleLocationTop: u32,
        pub chromaSampleLocationBot: u32,
        pub bitstreamRestrictionFlag: u32,
        pub timingInfoPresentFlag: u32,
        pub numUnitInTicks: u32,
        pub timeScale: u32,
        pub reserved: [u32; 12],
    }
}
/// `NV_ENC_CONFIG_HEVC_VUI_PARAMETERS`: the same struct as the H.264 one.
pub type NV_ENC_CONFIG_HEVC_VUI_PARAMETERS = NV_ENC_CONFIG_H264_VUI_PARAMETERS;

c_struct! {
    /// `NVENC_EXTERNAL_ME_HINT_COUNTS_PER_BLOCKTYPE`.
    pub struct NVENC_EXTERNAL_ME_HINT_COUNTS_PER_BLOCKTYPE {
        pub bitfields: u32,
        pub reserved1: [u32; 3],
    }
}
bits! { NVENC_EXTERNAL_ME_HINT_COUNTS_PER_BLOCKTYPE.bitfields {
    numCandsPerBlk16x16: 4,
    numCandsPerBlk16x8: 4,
    numCandsPerBlk8x16: 4,
    numCandsPerBlk8x8: 4,
    numCandsPerSb: 8,
    reserved: 8,
} }

c_struct! {
    /// `NV_ENC_CONFIG_H264`: H.264 encoder configuration.
    pub struct NV_ENC_CONFIG_H264 {
        pub bitfields: u32,
        pub level: u32,
        pub idrPeriod: u32,
        pub separateColourPlaneFlag: u32,
        pub disableDeblockingFilterIDC: u32,
        pub numTemporalLayers: u32,
        pub spsId: u32,
        pub ppsId: u32,
        pub adaptiveTransformMode: NV_ENC_H264_ADAPTIVE_TRANSFORM_MODE,
        pub fmoMode: NV_ENC_H264_FMO_MODE,
        pub bdirectMode: NV_ENC_H264_BDIRECT_MODE,
        pub entropyCodingMode: NV_ENC_H264_ENTROPY_CODING_MODE,
        pub stereoMode: NV_ENC_STEREO_PACKING_MODE,
        pub intraRefreshPeriod: u32,
        pub intraRefreshCnt: u32,
        pub maxNumRefFrames: u32,
        pub sliceMode: u32,
        pub sliceModeData: u32,
        pub h264VUIParameters: NV_ENC_CONFIG_H264_VUI_PARAMETERS,
        pub ltrNumFrames: u32,
        pub ltrTrustMode: u32,
        pub chromaFormatIDC: u32,
        pub maxTemporalLayers: u32,
        pub useBFramesAsRef: NV_ENC_BFRAME_REF_MODE,
        pub numRefL0: NV_ENC_NUM_REF_FRAMES,
        pub numRefL1: NV_ENC_NUM_REF_FRAMES,
        pub reserved1: [u32; 267],
        pub reserved2: [*mut c_void; 64],
    }
}
bits! { NV_ENC_CONFIG_H264.bitfields {
    enableTemporalSVC: 1,
    enableStereoMVC: 1,
    hierarchicalPFrames: 1,
    hierarchicalBFrames: 1,
    outputBufferingPeriodSEI: 1,
    outputPictureTimingSEI: 1,
    outputAUD: 1,
    disableSPSPPS: 1,
    outputFramePackingSEI: 1,
    outputRecoveryPointSEI: 1,
    enableIntraRefresh: 1,
    enableConstrainedEncoding: 1,
    repeatSPSPPS: 1,
    enableVFR: 1,
    enableLTR: 1,
    qpPrimeYZeroTransformBypassFlag: 1,
    useConstrainedIntraPred: 1,
    enableFillerDataInsertion: 1,
    disableSVCPrefixNalu: 1,
    enableScalabilityInfoSEI: 1,
    singleSliceIntraRefresh: 1,
    enableTimeCode: 1,
    reservedBitFields: 10,
} }

c_struct! {
    /// `NV_ENC_CONFIG_HEVC`: HEVC encoder configuration.
    pub struct NV_ENC_CONFIG_HEVC {
        pub level: u32,
        pub tier: u32,
        pub minCUSize: NV_ENC_HEVC_CUSIZE,
        pub maxCUSize: NV_ENC_HEVC_CUSIZE,
        pub bitfields: u32,
        pub idrPeriod: u32,
        pub intraRefreshPeriod: u32,
        pub intraRefreshCnt: u32,
        pub maxNumRefFramesInDPB: u32,
        pub ltrNumFrames: u32,
        pub vpsId: u32,
        pub spsId: u32,
        pub ppsId: u32,
        pub sliceMode: u32,
        pub sliceModeData: u32,
        pub maxTemporalLayersMinus1: u32,
        pub hevcVUIParameters: NV_ENC_CONFIG_HEVC_VUI_PARAMETERS,
        pub ltrTrustMode: u32,
        pub useBFramesAsRef: NV_ENC_BFRAME_REF_MODE,
        pub numRefL0: NV_ENC_NUM_REF_FRAMES,
        pub numRefL1: NV_ENC_NUM_REF_FRAMES,
        pub reserved1: [u32; 214],
        pub reserved2: [*mut c_void; 64],
    }
}
bits! { NV_ENC_CONFIG_HEVC.bitfields {
    useConstrainedIntraPred: 1,
    disableDeblockAcrossSliceBoundary: 1,
    outputBufferingPeriodSEI: 1,
    outputPictureTimingSEI: 1,
    outputAUD: 1,
    enableLTR: 1,
    disableSPSPPS: 1,
    repeatSPSPPS: 1,
    enableIntraRefresh: 1,
    chromaFormatIDC: 2,
    pixelBitDepthMinus8: 3,
    enableFillerDataInsertion: 1,
    enableConstrainedEncoding: 1,
    enableAlphaLayerEncoding: 1,
    singleSliceIntraRefresh: 1,
    outputRecoveryPointSEI: 1,
    outputTimeCodeSEI: 1,
    reserved: 12,
} }

c_struct! {
    /// `NV_ENC_FILM_GRAIN_PARAMS_AV1`: AV1 film grain synthesis parameters.
    pub struct NV_ENC_FILM_GRAIN_PARAMS_AV1 {
        pub bitfields: u32,
        pub pointYValue: [u8; 14],
        pub pointYScaling: [u8; 14],
        pub pointCbValue: [u8; 10],
        pub pointCbScaling: [u8; 10],
        pub pointCrValue: [u8; 10],
        pub pointCrScaling: [u8; 10],
        pub arCoeffsYPlus128: [u8; 24],
        pub arCoeffsCbPlus128: [u8; 25],
        pub arCoeffsCrPlus128: [u8; 25],
        pub reserved2: [u8; 2],
        pub cbMult: u8,
        pub cbLumaMult: u8,
        pub cbOffset: u16,
        pub crMult: u8,
        pub crLumaMult: u8,
        pub crOffset: u16,
    }
}
bits! { NV_ENC_FILM_GRAIN_PARAMS_AV1.bitfields {
    applyGrain: 1,
    chromaScalingFromLuma: 1,
    overlapFlag: 1,
    clipToRestrictedRange: 1,
    grainScalingMinus8: 2,
    arCoeffLag: 2,
    numYPoints: 4,
    numCbPoints: 4,
    numCrPoints: 4,
    arCoeffShiftMinus6: 2,
    grainScaleShift: 2,
    reserved1: 8,
} }

c_struct! {
    /// `NV_ENC_CONFIG_AV1`: AV1 encoder configuration.
    pub struct NV_ENC_CONFIG_AV1 {
        pub level: u32,
        pub tier: u32,
        pub minPartSize: NV_ENC_AV1_PART_SIZE,
        pub maxPartSize: NV_ENC_AV1_PART_SIZE,
        pub bitfields: u32,
        pub idrPeriod: u32,
        pub intraRefreshPeriod: u32,
        pub intraRefreshCnt: u32,
        pub maxNumRefFramesInDPB: u32,
        pub numTileColumns: u32,
        pub numTileRows: u32,
        pub tileWidths: *mut u32,
        pub tileHeights: *mut u32,
        pub maxTemporalLayersMinus1: u32,
        pub colorPrimaries: NV_ENC_VUI_COLOR_PRIMARIES,
        pub transferCharacteristics: NV_ENC_VUI_TRANSFER_CHARACTERISTIC,
        pub matrixCoefficients: NV_ENC_VUI_MATRIX_COEFFS,
        pub colorRange: u32,
        pub chromaSamplePosition: u32,
        pub useBFramesAsRef: NV_ENC_BFRAME_REF_MODE,
        pub filmGrainParams: *mut NV_ENC_FILM_GRAIN_PARAMS_AV1,
        pub numFwdRefs: NV_ENC_NUM_REF_FRAMES,
        pub numBwdRefs: NV_ENC_NUM_REF_FRAMES,
        pub reserved1: [u32; 235],
        pub reserved2: [*mut c_void; 62],
    }
}
bits! { NV_ENC_CONFIG_AV1.bitfields {
    outputAnnexBFormat: 1,
    enableTimingInfo: 1,
    enableDecoderModelInfo: 1,
    enableFrameIdNumbers: 1,
    disableSeqHdr: 1,
    repeatSeqHdr: 1,
    enableIntraRefresh: 1,
    chromaFormatIDC: 2,
    enableBitstreamPadding: 1,
    enableCustomTileConfig: 1,
    enableFilmGrainParams: 1,
    inputPixelBitDepthMinus8: 3,
    pixelBitDepthMinus8: 3,
    reserved: 14,
} }

c_struct! {
    /// `NV_ENC_CONFIG_H264_MEONLY`: H.264 motion-estimation-only configuration.
    pub struct NV_ENC_CONFIG_H264_MEONLY {
        pub bitfields: u32,
        pub reserved1: [u32; 255],
        pub reserved2: [*mut c_void; 64],
    }
}
bits! { NV_ENC_CONFIG_H264_MEONLY.bitfields {
    disablePartition16x16: 1,
    disablePartition8x16: 1,
    disablePartition16x8: 1,
    disablePartition8x8: 1,
    disableIntraSearch: 1,
    bStereoEnable: 1,
    reserved: 26,
} }

c_struct! {
    /// `NV_ENC_CONFIG_HEVC_MEONLY`: HEVC motion-estimation-only configuration.
    pub struct NV_ENC_CONFIG_HEVC_MEONLY {
        pub reserved: [u32; 256],
        pub reserved1: [*mut c_void; 64],
    }
}

c_union! {
    /// `NV_ENC_CODEC_CONFIG`: the codec-specific part of [`NV_ENC_CONFIG`].
    pub union NV_ENC_CODEC_CONFIG {
        pub h264Config: NV_ENC_CONFIG_H264,
        pub hevcConfig: NV_ENC_CONFIG_HEVC,
        pub av1Config: NV_ENC_CONFIG_AV1,
        pub h264MeOnlyConfig: NV_ENC_CONFIG_H264_MEONLY,
        pub hevcMeOnlyConfig: NV_ENC_CONFIG_HEVC_MEONLY,
        pub reserved: [u32; 320],
    }
}

c_struct! {
    /// `NV_ENC_CONFIG`: encoder configuration.
    pub struct NV_ENC_CONFIG {
        pub version: u32,
        pub profileGUID: GUID,
        pub gopLength: u32,
        pub frameIntervalP: i32,
        pub monoChromeEncoding: u32,
        pub frameFieldMode: NV_ENC_PARAMS_FRAME_FIELD_MODE,
        pub mvPrecision: NV_ENC_MV_PRECISION,
        pub rcParams: NV_ENC_RC_PARAMS,
        pub encodeCodecConfig: NV_ENC_CODEC_CONFIG,
        pub reserved: [u32; 278],
        pub reserved2: [*mut c_void; 64],
    }
}
/// `NV_ENC_CONFIG_VER`.
pub const NV_ENC_CONFIG_VER: u32 = struct_version(8) | VERSION_HIGH_BIT;

c_struct! {
    /// `NV_ENC_INITIALIZE_PARAMS`: input to `nvEncInitializeEncoder`.
    pub struct NV_ENC_INITIALIZE_PARAMS {
        pub version: u32,
        pub encodeGUID: GUID,
        pub presetGUID: GUID,
        pub encodeWidth: u32,
        pub encodeHeight: u32,
        pub darWidth: u32,
        pub darHeight: u32,
        pub frameRateNum: u32,
        pub frameRateDen: u32,
        pub enableEncodeAsync: u32,
        pub enablePTD: u32,
        pub bitfields: u32,
        pub privDataSize: u32,
        pub privData: *mut c_void,
        pub encodeConfig: *mut NV_ENC_CONFIG,
        pub maxEncodeWidth: u32,
        pub maxEncodeHeight: u32,
        pub maxMEHintCountsPerBlock: [NVENC_EXTERNAL_ME_HINT_COUNTS_PER_BLOCKTYPE; 2],
        pub tuningInfo: NV_ENC_TUNING_INFO,
        pub bufferFormat: NV_ENC_BUFFER_FORMAT,
        pub numStateBuffers: u32,
        pub outputStatsLevel: NV_ENC_OUTPUT_STATS_LEVEL,
        pub reserved: [u32; 285],
        pub reserved2: [*mut c_void; 64],
    }
}
bits! { NV_ENC_INITIALIZE_PARAMS.bitfields {
    reportSliceOffsets: 1,
    enableSubFrameWrite: 1,
    enableExternalMEHints: 1,
    enableMEOnlyMode: 1,
    enableWeightedPrediction: 1,
    splitEncodeMode: 4,
    enableOutputInVidmem: 1,
    enableReconFrameOutput: 1,
    enableOutputStats: 1,
    reservedBitFields: 20,
} }
/// `NV_ENC_INITIALIZE_PARAMS_VER`.
pub const NV_ENC_INITIALIZE_PARAMS_VER: u32 = struct_version(6) | VERSION_HIGH_BIT;

c_struct! {
    /// `NV_ENC_RECONFIGURE_PARAMS`: input to `nvEncReconfigureEncoder`.
    pub struct NV_ENC_RECONFIGURE_PARAMS {
        pub version: u32,
        pub reInitEncodeParams: NV_ENC_INITIALIZE_PARAMS,
        pub bitfields: u32,
    }
}
bits! { NV_ENC_RECONFIGURE_PARAMS.bitfields {
    resetEncoder: 1,
    forceIDR: 1,
    reserved: 30,
} }
/// `NV_ENC_RECONFIGURE_PARAMS_VER`.
pub const NV_ENC_RECONFIGURE_PARAMS_VER: u32 = struct_version(1) | VERSION_HIGH_BIT;

c_struct! {
    /// `NV_ENC_PRESET_CONFIG`: output of `nvEncGetEncodePresetConfigEx`.
    pub struct NV_ENC_PRESET_CONFIG {
        pub version: u32,
        pub presetCfg: NV_ENC_CONFIG,
        pub reserved1: [u32; 255],
        pub reserved2: [*mut c_void; 64],
    }
}
/// `NV_ENC_PRESET_CONFIG_VER`.
pub const NV_ENC_PRESET_CONFIG_VER: u32 = struct_version(4) | VERSION_HIGH_BIT;

c_struct! {
    /// `NV_ENC_PIC_PARAMS_MVC`: MVC picture parameters.
    pub struct NV_ENC_PIC_PARAMS_MVC {
        pub version: u32,
        pub viewID: u32,
        pub temporalID: u32,
        pub priorityID: u32,
        pub reserved1: [u32; 12],
        pub reserved2: [*mut c_void; 8],
    }
}
/// `NV_ENC_PIC_PARAMS_MVC_VER`.
pub const NV_ENC_PIC_PARAMS_MVC_VER: u32 = struct_version(1);

c_union! {
    /// `NV_ENC_PIC_PARAMS_H264_EXT`: H.264 extension picture parameters.
    pub union NV_ENC_PIC_PARAMS_H264_EXT {
        pub mvcPicParams: NV_ENC_PIC_PARAMS_MVC,
        pub reserved1: [u32; 32],
    }
}

c_struct! {
    /// `NV_ENC_SEI_PAYLOAD`: a user SEI message. The header also names it
    /// `NV_ENC_H264_SEI_PAYLOAD` and `NV_ENC_AV1_OBU_PAYLOAD`.
    pub struct NV_ENC_SEI_PAYLOAD {
        pub payloadSize: u32,
        pub payloadType: u32,
        pub payload: *mut u8,
    }
}
/// `NV_ENC_H264_SEI_PAYLOAD`.
pub type NV_ENC_H264_SEI_PAYLOAD = NV_ENC_SEI_PAYLOAD;
/// `NV_ENC_AV1_OBU_PAYLOAD`.
pub type NV_ENC_AV1_OBU_PAYLOAD = NV_ENC_SEI_PAYLOAD;

c_struct! {
    /// `NV_ENC_PIC_PARAMS_H264`: per-picture H.264 parameters.
    pub struct NV_ENC_PIC_PARAMS_H264 {
        pub displayPOCSyntax: u32,
        pub reserved3: u32,
        pub refPicFlag: u32,
        pub colourPlaneId: u32,
        pub forceIntraRefreshWithFrameCnt: u32,
        pub bitfields: u32,
        pub sliceTypeData: *mut u8,
        pub sliceTypeArrayCnt: u32,
        pub seiPayloadArrayCnt: u32,
        pub seiPayloadArray: *mut NV_ENC_SEI_PAYLOAD,
        pub sliceMode: u32,
        pub sliceModeData: u32,
        pub ltrMarkFrameIdx: u32,
        pub ltrUseFrameBitmap: u32,
        pub ltrUsageMode: u32,
        pub forceIntraSliceCount: u32,
        pub forceIntraSliceIdx: *mut u32,
        pub h264ExtPicParams: NV_ENC_PIC_PARAMS_H264_EXT,
        pub timeCode: NV_ENC_TIME_CODE,
        pub reserved: [u32; 203],
        pub reserved2: [*mut c_void; 61],
    }
}
bits! { NV_ENC_PIC_PARAMS_H264.bitfields {
    constrainedFrame: 1,
    sliceModeDataUpdate: 1,
    ltrMarkFrame: 1,
    ltrUseFrames: 1,
    reservedBitFields: 28,
} }

c_struct! {
    /// `NV_ENC_PIC_PARAMS_HEVC`: per-picture HEVC parameters.
    pub struct NV_ENC_PIC_PARAMS_HEVC {
        pub displayPOCSyntax: u32,
        pub refPicFlag: u32,
        pub temporalId: u32,
        pub forceIntraRefreshWithFrameCnt: u32,
        pub bitfields: u32,
        pub sliceTypeData: *mut u8,
        pub sliceTypeArrayCnt: u32,
        pub sliceMode: u32,
        pub sliceModeData: u32,
        pub ltrMarkFrameIdx: u32,
        pub ltrUseFrameBitmap: u32,
        pub ltrUsageMode: u32,
        pub seiPayloadArrayCnt: u32,
        pub reserved: u32,
        pub seiPayloadArray: *mut NV_ENC_SEI_PAYLOAD,
        pub timeCode: NV_ENC_TIME_CODE,
        pub reserved2: [u32; 237],
        pub reserved3: [*mut c_void; 61],
    }
}
bits! { NV_ENC_PIC_PARAMS_HEVC.bitfields {
    constrainedFrame: 1,
    sliceModeDataUpdate: 1,
    ltrMarkFrame: 1,
    ltrUseFrames: 1,
    reservedBitFields: 28,
} }

c_struct! {
    /// `NV_ENC_PIC_PARAMS_AV1`: per-picture AV1 parameters.
    pub struct NV_ENC_PIC_PARAMS_AV1 {
        pub displayPOCSyntax: u32,
        pub refPicFlag: u32,
        pub temporalId: u32,
        pub forceIntraRefreshWithFrameCnt: u32,
        pub bitfields: u32,
        pub numTileColumns: u32,
        pub numTileRows: u32,
        pub tileWidths: *mut u32,
        pub tileHeights: *mut u32,
        pub obuPayloadArrayCnt: u32,
        pub reserved: u32,
        pub obuPayloadArray: *mut NV_ENC_AV1_OBU_PAYLOAD,
        pub filmGrainParams: *mut NV_ENC_FILM_GRAIN_PARAMS_AV1,
        pub reserved2: [u32; 247],
        pub reserved3: [*mut c_void; 61],
    }
}
bits! { NV_ENC_PIC_PARAMS_AV1.bitfields {
    goldenFrameFlag: 1,
    arfFrameFlag: 1,
    arf2FrameFlag: 1,
    bwdFrameFlag: 1,
    overlayFrameFlag: 1,
    showExistingFrameFlag: 1,
    errorResilientModeFlag: 1,
    tileConfigUpdate: 1,
    enableCustomTileConfig: 1,
    filmGrainParamsUpdate: 1,
    reservedBitFields: 22,
} }

c_union! {
    /// `NV_ENC_CODEC_PIC_PARAMS`: the codec-specific part of
    /// [`NV_ENC_PIC_PARAMS`].
    pub union NV_ENC_CODEC_PIC_PARAMS {
        pub h264PicParams: NV_ENC_PIC_PARAMS_H264,
        pub hevcPicParams: NV_ENC_PIC_PARAMS_HEVC,
        pub av1PicParams: NV_ENC_PIC_PARAMS_AV1,
        pub reserved: [u32; 256],
    }
}

c_struct! {
    /// `NV_ENC_PIC_PARAMS`: input to `nvEncEncodePicture`.
    ///
    /// `meExternalHints` and `meExternalSbHints` point at
    /// `NVENC_EXTERNAL_ME_HINT` and `NVENC_EXTERNAL_ME_SB_HINT`, which this
    /// module does not define yet (external motion hints are not in the first
    /// release); they are untyped pointers until it does.
    pub struct NV_ENC_PIC_PARAMS {
        pub version: u32,
        pub inputWidth: u32,
        pub inputHeight: u32,
        pub inputPitch: u32,
        pub encodePicFlags: u32,
        pub frameIdx: u32,
        pub inputTimeStamp: u64,
        pub inputDuration: u64,
        pub inputBuffer: NV_ENC_INPUT_PTR,
        pub outputBitstream: NV_ENC_OUTPUT_PTR,
        pub completionEvent: *mut c_void,
        pub bufferFmt: NV_ENC_BUFFER_FORMAT,
        pub pictureStruct: NV_ENC_PIC_STRUCT,
        pub pictureType: NV_ENC_PIC_TYPE,
        pub codecPicParams: NV_ENC_CODEC_PIC_PARAMS,
        pub meHintCountsPerBlock: [NVENC_EXTERNAL_ME_HINT_COUNTS_PER_BLOCKTYPE; 2],
        pub meExternalHints: *mut c_void,
        pub reserved1: [u32; 6],
        pub reserved2: [*mut c_void; 2],
        pub qpDeltaMap: *mut i8,
        pub qpDeltaMapSize: u32,
        pub reservedBitFields: u32,
        pub meHintRefPicDist: [u16; 2],
        pub alphaBuffer: NV_ENC_INPUT_PTR,
        pub meExternalSbHints: *mut c_void,
        pub meSbHintsCount: u32,
        pub stateBufferIdx: u32,
        pub outputReconBuffer: NV_ENC_OUTPUT_PTR,
        pub reserved3: [u32; 284],
        pub reserved4: [*mut c_void; 57],
    }
}
/// `NV_ENC_PIC_PARAMS_VER`.
pub const NV_ENC_PIC_PARAMS_VER: u32 = struct_version(6) | VERSION_HIGH_BIT;

c_struct! {
    /// `NV_ENC_LOCK_BITSTREAM`: input and output of `nvEncLockBitstream`.
    pub struct NV_ENC_LOCK_BITSTREAM {
        pub version: u32,
        pub bitfields: u32,
        pub outputBitstream: *mut c_void,
        pub sliceOffsets: *mut u32,
        pub frameIdx: u32,
        pub hwEncodeStatus: u32,
        pub numSlices: u32,
        pub bitstreamSizeInBytes: u32,
        pub outputTimeStamp: u64,
        pub outputDuration: u64,
        pub bitstreamBufferPtr: *mut c_void,
        pub pictureType: NV_ENC_PIC_TYPE,
        pub pictureStruct: NV_ENC_PIC_STRUCT,
        pub frameAvgQP: u32,
        pub frameSatd: u32,
        pub ltrFrameIdx: u32,
        pub ltrFrameBitmap: u32,
        pub temporalId: u32,
        pub intraMBCount: u32,
        pub interMBCount: u32,
        pub averageMVX: i32,
        pub averageMVY: i32,
        pub alphaLayerSizeInBytes: u32,
        pub outputStatsPtrSize: u32,
        pub outputStatsPtr: *mut c_void,
        pub frameIdxDisplay: u32,
        pub reserved1: [u32; 220],
        pub reserved2: [*mut c_void; 63],
        pub reservedInternal: [u32; 8],
    }
}
bits! { NV_ENC_LOCK_BITSTREAM.bitfields {
    doNotWait: 1,
    ltrFrame: 1,
    getRCStats: 1,
    reservedBitFields: 29,
} }
/// `NV_ENC_LOCK_BITSTREAM_VER`.
pub const NV_ENC_LOCK_BITSTREAM_VER: u32 = struct_version(1) | VERSION_HIGH_BIT;

c_struct! {
    /// `NV_ENC_LOCK_INPUT_BUFFER`: input and output of `nvEncLockInputBuffer`.
    pub struct NV_ENC_LOCK_INPUT_BUFFER {
        pub version: u32,
        pub bitfields: u32,
        pub inputBuffer: NV_ENC_INPUT_PTR,
        pub bufferDataPtr: *mut c_void,
        pub pitch: u32,
        pub reserved1: [u32; 251],
        pub reserved2: [*mut c_void; 64],
    }
}
bits! { NV_ENC_LOCK_INPUT_BUFFER.bitfields {
    doNotWait: 1,
    reservedBitFields: 31,
} }
/// `NV_ENC_LOCK_INPUT_BUFFER_VER`.
pub const NV_ENC_LOCK_INPUT_BUFFER_VER: u32 = struct_version(1);

c_struct! {
    /// `NV_ENC_EVENT_PARAMS`: input to `nvEncRegisterAsyncEvent` and
    /// `nvEncUnregisterAsyncEvent`.
    pub struct NV_ENC_EVENT_PARAMS {
        pub version: u32,
        pub reserved: u32,
        pub completionEvent: *mut c_void,
        pub reserved1: [u32; 254],
        pub reserved2: [*mut c_void; 64],
    }
}
/// `NV_ENC_EVENT_PARAMS_VER`.
pub const NV_ENC_EVENT_PARAMS_VER: u32 = struct_version(1);
// The C dumps list this struct by size and alignment only (`deferred
// NV_ENC_EVENT_PARAMS 1544 8`, both systems). With these offsets there is no
// room for padding, so the fields are where C puts them. In 12.1 `reserved1`
// has 253 words and padding behind them; 12.2 made that a 254th word. (The
// driver is 64-bit only; the crate also compiles where pointers are smaller.)
#[cfg(target_pointer_width = "64")]
const _: () = {
    use core::mem::{align_of, offset_of, size_of};
    assert!(size_of::<NV_ENC_EVENT_PARAMS>() == 1544 && align_of::<NV_ENC_EVENT_PARAMS>() == 8);
    assert!(offset_of!(NV_ENC_EVENT_PARAMS, completionEvent) == 8);
    assert!(offset_of!(NV_ENC_EVENT_PARAMS, reserved1) == 16);
    assert!(offset_of!(NV_ENC_EVENT_PARAMS, reserved2) == 16 + 254 * 4);
};

c_struct! {
    /// `NV_ENC_MAP_INPUT_RESOURCE`: input and output of `nvEncMapInputResource`.
    pub struct NV_ENC_MAP_INPUT_RESOURCE {
        pub version: u32,
        pub subResourceIndex: u32,
        pub inputResource: *mut c_void,
        pub registeredResource: NV_ENC_REGISTERED_PTR,
        pub mappedResource: NV_ENC_INPUT_PTR,
        pub mappedBufferFmt: NV_ENC_BUFFER_FORMAT,
        pub reserved1: [u32; 251],
        pub reserved2: [*mut c_void; 63],
    }
}
/// `NV_ENC_MAP_INPUT_RESOURCE_VER`.
pub const NV_ENC_MAP_INPUT_RESOURCE_VER: u32 = struct_version(4);

c_struct! {
    /// `NV_ENC_REGISTER_RESOURCE`: input and output of `nvEncRegisterResource`.
    ///
    /// `pInputFencePoint` points at `NV_ENC_FENCE_POINT_D3D12`, which belongs
    /// to the Direct3D 12 path and is not defined here yet.
    pub struct NV_ENC_REGISTER_RESOURCE {
        pub version: u32,
        pub resourceType: NV_ENC_INPUT_RESOURCE_TYPE,
        pub width: u32,
        pub height: u32,
        pub pitch: u32,
        pub subResourceIndex: u32,
        pub resourceToRegister: *mut c_void,
        pub registeredResource: NV_ENC_REGISTERED_PTR,
        pub bufferFormat: NV_ENC_BUFFER_FORMAT,
        pub bufferUsage: NV_ENC_BUFFER_USAGE,
        pub pInputFencePoint: *mut c_void,
        pub chromaOffset: [u32; 2],
        pub reserved1: [u32; 245],
        pub reserved2: [*mut c_void; 61],
    }
}
/// `NV_ENC_REGISTER_RESOURCE_VER`.
pub const NV_ENC_REGISTER_RESOURCE_VER: u32 = struct_version(4);

c_struct! {
    /// `NV_ENC_SEQUENCE_PARAM_PAYLOAD`: input and output of
    /// `nvEncGetSequenceParams` (SPS/PPS, or the AV1 sequence header).
    pub struct NV_ENC_SEQUENCE_PARAM_PAYLOAD {
        pub version: u32,
        pub inBufferSize: u32,
        pub spsId: u32,
        pub ppsId: u32,
        pub spsppsBuffer: *mut c_void,
        pub outSPSPPSPayloadSize: *mut u32,
        pub reserved: [u32; 250],
        pub reserved2: [*mut c_void; 64],
    }
}
/// `NV_ENC_SEQUENCE_PARAM_PAYLOAD_VER`.
pub const NV_ENC_SEQUENCE_PARAM_PAYLOAD_VER: u32 = struct_version(1);

c_struct! {
    /// `NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS`: input to `nvEncOpenEncodeSessionEx`.
    pub struct NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS {
        pub version: u32,
        pub deviceType: NV_ENC_DEVICE_TYPE,
        pub device: *mut c_void,
        pub reserved: *mut c_void,
        pub apiVersion: u32,
        pub reserved1: [u32; 253],
        pub reserved2: [*mut c_void; 64],
    }
}
/// `NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER`.
pub const NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER: u32 = struct_version(1);
