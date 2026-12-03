//! The function-pointer types of `nvEncodeAPI.h` and the function table the
//! driver fills in (`NV_ENCODE_API_FUNCTION_LIST`).
//!
//! `NVENCAPI` is `__stdcall` on Windows and the C convention elsewhere, which
//! is what `extern "system"` means. Every pointer is an `Option`, because the
//! driver may leave an entry null.
//!
//! Parameter structs that this crate does not define yet (motion-estimation
//! only mode, statistics, async events, encoder-state restore, lookahead) are
//! taken as untyped pointers. Nothing calls those entries in the first
//! release.

use core::ffi::{c_char, c_int, c_void};

use super::{
    c_struct, struct_version, GUID, NVENCSTATUS, NV_ENC_BUFFER_FORMAT, NV_ENC_CAPS_PARAM,
    NV_ENC_CREATE_BITSTREAM_BUFFER, NV_ENC_CREATE_INPUT_BUFFER, NV_ENC_CUSTREAM_PTR,
    NV_ENC_INITIALIZE_PARAMS, NV_ENC_INPUT_PTR, NV_ENC_LOCK_BITSTREAM, NV_ENC_LOCK_INPUT_BUFFER,
    NV_ENC_MAP_INPUT_RESOURCE, NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS, NV_ENC_OUTPUT_PTR,
    NV_ENC_PIC_PARAMS, NV_ENC_PRESET_CONFIG, NV_ENC_RECONFIGURE_PARAMS, NV_ENC_REGISTERED_PTR,
    NV_ENC_REGISTER_RESOURCE, NV_ENC_SEQUENCE_PARAM_PAYLOAD, NV_ENC_TUNING_INFO,
};

/// Declares one `PNVENC...` function-pointer type.
macro_rules! api_fn {
    ($(#[$m:meta])* $name:ident ( $($arg:ident : $t:ty),* ) -> $ret:ty) => {
        $(#[$m])*
        pub type $name = Option<unsafe extern "system" fn($($arg: $t),*) -> $ret>;
    };
}

api_fn!(
    /// `NvEncOpenEncodeSession` (deprecated by NVIDIA; use the `Ex` form).
    PNVENCOPENENCODESESSION(device: *mut c_void, deviceType: u32, encoder: *mut *mut c_void) -> NVENCSTATUS
);
api_fn!(
    /// `NvEncGetEncodeGUIDCount`.
    PNVENCGETENCODEGUIDCOUNT(encoder: *mut c_void, encodeGUIDCount: *mut u32) -> NVENCSTATUS
);
api_fn!(
    /// `NvEncGetEncodeGUIDs`.
    PNVENCGETENCODEGUIDS(encoder: *mut c_void, GUIDs: *mut GUID, guidArraySize: u32, GUIDCount: *mut u32) -> NVENCSTATUS
);
api_fn!(
    /// `NvEncGetEncodeProfileGUIDCount`.
    PNVENCGETENCODEPROFILEGUIDCOUNT(encoder: *mut c_void, encodeGUID: GUID, encodeProfileGUIDCount: *mut u32) -> NVENCSTATUS
);
api_fn!(
    /// `NvEncGetEncodeProfileGUIDs`.
    PNVENCGETENCODEPROFILEGUIDS(encoder: *mut c_void, encodeGUID: GUID, profileGUIDs: *mut GUID, guidArraySize: u32, GUIDCount: *mut u32) -> NVENCSTATUS
);
api_fn!(
    /// `NvEncGetInputFormatCount`.
    PNVENCGETINPUTFORMATCOUNT(encoder: *mut c_void, encodeGUID: GUID, inputFmtCount: *mut u32) -> NVENCSTATUS
);
api_fn!(
    /// `NvEncGetInputFormats`.
    PNVENCGETINPUTFORMATS(encoder: *mut c_void, encodeGUID: GUID, inputFmts: *mut NV_ENC_BUFFER_FORMAT, inputFmtArraySize: u32, inputFmtCount: *mut u32) -> NVENCSTATUS
);
api_fn!(
    /// `NvEncGetEncodeCaps`.
    PNVENCGETENCODECAPS(encoder: *mut c_void, encodeGUID: GUID, capsParam: *mut NV_ENC_CAPS_PARAM, capsVal: *mut c_int) -> NVENCSTATUS
);
api_fn!(
    /// `NvEncGetEncodePresetCount`.
    PNVENCGETENCODEPRESETCOUNT(encoder: *mut c_void, encodeGUID: GUID, encodePresetGUIDCount: *mut u32) -> NVENCSTATUS
);
api_fn!(
    /// `NvEncGetEncodePresetGUIDs`.
    PNVENCGETENCODEPRESETGUIDS(encoder: *mut c_void, encodeGUID: GUID, presetGUIDs: *mut GUID, guidArraySize: u32, encodePresetGUIDCount: *mut u32) -> NVENCSTATUS
);
api_fn!(
    /// `NvEncGetEncodePresetConfig`.
    PNVENCGETENCODEPRESETCONFIG(encoder: *mut c_void, encodeGUID: GUID, presetGUID: GUID, presetConfig: *mut NV_ENC_PRESET_CONFIG) -> NVENCSTATUS
);
api_fn!(
    /// `NvEncGetEncodePresetConfigEx`.
    PNVENCGETENCODEPRESETCONFIGEX(encoder: *mut c_void, encodeGUID: GUID, presetGUID: GUID, tuningInfo: NV_ENC_TUNING_INFO, presetConfig: *mut NV_ENC_PRESET_CONFIG) -> NVENCSTATUS
);
api_fn!(
    /// `NvEncInitializeEncoder`.
    PNVENCINITIALIZEENCODER(encoder: *mut c_void, createEncodeParams: *mut NV_ENC_INITIALIZE_PARAMS) -> NVENCSTATUS
);
api_fn!(
    /// `NvEncCreateInputBuffer`.
    PNVENCCREATEINPUTBUFFER(encoder: *mut c_void, createInputBufferParams: *mut NV_ENC_CREATE_INPUT_BUFFER) -> NVENCSTATUS
);
api_fn!(
    /// `NvEncDestroyInputBuffer`.
    PNVENCDESTROYINPUTBUFFER(encoder: *mut c_void, inputBuffer: NV_ENC_INPUT_PTR) -> NVENCSTATUS
);
api_fn!(
    /// `NvEncCreateBitstreamBuffer`.
    PNVENCCREATEBITSTREAMBUFFER(encoder: *mut c_void, createBitstreamBufferParams: *mut NV_ENC_CREATE_BITSTREAM_BUFFER) -> NVENCSTATUS
);
api_fn!(
    /// `NvEncDestroyBitstreamBuffer`.
    PNVENCDESTROYBITSTREAMBUFFER(encoder: *mut c_void, bitstreamBuffer: NV_ENC_OUTPUT_PTR) -> NVENCSTATUS
);
api_fn!(
    /// `NvEncEncodePicture`.
    PNVENCENCODEPICTURE(encoder: *mut c_void, encodePicParams: *mut NV_ENC_PIC_PARAMS) -> NVENCSTATUS
);
api_fn!(
    /// `NvEncLockBitstream`.
    PNVENCLOCKBITSTREAM(encoder: *mut c_void, lockBitstreamBufferParams: *mut NV_ENC_LOCK_BITSTREAM) -> NVENCSTATUS
);
api_fn!(
    /// `NvEncUnlockBitstream`.
    PNVENCUNLOCKBITSTREAM(encoder: *mut c_void, bitstreamBuffer: NV_ENC_OUTPUT_PTR) -> NVENCSTATUS
);
api_fn!(
    /// `NvEncLockInputBuffer`.
    PNVENCLOCKINPUTBUFFER(encoder: *mut c_void, lockInputBufferParams: *mut NV_ENC_LOCK_INPUT_BUFFER) -> NVENCSTATUS
);
api_fn!(
    /// `NvEncUnlockInputBuffer`.
    PNVENCUNLOCKINPUTBUFFER(encoder: *mut c_void, inputBuffer: NV_ENC_INPUT_PTR) -> NVENCSTATUS
);
api_fn!(
    /// `NvEncGetEncodeStats`. `encodeStats` is a `NV_ENC_STAT*` (not defined here yet).
    PNVENCGETENCODESTATS(encoder: *mut c_void, encodeStats: *mut c_void) -> NVENCSTATUS
);
api_fn!(
    /// `NvEncGetSequenceParams`.
    PNVENCGETSEQUENCEPARAMS(encoder: *mut c_void, sequenceParamPayload: *mut NV_ENC_SEQUENCE_PARAM_PAYLOAD) -> NVENCSTATUS
);
api_fn!(
    /// `NvEncRegisterAsyncEvent`. `eventParams` is a `NV_ENC_EVENT_PARAMS*` (not defined here yet).
    PNVENCREGISTERASYNCEVENT(encoder: *mut c_void, eventParams: *mut c_void) -> NVENCSTATUS
);
api_fn!(
    /// `NvEncUnregisterAsyncEvent`. `eventParams` is a `NV_ENC_EVENT_PARAMS*` (not defined here yet).
    PNVENCUNREGISTERASYNCEVENT(encoder: *mut c_void, eventParams: *mut c_void) -> NVENCSTATUS
);
api_fn!(
    /// `NvEncMapInputResource`.
    PNVENCMAPINPUTRESOURCE(encoder: *mut c_void, mapInputResParams: *mut NV_ENC_MAP_INPUT_RESOURCE) -> NVENCSTATUS
);
api_fn!(
    /// `NvEncUnmapInputResource`.
    PNVENCUNMAPINPUTRESOURCE(encoder: *mut c_void, mappedInputBuffer: NV_ENC_INPUT_PTR) -> NVENCSTATUS
);
api_fn!(
    /// `NvEncDestroyEncoder`.
    PNVENCDESTROYENCODER(encoder: *mut c_void) -> NVENCSTATUS
);
api_fn!(
    /// `NvEncInvalidateRefFrames`.
    PNVENCINVALIDATEREFFRAMES(encoder: *mut c_void, invalidRefFrameTimeStamp: u64) -> NVENCSTATUS
);
api_fn!(
    /// `NvEncOpenEncodeSessionEx`.
    PNVENCOPENENCODESESSIONEX(openSessionExParams: *mut NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS, encoder: *mut *mut c_void) -> NVENCSTATUS
);
api_fn!(
    /// `NvEncRegisterResource`.
    PNVENCREGISTERRESOURCE(encoder: *mut c_void, registerResParams: *mut NV_ENC_REGISTER_RESOURCE) -> NVENCSTATUS
);
api_fn!(
    /// `NvEncUnregisterResource`.
    PNVENCUNREGISTERRESOURCE(encoder: *mut c_void, registeredRes: NV_ENC_REGISTERED_PTR) -> NVENCSTATUS
);
api_fn!(
    /// `NvEncReconfigureEncoder`.
    PNVENCRECONFIGUREENCODER(encoder: *mut c_void, reInitEncodeParams: *mut NV_ENC_RECONFIGURE_PARAMS) -> NVENCSTATUS
);
api_fn!(
    /// `NvEncCreateMVBuffer`. `createMVBufferParams` is a `NV_ENC_CREATE_MV_BUFFER*` (not defined here yet).
    PNVENCCREATEMVBUFFER(encoder: *mut c_void, createMVBufferParams: *mut c_void) -> NVENCSTATUS
);
api_fn!(
    /// `NvEncDestroyMVBuffer`.
    PNVENCDESTROYMVBUFFER(encoder: *mut c_void, mvBuffer: NV_ENC_OUTPUT_PTR) -> NVENCSTATUS
);
api_fn!(
    /// `NvEncRunMotionEstimationOnly`. `meOnlyParams` is a `NV_ENC_MEONLY_PARAMS*` (not defined here yet).
    PNVENCRUNMOTIONESTIMATIONONLY(encoder: *mut c_void, meOnlyParams: *mut c_void) -> NVENCSTATUS
);
api_fn!(
    /// `NvEncGetLastErrorString`: a NUL-terminated string owned by the driver.
    PNVENCGETLASTERROR(encoder: *mut c_void) -> *const c_char
);
api_fn!(
    /// `NvEncSetIOCudaStreams`.
    PNVENCSETIOCUDASTREAMS(encoder: *mut c_void, inputStream: NV_ENC_CUSTREAM_PTR, outputStream: NV_ENC_CUSTREAM_PTR) -> NVENCSTATUS
);
api_fn!(
    /// `NvEncGetSequenceParamEx`.
    PNVENCGETSEQUENCEPARAMEX(encoder: *mut c_void, encInitParams: *mut NV_ENC_INITIALIZE_PARAMS, sequenceParamPayload: *mut NV_ENC_SEQUENCE_PARAM_PAYLOAD) -> NVENCSTATUS
);
api_fn!(
    /// `NvEncRestoreEncoderState`. `restoreState` is a `NV_ENC_RESTORE_ENCODER_STATE_PARAMS*` (not defined here yet).
    PNVENCRESTOREENCODERSTATE(encoder: *mut c_void, restoreState: *mut c_void) -> NVENCSTATUS
);
api_fn!(
    /// `NvEncLookaheadPicture`. `lookaheadParams` is a `NV_ENC_LOOKAHEAD_PIC_PARAMS*` (not defined here yet).
    PNVENCLOOKAHEADPICTURE(encoder: *mut c_void, lookaheadParams: *mut c_void) -> NVENCSTATUS
);

c_struct! {
    /// `NV_ENCODE_API_FUNCTION_LIST`: the table `NvEncodeAPICreateInstance`
    /// fills in. Every later call into the driver goes through it.
    ///
    /// Two entries carry the header's own quirk: `nvEncGetEncodeProfileGUIDCount`
    /// and `nvEncGetEncodeProfileGUIDs` are declared there with the *preset*
    /// pointer types, which have the same signature. They are given the
    /// profile types here.
    pub struct NV_ENCODE_API_FUNCTION_LIST {
        pub version: u32,
        pub reserved: u32,
        pub nvEncOpenEncodeSession: PNVENCOPENENCODESESSION,
        pub nvEncGetEncodeGUIDCount: PNVENCGETENCODEGUIDCOUNT,
        pub nvEncGetEncodeProfileGUIDCount: PNVENCGETENCODEPROFILEGUIDCOUNT,
        pub nvEncGetEncodeProfileGUIDs: PNVENCGETENCODEPROFILEGUIDS,
        pub nvEncGetEncodeGUIDs: PNVENCGETENCODEGUIDS,
        pub nvEncGetInputFormatCount: PNVENCGETINPUTFORMATCOUNT,
        pub nvEncGetInputFormats: PNVENCGETINPUTFORMATS,
        pub nvEncGetEncodeCaps: PNVENCGETENCODECAPS,
        pub nvEncGetEncodePresetCount: PNVENCGETENCODEPRESETCOUNT,
        pub nvEncGetEncodePresetGUIDs: PNVENCGETENCODEPRESETGUIDS,
        pub nvEncGetEncodePresetConfig: PNVENCGETENCODEPRESETCONFIG,
        pub nvEncInitializeEncoder: PNVENCINITIALIZEENCODER,
        pub nvEncCreateInputBuffer: PNVENCCREATEINPUTBUFFER,
        pub nvEncDestroyInputBuffer: PNVENCDESTROYINPUTBUFFER,
        pub nvEncCreateBitstreamBuffer: PNVENCCREATEBITSTREAMBUFFER,
        pub nvEncDestroyBitstreamBuffer: PNVENCDESTROYBITSTREAMBUFFER,
        pub nvEncEncodePicture: PNVENCENCODEPICTURE,
        pub nvEncLockBitstream: PNVENCLOCKBITSTREAM,
        pub nvEncUnlockBitstream: PNVENCUNLOCKBITSTREAM,
        pub nvEncLockInputBuffer: PNVENCLOCKINPUTBUFFER,
        pub nvEncUnlockInputBuffer: PNVENCUNLOCKINPUTBUFFER,
        pub nvEncGetEncodeStats: PNVENCGETENCODESTATS,
        pub nvEncGetSequenceParams: PNVENCGETSEQUENCEPARAMS,
        pub nvEncRegisterAsyncEvent: PNVENCREGISTERASYNCEVENT,
        pub nvEncUnregisterAsyncEvent: PNVENCUNREGISTERASYNCEVENT,
        pub nvEncMapInputResource: PNVENCMAPINPUTRESOURCE,
        pub nvEncUnmapInputResource: PNVENCUNMAPINPUTRESOURCE,
        pub nvEncDestroyEncoder: PNVENCDESTROYENCODER,
        pub nvEncInvalidateRefFrames: PNVENCINVALIDATEREFFRAMES,
        pub nvEncOpenEncodeSessionEx: PNVENCOPENENCODESESSIONEX,
        pub nvEncRegisterResource: PNVENCREGISTERRESOURCE,
        pub nvEncUnregisterResource: PNVENCUNREGISTERRESOURCE,
        pub nvEncReconfigureEncoder: PNVENCRECONFIGUREENCODER,
        pub reserved1: *mut c_void,
        pub nvEncCreateMVBuffer: PNVENCCREATEMVBUFFER,
        pub nvEncDestroyMVBuffer: PNVENCDESTROYMVBUFFER,
        pub nvEncRunMotionEstimationOnly: PNVENCRUNMOTIONESTIMATIONONLY,
        pub nvEncGetLastErrorString: PNVENCGETLASTERROR,
        pub nvEncSetIOCudaStreams: PNVENCSETIOCUDASTREAMS,
        pub nvEncGetEncodePresetConfigEx: PNVENCGETENCODEPRESETCONFIGEX,
        pub nvEncGetSequenceParamEx: PNVENCGETSEQUENCEPARAMEX,
        pub nvEncRestoreEncoderState: PNVENCRESTOREENCODERSTATE,
        pub nvEncLookaheadPicture: PNVENCLOOKAHEADPICTURE,
        pub reserved2: [*mut c_void; 275],
    }
}
/// `NV_ENCODE_API_FUNCTION_LIST_VER`.
pub const NV_ENCODE_API_FUNCTION_LIST_VER: u32 = struct_version(2);

/// The exported `NvEncodeAPIGetMaxSupportedVersion`. The value it writes is
/// `(major << 4) | minor`; see [`crate::ApiVersion`].
pub type NvEncodeAPIGetMaxSupportedVersionFn =
    unsafe extern "system" fn(version: *mut u32) -> NVENCSTATUS;

/// The exported `NvEncodeAPICreateInstance`.
pub type NvEncodeAPICreateInstanceFn =
    unsafe extern "system" fn(functionList: *mut NV_ENCODE_API_FUNCTION_LIST) -> NVENCSTATUS;
