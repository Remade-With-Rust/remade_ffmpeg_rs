#!/usr/bin/env bash
# Poison each kind of assertion in the NVENC layout proof, one at a time.
# Developer tool, never part of the build.
#
#   bash tools/nvenc/poison.sh [extra cargo args, e.g. --target x86_64-pc-windows-msvc]
#
# Each poison edits one thing in crates/rusty_nvenc/src/abi/, runs
# `cargo check -p rusty_nvenc`, and must make it FAIL; the file is restored
# after each one. A line saying the build still passes means that assertion
# cannot fail and proves nothing. Run it on a clean tree: it ends by checking
# that the restored tree builds.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
A=crates/rusty_nvenc/src/abi
keep="$(mktemp)"
trap 'rm -f "$keep"' EXIT
run() { # name file sed-expr
    local name="$1" file="$2" expr="$3"
    cp "$file" "$keep"
    sed -i "$expr" "$file"
    if cmp -s "$file" "$keep"; then
        echo "POISON $name: SED DID NOT APPLY"
    else
        out=$(cargo check -p rusty_nvenc "${EXTRA[@]}" --message-format short 2>&1)
        if [ $? -ne 0 ]; then
            n=$(echo "$out" | grep -c 'error\[E0080\]')
            first=$(echo "$out" | grep -m1 -E 'error' | cut -c1-150)
            echo "POISON $name: BUILD FAILS ($n const-eval errors) :: $first"
        else
            echo "POISON $name: !!! BUILD STILL PASSES !!!"
        fi
    fi
    cp "$keep" "$file"
}
EXTRA=("$@")
run "field type u32->u64 (NV_ENC_INITIALIZE_PARAMS.encodeWidth)" $A/structs.rs \
    's/^        pub encodeWidth: u32,/        pub encodeWidth: u64,/'
run "field type u32->u16, same struct size via padding (NV_ENC_QP.qpIntra)" $A/structs.rs \
    's/^        pub qpIntra: u32,/        pub qpIntra: u16,/'
run "two same-typed fields swapped (NV_ENC_PIC_PARAMS inputWidth/inputHeight)" $A/structs.rs \
    '/pub struct NV_ENC_PIC_PARAMS {/,/pub inputPitch/{s/pub inputWidth: u32/pub TMPX: u32/;s/pub inputHeight: u32/pub inputWidth: u32/;s/pub TMPX: u32/pub inputHeight: u32/}'
run "reserved array one short (NV_ENCODE_API_FUNCTION_LIST.reserved2)" $A/functions.rs \
    's/pub reserved2: \[\*mut c_void; 275\]/pub reserved2: [*mut c_void; 274]/'
run "bitfield width 4->3 (NV_ENC_RC_PARAMS.aqStrength)" $A/structs.rs \
    's/^    aqStrength: 4,/    aqStrength: 3,/'
run "struct revision 8->7 (NV_ENC_CONFIG_VER)" $A/structs.rs \
    's/struct_version(8) | VERSION_HIGH_BIT/struct_version(7) | VERSION_HIGH_BIT/'
run "high bit dropped (NV_ENC_LOCK_BITSTREAM_VER)" $A/structs.rs \
    's/^pub const NV_ENC_LOCK_BITSTREAM_VER: u32 = struct_version(1) | VERSION_HIGH_BIT;/pub const NV_ENC_LOCK_BITSTREAM_VER: u32 = struct_version(1);/'
run "API minor 1->2 (the one version constant)" $A/mod.rs \
    's/^pub const NVENCAPI_MINOR_VERSION: u32 = 1;/pub const NVENCAPI_MINOR_VERSION: u32 = 2;/'
run "struct version formula marker 7->6" $A/mod.rs \
    's/(0x7 << 28)/(0x6 << 28)/'
run "GUID last byte (NV_ENC_CODEC_HEVC_GUID)" $A/guids.rs \
    's/0xbd, 0xa9, 0x97, 0x5f, 0x76, 0x03\]/0xbd, 0xa9, 0x97, 0x5f, 0x76, 0x30]/'
run "GUID Data2 (NV_ENC_PRESET_P4_GUID)" $A/guids.rs \
    '/NV_ENC_PRESET_P4_GUID: GUID/,/};/s/Data2: 0xdf06/Data2: 0xdf07/'
run "enum value (NV_ENC_BUFFER_FORMAT_NV12)" $A/enums.rs \
    's/NV_ENC_BUFFER_FORMAT_NV12 = 0x00000001,/NV_ENC_BUFFER_FORMAT_NV12 = 0x00000002,/'
run "implicit enum value (NV_ENC_ERR_GENERIC)" $A/enums.rs \
    's/NV_ENC_ERR_GENERIC = 20,/NV_ENC_ERR_GENERIC = 21,/'
run "dump line itself (linux dump: NV_ENC_QP size 12->16)" $A/layout/linux_x86_64.in \
    's/^s!(NV_ENC_QP, 12, 4);/s!(NV_ENC_QP, 16, 4);/'
run "CUDA struct field usize->u32 (CUDA_MEMCPY2D.srcPitch)" $A/cuda.rs \
    's/^        pub srcPitch: usize,/        pub srcPitch: u32,/'
run "CUDA constant (CU_MEMORYTYPE_DEVICE)" $A/cuda.rs \
    's/^pub const CU_MEMORYTYPE_DEVICE: u32 = 2;/pub const CU_MEMORYTYPE_DEVICE: u32 = 3;/'
run "field cut out of a reserved array (NV_ENC_CONFIG_HEVC.tfLevel, API 12.2)" $A/newer.rs \
    '/added! { NV_ENC_CONFIG_HEVC/,/^} }/s/tfLevel: 0,/tfLevel: 1,/'
run "field of a newer struct u32->u64 (NV_ENC_INITIALIZE_PARAMS_R7.encodeWidth)" $A/newer.rs \
    's/^        pub encodeWidth: u32,/        pub encodeWidth: u64,/'
run "API 12.2 session with the 13.0 words (StructVersions::V12_2)" $A/newer.rs \
    's/Self::newer(api_version(12, 2))/Self::newer(api_version(13, 0))/'
run "dump line of API 13.0 (NV_ENC_RECONFIGURE_PARAMS.forceIDR)" $A/layout/v13_0.in \
    's/^b!(NV_ENC_RECONFIGURE_PARAMS, forceIDR, 14465, 1);/b!(NV_ENC_RECONFIGURE_PARAMS, forceIDR, 14529, 1);/'
echo "--- restored; clean build:"
cargo check -p rusty_nvenc "${EXTRA[@]}" --message-format short 2>&1 | tail -1
