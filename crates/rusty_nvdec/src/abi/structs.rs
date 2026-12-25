//! The structs and unions of `cuviddec.h` and `nvcuvid.h`, in the headers'
//! order. Every size and offset is proven in `layout.rs`.
//!
//! Types that have no name in C are named here: the rectangles, the members
//! of `CUVIDEOFORMAT`, and the unions (an anonymous union is a named field:
//! `ext`, `info`, `seqhdr`). A run of bitfields is one integer, with a
//! [`Bits`](super::Bits) constant for each field.

use core::ffi::{c_ulong, c_void};

use super::{bits, c_struct, c_union};
use super::{
    cudaVideoChromaFormat, cudaVideoCodec, cudaVideoDeinterlaceMode, cudaVideoSurfaceFormat,
    cuvidDecodeStatus, MAX_CLOCK_TS, PFNVIDDECODECALLBACK, PFNVIDDISPLAYCALLBACK,
    PFNVIDOPPOINTCALLBACK, PFNVIDSEIMSGCALLBACK, PFNVIDSEQUENCECALLBACK,
};

c_struct! {
    /// `CUVIDDECODECAPS`.
    pub struct CUVIDDECODECAPS {
        pub eCodecType: cudaVideoCodec,
        pub eChromaFormat: cudaVideoChromaFormat,
        pub nBitDepthMinus8: u32,
        pub reserved1: [u32; 3],
        pub bIsSupported: u8,
        pub nNumNVDECs: u8,
        pub nOutputFormatMask: u16,
        pub nMaxWidth: u32,
        pub nMaxHeight: u32,
        pub nMaxMBCount: u32,
        pub nMinWidth: u16,
        pub nMinHeight: u16,
        pub bIsHistogramSupported: u8,
        pub nCounterBitDepth: u8,
        pub nMaxHistogramBins: u16,
        pub reserved3: [u32; 10],
    }
}

c_struct! {
    /// `CUVIDRECT16`.
    pub struct CUVIDRECT16 {
        pub left: i16,
        pub top: i16,
        pub right: i16,
        pub bottom: i16,
    }
}

c_struct! {
    /// `CUVIDDECODECREATEINFO`.
    pub struct CUVIDDECODECREATEINFO {
        pub ulWidth: c_ulong,
        pub ulHeight: c_ulong,
        pub ulNumDecodeSurfaces: c_ulong,
        pub CodecType: cudaVideoCodec,
        pub ChromaFormat: cudaVideoChromaFormat,
        pub ulCreationFlags: c_ulong,
        pub bitDepthMinus8: c_ulong,
        pub ulIntraDecodeOnly: c_ulong,
        pub ulMaxWidth: c_ulong,
        pub ulMaxHeight: c_ulong,
        pub Reserved1: c_ulong,
        pub display_area: CUVIDRECT16,
        pub OutputFormat: cudaVideoSurfaceFormat,
        pub DeinterlaceMode: cudaVideoDeinterlaceMode,
        pub ulTargetWidth: c_ulong,
        pub ulTargetHeight: c_ulong,
        pub ulNumOutputSurfaces: c_ulong,
        pub vidLock: *mut c_void,
        pub target_rect: CUVIDRECT16,
        pub enableHistogram: c_ulong,
        pub Reserved2: [c_ulong; 4],
    }
}

c_struct! {
    /// `CUVIDH264DPBENTRY`.
    pub struct CUVIDH264DPBENTRY {
        pub PicIdx: i32,
        pub FrameIdx: i32,
        pub is_long_term: i32,
        pub not_existing: i32,
        pub used_for_reference: i32,
        pub FieldOrderCnt: [i32; 2],
    }
}

c_struct! {
    /// `CUVIDH264MVCEXT`.
    pub struct CUVIDH264MVCEXT {
        pub num_views_minus1: i32,
        pub view_id: i32,
        pub inter_view_flag: u8,
        pub num_inter_view_refs_l0: u8,
        pub num_inter_view_refs_l1: u8,
        pub MVCReserved8Bits: u8,
        pub InterViewRefsL0: [i32; 16],
        pub InterViewRefsL1: [i32; 16],
    }
}

c_struct! {
    /// `CUVIDH264SVCEXT`.
    pub struct CUVIDH264SVCEXT {
        pub profile_idc: u8,
        pub level_idc: u8,
        pub DQId: u8,
        pub DQIdMax: u8,
        pub disable_inter_layer_deblocking_filter_idc: u8,
        pub ref_layer_chroma_phase_y_plus1: u8,
        pub inter_layer_slice_alpha_c0_offset_div2: i8,
        pub inter_layer_slice_beta_offset_div2: i8,
        pub DPBEntryValidFlag: u16,
        pub inter_layer_deblocking_filter_control_present_flag: u8,
        pub extended_spatial_scalability_idc: u8,
        pub adaptive_tcoeff_level_prediction_flag: u8,
        pub slice_header_restriction_flag: u8,
        pub chroma_phase_x_plus1_flag: u8,
        pub chroma_phase_y_plus1: u8,
        pub tcoeff_level_prediction_flag: u8,
        pub constrained_intra_resampling_flag: u8,
        pub ref_layer_chroma_phase_x_plus1_flag: u8,
        pub store_ref_base_pic_flag: u8,
        pub Reserved8BitsA: u8,
        pub Reserved8BitsB: u8,
        pub scaled_ref_layer_left_offset: i16,
        pub scaled_ref_layer_top_offset: i16,
        pub scaled_ref_layer_right_offset: i16,
        pub scaled_ref_layer_bottom_offset: i16,
        pub Reserved16Bits: u16,
        pub pNextLayer: *mut CUVIDPICPARAMS,
        pub bRefBaseLayer: i32,
    }
}

c_union! {
    /// `CUVIDH264FMO`.
    pub union CUVIDH264FMO {
        pub slice_group_map_addr: u64,
        pub pMb2SliceGroupMap: *const u8,
    }
}

c_union! {
    /// `CUVIDH264EXT`.
    pub union CUVIDH264EXT {
        pub mvcext: CUVIDH264MVCEXT,
        pub svcext: CUVIDH264SVCEXT,
        /// Not in the header: spans the union, whose C members leave its last
        /// four bytes to padding, so that `ZERO` writes every byte.
        pub whole: [u64; 18],
    }
}

c_struct! {
    /// `CUVIDH264PICPARAMS`.
    pub struct CUVIDH264PICPARAMS {
        pub log2_max_frame_num_minus4: i32,
        pub pic_order_cnt_type: i32,
        pub log2_max_pic_order_cnt_lsb_minus4: i32,
        pub delta_pic_order_always_zero_flag: i32,
        pub frame_mbs_only_flag: i32,
        pub direct_8x8_inference_flag: i32,
        pub num_ref_frames: i32,
        pub residual_colour_transform_flag: u8,
        pub bit_depth_luma_minus8: u8,
        pub bit_depth_chroma_minus8: u8,
        pub qpprime_y_zero_transform_bypass_flag: u8,
        pub entropy_coding_mode_flag: i32,
        pub pic_order_present_flag: i32,
        pub num_ref_idx_l0_active_minus1: i32,
        pub num_ref_idx_l1_active_minus1: i32,
        pub weighted_pred_flag: i32,
        pub weighted_bipred_idc: i32,
        pub pic_init_qp_minus26: i32,
        pub deblocking_filter_control_present_flag: i32,
        pub redundant_pic_cnt_present_flag: i32,
        pub transform_8x8_mode_flag: i32,
        pub MbaffFrameFlag: i32,
        pub constrained_intra_pred_flag: i32,
        pub chroma_qp_index_offset: i32,
        pub second_chroma_qp_index_offset: i32,
        pub ref_pic_flag: i32,
        pub frame_num: i32,
        pub CurrFieldOrderCnt: [i32; 2],
        pub dpb: [CUVIDH264DPBENTRY; 16],
        pub WeightScale4x4: [[u8; 16]; 6],
        pub WeightScale8x8: [[u8; 64]; 2],
        pub fmo_aso_enable: u8,
        pub num_slice_groups_minus1: u8,
        pub slice_group_map_type: u8,
        pub pic_init_qs_minus26: i8,
        pub slice_group_change_rate_minus1: u32,
        pub fmo: CUVIDH264FMO,
        pub Reserved: [u32; 12],
        pub ext: CUVIDH264EXT,
    }
}

c_struct! {
    /// `CUVIDMPEG2PICPARAMS`.
    pub struct CUVIDMPEG2PICPARAMS {
        pub ForwardRefIdx: i32,
        pub BackwardRefIdx: i32,
        pub picture_coding_type: i32,
        pub full_pel_forward_vector: i32,
        pub full_pel_backward_vector: i32,
        pub f_code: [[i32; 2]; 2],
        pub intra_dc_precision: i32,
        pub frame_pred_frame_dct: i32,
        pub concealment_motion_vectors: i32,
        pub q_scale_type: i32,
        pub intra_vlc_format: i32,
        pub alternate_scan: i32,
        pub top_field_first: i32,
        pub QuantMatrixIntra: [u8; 64],
        pub QuantMatrixInter: [u8; 64],
    }
}

c_struct! {
    /// `CUVIDMPEG4PICPARAMS`.
    pub struct CUVIDMPEG4PICPARAMS {
        pub ForwardRefIdx: i32,
        pub BackwardRefIdx: i32,
        pub video_object_layer_width: i32,
        pub video_object_layer_height: i32,
        pub vop_time_increment_bitcount: i32,
        pub top_field_first: i32,
        pub resync_marker_disable: i32,
        pub quant_type: i32,
        pub quarter_sample: i32,
        pub short_video_header: i32,
        pub divx_flags: i32,
        pub vop_coding_type: i32,
        pub vop_coded: i32,
        pub vop_rounding_type: i32,
        pub alternate_vertical_scan_flag: i32,
        pub interlaced: i32,
        pub vop_fcode_forward: i32,
        pub vop_fcode_backward: i32,
        pub trd: [i32; 2],
        pub trb: [i32; 2],
        pub QuantMatrixIntra: [u8; 64],
        pub QuantMatrixInter: [u8; 64],
        pub gmc_enabled: i32,
    }
}

c_struct! {
    /// `CUVIDVC1PICPARAMS`.
    pub struct CUVIDVC1PICPARAMS {
        pub ForwardRefIdx: i32,
        pub BackwardRefIdx: i32,
        pub FrameWidth: i32,
        pub FrameHeight: i32,
        pub intra_pic_flag: i32,
        pub ref_pic_flag: i32,
        pub progressive_fcm: i32,
        pub profile: i32,
        pub postprocflag: i32,
        pub pulldown: i32,
        pub interlace: i32,
        pub tfcntrflag: i32,
        pub finterpflag: i32,
        pub psf: i32,
        pub multires: i32,
        pub syncmarker: i32,
        pub rangered: i32,
        pub maxbframes: i32,
        pub panscan_flag: i32,
        pub refdist_flag: i32,
        pub extended_mv: i32,
        pub dquant: i32,
        pub vstransform: i32,
        pub loopfilter: i32,
        pub fastuvmc: i32,
        pub overlap: i32,
        pub quantizer: i32,
        pub extended_dmv: i32,
        pub range_mapy_flag: i32,
        pub range_mapy: i32,
        pub range_mapuv_flag: i32,
        pub range_mapuv: i32,
        pub rangeredfrm: i32,
    }
}

c_struct! {
    /// `CUVIDJPEGPICPARAMS`.
    pub struct CUVIDJPEGPICPARAMS {
        pub Reserved: i32,
    }
}

c_struct! {
    /// `CUVIDHEVCPICPARAMS`.
    pub struct CUVIDHEVCPICPARAMS {
        pub pic_width_in_luma_samples: i32,
        pub pic_height_in_luma_samples: i32,
        pub log2_min_luma_coding_block_size_minus3: u8,
        pub log2_diff_max_min_luma_coding_block_size: u8,
        pub log2_min_transform_block_size_minus2: u8,
        pub log2_diff_max_min_transform_block_size: u8,
        pub pcm_enabled_flag: u8,
        pub log2_min_pcm_luma_coding_block_size_minus3: u8,
        pub log2_diff_max_min_pcm_luma_coding_block_size: u8,
        pub pcm_sample_bit_depth_luma_minus1: u8,
        pub pcm_sample_bit_depth_chroma_minus1: u8,
        pub pcm_loop_filter_disabled_flag: u8,
        pub strong_intra_smoothing_enabled_flag: u8,
        pub max_transform_hierarchy_depth_intra: u8,
        pub max_transform_hierarchy_depth_inter: u8,
        pub amp_enabled_flag: u8,
        pub separate_colour_plane_flag: u8,
        pub log2_max_pic_order_cnt_lsb_minus4: u8,
        pub num_short_term_ref_pic_sets: u8,
        pub long_term_ref_pics_present_flag: u8,
        pub num_long_term_ref_pics_sps: u8,
        pub sps_temporal_mvp_enabled_flag: u8,
        pub sample_adaptive_offset_enabled_flag: u8,
        pub scaling_list_enable_flag: u8,
        pub IrapPicFlag: u8,
        pub IdrPicFlag: u8,
        pub bit_depth_luma_minus8: u8,
        pub bit_depth_chroma_minus8: u8,
        pub log2_max_transform_skip_block_size_minus2: u8,
        pub log2_sao_offset_scale_luma: u8,
        pub log2_sao_offset_scale_chroma: u8,
        pub high_precision_offsets_enabled_flag: u8,
        pub reserved1: [u8; 10],
        pub dependent_slice_segments_enabled_flag: u8,
        pub slice_segment_header_extension_present_flag: u8,
        pub sign_data_hiding_enabled_flag: u8,
        pub cu_qp_delta_enabled_flag: u8,
        pub diff_cu_qp_delta_depth: u8,
        pub init_qp_minus26: i8,
        pub pps_cb_qp_offset: i8,
        pub pps_cr_qp_offset: i8,
        pub constrained_intra_pred_flag: u8,
        pub weighted_pred_flag: u8,
        pub weighted_bipred_flag: u8,
        pub transform_skip_enabled_flag: u8,
        pub transquant_bypass_enabled_flag: u8,
        pub entropy_coding_sync_enabled_flag: u8,
        pub log2_parallel_merge_level_minus2: u8,
        pub num_extra_slice_header_bits: u8,
        pub loop_filter_across_tiles_enabled_flag: u8,
        pub loop_filter_across_slices_enabled_flag: u8,
        pub output_flag_present_flag: u8,
        pub num_ref_idx_l0_default_active_minus1: u8,
        pub num_ref_idx_l1_default_active_minus1: u8,
        pub lists_modification_present_flag: u8,
        pub cabac_init_present_flag: u8,
        pub pps_slice_chroma_qp_offsets_present_flag: u8,
        pub deblocking_filter_override_enabled_flag: u8,
        pub pps_deblocking_filter_disabled_flag: u8,
        pub pps_beta_offset_div2: i8,
        pub pps_tc_offset_div2: i8,
        pub tiles_enabled_flag: u8,
        pub uniform_spacing_flag: u8,
        pub num_tile_columns_minus1: u8,
        pub num_tile_rows_minus1: u8,
        pub column_width_minus1: [u16; 21],
        pub row_height_minus1: [u16; 21],
        pub sps_range_extension_flag: u8,
        pub transform_skip_rotation_enabled_flag: u8,
        pub transform_skip_context_enabled_flag: u8,
        pub implicit_rdpcm_enabled_flag: u8,
        pub explicit_rdpcm_enabled_flag: u8,
        pub extended_precision_processing_flag: u8,
        pub intra_smoothing_disabled_flag: u8,
        pub persistent_rice_adaptation_enabled_flag: u8,
        pub cabac_bypass_alignment_enabled_flag: u8,
        pub pps_range_extension_flag: u8,
        pub cross_component_prediction_enabled_flag: u8,
        pub chroma_qp_offset_list_enabled_flag: u8,
        pub diff_cu_chroma_qp_offset_depth: u8,
        pub chroma_qp_offset_list_len_minus1: u8,
        pub cb_qp_offset_list: [i8; 6],
        pub cr_qp_offset_list: [i8; 6],
        pub reserved2: [u8; 2],
        pub reserved3: [u32; 8],
        pub NumBitsForShortTermRPSInSlice: i32,
        pub NumDeltaPocsOfRefRpsIdx: i32,
        pub NumPocTotalCurr: i32,
        pub NumPocStCurrBefore: i32,
        pub NumPocStCurrAfter: i32,
        pub NumPocLtCurr: i32,
        pub CurrPicOrderCntVal: i32,
        pub RefPicIdx: [i32; 16],
        pub PicOrderCntVal: [i32; 16],
        pub IsLongTerm: [u8; 16],
        pub RefPicSetStCurrBefore: [u8; 8],
        pub RefPicSetStCurrAfter: [u8; 8],
        pub RefPicSetLtCurr: [u8; 8],
        pub RefPicSetInterLayer0: [u8; 8],
        pub RefPicSetInterLayer1: [u8; 8],
        pub reserved4: [u32; 12],
        pub ScalingList4x4: [[u8; 16]; 6],
        pub ScalingList8x8: [[u8; 64]; 6],
        pub ScalingList16x16: [[u8; 64]; 6],
        pub ScalingList32x32: [[u8; 64]; 2],
        pub ScalingListDCCoeff16x16: [u8; 6],
        pub ScalingListDCCoeff32x32: [u8; 2],
    }
}

c_struct! {
    /// `CUVIDVP8PICPARAMS`.
    pub struct CUVIDVP8PICPARAMS {
        pub width: i32,
        pub height: i32,
        pub first_partition_size: u32,
        pub LastRefIdx: u8,
        pub GoldenRefIdx: u8,
        pub AltRefIdx: u8,
        pub wFrameTagFlags: u8,
        pub Reserved1: [u8; 4],
        pub Reserved2: [u32; 3],
    }
}

bits!(CUVIDVP8PICPARAMS.wFrameTagFlags {
    frame_type: 1,
    version: 3,
    show_frame: 1,
    update_mb_segmentation_data: 1,
    Reserved2Bits: 2,
});

c_struct! {
    /// `CUVIDVP9PICPARAMS`.
    pub struct CUVIDVP9PICPARAMS {
        pub width: u32,
        pub height: u32,
        pub LastRefIdx: u8,
        pub GoldenRefIdx: u8,
        pub AltRefIdx: u8,
        pub colorSpace: u8,
        pub bitfields1: u16,
        pub reserved16Bits: u16,
        pub refFrameSignBias: [u8; 4],
        pub bitDepthMinus8Luma: u8,
        pub bitDepthMinus8Chroma: u8,
        pub loopFilterLevel: u8,
        pub loopFilterSharpness: u8,
        pub modeRefLfEnabled: u8,
        pub log2_tile_columns: u8,
        pub log2_tile_rows: u8,
        pub bitfields2: u8,
        pub segmentFeatureEnable: [[u8; 4]; 8],
        pub segmentFeatureData: [[i16; 4]; 8],
        pub mb_segment_tree_probs: [u8; 7],
        pub segment_pred_probs: [u8; 3],
        pub reservedSegment16Bits: [u8; 2],
        pub qpYAc: i32,
        pub qpYDc: i32,
        pub qpChDc: i32,
        pub qpChAc: i32,
        pub activeRefIdx: [u32; 3],
        pub resetFrameContext: u32,
        pub mcomp_filter_type: u32,
        pub mbRefLfDelta: [u32; 4],
        pub mbModeLfDelta: [u32; 2],
        pub frameTagSize: u32,
        pub offsetToDctParts: u32,
        pub reserved128Bits: [u32; 4],
    }
}

bits!(CUVIDVP9PICPARAMS.bitfields1 {
    profile: 3,
    frameContextIdx: 2,
    frameType: 1,
    showFrame: 1,
    errorResilient: 1,
    frameParallelDecoding: 1,
    subSamplingX: 1,
    subSamplingY: 1,
    intraOnly: 1,
    allow_high_precision_mv: 1,
    refreshEntropyProbs: 1,
    reserved2Bits: 2,
});

bits!(CUVIDVP9PICPARAMS.bitfields2 {
    segmentEnabled: 1,
    segmentMapUpdate: 1,
    segmentMapTemporalUpdate: 1,
    segmentFeatureMode: 1,
    reserved4Bits: 4,
});

c_struct! {
    /// `CUVIDAV1REFFRAME`.
    pub struct CUVIDAV1REFFRAME {
        pub width: u32,
        pub height: u32,
        pub index: u8,
        pub reserved24Bits: [u8; 3],
    }
}

c_struct! {
    /// `CUVIDAV1GLOBALMOTION`.
    pub struct CUVIDAV1GLOBALMOTION {
        pub bitfields1: u8,
        pub reserved24Bits: [i8; 3],
        pub wmmat: [i32; 6],
    }
}

bits!(CUVIDAV1GLOBALMOTION.bitfields1 {
    invalid: 1,
    wmtype: 2,
    reserved5Bits: 5,
});

c_struct! {
    /// `CUVIDAV1PICPARAMS`.
    pub struct CUVIDAV1PICPARAMS {
        pub width: u32,
        pub height: u32,
        pub frame_offset: u32,
        pub decodePicIdx: i32,
        pub bitfields1: u32,
        pub bitfields2: u32,
        pub bitfields3: u32,
        pub tile_widths: [u16; 64],
        pub tile_heights: [u16; 64],
        pub bitfields4: u8,
        pub cdef_y_strength: [u8; 8],
        pub cdef_uv_strength: [u8; 8],
        pub bitfields5: u8,
        pub base_qindex: u8,
        pub qp_y_dc_delta_q: i8,
        pub qp_u_dc_delta_q: i8,
        pub qp_v_dc_delta_q: i8,
        pub qp_u_ac_delta_q: i8,
        pub qp_v_ac_delta_q: i8,
        pub qm_y: u8,
        pub qm_u: u8,
        pub qm_v: u8,
        pub bitfields6: u8,
        pub segmentation_feature_data: [[i16; 8]; 8],
        pub segmentation_feature_mask: [u8; 8],
        pub loop_filter_level: [u8; 2],
        pub loop_filter_level_u: u8,
        pub loop_filter_level_v: u8,
        pub loop_filter_sharpness: u8,
        pub loop_filter_ref_deltas: [i8; 8],
        pub loop_filter_mode_deltas: [i8; 2],
        pub bitfields7: u8,
        pub lr_unit_size: [u8; 3],
        pub lr_type: [u8; 3],
        pub primary_ref_frame: u8,
        pub ref_frame_map: [u8; 8],
        pub bitfields8: u8,
        pub reserved5_32bits: [u8; 4],
        pub ref_frame: [CUVIDAV1REFFRAME; 7],
        pub global_motion: [CUVIDAV1GLOBALMOTION; 7],
        pub bitfields9: u16,
        pub num_y_points: u8,
        pub scaling_points_y: [[u8; 2]; 14],
        pub num_cb_points: u8,
        pub scaling_points_cb: [[u8; 2]; 10],
        pub num_cr_points: u8,
        pub scaling_points_cr: [[u8; 2]; 10],
        pub reserved7_8bits: u8,
        pub random_seed: u16,
        pub ar_coeffs_y: [i16; 24],
        pub ar_coeffs_cb: [i16; 25],
        pub ar_coeffs_cr: [i16; 25],
        pub cb_mult: u8,
        pub cb_luma_mult: u8,
        pub cb_offset: i16,
        pub cr_mult: u8,
        pub cr_luma_mult: u8,
        pub cr_offset: i16,
        pub reserved: [i32; 7],
    }
}

bits!(CUVIDAV1PICPARAMS.bitfields1 {
    profile: 3,
    use_128x128_superblock: 1,
    subsampling_x: 1,
    subsampling_y: 1,
    mono_chrome: 1,
    bit_depth_minus8: 4,
    enable_filter_intra: 1,
    enable_intra_edge_filter: 1,
    enable_interintra_compound: 1,
    enable_masked_compound: 1,
    enable_dual_filter: 1,
    enable_order_hint: 1,
    order_hint_bits_minus1: 3,
    enable_jnt_comp: 1,
    enable_superres: 1,
    enable_cdef: 1,
    enable_restoration: 1,
    enable_fgs: 1,
    reserved0_7bits: 7,
});

bits!(CUVIDAV1PICPARAMS.bitfields2 {
    frame_type: 2,
    show_frame: 1,
    disable_cdf_update: 1,
    allow_screen_content_tools: 1,
    force_integer_mv: 1,
    coded_denom: 3,
    allow_intrabc: 1,
    allow_high_precision_mv: 1,
    interp_filter: 3,
    switchable_motion_mode: 1,
    use_ref_frame_mvs: 1,
    disable_frame_end_update_cdf: 1,
    delta_q_present: 1,
    delta_q_res: 2,
    using_qmatrix: 1,
    coded_lossless: 1,
    use_superres: 1,
    tx_mode: 2,
    reference_mode: 1,
    allow_warped_motion: 1,
    reduced_tx_set: 1,
    skip_mode: 1,
    reserved1_3bits: 3,
});

bits!(CUVIDAV1PICPARAMS.bitfields3 {
    num_tile_cols: 8,
    num_tile_rows: 8,
    context_update_tile_id: 16,
});

bits!(CUVIDAV1PICPARAMS.bitfields4 {
    cdef_damping_minus_3: 2,
    cdef_bits: 2,
    reserved2_4bits: 4,
});

bits!(CUVIDAV1PICPARAMS.bitfields5 {
    SkipModeFrame0: 4,
    SkipModeFrame1: 4,
});

bits!(CUVIDAV1PICPARAMS.bitfields6 {
    segmentation_enabled: 1,
    segmentation_update_map: 1,
    segmentation_update_data: 1,
    segmentation_temporal_update: 1,
    reserved3_4bits: 4,
});

bits!(CUVIDAV1PICPARAMS.bitfields7 {
    loop_filter_delta_enabled: 1,
    loop_filter_delta_update: 1,
    delta_lf_present: 1,
    delta_lf_res: 2,
    delta_lf_multi: 1,
    reserved4_2bits: 2,
});

bits!(CUVIDAV1PICPARAMS.bitfields8 {
    temporal_layer_id: 4,
    spatial_layer_id: 4,
});

bits!(CUVIDAV1PICPARAMS.bitfields9 {
    apply_grain: 1,
    overlap_flag: 1,
    scaling_shift_minus8: 2,
    chroma_scaling_from_luma: 1,
    ar_coeff_lag: 2,
    ar_coeff_shift_minus6: 2,
    grain_scale_shift: 2,
    clip_to_restricted_range: 1,
    reserved6_4bits: 4,
});

c_union! {
    /// `CUVIDCODECSPECIFIC`.
    pub union CUVIDCODECSPECIFIC {
        pub mpeg2: CUVIDMPEG2PICPARAMS,
        pub h264: CUVIDH264PICPARAMS,
        pub vc1: CUVIDVC1PICPARAMS,
        pub mpeg4: CUVIDMPEG4PICPARAMS,
        pub jpeg: CUVIDJPEGPICPARAMS,
        pub hevc: CUVIDHEVCPICPARAMS,
        pub vp8: CUVIDVP8PICPARAMS,
        pub vp9: CUVIDVP9PICPARAMS,
        pub av1: CUVIDAV1PICPARAMS,
        pub CodecReserved: [u32; 1024],
    }
}

c_struct! {
    /// `CUVIDPICPARAMS`.
    pub struct CUVIDPICPARAMS {
        pub PicWidthInMbs: i32,
        pub FrameHeightInMbs: i32,
        pub CurrPicIdx: i32,
        pub field_pic_flag: i32,
        pub bottom_field_flag: i32,
        pub second_field: i32,
        pub nBitstreamDataLen: u32,
        pub pBitstreamData: *const u8,
        pub nNumSlices: u32,
        pub pSliceDataOffsets: *const u32,
        pub ref_pic_flag: i32,
        pub intra_pic_flag: i32,
        pub Reserved: [u32; 30],
        pub CodecSpecific: CUVIDCODECSPECIFIC,
    }
}

c_struct! {
    /// `CUVIDPROCPARAMS`.
    pub struct CUVIDPROCPARAMS {
        pub progressive_frame: i32,
        pub second_field: i32,
        pub top_field_first: i32,
        pub unpaired_field: i32,
        pub reserved_flags: u32,
        pub reserved_zero: u32,
        pub raw_input_dptr: u64,
        pub raw_input_pitch: u32,
        pub raw_input_format: u32,
        pub raw_output_dptr: u64,
        pub raw_output_pitch: u32,
        pub Reserved1: u32,
        pub output_stream: *mut c_void,
        pub Reserved: [u32; 46],
        pub histogram_dptr: *mut u64,
        pub Reserved2: [*mut c_void; 1],
    }
}

c_struct! {
    /// `CUVIDGETDECODESTATUS`.
    pub struct CUVIDGETDECODESTATUS {
        pub decodeStatus: cuvidDecodeStatus,
        pub reserved: [u32; 31],
        pub pReserved: [*mut c_void; 8],
    }
}

c_struct! {
    /// `CUVIDRECONFIGUREDECODERINFO`.
    pub struct CUVIDRECONFIGUREDECODERINFO {
        pub ulWidth: u32,
        pub ulHeight: u32,
        pub ulTargetWidth: u32,
        pub ulTargetHeight: u32,
        pub ulNumDecodeSurfaces: u32,
        pub reserved1: [u32; 12],
        pub display_area: CUVIDRECT16,
        pub target_rect: CUVIDRECT16,
        pub reserved2: [u32; 11],
    }
}

c_struct! {
    /// `HEVCTIMECODESET`.
    pub struct HEVCTIMECODESET {
        pub time_offset_value: u32,
        pub n_frames: u16,
        pub clock_timestamp_flag: u8,
        pub units_field_based_flag: u8,
        pub counting_type: u8,
        pub full_timestamp_flag: u8,
        pub discontinuity_flag: u8,
        pub cnt_dropped_flag: u8,
        pub seconds_value: u8,
        pub minutes_value: u8,
        pub hours_value: u8,
        pub seconds_flag: u8,
        pub minutes_flag: u8,
        pub hours_flag: u8,
        pub time_offset_length: u8,
        pub reserved: u8,
    }
}

c_struct! {
    /// `HEVCSEITIMECODE`.
    pub struct HEVCSEITIMECODE {
        pub time_code_set: [HEVCTIMECODESET; MAX_CLOCK_TS],
        pub num_clock_ts: u8,
    }
}

c_struct! {
    /// `CUSEIMESSAGE`.
    pub struct CUSEIMESSAGE {
        pub sei_message_type: u8,
        pub reserved: [u8; 3],
        pub sei_message_size: u32,
    }
}

c_struct! {
    /// `CUVIDFRAMERATE`.
    pub struct CUVIDFRAMERATE {
        pub numerator: u32,
        pub denominator: u32,
    }
}

c_struct! {
    /// `CUVIDRECT32`.
    pub struct CUVIDRECT32 {
        pub left: i32,
        pub top: i32,
        pub right: i32,
        pub bottom: i32,
    }
}

c_struct! {
    /// `CUVIDASPECTRATIO`.
    pub struct CUVIDASPECTRATIO {
        pub x: i32,
        pub y: i32,
    }
}

c_struct! {
    /// `CUVIDSIGNALDESCRIPTION`.
    pub struct CUVIDSIGNALDESCRIPTION {
        pub bitfields1: u8,
        pub color_primaries: u8,
        pub transfer_characteristics: u8,
        pub matrix_coefficients: u8,
    }
}

bits!(CUVIDSIGNALDESCRIPTION.bitfields1 {
    video_format: 3,
    video_full_range_flag: 1,
    reserved_zero_bits: 4,
});

c_struct! {
    /// `CUVIDEOFORMAT`.
    pub struct CUVIDEOFORMAT {
        pub codec: cudaVideoCodec,
        pub frame_rate: CUVIDFRAMERATE,
        pub progressive_sequence: u8,
        pub bit_depth_luma_minus8: u8,
        pub bit_depth_chroma_minus8: u8,
        pub min_num_decode_surfaces: u8,
        pub coded_width: u32,
        pub coded_height: u32,
        pub display_area: CUVIDRECT32,
        pub chroma_format: cudaVideoChromaFormat,
        pub bitrate: u32,
        pub display_aspect_ratio: CUVIDASPECTRATIO,
        pub video_signal_description: CUVIDSIGNALDESCRIPTION,
        pub seqhdr_data_length: u32,
    }
}

c_struct! {
    /// `CUVIDAV1OPERATINGPOINTS`.
    pub struct CUVIDAV1OPERATINGPOINTS {
        pub operating_points_cnt: u8,
        pub reserved24_bits: [u8; 3],
        pub operating_points_idc: [u16; 32],
    }
}

c_union! {
    /// `CUVIDOPERATINGPOINTUNION`.
    pub union CUVIDOPERATINGPOINTUNION {
        pub av1: CUVIDAV1OPERATINGPOINTS,
        pub CodecReserved: [u8; 1024],
    }
}

c_struct! {
    /// `CUVIDOPERATINGPOINTINFO`.
    pub struct CUVIDOPERATINGPOINTINFO {
        pub codec: cudaVideoCodec,
        pub info: CUVIDOPERATINGPOINTUNION,
    }
}

c_struct! {
    /// `CUVIDSEIMESSAGEINFO`.
    pub struct CUVIDSEIMESSAGEINFO {
        pub pSEIData: *mut c_void,
        pub pSEIMessage: *mut CUSEIMESSAGE,
        pub sei_message_count: u32,
        pub picIdx: u32,
    }
}

c_struct! {
    /// `CUVIDAV1SEQHDR`.
    pub struct CUVIDAV1SEQHDR {
        pub max_width: u32,
        pub max_height: u32,
        pub reserved: [u8; 1016],
    }
}

c_union! {
    /// `CUVIDSEQHDRUNION`.
    pub union CUVIDSEQHDRUNION {
        pub av1: CUVIDAV1SEQHDR,
        pub raw_seqhdr_data: [u8; 1024],
    }
}

c_struct! {
    /// `CUVIDEOFORMATEX`.
    pub struct CUVIDEOFORMATEX {
        pub format: CUVIDEOFORMAT,
        pub seqhdr: CUVIDSEQHDRUNION,
    }
}

c_struct! {
    /// `CUVIDSOURCEDATAPACKET`.
    pub struct CUVIDSOURCEDATAPACKET {
        pub flags: c_ulong,
        pub payload_size: c_ulong,
        pub payload: *const u8,
        pub timestamp: i64,
    }
}

c_struct! {
    /// `CUVIDPARSERDISPINFO`.
    pub struct CUVIDPARSERDISPINFO {
        pub picture_index: i32,
        pub progressive_frame: i32,
        pub top_field_first: i32,
        pub repeat_first_field: i32,
        pub timestamp: i64,
    }
}

c_struct! {
    /// `CUVIDPARSERPARAMS`.
    pub struct CUVIDPARSERPARAMS {
        pub CodecType: cudaVideoCodec,
        pub ulMaxNumDecodeSurfaces: u32,
        pub ulClockRate: u32,
        pub ulErrorThreshold: u32,
        pub ulMaxDisplayDelay: u32,
        pub bitfields1: u32,
        pub uReserved1: [u32; 4],
        pub pUserData: *mut c_void,
        pub pfnSequenceCallback: Option<PFNVIDSEQUENCECALLBACK>,
        pub pfnDecodePicture: Option<PFNVIDDECODECALLBACK>,
        pub pfnDisplayPicture: Option<PFNVIDDISPLAYCALLBACK>,
        pub pfnGetOperatingPoint: Option<PFNVIDOPPOINTCALLBACK>,
        pub pfnGetSEIMsg: Option<PFNVIDSEIMSGCALLBACK>,
        pub pvReserved2: [*mut c_void; 5],
        pub pExtVideoInfo: *mut CUVIDEOFORMATEX,
    }
}

bits!(CUVIDPARSERPARAMS.bitfields1 {
    bAnnexb: 1,
    uReserved: 31,
});
