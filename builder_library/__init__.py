#!/usr/bin/env python3
"""
DOCUMENTARY ENGINE CORE LIBRARY (builder_library)
Modularized Visual Core, Color Grading & Film Crackling, Typography,
24 Cinema Transitions, Realistic Newspapers, Kinetic Physics,
Biomechanical Voice Humanization, Video & Audio Anti-Detection & Master Pipeline.
"""

from .audio import (
    AudioConfig,
    apply_anti_detection_audio_transform,
    build_master_clip_audio,
    concat_media_files,
    get_anti_detection_audio_ffmpeg_filter,
    mux_final_broadcast,
    parallel_synthesize_narrations,
    verify_anti_detection_audio_transform,
)
from .components import (
    render_evidence_board_scene,
    render_social_post_scene,
    render_stat_counter_scene,
    render_timeline_scene,
    render_vertical_scroll_scene,
)
from .film_fx import (
    apply_analog_film_emulation,
    apply_color_grade,
    apply_final_film_pass,
    apply_vintage_crackle,
    init_film_grain_cache,
)
from .kinetic import (
    render_polaroid_rain_scene,
    render_redacted_doc_scene,
    render_versus_split_scene,
)
from .media import (
    AssetCatalog,
    MediaConfig,
    apply_anti_detection_video_transform,
    apply_anti_detection_white_noise,
    assert_all_assets_ready,
    detect_static_video,
    download_clip_slice_with_retries,
    execute_yt_dlp_slice,
    extract_scene_image_refs,
    extract_scene_video_ids,
    fetch_archival_video_slices,
    import_previous_clips,
    inspect_video_metrics,
    safe_send_to_trash,
    verify_anti_detection_video_transform,
    verify_image_file,
    verify_video_file,
)
from .narration import (
    NarrationConfig,
    apply_biomechanical_jitter,
    apply_biomechanical_shimmer,
    apply_broadcast_vocal_chain,
    apply_glottal_aspiration,
    apply_spectral_air_extension_48k,
    apply_studio_acoustic_presence,
    apply_studio_room_stereorization,
    apply_vocoder_dequantization,
    assemble_master_narration_track,
    generate_fractional_brownian_motion,
    generate_studio_room_tone,
    humanize_kokoro_voice,
    precondition_narration_script,
    split_sentences_for_dynamic_prosody,
    synthesize_humanized_scene_audio,
    synthesize_organic_breath,
    transduce_living_vocal_tract,
    verify_voice_humanization_acoustics,
)
from .newspaper import render_newspaper_scene
from .pipeline import (
    PipelineConfig,
    build_documentary_pipeline,
    flatten_scene_manifest,
    render_scene_worker,
)
from .scenes import (
    DocumentaryRenderer,
    render_hero_scene,
    render_quad_grid_scene,
    render_quote_scene,
    render_rapid_montage_scene,
    render_split_scene,
    render_spotlight_scene,
    render_triptych_scene,
    render_typewriter_scene,
    render_video_broadcast_scene,
    render_video_montage_scene,
)
from .transitions import apply_scene_transition
from .typography import (
    draw_tracked_text,
    find_best_font,
    get_modern_font,
    get_tracked_width,
    render_archival_overlays,
    render_photo_caption,
    render_title_header,
    wrap_text_lines,
)
from .visual_core import (
    COLOR_CARBON,
    COLOR_HAIRLINE,
    COLOR_MUTED_SILVER,
    COLOR_OBSIDIAN,
    COLOR_OFFWHITE,
    COLOR_SILVER,
    COLOR_WHITE,
    SceneType,
    TransitionType,
    apply_drop_shadow,
    apply_vignette,
    blend_patch,
    blit_panel_clipped,
    create_blurred_backdrop,
    draw_hairline_border,
    ease_cosine,
    ease_in_out_cubic,
    ease_out_back,
    ease_out_cubic,
    fit_image,
    generate_procedural_stage_motion,
    get_vignette_mask,
    grade_dark_backdrop,
    init_ambient_canvas,
    ken_burns,
    pil_to_cv2_patch,
    prepare_translucent_backdrop,
    render_panel_sequence,
)