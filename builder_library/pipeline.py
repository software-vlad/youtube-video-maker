"""
Scene manifest normalization, parallel per-scene render worker, transition anchor
pre-rendering, segment stitching, workspace cleanup, and master build pipeline.
"""

import os
import random
import re
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np

from .audio import (
    build_master_clip_audio,
    concat_media_files,
    mux_final_broadcast,
    parallel_synthesize_narrations,
)
from .film_fx import apply_final_film_pass
from .media import (
    AssetCatalog,
    assert_all_assets_ready,
    extract_scene_video_ids,
    fetch_archival_video_slices,
    import_previous_clips,
    safe_send_to_trash,
    tqdm,
)
from .scenes import DocumentaryRenderer
from .transitions import apply_scene_transition
from .visual_core import TransitionType


class PipelineConfig:
    DEFAULT_KOKORO_DIR = "kokoro_voice"
    DEFAULT_VOICE = "bm_george"
    DEFAULT_VOICE_SPEED = 0.92
    DEFAULT_WIDTH = 1920
    DEFAULT_HEIGHT = 1080
    DEFAULT_FPS = 30
    DEFAULT_VOICE_WORKERS = 4
    DEFAULT_DOWNLOAD_WORKERS = 10
    MAX_DEFAULT_RENDER_WORKERS = 12
    DEFAULT_LEAD_IN_SEC = 8.2
    DEFAULT_LEAD_OUT_SEC = 4.2
    DEFAULT_TRANSITION_SEC = 0.60
    FAST_TRANSITION_SEC = 0.36
    FILM_GRAIN_INTENSITY = 0.032


def flatten_scene_manifest(story_manifest, selected_act=None, fast_mode=False):
    if not story_manifest:
        return []
    first = story_manifest[0]
    if isinstance(first, list):
        act_lists = [act_scenes for act_idx, act_scenes in enumerate(story_manifest) if selected_act is None or selected_act == act_idx]
    elif isinstance(first, dict) and "scenes" in first:
        act_lists = [act["scenes"] for act_idx, act in enumerate(story_manifest) if selected_act is None or selected_act == act_idx]
    elif isinstance(first, dict):
        act_lists = [story_manifest]
    else:
        return []

    flat_scenes = []
    for act_scenes in act_lists:
        for sc in act_scenes:
            item = dict(sc)
            item["scene_seed"] = len(flat_scenes)
            if fast_mode:
                item["default_dur"] = max(2.2, item.get("default_dur", 5.5) * 0.5)
            flat_scenes.append(item)
    return flat_scenes


def render_scene_worker(task):
    (
        s_idx, sc, image_dir, clips_dir, image_map, seg_output_path,
        prev_anchor_path, start_frame_global, total_duration, width, height,
        fps, default_transition_frames,
    ) = task

    asset_catalog = AssetCatalog(image_dir, clips_dir, image_map=image_map)
    sc_frames = sc.get("frames", int(round(sc["duration"] * fps)))
    ttype = sc.get("transition", TransitionType.CROSSFADE)

    if sc.get("transition_dur"):
        transition_frames = max(1, int(round(sc["transition_dur"] * fps)))
    elif ttype in TransitionType.FAST_TYPES:
        transition_frames = max(1, int(round(PipelineConfig.FAST_TRANSITION_SEC * fps)))
    else:
        transition_frames = default_transition_frames
    transition_frames = min(transition_frames, max(1, sc_frames - 1))

    prev_canvas = cv2.imread(prev_anchor_path) if (prev_anchor_path and os.path.exists(prev_anchor_path) and ttype != TransitionType.CUT) else None
    writer = cv2.VideoWriter(seg_output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        asset_catalog.release()
        return s_idx, sc_frames, False, "Failed to open video writer"

    t0 = time.time()
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    for f_idx in range(sc_frames):
        prog = f_idx / max(1, sc_frames - 1)
        cur_time = (start_frame_global + f_idx) / float(fps)
        DocumentaryRenderer.render_scene(canvas, asset_catalog, sc, cur_time, prog)

        graded_curr = apply_final_film_pass(
            canvas,
            start_frame_global + f_idx,
            grade=sc.get("grade", "default"),
            crackle=sc.get("crackle", 0.25),
            grain_intensity=sc.get("grain", PipelineConfig.FILM_GRAIN_INTENSITY),
            vignette=sc.get("vignette", False),
        )

        if f_idx < transition_frames and prev_canvas is not None:
            out_frame = apply_scene_transition(prev_canvas, graded_curr, f_idx / float(transition_frames), ttype)
        else:
            out_frame = graded_curr

        writer.write(out_frame)

    writer.release()
    asset_catalog.release()
    return s_idx, sc_frames, True, f"{sc_frames / max(0.001, time.time() - t0):.1f} fps"


def _resolve_run_paths(clips_dir, image_dir, output_file):
    random_id = f"{random.randint(100000, 999999)}"
    if clips_dir is None or clips_dir == "clips":
        clips_dir = f"clips_{random_id}"
    if image_dir is None or image_dir == "downloaded_images":
        image_dir = "downloaded_images" if (os.path.exists("downloaded_images") and len(os.listdir("downloaded_images")) > 0) else f"images_{random_id}"
    if not output_file or output_file == "documentary.mp4":
        output_file = f"documentary_{random_id}.mp4"
    else:
        root_name, ext = os.path.splitext(output_file)
        if not ext:
            ext = ".mp4"
        if not re.search(r"\d{5,}", root_name):
            output_file = f"{root_name}_{random_id}{ext}"
    return random_id, clips_dir, image_dir, output_file


def _prerender_transition_anchors(scenes, image_dir, clips_dir, image_map, anchor_dir, width, height, fps):
    print("Pre-rendering transition anchors at prog=1.0...")
    asset_catalog = AssetCatalog(image_dir, clips_dir, image_map=image_map)
    anchor_paths, cum_frames = {}, 0
    for s_idx, sc in enumerate(scenes):
        sc_frames = sc["frames"]
        if s_idx < len(scenes) - 1:
            canvas = np.zeros((height, width, 3), dtype=np.uint8)
            DocumentaryRenderer.render_scene(canvas, asset_catalog, sc, (cum_frames + sc_frames - 1) / float(fps), prog=1.0)
            final_graded = apply_final_film_pass(
                canvas,
                cum_frames + sc_frames - 1,
                grade=sc.get("grade", "default"),
                crackle=sc.get("crackle", 0.25),
                grain_intensity=sc.get("grain", PipelineConfig.FILM_GRAIN_INTENSITY),
                vignette=sc.get("vignette", False),
            )
            anchor_file = os.path.join(anchor_dir, f"anchor_{s_idx:03d}.png")
            cv2.imwrite(anchor_file, final_graded)
            anchor_paths[s_idx] = anchor_file
        cum_frames += sc_frames
    asset_catalog.release()
    return anchor_paths


def _stitch_video_segments(segment_files, temp_stitched_video, run_root, fps, width, height):
    if concat_media_files(segment_files, os.path.join(run_root, "concat_list.txt"), temp_stitched_video):
        return
    master_writer = cv2.VideoWriter(temp_stitched_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    for sf in segment_files:
        cap = cv2.VideoCapture(sf)
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            master_writer.write(frame)
        cap.release()
    master_writer.release()


def _cleanup_workspace_and_assets(run_root, image_dir, clips_dir):
    print("\n" + "=" * 78)
    print(f"CLEANUP: Nuking temporary workspace '{run_root}'...")
    try:
        shutil.rmtree(run_root, ignore_errors=True)
        print("  [OK] Workspace nuked.")
    except Exception as e:
        print(f"  [WARNING] Could not nuke workspace: {e}")

    print("RECOVERABLE CLEANUP: Moving downloaded media assets to trash...")
    for _, path in (("images", image_dir), ("clips", clips_dir)):
        if path and os.path.exists(path):
            print(f"  [TRASHED] '{path}' sent to trash." if safe_send_to_trash(path) else f"  [NOTICE] Could not trash '{path}' (retained).")


def build_documentary_pipeline(
    story_acts, video_catalog=None, image_map=None, image_dir=None, clips_dir=None,
    prev_clips_dir=None, output_file=None, kokoro_dir=PipelineConfig.DEFAULT_KOKORO_DIR,
    voice=PipelineConfig.DEFAULT_VOICE, voice_speed=PipelineConfig.DEFAULT_VOICE_SPEED,
    width=PipelineConfig.DEFAULT_WIDTH, height=PipelineConfig.DEFAULT_HEIGHT,
    fps=PipelineConfig.DEFAULT_FPS, selected_act=None, fast_mode=False,
    generate_audio=True, download_clips=False, voice_workers=PipelineConfig.DEFAULT_VOICE_WORKERS,
    render_workers=None, video_lead_in_sec=PipelineConfig.DEFAULT_LEAD_IN_SEC,
    video_lead_out_sec=PipelineConfig.DEFAULT_LEAD_OUT_SEC,
):
    random_id, clips_dir, image_dir, output_file = _resolve_run_paths(clips_dir, image_dir, output_file)
    if render_workers is None:
        render_workers = max(1, min(PipelineConfig.MAX_DEFAULT_RENDER_WORKERS, os.cpu_count() or 4))

    scenes = flatten_scene_manifest(story_acts, selected_act, fast_mode)
    if prev_clips_dir:
        import_previous_clips(prev_clips_dir, clips_dir, extract_scene_video_ids(scenes))
    if download_clips and video_catalog:
        fetch_archival_video_slices(clips_dir=clips_dir, scenes=scenes, video_catalog=video_catalog, max_workers=PipelineConfig.DEFAULT_DOWNLOAD_WORKERS)
    assert_all_assets_ready(scenes=scenes, image_dir=image_dir, clips_dir=clips_dir, video_catalog=video_catalog, image_map=image_map)

    out_dir = os.path.dirname(os.path.abspath(output_file)) or "."
    os.makedirs(out_dir, exist_ok=True)
    run_root = os.path.join(out_dir, f"temp_{random_id}")
    seg_dir, anchor_dir, audio_dir, cache_tts_dir = (
        os.path.join(run_root, "segments"), os.path.join(run_root, "anchors"),
        os.path.join(run_root, "audio"), os.path.join(out_dir, "cache", "tts"),
    )
    for d in (seg_dir, anchor_dir, audio_dir, cache_tts_dir):
        os.makedirs(d, exist_ok=True)

    master_audio_wav = parallel_synthesize_narrations(
        scenes=scenes, kokoro_dir=kokoro_dir, voice=voice, speed=voice_speed,
        run_audio_dir=audio_dir, cache_dir=cache_tts_dir, fps=fps, num_workers=voice_workers,
        enabled=generate_audio, video_lead_in_sec=video_lead_in_sec, video_lead_out_sec=video_lead_out_sec,
    )

    total_duration, total_frames = sum(s["duration"] for s in scenes), sum(s["frames"] for s in scenes)
    default_transition_frames = int(round(PipelineConfig.DEFAULT_TRANSITION_SEC * fps))

    print("=" * 78)
    print("PRO DOCUMENTARY PIPELINE (19 SCENE ENGINES, FILM FX, COLOR GRADES)")
    print(f"Isolated Workspace: {run_root}")
    print(f"Clips Directory:    {clips_dir}")
    print(f"Images Directory:   {image_dir}")
    print(f"Master Output File: {output_file}")
    print(f"Resolution:         {width}x{height} @ {fps} fps")
    print(f"Total Scenes:       {len(scenes)} scenes ({total_duration:.1f}s, {total_frames:,} frames)")
    print(f"Render Workers:     {render_workers} Parallel Processes")
    print("=" * 78)

    anchor_paths = _prerender_transition_anchors(scenes, image_dir, clips_dir, image_map, anchor_dir, width, height, fps)
    tasks, segment_files, cum_frames = [], [], 0
    for s_idx, sc in enumerate(scenes):
        seg_file = os.path.join(seg_dir, f"segment_{s_idx:03d}.mp4")
        segment_files.append(seg_file)
        tasks.append((
            s_idx, sc, image_dir, clips_dir, image_map, seg_file,
            anchor_paths.get(s_idx - 1), cum_frames, total_duration, width, height, fps, default_transition_frames,
        ))
        cum_frames += sc["frames"]

    t_start, completed_frames = time.time(), 0
    with tqdm(total=total_frames, desc="Rendering Frames", unit="frame") as pbar:
        with ProcessPoolExecutor(max_workers=render_workers) as executor:
            futures = {executor.submit(render_scene_worker, task): task[0] for task in tasks}
            for fut in as_completed(futures):
                s_idx = futures[fut]
                _, frames_done, success, msg = fut.result()
                if not success:
                    print(f"\n[ERROR] Scene {s_idx + 1} render failed: {msg}")
                    shutil.rmtree(run_root, ignore_errors=True)
                    return False
                completed_frames += frames_done
                pbar.update(frames_done)
                pbar.set_postfix_str(f"Aggregate: {completed_frames / max(0.001, time.time() - t_start):.1f} fps")

    render_elapsed = time.time() - t_start
    print("=" * 78)
    print(f"Parallel render done: {total_frames:,} frames in {render_elapsed:.2f}s ({total_frames / render_elapsed:.1f} fps aggregate)")
    print("Stitching video segments & extracting live concert audio bed...")
    print("=" * 78)

    temp_stitched_video = os.path.join(run_root, "video_stitched_temp.mp4")
    _stitch_video_segments(segment_files, temp_stitched_video, run_root, fps, width, height)
    master_clip_audio = build_master_clip_audio(scenes, clips_dir, audio_dir, run_root)
    mux_final_broadcast(temp_stitched_video, output_file, master_audio_wav=master_audio_wav, master_clip_audio=master_clip_audio)

    _cleanup_workspace_and_assets(run_root, image_dir, clips_dir)
    print("=" * 78)
    print(f"[COMPLETE] Documentary built successfully in {time.time() - t_start:.2f}s!")
    print(f"Master Output: {output_file} ({os.path.getsize(output_file):,} bytes)")
    print("=" * 78 + "\n")
    return True
