"""
GLAD video-level parallel processing (detection-only output).
Each video's frames remain sequential. Videos with GLAD detection bounding boxes are saved to Kaggle working storage.
"""

import os
import sys
import cv2
import time
import multiprocessing as mp
import traceback
import queue

# Actual Kaggle dataset paths
PROJECT_DIR = "/kaggle/input/datasets/polakucharan/project-mav/GLAD_Temp"
RUNTIME_DIR = "/kaggle/working/glad_runtime"
YOLOV5_DIR = os.path.join(PROJECT_DIR, "yolov5")

# Import the patched TensorRT detector module first.
# This is the writable copy that handles all TensorRT engine outputs.
if RUNTIME_DIR not in sys.path:
    sys.path.insert(0, RUNTIME_DIR)
if PROJECT_DIR not in sys.path:
    sys.path.insert(1, PROJECT_DIR)
if YOLOV5_DIR not in sys.path:
    sys.path.insert(0, YOLOV5_DIR)

from detectors_trt import Detector1, Detector2, Detector3
from MOD2 import MOD2_global, MOD2_local
from Functions import enlarge_region2


# ============================================================
# 1. CONFIGURATION — KAGGLE (ALREADY-EXTRACTED DATASET)
# ============================================================

DATASET_DIR = "/kaggle/input/datasets/polakucharan/glad-dataset/MAV_Split"

PART_1_VIDEO_DIR = os.path.join(DATASET_DIR, "Part_1", "Videos")
PART_2_VIDEO_DIR = os.path.join(DATASET_DIR, "Part_2", "Videos")

# Based on the Kaggle Input panel:
# project-mav / GLAD_Temp / engines
ENGINE_DIR = os.path.join(PROJECT_DIR, "engines")

# Kaggle Input is read-only. Save generated videos under /kaggle/working.
OUTPUT_DIR = "/kaggle/working/Detected_Videos"

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv")

# Original GLAD parameters
a = 160
border = 1
border1 = 1

# Two GPUs, two independent processes per GPU = four video workers.
GPU_COUNT = 2
WORKERS_PER_GPU = 2
WORKER_COUNT = GPU_COUNT * WORKERS_PER_GPU

# True = run only first 4 videos as a smoke test. False = all 60 videos.
TEST_MODE = False

os.makedirs(OUTPUT_DIR, exist_ok=True)


def discover_videos(video_dir, split_name):
    """Find video files directly inside an already-extracted Videos folder."""
    if not os.path.isdir(video_dir):
        raise FileNotFoundError(
            f"Video folder not found: {video_dir}. "
            "Check the Kaggle dataset slug and folder capitalization."
        )

    found = []
    for current_root, _, filenames in os.walk(video_dir):
        for filename in filenames:
            if filename.lower().endswith(VIDEO_EXTENSIONS):
                found.append((split_name, os.path.join(current_root, filename)))

    return found


VIDEO_ITEMS = []
VIDEO_ITEMS.extend(discover_videos(PART_1_VIDEO_DIR, "Part_1"))
VIDEO_ITEMS.extend(discover_videos(PART_2_VIDEO_DIR, "Part_2"))
VIDEO_ITEMS.sort(key=lambda item: (item[0], item[1]))

print(f"Part_1 videos: {sum(1 for split, _ in VIDEO_ITEMS if split == 'Part_1')}")
print(f"Part_2 videos: {sum(1 for split, _ in VIDEO_ITEMS if split == 'Part_2')}")

if not VIDEO_ITEMS:
    raise ValueError(
        "No supported video files found. Check the Videos folders "
        "and supported extensions."
    )

print("Total videos found:", len(VIDEO_ITEMS))
print("Detection-only videos will be saved to:", OUTPUT_DIR)


# ============================================================
# 2. INITIALIZE TENSORRT DETECTORS
# ============================================================

GLOBAL_ENGINE = os.path.join(ENGINE_DIR, "yolov5s_GLAD-fp16.engine")
LOCAL_ENGINE = os.path.join(ENGINE_DIR, "yolov5s_GLAD-crop-fp16.engine")

for engine_path in (GLOBAL_ENGINE, LOCAL_ENGINE):
    if not os.path.isfile(engine_path):
        raise FileNotFoundError(f"TensorRT engine not found: {engine_path}")

# Each worker process creates its own three detector instances on its assigned GPU.
# Do not initialize TensorRT engines in the parent process.


def run_detector(detector, *args):
    return detector.detect(*args)


# ============================================================
# 4. PROCESS ONE VIDEO
# ============================================================

def process_video(video_index, split_name, video_path, detector1, detector2, detector3):
    """Process one video in frame order and save its detection-only output."""

    if not os.path.isfile(video_path):
        print(f"Skipping missing video: {video_path}")
        return None

    video_name = os.path.splitext(os.path.basename(video_path))[0]


    # Prefix split name so identical filenames from the two splits do not overwrite.
    output_path = os.path.join(
        OUTPUT_DIR, f"{split_name}_{video_name}_detected.mp4"
    )

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        print(f"Could not open video: {video_path}")
        return None

    fps_input = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps_input <= 0:
        fps_input = 30.0

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(
        output_path, fourcc, fps_input, (width, height)
    )

    if not video_writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not create output video: {output_path}")

    print(
        f"\n[Worker {video_index}] [{split_name}] {video_name} | "
        f"{width}x{height} | {fps_input:.2f} FPS | {total_frames} frames"
    )

    # These variables must be independent for every video.
    count = 0
    flag = 0
    prveframe = None
    local_num = 0
    x2 = y2 = w2 = h2 = 0
    x1 = y1 = w1 = h1 = 0

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            count += 1

            if prveframe is None:
                prveframe = frame.copy()
                # Inference is skipped on the first frame, but the frame is saved.
                first_frame_show = frame.copy()

                video_writer.write(first_frame_show)
                continue

            frame_show = frame.copy()
            t1 = time.time()
            status = "Unknown"
            init_rect = []

            # ================= GLOBAL DETECTION MODE =================
            if flag == 0:
                boxes = run_detector(detector1, frame)

                # Global YOLO failure -> global motion detection.
                if len(boxes) == 0:
                    boxes_MOD = MOD2_global(prveframe, frame)

                    if len(boxes_MOD) != 0:
                        x, y = boxes_MOD[0], boxes_MOD[1]
                        w, h = boxes_MOD[2], boxes_MOD[3]

                        x1, y1, w1, h1 = enlarge_region2(x, y, a, width, height)
                        x2, y2 = x - x1, y - y1
                        w2, h2 = w, h

                        x_center = x2 + w2 / 2
                        y_center = y2 + h2 / 2
                        local_region = frame[y1:y1 + h1, x1:x1 + w1]

                        boxes_local_yolo = run_detector(detector3, local_region, x_center, y_center)

                        if len(boxes_local_yolo) != 0:
                            x2, y2 = boxes_local_yolo[0], boxes_local_yolo[1]
                            w2, h2 = boxes_local_yolo[2], boxes_local_yolo[3]
                            init_rect = [x2 + x1, y2 + y1, w2, h2]

                            color = (0, 255, 0)  # GREEN = GLOBAL mode
                            cv2.rectangle(frame_show,
                                          (int(x2 + x1 - border1), int(y2 + y1 - border1)),
                                          (int(x2 + x1 + w2 + border1), int(y2 + y1 + h2 + border1)),
                                          color, border, lineType=cv2.LINE_AA)

                            xleft, ytop = x2 + x1, y2 + y1
                            flag = 1
                            local_num = 0
                            x1, y1, w1, h1 = enlarge_region2(xleft, ytop, a, width, height)
                            x2, y2 = init_rect[0] - x1, init_rect[1] - y1
                            status = "Global MOD"
                        else:
                            flag = 0
                            status = "Both Failure"
                    else:
                        flag = 0
                        status = "Both Failure"

                # Global YOLO success.
                else:
                    x, y, w, h = boxes[0], boxes[1], boxes[2], boxes[3]
                    init_rect = [x, y, w, h]

                    color = (0, 255, 0)  # GREEN = GLOBAL mode
                    cv2.rectangle(frame_show,
                                  (int(x - border1), int(y - border1)),
                                  (int(x + w + border1), int(y + h + border1)),
                                  color, border, lineType=cv2.LINE_AA)

                    local_num = 0
                    flag = 1
                    x1, y1, w1, h1 = enlarge_region2(x, y, a, width, height)
                    x2, y2, w2, h2 = x - x1, y - y1, w, h
                    status = "Global YOLO"

            # ================= LOCAL DETECTION MODE =================
            else:
                track_crop1 = prveframe[y1:y1 + h1, x1:x1 + w1]
                track_crop2 = frame[y1:y1 + h1, x1:x1 + w1]
                x_prev = x2 + w2 / 2
                y_prev = y2 + h2 / 2

                boxes = run_detector(detector2, track_crop2, x_prev, y_prev)

                # Local YOLO failure -> local motion detection.
                if len(boxes) == 0:
                    boxes_MOD = MOD2_local(track_crop1, track_crop2, x_prev, y_prev)

                    if len(boxes_MOD) != 0:
                        x2, y2 = boxes_MOD[0], boxes_MOD[1]
                        w2, h2 = boxes_MOD[2], boxes_MOD[3]
                        init_rect = [x2 + x1, y2 + y1, w2, h2]

                        color = (255, 0, 0)  # BLUE = LOCAL mode (OpenCV BGR)
                        cv2.rectangle(frame_show,
                                      (int(x2 + x1 - border1), int(y2 + y1 - border1)),
                                      (int(x2 + x1 + w2 + border1), int(y2 + y1 + h2 + border1)),
                                      color, border, lineType=cv2.LINE_AA)

                        local_num = 0
                        flag = 1
                        x1, y1, w1, h1 = enlarge_region2(
                            x2 + x1, y2 + y1, a, width, height
                        )
                        status = "Local MOD"
                    else:
                        init_rect = []
                        status = "Local Both Failure"
                        local_num += 1

                # Local YOLO success.
                else:
                    x2, y2, w2, h2 = boxes[0], boxes[1], boxes[2], boxes[3]
                    init_rect = [x2 + x1, y2 + y1, w2, h2]

                    color = (255, 0, 0)  # BLUE = LOCAL mode (OpenCV BGR)
                    cv2.rectangle(frame_show,
                                  (int(x2 + x1 - border1), int(y2 + y1 - border1)),
                                  (int(x2 + x1 + w2 + border1), int(y2 + y1 + h2 + border1)),
                                  color, border, lineType=cv2.LINE_AA)

                    local_num = 0
                    flag = 1
                    x1, y1, w1, h1 = enlarge_region2(
                        x2 + x1, y2 + y1, a, width, height
                    )
                    status = "Local YOLO"

                # Return to global detection after 30 consecutive local failures.
                if local_num == 30:
                    print("Returning to global detection")
                    flag = 0

            elapsed = time.time() - t1
            fps = 1.0 / max(elapsed, 1e-9)

            print(f"Frame: {count}/{total_frames} | FPS: {fps:.2f} | Status: {status}")

            video_writer.write(frame_show)
            prveframe = frame.copy()

    finally:
        cap.release()
        video_writer.release()

    print(f"[Worker {video_index}] Saved: {output_path}")
    return output_path


# ============================================================
# 5. MULTI-GPU / MULTIPROCESS VIDEO EXECUTION
# ============================================================

def worker_process(worker_id, gpu_id, assigned_videos, result_queue):
    """One process owns its own TensorRT detectors and processes videos sequentially."""
    try:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable inside worker process.")
        if gpu_id >= torch.cuda.device_count():
            raise RuntimeError(
                f"Worker {worker_id}: requested GPU {gpu_id}, but only "
                f"{torch.cuda.device_count()} CUDA GPU(s) are visible."
            )

        torch.cuda.set_device(gpu_id)
        print(
            f"\n[Worker {worker_id}] PID={os.getpid()} | GPU {gpu_id}: "
            f"{torch.cuda.get_device_name(gpu_id)} | Videos={len(assigned_videos)}",
            flush=True
        )

        # Import inside the worker after selecting its GPU.
        from detectors_trt import Detector1, Detector2, Detector3
        detector1 = Detector1(GLOBAL_ENGINE, gpu_id=gpu_id)
        detector2 = Detector2(LOCAL_ENGINE, gpu_id=gpu_id)
        detector3 = Detector3(LOCAL_ENGINE, gpu_id=gpu_id)
        print(f"[Worker {worker_id}] All three detectors initialized on GPU {gpu_id}.", flush=True)

        worker_outputs = []
        for video_index, (split_name, video_path) in assigned_videos:
            try:
                output_path = process_video(
                    video_index, split_name, video_path,
                    detector1, detector2, detector3
                )
                if output_path:
                    worker_outputs.append(output_path)
                    result_queue.put((worker_id, video_path, output_path, None))
                else:
                    result_queue.put((worker_id, video_path, None, "Video returned no output"))
            except Exception as exc:
                traceback.print_exc()
                result_queue.put((worker_id, video_path, None, repr(exc)))

        print(f"[Worker {worker_id}] Finished. Saved {len(worker_outputs)} video(s).", flush=True)

    except Exception as exc:
        traceback.print_exc()
        result_queue.put((worker_id, None, None, f"Worker initialization failed: {exc!r}"))


if __name__ == "__main__":
    if TEST_MODE:
        videos_to_process = VIDEO_ITEMS[:4]
    else:
        videos_to_process = VIDEO_ITEMS

    print(f"Videos selected for processing: {len(videos_to_process)}", flush=True)
    print(f"GPU count configured: {GPU_COUNT}; workers per GPU: {WORKERS_PER_GPU}", flush=True)

    # Round-robin assignment distributes consecutive videos across all workers.
    worker_assignments = [[] for _ in range(WORKER_COUNT)]
    for index, item in enumerate(videos_to_process, start=1):
        worker_id = (index - 1) % WORKER_COUNT
        worker_assignments[worker_id].append((index, item))

    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    processes = []

    for worker_id, assigned_videos in enumerate(worker_assignments):
        if not assigned_videos:
            continue
        gpu_id = worker_id // WORKERS_PER_GPU
        print(
            f"Worker {worker_id + 1} | GPU {gpu_id} | "
            f"{len(assigned_videos)} video(s)", flush=True
        )
        process = ctx.Process(
            target=worker_process,
            args=(worker_id + 1, gpu_id, assigned_videos, result_queue),
            name=f"GLAD-Worker-{worker_id + 1}"
        )
        process.start()
        processes.append(process)

    for process in processes:
        process.join()
        print(f"{process.name}: exit code = {process.exitcode}", flush=True)

    # Collect one result for every selected video (plus any worker init errors).
    results = []
    expected_messages = len(videos_to_process)
    for _ in range(expected_messages):
        try:
            results.append(result_queue.get(timeout=10))
        except queue.Empty:
            break

    successful = [item for item in results if item[2] is not None]
    failed = [item for item in results if item[2] is None]

    print("\nAll worker processes finished.", flush=True)
    print(f"Successfully saved: {len(successful)} / {len(videos_to_process)}", flush=True)
    print(f"Failed videos/tasks: {len(failed)}", flush=True)
    for worker_id, source_path, output_path, error in successful:
        print(f"SUCCESS | Worker {worker_id} | {output_path}", flush=True)
    for worker_id, source_path, output_path, error in failed:
        print(f"FAILED | Worker {worker_id} | {source_path} | {error}", flush=True)

    result_queue.close()
    result_queue.join_thread()
