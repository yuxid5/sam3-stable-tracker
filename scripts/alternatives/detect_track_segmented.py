"""
SAM3 分段并行处理 (Stage 1)

将长视频切成 N 段，分配到 N 个 GPU 并行处理，最后跨段 ID 合并。
每个 GPU 运行独立的单 GPU SAM3 会话，不需要 NCCL 通信。

用法: python 1_sam3_segmented_parallel.py
"""

import os
import json
import torch
import torch.multiprocessing as mp
import numpy as np
import cv2
import time
import gc
import datetime
from typing import Dict, Optional, Tuple, List
from PIL import Image

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# ============ 配置 ============
MODEL_DIR = "/root/.cache/modelscope/hub/models/facebook/sam3"
CHECKPOINT_PATH = f"{MODEL_DIR}/sam3.pt"
BPE_PATH = f"{MODEL_DIR}/bpe_simple_vocab_16e6.txt.gz"

VIDEO_PATH = "/root/autodl-tmp/object_detection/video_dataset/new_pe_class.mov"
TEXT_PROMPT = "person"
OUTPUT_DIR = "/root/autodl-tmp/object_detection/keyframe_data"
KEYFRAME_INTERVAL = 2

TOTAL_DURATION_SEC = 60
OVERLAP_SEC = 10
NUM_GPUS = 4

OFFLOAD_TO_CPU = True
OFFLOAD_STATE_TO_CPU = True


# ============ 工具函数 ============

def get_video_info(video_path: str) -> dict:
    cap = cv2.VideoCapture(video_path)
    info = {
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    info["duration"] = info["total_frames"] / info["fps"] if info["fps"] > 0 else 0
    cap.release()
    return info


def extract_frames_range(video_path: str, start_frame: int, end_frame: int,
                         interval: int) -> List[Image.Image]:
    cap = cv2.VideoCapture(video_path)
    pil_frames = []
    for frame_no in range(start_frame, end_frame, interval):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
        ret, frame = cap.read()
        if not ret:
            break
        pil_frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    cap.release()
    return pil_frames


def mask_to_bbox(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    if mask.ndim == 3:
        mask = mask.squeeze()
    ys, xs = np.where(mask > 0.5)
    if len(xs) == 0 or len(ys) == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


def extract_keyframe_bboxes(outputs: dict) -> Dict[int, Tuple]:
    masks = outputs.get("out_binary_masks", None)
    obj_ids = outputs.get("out_obj_ids", None)
    if masks is None or obj_ids is None:
        return {}
    if hasattr(masks, 'cpu'):
        masks = masks.cpu().numpy()
    if hasattr(obj_ids, 'tolist'):
        obj_ids = obj_ids.tolist()
    if len(masks.shape) == 4:
        masks = masks.squeeze(1)
    bboxes = {}
    for mask, obj_id in zip(masks, obj_ids):
        bbox = mask_to_bbox(mask)
        if bbox is not None:
            bboxes[obj_id] = bbox
    return bboxes


def compute_segments(max_frames: int, num_segments: int, overlap_frames: int) -> List[Tuple[int, int]]:
    """计算分段边界，支持任意段数"""
    segments = []
    base_len = max_frames // num_segments
    for i in range(num_segments):
        start = max(0, i * base_len - (overlap_frames if i > 0 else 0))
        end = min(max_frames, (i + 1) * base_len + (overlap_frames if i < num_segments - 1 else 0))
        segments.append((start, end))
    return segments


def compute_iou(box_a, box_b):
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0


# ============ 单 GPU Worker ============

def worker_process(gpu_id: int, seg_start: int, seg_end: int, result_path: str):
    """
    在指定 GPU 上独立运行 SAM3 处理一个视频段。
    结果保存为 JSON 文件，由主进程读取合并。
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    torch.cuda.set_device(0)

    seg_name = f"GPU{gpu_id}"
    print(f"  [{seg_name}] 开始: 帧 {seg_start}-{seg_end}, PID={os.getpid()}")

    # 提取帧
    t0 = time.time()
    pil_frames = extract_frames_range(VIDEO_PATH, seg_start, seg_end, KEYFRAME_INTERVAL)
    print(f"  [{seg_name}] 提取了 {len(pil_frames)} 个关键帧 ({time.time()-t0:.1f}s)")

    # 加载模型
    from sam3.model_builder import build_sam3_video_predictor
    predictor = build_sam3_video_predictor(
        checkpoint_path=CHECKPOINT_PATH,
        bpe_path=BPE_PATH,
    )
    print(f"  [{seg_name}] 模型加载完成 ({time.time()-t0:.1f}s)")

    # 创建会话
    resp = predictor.handle_request(dict(
        type="start_session",
        resource_path=pil_frames,
        offload_video_to_cpu=OFFLOAD_TO_CPU,
        offload_state_to_cpu=OFFLOAD_STATE_TO_CPU,
    ))
    session_id = resp["session_id"]

    # 添加提示
    predictor.handle_request(dict(
        type="add_prompt",
        session_id=session_id,
        frame_index=0,
        text=TEXT_PROMPT,
    ))

    # 传播跟踪
    all_bboxes = {}
    for result in predictor.handle_stream_request(dict(
        type="propagate_in_video",
        session_id=session_id,
        propagation_direction="forward",
    )):
        kf_idx = result["frame_index"]
        bboxes = extract_keyframe_bboxes(result["outputs"])
        all_bboxes[kf_idx] = bboxes
        if kf_idx < 2 or kf_idx % 30 == 0:
            print(f"    [{seg_name}] 帧 {kf_idx}: {len(bboxes)} 个目标")
        del result

    predictor.handle_request(dict(type="close_session", session_id=session_id))
    elapsed = time.time() - t0
    print(f"  [{seg_name}] 完成: {len(all_bboxes)} 帧, 耗时 {elapsed:.1f}s")

    # 保存结果到临时 JSON
    output = {
        "seg_start": seg_start,
        "seg_end": seg_end,
        "gpu_id": gpu_id,
        "elapsed_sec": elapsed,
        "bboxes": {str(k): {str(oid): list(b) for oid, b in v.items()} for k, v in all_bboxes.items()},
    }
    with open(result_path, "w") as f:
        json.dump(output, f)

    del predictor, pil_frames
    gc.collect()
    torch.cuda.empty_cache()


# ============ 跨段 ID 合并 ============

def merge_two_segments(seg_a_bboxes, seg_b_bboxes,
                       seg_a_start, seg_a_end, seg_b_start,
                       interval, iou_threshold=0.3):
    """合并相邻两段的 ID，返回 seg_b_id → seg_a_id 映射"""
    overlap_start = seg_b_start
    overlap_end = seg_a_end
    overlap_global_frames = list(range(overlap_start, overlap_end, interval))

    overlap_kf_a = [(f - seg_a_start) // interval for f in overlap_global_frames]
    overlap_kf_b = [(f - seg_b_start) // interval for f in overlap_global_frames]

    valid = [(a, b) for a, b in zip(overlap_kf_a, overlap_kf_b)
             if a in seg_a_bboxes and b in seg_b_bboxes]
    if not valid:
        return {}
    overlap_kf_a, overlap_kf_b = zip(*valid)

    pair_ious = {}
    for kf_a, kf_b in zip(overlap_kf_a, overlap_kf_b):
        for a_id, a_box in seg_a_bboxes.get(kf_a, {}).items():
            for b_id, b_box in seg_b_bboxes.get(kf_b, {}).items():
                iou = compute_iou(a_box, b_box)
                if iou > 0:
                    pair_ious.setdefault((a_id, b_id), []).append(iou)

    b_to_a = {}
    b_best_iou = {}
    for (a_id, b_id), ious in pair_ious.items():
        avg_iou = sum(ious) / len(ious)
        if avg_iou >= iou_threshold:
            if b_id not in b_best_iou or avg_iou > b_best_iou[b_id]:
                b_to_a[b_id] = a_id
                b_best_iou[b_id] = avg_iou

    return b_to_a


def merge_all_segments(segment_data_list, segments, interval):
    """
    逐段合并所有段的 ID，生成全局统一的 bbox 结果。
    segment_data_list: [{seg_start, seg_end, bboxes: {local_kf_idx: {obj_id: bbox}}}]
    """
    merged_bboxes = {}
    next_global_id = 0

    # 段 0 直接写入
    seg0 = segment_data_list[0]
    seg0_start = seg0["seg_start"]
    id_remap_chain = {}  # 累积的全局 ID 映射

    for kf_local, bboxes in seg0["bboxes"].items():
        kf_local = int(kf_local)
        global_frame = seg0_start + kf_local * interval
        global_kf_idx = global_frame // interval
        merged_bboxes[global_kf_idx] = {int(oid): tuple(b) for oid, b in bboxes.items()}

    all_ids_so_far = set()
    for bboxes in merged_bboxes.values():
        all_ids_so_far.update(bboxes.keys())
    if all_ids_so_far:
        next_global_id = max(all_ids_so_far) + 1

    # 逐段合并后续段
    for seg_idx in range(1, len(segment_data_list)):
        prev_seg = segment_data_list[seg_idx - 1]
        curr_seg = segment_data_list[seg_idx]

        prev_bboxes_int = {int(k): {int(oid): tuple(b) for oid, b in v.items()}
                           for k, v in prev_seg["bboxes"].items()}
        curr_bboxes_int = {int(k): {int(oid): tuple(b) for oid, b in v.items()}
                           for k, v in curr_seg["bboxes"].items()}

        b_to_a = merge_two_segments(
            prev_bboxes_int, curr_bboxes_int,
            prev_seg["seg_start"], prev_seg["seg_end"], curr_seg["seg_start"],
            interval,
        )

        # 把 b_to_a 映射链接到全局 ID（前一段可能也被重映射过）
        # 先收集当前段所有 ID
        all_curr_ids = set()
        for bboxes in curr_bboxes_int.values():
            all_curr_ids.update(bboxes.keys())

        curr_to_global = {}
        matched = 0
        new_targets = 0
        for b_id in sorted(all_curr_ids):
            if b_id in b_to_a:
                a_id = b_to_a[b_id]
                # a_id 可能已经被前面的段重映射过
                curr_to_global[b_id] = id_remap_chain.get(a_id, a_id)
                matched += 1
            else:
                curr_to_global[b_id] = next_global_id
                next_global_id += 1
                new_targets += 1

        print(f"  段{seg_idx}: {matched} 个匹配, {new_targets} 个新目标")

        # 更新全局映射链
        id_remap_chain.update(curr_to_global)

        # 写入合并结果（跳过已被前段覆盖的重叠帧）
        curr_start = curr_seg["seg_start"]
        for kf_local_str, bboxes in curr_seg["bboxes"].items():
            kf_local = int(kf_local_str)
            global_frame = curr_start + kf_local * interval
            global_kf_idx = global_frame // interval
            if global_kf_idx in merged_bboxes:
                continue
            remapped = {}
            for oid_str, bbox in bboxes.items():
                oid = int(oid_str)
                if oid in curr_to_global:
                    remapped[curr_to_global[oid]] = tuple(bbox)
            merged_bboxes[global_kf_idx] = remapped

    return merged_bboxes


# ============ 主流程 ============

def main():
    info = get_video_info(VIDEO_PATH)
    fps = info["fps"]
    max_frames = min(int(TOTAL_DURATION_SEC * fps), info["total_frames"])
    overlap_frames = int(OVERLAP_SEC * fps)

    num_gpus = min(NUM_GPUS, torch.cuda.device_count())
    segments = compute_segments(max_frames, num_gpus, overlap_frames)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    video_name = os.path.splitext(os.path.basename(VIDEO_PATH))[0]
    output_path = os.path.join(OUTPUT_DIR, f"{video_name}_seg{num_gpus}gpu_{timestamp}.json")
    tmp_dir = os.path.join(OUTPUT_DIR, f"_tmp_seg_{timestamp}")
    os.makedirs(tmp_dir, exist_ok=True)

    print("=" * 60)
    print("SAM3 分段并行处理")
    print("=" * 60)
    print(f"视频: {VIDEO_PATH}")
    print(f"FPS: {fps:.1f}, 处理: {TOTAL_DURATION_SEC}s = {max_frames} 帧")
    print(f"分段: {num_gpus} 段 (GPU), 重叠 {OVERLAP_SEC}s, 间隔 {KEYFRAME_INTERVAL}")
    for i, (s, e) in enumerate(segments):
        nkf = len(range(s, e, KEYFRAME_INTERVAL))
        print(f"  GPU {i}: 帧 {s}-{e} ({(e-s)/fps:.1f}s, {nkf} 关键帧)")
    print(f"输出: {output_path}")
    print("=" * 60)

    # 启动并行 worker
    print(f"\n启动 {num_gpus} 个 GPU worker...")
    t0 = time.time()

    processes = []
    result_paths = []
    for i, (seg_start, seg_end) in enumerate(segments):
        rpath = os.path.join(tmp_dir, f"seg_{i}.json")
        result_paths.append(rpath)
        p = mp.Process(target=worker_process, args=(i, seg_start, seg_end, rpath))
        p.start()
        processes.append(p)
        print(f"  GPU {i} worker 已启动 (PID={p.pid})")

    # 等待所有 worker 完成
    for i, p in enumerate(processes):
        p.join()
        if p.exitcode != 0:
            print(f"  [WARNING] GPU {i} worker 退出码: {p.exitcode}")
        else:
            print(f"  GPU {i} worker 完成")

    parallel_time = time.time() - t0
    print(f"\n所有 worker 完成, 并行耗时: {parallel_time:.1f}s")

    # 读取各段结果
    segment_data_list = []
    for i, rpath in enumerate(result_paths):
        if not os.path.exists(rpath):
            print(f"  [ERROR] GPU {i} 结果文件不存在: {rpath}")
            continue
        with open(rpath) as f:
            data = json.load(f)
        print(f"  GPU {i}: {len(data['bboxes'])} 帧, {data['elapsed_sec']:.1f}s")
        segment_data_list.append(data)

    if len(segment_data_list) != num_gpus:
        print(f"[ERROR] 只有 {len(segment_data_list)}/{num_gpus} 段完成，无法合并")
        return

    # 跨段 ID 合并
    print(f"\n跨段 ID 合并 ({len(segment_data_list)} 段)...")
    merged_bboxes = merge_all_segments(segment_data_list, segments, KEYFRAME_INTERVAL)

    total_objs = set()
    for bboxes in merged_bboxes.values():
        total_objs.update(bboxes.keys())

    print(f"合并结果: {len(merged_bboxes)} 帧, {len(total_objs)} 个唯一目标")

    # 保存最终 JSON
    output_data = {
        "video_path": VIDEO_PATH,
        "video_info": info,
        "keyframe_interval": KEYFRAME_INTERVAL,
        "keyframe_indices": sorted([k * KEYFRAME_INTERVAL for k in merged_bboxes.keys()]),
        "text_prompt": TEXT_PROMPT,
        "keyframe_bboxes": {
            str(k): {str(oid): list(b) for oid, b in v.items()}
            for k, v in sorted(merged_bboxes.items())
        },
        "created_at": datetime.datetime.now().isoformat(),
        "processing_info": {
            "mode": "segmented_parallel",
            "num_gpus": num_gpus,
            "segments": [{"gpu": i, "start": s, "end": e} for i, (s, e) in enumerate(segments)],
            "overlap_sec": OVERLAP_SEC,
            "parallel_time_sec": parallel_time,
            "per_gpu_times": [d["elapsed_sec"] for d in segment_data_list],
        },
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    # 清理临时文件
    import shutil
    shutil.rmtree(tmp_dir, ignore_errors=True)

    print(f"\n保存到: {output_path}")
    print(f"文件大小: {os.path.getsize(output_path) / 1024:.1f} KB")

    print("\n" + "=" * 60)
    print(f"完成! 并行耗时: {parallel_time:.1f}s")
    print(f"下一步: 修改 2_sam3_clustering_postprocess.py 的 INPUT_JSON_PATH 为:")
    print(f"  {output_path}")
    print("=" * 60)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
