"""
SAM3 关键帧提取 (Stage 1)

功能：运行 SAM3 模型，提取关键帧 bbox，保存到 JSON
"""

import os

# 项目根目录（自动推导）
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys; sys.path.insert(0, PROJECT_ROOT)  # 优先使用项目内的 sam3 库
import json
import torch
import numpy as np
import cv2
import datetime
import gc
import time
import subprocess
from typing import Dict, Optional, Tuple, List
from PIL import Image
from concurrent.futures import ThreadPoolExecutor

# ============ 配置 ============
MODEL_DIR = "/root/.cache/modelscope/hub/models/facebook/sam3"
CHECKPOINT_PATH = f"{MODEL_DIR}/sam3.pt"
BPE_PATH = f"{MODEL_DIR}/bpe_simple_vocab_16e6.txt.gz"

# 视频路径
VIDEO_PATH = "/root/long_排球视频_数据.mp4"

# 文本提示
TEXT_PROMPT = "person"

# 输出目录
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output/1_tracking_json")

# 关键帧间隔
KEYFRAME_INTERVAL = 3

# 处理帧数限制（None 表示全部）
MAX_FRAMES = 18000

# 显存优化
OFFLOAD_TO_CPU = True
OFFLOAD_STATE_TO_CPU = False
MAX_NUM_OBJECTS = 20
# ================================


def get_video_info(video_path: str) -> dict:
    """获取视频信息"""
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


def setup_video_predictor():
    """构建视频预测器"""
    from sam3.model_builder import build_sam3_video_predictor
    
    print(f"加载模型: {CHECKPOINT_PATH}")
    video_predictor = build_sam3_video_predictor(
        checkpoint_path=CHECKPOINT_PATH,
        bpe_path=BPE_PATH,
    )
    
    if MAX_NUM_OBJECTS > 0:
        video_predictor.model.max_num_objects = MAX_NUM_OBJECTS
        print(f"设置 max_num_objects = {MAX_NUM_OBJECTS}")
    
    return video_predictor


def mask_to_bbox(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """从二值 mask 提取 bounding box"""
    if mask.ndim == 3:
        mask = mask.squeeze()
    
    ys, xs = np.where(mask > 0.5)
    if len(xs) == 0 or len(ys) == 0:
        return None
    
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    return (x1, y1, x2, y2)


def extract_keyframe_bboxes(outputs: dict, text_prompt: str) -> Dict[int, Tuple]:
    """从 SAM3 输出中提取每个目标的 bbox"""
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
    for i, (mask, obj_id) in enumerate(zip(masks, obj_ids)):
        bbox = mask_to_bbox(mask)
        if bbox is not None:
            bboxes[obj_id] = bbox
    
    return bboxes


def process_and_save_keyframes(
    video_predictor,
    video_path: str,
    text_prompt: str,
    output_path: str,
    keyframe_interval: int = 30,
    max_frames: int = None
):
    """提取关键帧 bbox 并保存到 JSON"""
    
    # 支持 None 或 <= 0 表示每帧都处理
    if keyframe_interval is None or keyframe_interval <= 0:
        keyframe_interval = 1
    
    info = get_video_info(video_path)
    total_frames = info['total_frames']
    if max_frames:
        total_frames = min(total_frames, max_frames)
    
    print(f"\n{'='*60}")
    print(f"视频: {video_path}")
    print(f"分辨率: {info['width']}x{info['height']}")
    print(f"帧率: {info['fps']:.2f} FPS")
    print(f"总帧数: {total_frames}")
    print(f"关键帧间隔: {keyframe_interval}")
    print(f"文本提示: {text_prompt}")
    print(f"{'='*60}\n")
    
    # ========== Step 1: 提取关键帧 ==========
    print("[Step 1] 提取关键帧...")
    start_time = time.time()
    
    keyframe_indices = list(range(0, total_frames, keyframe_interval))
    if keyframe_indices[-1] != total_frames - 1:
        keyframe_indices.append(total_frames - 1)
    
    num_keyframes = len(keyframe_indices)
    print(f"  需要提取 {num_keyframes} 个关键帧...")
    
    # ===== 使用 ffmpeg 多线程解码（最快方案）=====
    print(f"  使用 ffmpeg 多线程解码...")
    
    width, height = info['width'], info['height']
    frame_size = width * height * 3
    
    # ffmpeg 命令：12线程解码 + 选帧 + 限制帧数 + 输出 raw RGB
    cmd = [
        'ffmpeg', '-threads', '12', '-i', video_path,
        '-vf', f'select=not(mod(n\\,{keyframe_interval}))',
        '-frames:v', str(num_keyframes),  # 限制输出帧数
        '-vsync', 'vfr',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24',
        '-'
    ]
    
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    
    raw_frames = []
    while len(raw_frames) < num_keyframes:  # 加保险：达到目标帧数就停止
        raw = proc.stdout.read(frame_size)
        if len(raw) < frame_size:
            break
        frame = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3))
        raw_frames.append(frame)
        
        # 进度显示
        if len(raw_frames) % 200 == 0:
            print(f"  已读取 {len(raw_frames)} 帧, 耗时 {time.time() - start_time:.1f}s")
    
    proc.terminate()  # 确保终止 ffmpeg 进程
    proc.wait()
    read_time = time.time() - start_time
    print(f"  ffmpeg 读取完成: {len(raw_frames)} 帧, 耗时 {read_time:.1f}s")
    
    # 多线程转换为 PIL
    def to_pil(rgb_frame):
        return Image.fromarray(rgb_frame)
    
    print(f"  并行转换为 PIL...")
    with ThreadPoolExecutor(max_workers=8) as executor:
        keyframes_pil = list(executor.map(to_pil, raw_frames))
    
    del raw_frames
    gc.collect()
    
    total_time = time.time() - start_time
    print(f"  提取了 {len(keyframes_pil)} 个关键帧, 总耗时 {total_time:.1f}s")
    
    # ========== Step 2: 用 SAM3 处理关键帧 ==========
    print(f"\n[Step 2] SAM3 处理关键帧...")
    
    response = video_predictor.handle_request(
        request=dict(
            type="start_session",
            resource_path=keyframes_pil,
            offload_video_to_cpu=OFFLOAD_TO_CPU,
            offload_state_to_cpu=OFFLOAD_STATE_TO_CPU,
        )
    )
    session_id = response["session_id"]
    print(f"  会话创建: {session_id[:8]}...")
    
    keyframe_bboxes = {}
    
    try:
        print(f"  添加提示: '{text_prompt}'")
        video_predictor.handle_request(
            request=dict(
                type="add_prompt",
                session_id=session_id,
                frame_index=0,
                text=text_prompt,
            )
        )
        
        print(f"  传播跟踪...")
        for result in video_predictor.handle_stream_request(
            request=dict(
                type="propagate_in_video",
                session_id=session_id,
                propagation_direction="forward",
            )
        ):
            kf_idx = result["frame_index"]
            bboxes = extract_keyframe_bboxes(result["outputs"], text_prompt)
            keyframe_bboxes[kf_idx] = bboxes
            
            if kf_idx < 3 or kf_idx % 50 == 0:
                print(f"  关键帧 {kf_idx} (视频帧 {keyframe_indices[kf_idx]}): {len(bboxes)} 个目标")
            
            del result
        
        print(f"  处理了 {len(keyframe_bboxes)} 个关键帧")
        
    finally:
        video_predictor.handle_request(
            request=dict(type="close_session", session_id=session_id)
        )
    
    del keyframes_pil
    gc.collect()
    
    # ========== Step 3: 保存到 JSON ==========
    print(f"\n[Step 3] 保存结果...")
    
    # 转换为 JSON 格式
    bboxes_json = {}
    for kf_seq_idx, bboxes in keyframe_bboxes.items():
        bboxes_json[str(kf_seq_idx)] = {
            str(obj_id): list(bbox)
            for obj_id, bbox in bboxes.items()
        }
    
    data = {
        "video_path": video_path,
        "video_info": info,
        "keyframe_interval": keyframe_interval,
        "keyframe_indices": keyframe_indices,
        "text_prompt": text_prompt,
        "keyframe_bboxes": bboxes_json,
        "created_at": datetime.datetime.now().isoformat(),
    }
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    print(f"  保存到: {output_path}")
    print(f"  文件大小: {os.path.getsize(output_path) / 1024:.1f} KB")


if __name__ == "__main__":
    print("=" * 60)
    print("SAM3 关键帧提取 (Stage 1)")
    print("=" * 60)
    
    if not os.path.exists(VIDEO_PATH):
        print(f"错误: 视频不存在 {VIDEO_PATH}")
        exit(1)
    
    # 构建预测器
    video_predictor = setup_video_predictor()
    
    # 生成输出文件名
    video_name = os.path.splitext(os.path.basename(VIDEO_PATH))[0]
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(OUTPUT_DIR, f"{video_name}_{timestamp}.json")
    
    print(f"输出文件: {output_path}")
    
    # 处理并保存
    process_and_save_keyframes(
        video_predictor=video_predictor,
        video_path=VIDEO_PATH,
        text_prompt=TEXT_PROMPT,
        output_path=output_path,
        keyframe_interval=KEYFRAME_INTERVAL,
        max_frames=MAX_FRAMES
    )
    
    print("\n" + "=" * 60)
    print("完成！")
    print(f"下一步: 修改 sam3_clustering_postprocess.py 的 INPUT_JSON_PATH 为:")
    print(f"  {output_path}")
    print("=" * 60)
