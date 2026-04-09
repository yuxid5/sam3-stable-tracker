"""
SAM3 关键帧提取 (Stage 1) - 多GPU并行版本

功能：运行 SAM3 模型，提取关键帧 bbox，保存到 JSON
优化：使用多GPU并行处理不同对象，加速推理

多GPU工作原理：
- SAM3 会将检测到的对象均匀分配到各个GPU
- 每个GPU独立处理其分配的对象的mask
- 通过NCCL进行GPU间通信和结果汇总
- 这种方式在对象数量多时加速效果明显
"""

import os
import json
import torch
import numpy as np
import cv2
import datetime
import gc
import time
import subprocess
import signal
from typing import Dict, Optional, Tuple, List
from PIL import Image
from concurrent.futures import ThreadPoolExecutor

# ============ NCCL 超时配置 ============
# 增加 NCCL 超时时间，防止长时间处理时超时
os.environ["NCCL_TIMEOUT"] = "3600"  # 60分钟（增加）
os.environ["SAM3_COLLECTIVE_OP_TIMEOUT_SEC"] = "1200"  # 20分钟（增加）
os.environ["TORCH_NCCL_BLOCKING_WAIT"] = "0"  # 非阻塞等待
os.environ["NCCL_ASYNC_ERROR_HANDLING"] = "1"  # 异步错误处理，获取更多信息
os.environ["TORCH_NCCL_TRACE_BUFFER_SIZE"] = "1000"  # 启用 FlightRecorder 追踪
os.environ["NCCL_IB_DISABLE"] = "1"  # 禁用 InfiniBand，使用 TCP（更稳定）
os.environ["NCCL_P2P_DISABLE"] = "0"  # 保持 P2P 启用（同一机器内）

# ============ CUDA 优化 ============
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"  # 减少显存碎片
os.environ["CUDA_LAUNCH_BLOCKING"] = "0"  # 保持异步执行（性能）

# ============ 配置 ============
MODEL_DIR = "/root/.cache/modelscope/hub/models/facebook/sam3"
CHECKPOINT_PATH = f"{MODEL_DIR}/sam3.pt"
BPE_PATH = f"{MODEL_DIR}/bpe_simple_vocab_16e6.txt.gz"

# 视频路径
VIDEO_PATH = "/root/autodl-tmp/object_detection/video_dataset/cut.mp4"

# 文本提示
TEXT_PROMPT = "person"

# 输出目录
OUTPUT_DIR = "/root/autodl-tmp/object_detection/keyframe_data"

# 关键帧间隔
KEYFRAME_INTERVAL = 2

# 处理帧数限制（None 表示全部）
MAX_FRAMES = None


# ============ 多GPU配置 ============
# 指定使用的GPU ID列表，例如 [0, 1, 2, 3] 表示使用4张GPU
# None 表示只使用当前GPU（单GPU模式）
GPUS_TO_USE = [0, 1, 2, 3]  # 使用4张GPU

# ============ 显存优化 ============
OFFLOAD_TO_CPU = True
OFFLOAD_STATE_TO_CPU = True
# 多GPU模式下，每个GPU可以处理更多对象
# 总对象数 = MAX_NUM_OBJECTS，会均分到各GPU
# 注意：过高会导致显存压力大，引发NCCL同步超时
MAX_NUM_OBJECTS = 80  # 最大跟踪目标数（降低以提高稳定性）
# ================================


def get_gpu_info():
    """获取GPU信息"""
    if not torch.cuda.is_available():
        return "No CUDA available"
    
    info_lines = []
    num_gpus = torch.cuda.device_count()
    info_lines.append(f"可用GPU数量: {num_gpus}")
    
    for i in range(num_gpus):
        props = torch.cuda.get_device_properties(i)
        memory_total = props.total_memory / 1024**3
        info_lines.append(f"  GPU {i}: {props.name} ({memory_total:.1f} GB)")
    
    return "\n".join(info_lines)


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


def setup_video_predictor_multigpu(gpus_to_use: List[int] = None):
    """
    构建多GPU视频预测器
    
    Args:
        gpus_to_use: GPU ID列表，例如 [0, 1, 2, 3]
                     如果为 None，则使用单GPU模式
    """
    from sam3.model_builder import build_sam3_video_predictor
    
    # 验证GPU可用性
    if gpus_to_use is not None:
        num_available = torch.cuda.device_count()
        for gpu_id in gpus_to_use:
            if gpu_id >= num_available:
                raise ValueError(f"GPU {gpu_id} 不可用，系统只有 {num_available} 个GPU")
        print(f"多GPU模式: 使用 {len(gpus_to_use)} 个GPU: {gpus_to_use}")
    else:
        print("单GPU模式")
    
    print(f"加载模型: {CHECKPOINT_PATH}")
    
    # 构建多GPU预测器
    # gpus_to_use 参数控制使用哪些GPU
    video_predictor = build_sam3_video_predictor(
        checkpoint_path=CHECKPOINT_PATH,
        bpe_path=BPE_PATH,
        gpus_to_use=gpus_to_use,  # 关键参数：指定GPU列表
    )
    
    # 设置最大对象数
    # 多GPU模式下，对象会被均分到各个GPU
    if MAX_NUM_OBJECTS > 0:
        video_predictor.model.max_num_objects = MAX_NUM_OBJECTS
        if gpus_to_use:
            objects_per_gpu = MAX_NUM_OBJECTS // len(gpus_to_use)
            print(f"设置 max_num_objects = {MAX_NUM_OBJECTS} (每GPU约 {objects_per_gpu} 个对象)")
        else:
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


def _save_partial_results(keyframe_bboxes, keyframe_indices, info, text_prompt, 
                          output_path, gpus_to_use, processing_time):
    """保存部分结果（用于中间检查点）"""
    bboxes_json = {}
    for kf_seq_idx, bboxes in keyframe_bboxes.items():
        bboxes_json[str(kf_seq_idx)] = {
            str(obj_id): list(bbox)
            for obj_id, bbox in bboxes.items()
        }
    
    data = {
        "video_path": info.get("video_path", ""),
        "video_info": info,
        "keyframe_indices": keyframe_indices[:len(keyframe_bboxes)],
        "text_prompt": text_prompt,
        "keyframe_bboxes": bboxes_json,
        "created_at": datetime.datetime.now().isoformat(),
        "is_partial": True,
        "frames_processed": len(keyframe_bboxes),
        "processing_info": {
            "num_gpus": len(gpus_to_use) if gpus_to_use else 1,
            "gpus_used": gpus_to_use if gpus_to_use else [0],
            "processing_time_sec": processing_time,
        }
    }
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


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


def process_and_save_keyframes_multigpu(
    video_predictor,
    video_path: str,
    text_prompt: str,
    output_path: str,
    keyframe_interval: int = 30,
    max_frames: int = None,
    gpus_to_use: List[int] = None
):
    """提取关键帧 bbox 并保存到 JSON（多GPU版本）"""
    
    # 支持 None 或 <= 0 表示每帧都处理
    if keyframe_interval is None or keyframe_interval <= 0:
        keyframe_interval = 1
    
    info = get_video_info(video_path)
    total_frames = info['total_frames']
    if max_frames:
        total_frames = min(total_frames, max_frames)
    
    num_gpus = len(gpus_to_use) if gpus_to_use else 1
    
    print(f"\n{'='*60}")
    print(f"SAM3 多GPU关键帧提取")
    print(f"{'='*60}")
    print(f"视频: {video_path}")
    print(f"分辨率: {info['width']}x{info['height']}")
    print(f"帧率: {info['fps']:.2f} FPS")
    print(f"总帧数: {total_frames}")
    print(f"关键帧间隔: {keyframe_interval}")
    print(f"文本提示: {text_prompt}")
    print(f"GPU数量: {num_gpus}")
    print(f"{'='*60}\n")
    
    # ========== Step 1: 提取关键帧 ==========
    print("[Step 1] 提取关键帧...")
    start_time = time.time()
    
    keyframe_indices = list(range(0, total_frames, keyframe_interval))
    if keyframe_indices[-1] != total_frames - 1:
        keyframe_indices.append(total_frames - 1)
    
    num_keyframes = len(keyframe_indices)
    print(f"  需要提取 {num_keyframes} 个关键帧...")
    
    # ===== 使用 ffmpeg 多线程解码 =====
    print(f"  使用 ffmpeg 多线程解码...")
    
    width, height = info['width'], info['height']
    frame_size = width * height * 3
    
    cmd = [
        'ffmpeg', '-threads', '12', '-i', video_path,
        '-vf', f'select=not(mod(n\\,{keyframe_interval}))',
        '-frames:v', str(num_keyframes),
        '-vsync', 'vfr',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24',
        '-'
    ]
    
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    
    raw_frames = []
    while len(raw_frames) < num_keyframes:
        raw = proc.stdout.read(frame_size)
        if len(raw) < frame_size:
            break
        frame = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3))
        raw_frames.append(frame)
        
        if len(raw_frames) % 200 == 0:
            print(f"  已读取 {len(raw_frames)} 帧, 耗时 {time.time() - start_time:.1f}s")
    
    proc.terminate()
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
    
    # ========== Step 2: 用 SAM3 多GPU处理关键帧 ==========
    print(f"\n[Step 2] SAM3 多GPU处理关键帧 (使用 {num_gpus} 个GPU)...")
    sam3_start_time = time.time()
    
    print(f"  创建会话中 (每个GPU需独立预处理 {len(keyframes_pil)} 帧图像, 请耐心等待)...")
    print(f"    - 预处理包括: resize到1008x1008、归一化、转GPU显存")
    print(f"    - 预估耗时: {len(keyframes_pil) * num_gpus * 0.03:.0f}-{len(keyframes_pil) * num_gpus * 0.05:.0f} 秒")
    session_start = time.time()
    
    response = video_predictor.handle_request(
        request=dict(
            type="start_session",
            resource_path=keyframes_pil,
            offload_video_to_cpu=OFFLOAD_TO_CPU,
            offload_state_to_cpu=OFFLOAD_STATE_TO_CPU,
        )
    )
    session_id = response["session_id"]
    session_time = time.time() - session_start
    print(f"  会话创建完成: {session_id[:8]}... (耗时 {session_time:.1f}s)")
    
    keyframe_bboxes = {}
    
    last_save_idx = 0
    save_interval = 100  # 每100帧保存一次中间结果
    
    try:
        print(f"  添加提示: '{text_prompt}' ...")
        prompt_start = time.time()
        video_predictor.handle_request(
            request=dict(
                type="add_prompt",
                session_id=session_id,
                frame_index=0,
                text=text_prompt,
            )
        )
        prompt_time = time.time() - prompt_start
        print(f"  提示添加完成 (耗时 {prompt_time:.1f}s, 包含检测器初始化)")
        
        print(f"  传播跟踪 (多GPU并行处理对象)...")
        propagate_start = time.time()
        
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
                elapsed = time.time() - propagate_start
                fps = (kf_idx + 1) / elapsed if elapsed > 0 else 0
                # 获取显存使用情况
                mem_used = torch.cuda.memory_allocated() / 1024**3
                mem_reserved = torch.cuda.memory_reserved() / 1024**3
                print(f"  关键帧 {kf_idx} (视频帧 {keyframe_indices[kf_idx]}): "
                      f"{len(bboxes)} 个目标, 速度: {fps:.2f} 帧/秒, "
                      f"显存: {mem_used:.1f}/{mem_reserved:.1f} GB")
            
            # 定期保存中间结果（防止崩溃丢失数据）
            if kf_idx - last_save_idx >= save_interval:
                checkpoint_path = output_path.replace('.json', f'_checkpoint_{kf_idx}.json')
                info_with_path = {**info, "video_path": video_path}
                _save_partial_results(keyframe_bboxes, keyframe_indices, info_with_path, text_prompt, 
                                     checkpoint_path, gpus_to_use, time.time() - sam3_start_time)
                last_save_idx = kf_idx
                print(f"  📌 中间保存: {checkpoint_path}")
                # 清理显存碎片，防止长时间运行后碎片累积
                torch.cuda.empty_cache()
            
            del result
        
        sam3_time = time.time() - sam3_start_time
        avg_time_per_frame = sam3_time / len(keyframe_bboxes) if keyframe_bboxes else 0
        print(f"  处理了 {len(keyframe_bboxes)} 个关键帧")
        print(f"  SAM3处理耗时: {sam3_time:.1f}s (平均 {avg_time_per_frame*1000:.1f}ms/帧)")
        
    except Exception as e:
        import traceback
        print(f"\n" + "="*60)
        print(f"⚠️ 处理过程中出错!")
        print(f"  错误类型: {type(e).__name__}")
        print(f"  错误信息: {e}")
        print(f"  已处理帧数: {len(keyframe_bboxes)}")
        print(f"  最后处理的帧: {max(keyframe_bboxes.keys()) if keyframe_bboxes else 'N/A'}")
        print(f"\n完整堆栈追踪:")
        traceback.print_exc()
        print("="*60)
        print(f"尝试保存已有数据...")
        sam3_time = time.time() - sam3_start_time
        
    finally:
        try:
            video_predictor.handle_request(
                request=dict(type="close_session", session_id=session_id)
            )
        except Exception as e:
            print(f"  关闭会话时出错: {e}")
    
    del keyframes_pil
    gc.collect()
    torch.cuda.empty_cache()
    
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
        "processing_info": {
            "num_gpus": num_gpus,
            "gpus_used": gpus_to_use if gpus_to_use else [0],
            "max_num_objects": MAX_NUM_OBJECTS,
            "sam3_processing_time_sec": sam3_time,
        }
    }
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    print(f"  保存到: {output_path}")
    print(f"  文件大小: {os.path.getsize(output_path) / 1024:.1f} KB")
    
    return sam3_time


def shutdown_predictor(video_predictor, timeout_sec=30):
    """
    正确关闭多GPU预测器
    
    由于 SAM3 多GPU模式在关闭时可能出现 NCCL 同步问题，
    我们使用超时机制来避免无限等待。
    """
    import threading
    
    def _shutdown():
        try:
            video_predictor.shutdown()
        except Exception as e:
            print(f"[shutdown] 内部错误: {e}")
    
    print(f"正在关闭多GPU预测器 (超时: {timeout_sec}秒)...")
    
    # 使用线程执行 shutdown，设置超时
    shutdown_thread = threading.Thread(target=_shutdown)
    shutdown_thread.daemon = True
    shutdown_thread.start()
    shutdown_thread.join(timeout=timeout_sec)
    
    if shutdown_thread.is_alive():
        print(f"⚠️ 关闭超时（{timeout_sec}秒），强制跳过")
        print("  注意：Worker进程可能仍在后台运行，这不影响已保存的数据")
    else:
        print("✓ 多GPU预测器已关闭")


if __name__ == "__main__":
    print("=" * 60)
    print("SAM3 关键帧提取 (Stage 1) - 多GPU版本")
    print("=" * 60)
    
    # 显示GPU信息
    print("\n" + get_gpu_info() + "\n")
    
    if not os.path.exists(VIDEO_PATH):
        print(f"错误: 视频不存在 {VIDEO_PATH}")
        exit(1)
    
    # 验证GPU配置
    if GPUS_TO_USE:
        num_available = torch.cuda.device_count()
        if max(GPUS_TO_USE) >= num_available:
            print(f"错误: 请求使用GPU {GPUS_TO_USE}，但只有 {num_available} 个GPU可用")
            print(f"请修改 GPUS_TO_USE 配置")
            exit(1)
        print(f"将使用 {len(GPUS_TO_USE)} 个GPU: {GPUS_TO_USE}")
    else:
        print("使用单GPU模式")
    
    # 构建多GPU预测器
    video_predictor = setup_video_predictor_multigpu(gpus_to_use=GPUS_TO_USE)
    
    # 生成输出文件名
    video_name = os.path.splitext(os.path.basename(VIDEO_PATH))[0]
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    num_gpus = len(GPUS_TO_USE) if GPUS_TO_USE else 1
    output_path = os.path.join(OUTPUT_DIR, f"{video_name}_{num_gpus}gpu_{timestamp}.json")
    
    print(f"输出文件: {output_path}")
    
    try:
        # 处理并保存
        processing_time = process_and_save_keyframes_multigpu(
            video_predictor=video_predictor,
            video_path=VIDEO_PATH,
            text_prompt=TEXT_PROMPT,
            output_path=output_path,
            keyframe_interval=KEYFRAME_INTERVAL,
            max_frames=MAX_FRAMES,
            gpus_to_use=GPUS_TO_USE
        )
        
        print("\n" + "=" * 60)
        print("完成！")
        print(f"使用 {num_gpus} 个GPU，SAM3处理耗时: {processing_time:.1f}s")
        print(f"下一步: 修改 2_sam3_clustering_postprocess.py 的 INPUT_JSON_PATH 为:")
        print(f"  {output_path}")
        print("=" * 60)
        
    finally:
        # 确保正确关闭多GPU预测器
        shutdown_predictor(video_predictor)
