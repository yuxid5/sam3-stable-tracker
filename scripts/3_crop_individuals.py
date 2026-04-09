"""
SAM3 个体追踪子图提取 (Stage 3)

功能：为每个追踪目标生成独立的子图文件夹
输出结构：
  video_output_individual/
    └── 20260119_150000/
        ├── 0/           # ID为0的目标
        │   ├── 0000.jpg  # 帧0
        │   ├── 0001.jpg  # 帧1
        │   └── ...
        ├── 1/           # ID为1的目标
        │   └── ...
        └── ...
"""

import os

# 项目根目录（自动推导）
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys; sys.path.insert(0, PROJECT_ROOT)  # 优先使用项目内的 sam3 库
import json
import numpy as np
import cv2
import datetime
import time
import subprocess
from typing import Dict, List, Tuple, Optional
from PIL import Image, ImageDraw, ImageFont
from multiprocessing import Pool, cpu_count
from functools import partial
from tqdm import tqdm
from collections import defaultdict

# ============ 配置 ============
# 输入：指定 JSON 文件路径，留空则自动选择 keyframe_data 目录下最新的
INPUT_JSON_PATH = ""  # 留空自动选择最新
KEYFRAME_DATA_DIR = os.path.join(PROJECT_ROOT, "output/1_tracking_json")

# 输出目录
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output/3_individuals")

# 子图裁剪配置
CROP_SCALE = 5.0           # 裁剪放大倍数（相对于目标bbox的短边）
# 裁剪尺寸将保持与原视频相同的宽高比，所有帧尺寸固定

# 标签配置
LABEL_FONT_SIZE = 16
LABEL_FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
BBOX_COLOR = (0, 255, 0)   # 绿色框
BBOX_THICKNESS = 2
BBOX_EXPAND = 8            # 边框向外扩展像素数（避免遮挡目标）

# 输出配置
IMAGE_FORMAT = "jpg"       # "jpg" 或 "png"
JPEG_QUALITY = 95

# 并行配置
NUM_WORKERS = 16
# ================================


def get_latest_json(directory: str) -> Optional[str]:
    """获取目录下最新的 JSON 文件"""
    if not os.path.exists(directory):
        return None
    
    json_files = [f for f in os.listdir(directory) if f.endswith('.json')]
    if not json_files:
        return None
    
    json_files_with_time = [
        (f, os.path.getmtime(os.path.join(directory, f)))
        for f in json_files
    ]
    json_files_with_time.sort(key=lambda x: x[1], reverse=True)
    
    return os.path.join(directory, json_files_with_time[0][0])


def interpolate_bbox(bbox_a: Tuple, bbox_b: Tuple, t: float) -> Tuple:
    """线性插值两个 bbox"""
    x1 = int(bbox_a[0] * (1 - t) + bbox_b[0] * t)
    y1 = int(bbox_a[1] * (1 - t) + bbox_b[1] * t)
    x2 = int(bbox_a[2] * (1 - t) + bbox_b[2] * t)
    y2 = int(bbox_a[3] * (1 - t) + bbox_b[3] * t)
    return (x1, y1, x2, y2)


def interpolate_all_frames(
    keyframe_indices: List[int],
    keyframe_bboxes: Dict[int, Dict[int, Tuple]]
) -> Dict[int, Dict[int, Tuple]]:
    """
    对所有帧进行 bbox 插值
    
    处理逻辑：
    - 如果目标在两个相邻关键帧都存在：线性插值中间帧
    - 如果目标只在前一个关键帧存在：只在该关键帧位置保留（即将消失）
    - 如果目标只在后一个关键帧存在：只在该关键帧位置保留（刚刚出现）
    
    Args:
        keyframe_indices: 关键帧的原始帧索引列表 [0, 5, 10, 15, ...]
        keyframe_bboxes: 关键帧序号 -> {obj_id: bbox} 的映射
    
    Returns:
        所有帧的 bbox：frame_idx -> {obj_id: bbox}
    """
    all_frame_bboxes = {}
    
    for i in range(len(keyframe_indices) - 1):
        kf_a_seq = i      # 关键帧序号（在 keyframe_bboxes 中的 key）
        kf_b_seq = i + 1
        frame_a = keyframe_indices[i]    # 实际帧索引
        frame_b = keyframe_indices[i + 1]
        
        bboxes_a = keyframe_bboxes.get(kf_a_seq, {})
        bboxes_b = keyframe_bboxes.get(kf_b_seq, {})
        
        # 分类目标
        common_ids = set(bboxes_a.keys()) & set(bboxes_b.keys())  # 两边都有
        only_in_a = set(bboxes_a.keys()) - set(bboxes_b.keys())   # 只在前一帧
        only_in_b = set(bboxes_b.keys()) - set(bboxes_a.keys())   # 只在后一帧
        
        # 对这两个关键帧之间的所有帧进行处理
        for frame_idx in range(frame_a, frame_b):
            t = (frame_idx - frame_a) / max(1, frame_b - frame_a)
            
            frame_bboxes = {}
            
            # 1. 两边都存在的目标：线性插值
            for obj_id in common_ids:
                bbox_a = bboxes_a[obj_id]
                bbox_b = bboxes_b[obj_id]
                frame_bboxes[obj_id] = interpolate_bbox(bbox_a, bbox_b, t)
            
            # 2. 只在前一帧存在的目标：只在 frame_a 这一帧保留
            if frame_idx == frame_a:
                for obj_id in only_in_a:
                    frame_bboxes[obj_id] = bboxes_a[obj_id]
            
            all_frame_bboxes[frame_idx] = frame_bboxes
        
        # 3. 只在后一帧存在的目标：在 frame_b 这一帧保留
        # (frame_b 会在下一个循环作为 frame_a 处理，或者是最后一帧)
    
    # 添加最后一个关键帧
    last_kf_seq = len(keyframe_indices) - 1
    last_frame_idx = keyframe_indices[-1]
    all_frame_bboxes[last_frame_idx] = keyframe_bboxes.get(last_kf_seq, {})
    
    return all_frame_bboxes


def load_keyframe_data(json_path: str) -> dict:
    """加载关键帧数据"""
    print(f"加载关键帧数据: {json_path}")
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    keyframe_bboxes = {}
    for kf_seq_idx_str, bboxes in data["keyframe_bboxes"].items():
        kf_seq_idx = int(kf_seq_idx_str)
        keyframe_bboxes[kf_seq_idx] = {
            int(obj_id): tuple(bbox)
            for obj_id, bbox in bboxes.items()
        }
    data["keyframe_bboxes"] = keyframe_bboxes
    
    print(f"  视频: {data['video_path']}")
    print(f"  关键帧数量: {len(keyframe_bboxes)}")
    
    return data


def calculate_fixed_crop_size(
    max_bbox: Tuple[int, int, int, int],
    frame_w: int,
    frame_h: int,
    scale: float = 3.0
) -> Tuple[int, int]:
    """
    计算固定的裁剪尺寸（保持原视频宽高比）
    
    Args:
        max_bbox: 目标所有帧中最大的 bbox (x1, y1, x2, y2)
        frame_w, frame_h: 原视频的宽高
        scale: 放大倍数（相对于 bbox 短边）
    
    Returns:
        (crop_w, crop_h) 固定裁剪尺寸
    """
    x1, y1, x2, y2 = max_bbox
    bbox_w = x2 - x1
    bbox_h = y2 - y1
    
    # 以 bbox 的较短边为基准，乘以放大倍数
    base_size = min(bbox_w, bbox_h) * scale
    
    # 保持原视频的宽高比
    aspect_ratio = frame_w / frame_h
    
    if aspect_ratio >= 1:
        # 横屏视频：宽度基于高度
        crop_h = int(base_size)
        crop_w = int(crop_h * aspect_ratio)
    else:
        # 竖屏视频：高度基于宽度
        crop_w = int(base_size)
        crop_h = int(crop_w / aspect_ratio)
    
    # 确保不超过原视频尺寸
    if crop_w > frame_w:
        crop_w = frame_w
        crop_h = int(crop_w / aspect_ratio)
    if crop_h > frame_h:
        crop_h = frame_h
        crop_w = int(crop_h * aspect_ratio)
    
    # 确保最小尺寸
    crop_w = max(crop_w, 100)
    crop_h = max(crop_h, 100)
    
    return (crop_w, crop_h)


def calculate_crop_region_fixed(
    bbox: Tuple[int, int, int, int],
    frame_w: int,
    frame_h: int,
    fixed_crop_w: int,
    fixed_crop_h: int
) -> Tuple[int, int, int, int]:
    """
    计算裁剪区域（使用固定尺寸，以目标中心为中心）
    
    Args:
        bbox: 目标的 (x1, y1, x2, y2)
        frame_w, frame_h: 帧的宽高
        fixed_crop_w, fixed_crop_h: 固定裁剪尺寸
    
    Returns:
        (crop_x1, crop_y1, crop_x2, crop_y2)
    """
    x1, y1, x2, y2 = bbox
    
    # 计算 bbox 中心点
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    
    # 以中心点计算裁剪区域
    crop_x1 = cx - fixed_crop_w // 2
    crop_y1 = cy - fixed_crop_h // 2
    crop_x2 = crop_x1 + fixed_crop_w
    crop_y2 = crop_y1 + fixed_crop_h
    
    # 边界约束（保持裁剪尺寸不变，只平移）
    if crop_x1 < 0:
        crop_x2 -= crop_x1
        crop_x1 = 0
    if crop_y1 < 0:
        crop_y2 -= crop_y1
        crop_y1 = 0
    if crop_x2 > frame_w:
        crop_x1 -= (crop_x2 - frame_w)
        crop_x2 = frame_w
    if crop_y2 > frame_h:
        crop_y1 -= (crop_y2 - frame_h)
        crop_y2 = frame_h
    
    # 再次确保不越界
    crop_x1 = max(0, crop_x1)
    crop_y1 = max(0, crop_y1)
    crop_x2 = min(frame_w, crop_x2)
    crop_y2 = min(frame_h, crop_y2)
    
    return (crop_x1, crop_y1, crop_x2, crop_y2)


def init_worker(font_path, font_size):
    """初始化 worker 进程的全局变量"""
    global G_PIL_FONT
    try:
        G_PIL_FONT = ImageFont.truetype(font_path, font_size)
    except:
        G_PIL_FONT = ImageFont.load_default()


def process_single_object_frame(args):
    """
    处理单个目标在单帧的子图
    
    Returns:
        (obj_id, frame_idx, image_bytes) 或 None
    """
    (obj_id, frame_idx, bbox, frame_data, frame_w, frame_h,
     fixed_crop_w, fixed_crop_h, bbox_color, bbox_thickness, bbox_expand,
     img_format, jpeg_quality) = args
    
    global G_PIL_FONT
    
    # 从原始字节还原帧
    frame = np.frombuffer(frame_data, dtype=np.uint8).reshape((frame_h, frame_w, 3)).copy()
    
    # 计算裁剪区域（使用固定尺寸）
    crop_x1, crop_y1, crop_x2, crop_y2 = calculate_crop_region_fixed(
        bbox, frame_w, frame_h, fixed_crop_w, fixed_crop_h
    )
    
    # 裁剪
    crop = frame[crop_y1:crop_y2, crop_x1:crop_x2].copy()
    
    # 如果裁剪尺寸不完全匹配（边界情况），resize 到固定尺寸
    actual_h, actual_w = crop.shape[:2]
    if actual_w != fixed_crop_w or actual_h != fixed_crop_h:
        crop = cv2.resize(crop, (fixed_crop_w, fixed_crop_h), interpolation=cv2.INTER_LINEAR)
    
    if crop.size == 0:
        return None
    
    # 计算 bbox 在裁剪图中的相对位置
    # 注意：如果进行了 resize，需要重新计算
    x1, y1, x2, y2 = bbox
    
    # 计算原始裁剪区域的尺寸
    orig_crop_w = crop_x2 - crop_x1
    orig_crop_h = crop_y2 - crop_y1
    
    # 计算缩放比例
    scale_x = fixed_crop_w / orig_crop_w if orig_crop_w > 0 else 1.0
    scale_y = fixed_crop_h / orig_crop_h if orig_crop_h > 0 else 1.0
    
    # 计算相对位置（考虑缩放）
    rel_x1 = int((x1 - crop_x1) * scale_x)
    rel_y1 = int((y1 - crop_y1) * scale_y)
    rel_x2 = int((x2 - crop_x1) * scale_x)
    rel_y2 = int((y2 - crop_y1) * scale_y)
    
    # 边框向外扩展（避免遮挡目标）
    crop_h, crop_w = fixed_crop_h, fixed_crop_w
    draw_x1 = max(0, rel_x1 - bbox_expand)
    draw_y1 = max(0, rel_y1 - bbox_expand)
    draw_x2 = min(crop_w - 1, rel_x2 + bbox_expand)
    draw_y2 = min(crop_h - 1, rel_y2 + bbox_expand)
    
    # 绘制边界框
    cv2.rectangle(crop, (draw_x1, draw_y1), (draw_x2, draw_y2), bbox_color, bbox_thickness)
    
    # 绘制 ID 标签（使用 PIL）
    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    crop_pil = Image.fromarray(crop_rgb)
    draw = ImageDraw.Draw(crop_pil)
    
    label_text = str(obj_id)
    
    # 计算标签尺寸
    try:
        text_bbox = draw.textbbox((0, 0), label_text, font=G_PIL_FONT)
        text_w = text_bbox[2] - text_bbox[0]
        text_h = text_bbox[3] - text_bbox[1]
    except:
        text_w, text_h = 20, 20
    
    # 标签位置（扩展后边框左上角上方）
    label_x = draw_x1
    label_y = max(0, draw_y1 - text_h - 4)
    
    # 绘制标签背景
    bg_x1 = label_x
    bg_y1 = label_y
    bg_x2 = label_x + text_w + 6
    bg_y2 = label_y + text_h + 4
    draw.rectangle([bg_x1, bg_y1, bg_x2, bg_y2], fill=(0, 200, 0))
    
    # 绘制标签文字
    draw.text((label_x + 3, label_y + 2), label_text, fill=(255, 255, 255), font=G_PIL_FONT)
    
    # 转回 OpenCV 格式
    crop_result = cv2.cvtColor(np.array(crop_pil), cv2.COLOR_RGB2BGR)
    
    # 编码图像
    if img_format == "jpg":
        _, encoded = cv2.imencode('.jpg', crop_result, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    else:
        _, encoded = cv2.imencode('.png', crop_result)
    
    return (obj_id, frame_idx, encoded.tobytes())


def collect_all_object_ids(keyframe_bboxes: Dict) -> set:
    """收集所有出现过的目标 ID"""
    all_ids = set()
    for frame_bboxes in keyframe_bboxes.values():
        all_ids.update(frame_bboxes.keys())
    return all_ids


def render_tracking_video(
    video_path: str,
    all_frame_bboxes: Dict[int, Dict[int, Tuple]],
    video_info: dict,
    output_path: str
):
    """
    渲染带追踪框的总视频
    """
    print(f"\n[渲染总视频]")
    start_time = time.time()
    
    fps = video_info["fps"]
    frame_w = video_info["width"]
    frame_h = video_info["height"]
    
    # 加载字体
    try:
        pil_font = ImageFont.truetype(LABEL_FONT_PATH, 8)
    except:
        pil_font = ImageFont.load_default()
    
    try:
        counter_font = ImageFont.truetype(LABEL_FONT_PATH, 16)
    except:
        counter_font = ImageFont.load_default()
    
    sorted_frame_indices = sorted(all_frame_bboxes.keys())
    num_frames = len(sorted_frame_indices)
    max_frame_idx = max(sorted_frame_indices) if sorted_frame_indices else 0
    
    print(f"  帧数: {num_frames} (帧范围: 0-{max_frame_idx})")
    
    # 读取视频帧（优化版）
    print(f"  读取视频帧...")
    frame_size = frame_w * frame_h * 3
    num_frames_to_read = max_frame_idx + 1
    
    cmd = [
        'ffmpeg',
        '-hwaccel', 'auto',
        '-threads', '0',
        '-i', video_path,
        '-frames:v', str(num_frames_to_read),
        '-f', 'rawvideo', '-pix_fmt', 'bgr24',
        '-'
    ]
    
    proc = subprocess.Popen(
        cmd, 
        stdout=subprocess.PIPE, 
        stderr=subprocess.DEVNULL,
        bufsize=frame_size * 10
    )
    
    # 批量读取
    frame_indices_set = set(sorted_frame_indices)
    raw_frames = {}
    BATCH_FRAMES = 50
    batch_size = frame_size * BATCH_FRAMES
    frame_idx = 0
    buffer = b''
    
    while frame_idx < num_frames_to_read:
        chunk = proc.stdout.read(batch_size)
        if not chunk:
            break
        buffer += chunk
        
        while len(buffer) >= frame_size and frame_idx < num_frames_to_read:
            frame_data = buffer[:frame_size]
            buffer = buffer[frame_size:]
            
            if frame_idx in frame_indices_set:
                raw_frames[frame_idx] = frame_data
            frame_idx += 1
    
    proc.terminate()
    proc.wait()
    
    print(f"  读取了 {len(raw_frames)} 帧")
    
    # 创建临时视频
    temp_path = output_path + ".temp.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(temp_path, fourcc, int(fps), (frame_w, frame_h))
    
    # 渲染每一帧
    print(f"  渲染视频...")
    for frame_idx in tqdm(sorted_frame_indices, desc="  渲染"):
        if frame_idx not in raw_frames:
            continue
        
        raw_data = raw_frames[frame_idx]
        frame = np.frombuffer(raw_data, dtype=np.uint8).reshape((frame_h, frame_w, 3)).copy()
        
        bboxes = all_frame_bboxes.get(frame_idx, {})
        
        # 绘制人物框（白色）
        for obj_id, bbox in bboxes.items():
            x1, y1, x2, y2 = [int(v) for v in bbox]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 1)
        
        # 使用 PIL 绘制标签
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_pil = Image.fromarray(frame_rgb)
        draw = ImageDraw.Draw(frame_pil)
        
        for obj_id, bbox in bboxes.items():
            x1, y1, x2, y2 = [int(v) for v in bbox]
            label = str(obj_id)
            
            text_bbox = draw.textbbox((0, 0), label, font=pil_font)
            text_w = text_bbox[2] - text_bbox[0]
            text_h = text_bbox[3] - text_bbox[1]
            
            bg_x = x1
            bg_y = max(0, y1 - text_h - 6)
            
            draw.rectangle([bg_x, bg_y, bg_x + text_w + 4, bg_y + text_h + 4], fill=(255, 255, 255))
            draw.text((bg_x + 2, bg_y + 2), label, font=pil_font, fill=(0, 0, 0))
        
        # 帧计数器
        counter_text = f"Frame: {frame_idx:05d}"
        text_bbox = draw.textbbox((0, 0), counter_text, font=counter_font)
        text_w = text_bbox[2] - text_bbox[0]
        text_h = text_bbox[3] - text_bbox[1]
        
        draw.rectangle([5, 5, 5 + text_w + 6, 5 + text_h + 6], fill=(0, 0, 0))
        draw.text((8, 8), counter_text, font=counter_font, fill=(255, 255, 255))
        
        frame_out = cv2.cvtColor(np.array(frame_pil), cv2.COLOR_RGB2BGR)
        video_writer.write(frame_out)
    
    video_writer.release()
    
    # 释放内存
    del raw_frames
    
    # 转码为 H.264（浏览器兼容）
    print(f"  转码为 H.264...")
    ffmpeg_cmd = [
        'ffmpeg', '-y', '-i', temp_path,
        '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '23',
        '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart',
        output_path
    ]
    
    result = subprocess.run(ffmpeg_cmd, capture_output=True)
    
    if os.path.exists(temp_path):
        os.remove(temp_path)
    
    if result.returncode == 0:
        print(f"  总视频已保存: {output_path}")
    else:
        print(f"  转码失败")
    
    print(f"  耗时: {time.time() - start_time:.1f}s")


def main():
    print("=" * 60)
    print("SAM3 个体追踪子图提取 (Stage 3)")
    print("=" * 60)
    
    # 确定输入文件
    if INPUT_JSON_PATH and os.path.exists(INPUT_JSON_PATH):
        json_path = INPUT_JSON_PATH
    else:
        json_path = get_latest_json(KEYFRAME_DATA_DIR)
        if not json_path:
            print(f"错误: 在 {KEYFRAME_DATA_DIR} 中未找到 JSON 文件")
            return
    
    # 加载数据
    data = load_keyframe_data(json_path)
    video_path = data["video_path"]
    keyframe_indices = data["keyframe_indices"]
    keyframe_bboxes = data["keyframe_bboxes"]
    video_info = data["video_info"]
    keyframe_interval = data.get("keyframe_interval", 1)
    
    if not os.path.exists(video_path):
        print(f"错误: 视频不存在 {video_path}")
        return
    
    frame_w = video_info["width"]
    frame_h = video_info["height"]
    total_frames = video_info.get("total_frames", keyframe_indices[-1] + 1)
    
    # 收集所有目标 ID 并计算每个目标的最大 bbox
    all_obj_ids = collect_all_object_ids(keyframe_bboxes)
    print(f"追踪目标数量: {len(all_obj_ids)}")
    print(f"关键帧数量: {len(keyframe_indices)}")
    print(f"视频总帧数: {total_frames}")
    
    # ========== Step 1: 插值所有帧的 bbox ==========
    print(f"\n[Step 1] 插值中间帧 bbox...")
    start_time = time.time()
    
    all_frame_bboxes = interpolate_all_frames(keyframe_indices, keyframe_bboxes)
    print(f"  生成了 {len(all_frame_bboxes)} 帧的 bbox 数据")
    print(f"  耗时: {time.time() - start_time:.1f}s")
    
    # 计算每个目标所有帧中最大的 bbox（用于确定固定裁剪尺寸）
    obj_max_bboxes = {}  # obj_id -> (x1, y1, x2, y2) 最大 bbox
    for obj_id in all_obj_ids:
        max_area = 0
        max_bbox = None
        for frame_idx, bboxes in all_frame_bboxes.items():
            if obj_id in bboxes:
                bbox = bboxes[obj_id]
                x1, y1, x2, y2 = bbox
                area = (x2 - x1) * (y2 - y1)
                if area > max_area:
                    max_area = area
                    max_bbox = bbox
        if max_bbox:
            obj_max_bboxes[obj_id] = max_bbox
    
    # 计算每个目标的固定裁剪尺寸
    obj_crop_sizes = {}  # obj_id -> (crop_w, crop_h)
    for obj_id, max_bbox in obj_max_bboxes.items():
        crop_w, crop_h = calculate_fixed_crop_size(
            max_bbox, frame_w, frame_h, CROP_SCALE
        )
        obj_crop_sizes[obj_id] = (crop_w, crop_h)
    
    print(f"裁剪放大倍数: {CROP_SCALE}x, 保持原视频比例 {frame_w}:{frame_h}")
    
    # 创建输出目录
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_subdir = os.path.join(OUTPUT_DIR, timestamp)
    os.makedirs(output_subdir, exist_ok=True)
    print(f"输出目录: {output_subdir}")
    
    # 为每个目标创建文件夹
    for obj_id in all_obj_ids:
        obj_dir = os.path.join(output_subdir, str(obj_id))
        os.makedirs(obj_dir, exist_ok=True)
    
    # ========== Step 2: 读取所有需要的帧 ==========
    print(f"\n[Step 2] 读取视频帧...")
    start_time = time.time()
    
    frame_size = frame_w * frame_h * 3
    sorted_frame_indices = sorted(all_frame_bboxes.keys())
    max_frame_idx = max(sorted_frame_indices)
    num_frames_to_read = max_frame_idx + 1
    
    # 使用 ffmpeg 读取所有帧（优化版）
    # -hwaccel auto: 尝试硬件加速
    # -threads 0: 自动选择最优线程数
    cmd = [
        'ffmpeg',
        '-hwaccel', 'auto',      # 自动硬件加速
        '-threads', '0',         # 自动线程数
        '-i', video_path,
        '-frames:v', str(num_frames_to_read),
        '-f', 'rawvideo', '-pix_fmt', 'bgr24',
        '-'
    ]
    
    proc = subprocess.Popen(
        cmd, 
        stdout=subprocess.PIPE, 
        stderr=subprocess.DEVNULL,
        bufsize=frame_size * 10  # 缓冲 10 帧
    )
    
    # 批量读取（一次读取多帧）
    frame_indices_set = set(sorted_frame_indices)
    raw_frames = {}
    
    BATCH_FRAMES = 50  # 每次读取 50 帧
    batch_size = frame_size * BATCH_FRAMES
    frame_idx = 0
    buffer = b''
    
    while frame_idx < num_frames_to_read:
        # 批量读取
        chunk = proc.stdout.read(batch_size)
        if not chunk:
            break
        buffer += chunk
        
        # 处理缓冲区中的完整帧
        while len(buffer) >= frame_size and frame_idx < num_frames_to_read:
            frame_data = buffer[:frame_size]
            buffer = buffer[frame_size:]
            
            if frame_idx in frame_indices_set:
                raw_frames[frame_idx] = frame_data
            
            frame_idx += 1
        
        if frame_idx % 500 == 0:
            print(f"  已读取 {frame_idx}/{num_frames_to_read} 帧...")
    
    proc.terminate()
    proc.wait()
    
    print(f"  读取了 {len(raw_frames)} 帧, 耗时 {time.time() - start_time:.1f}s")
    
    # ========== Step 3: 构建处理任务 ==========
    print(f"\n[Step 3] 构建处理任务...")
    
    tasks = []
    for frame_idx, bboxes in all_frame_bboxes.items():
        if frame_idx not in raw_frames:
            continue
        
        frame_data = raw_frames[frame_idx]
        
        for obj_id, bbox in bboxes.items():
            # 获取该目标的固定裁剪尺寸
            if obj_id not in obj_crop_sizes:
                continue
            fixed_crop_w, fixed_crop_h = obj_crop_sizes[obj_id]
            
            tasks.append((
                obj_id,
                frame_idx,  # 现在使用实际帧索引
                bbox,
                frame_data,
                frame_w,
                frame_h,
                fixed_crop_w,
                fixed_crop_h,
                BBOX_COLOR,
                BBOX_THICKNESS,
                BBOX_EXPAND,
                IMAGE_FORMAT,
                JPEG_QUALITY
            ))
    
    print(f"  总任务数: {len(tasks)}")
    
    # ========== Step 4: 并行处理 ==========
    print(f"\n[Step 4] 并行处理子图...")
    start_time = time.time()
    
    num_workers = NUM_WORKERS if NUM_WORKERS > 0 else cpu_count()
    
    # 统计每个目标的图片数量
    obj_frame_counts = defaultdict(int)
    
    with Pool(
        processes=num_workers,
        initializer=init_worker,
        initargs=(LABEL_FONT_PATH, LABEL_FONT_SIZE)
    ) as pool:
        results = list(tqdm(
            pool.imap(process_single_object_frame, tasks, chunksize=50),
            total=len(tasks),
            desc="处理子图"
        ))
    
    # 保存结果
    print(f"\n[Step 5] 保存子图...")
    
    ext = "jpg" if IMAGE_FORMAT == "jpg" else "png"
    saved_count = 0
    
    for result in results:
        if result is None:
            continue
        
        obj_id, frame_idx, img_bytes = result
        
        # 文件名：帧索引（4位数字）
        filename = f"{frame_idx:04d}.{ext}"
        filepath = os.path.join(output_subdir, str(obj_id), filename)
        
        with open(filepath, 'wb') as f:
            f.write(img_bytes)
        
        obj_frame_counts[obj_id] += 1
        saved_count += 1
    
    process_time = time.time() - start_time
    
    print(f"  子图处理耗时: {process_time:.1f}s")
    
    # ========== Step 6: 为每个目标生成视频（并行） ==========
    print(f"\n[Step 6] 为每个目标生成视频...")
    start_time = time.time()
    
    fps = video_info.get("fps", 30.0)
    
    def generate_video(obj_id):
        """生成单个目标的视频"""
        obj_dir = os.path.join(output_subdir, str(obj_id))
        video_path_out = os.path.join(obj_dir, "video.mp4")
        
        # 使用 ffmpeg 从图片序列生成视频（压缩优化，减小文件大小）
        ffmpeg_cmd = [
            'ffmpeg', '-y',
            '-framerate', str(int(fps)),
            '-pattern_type', 'glob',
            '-i', os.path.join(obj_dir, f'*.{ext}'),
            '-c:v', 'libx264',
            '-preset', 'fast',
            '-crf', '28',             # 更高压缩率（23->28）
            '-vf', 'scale=min(480\\,iw):-2',  # 限制最大宽度480
            '-pix_fmt', 'yuv420p',
            '-movflags', '+faststart',
            video_path_out
        ]
        
        subprocess.run(ffmpeg_cmd, capture_output=True)
        # 检查文件是否生成成功（比依赖退出码更可靠）
        return os.path.exists(video_path_out) and os.path.getsize(video_path_out) > 0
    
    # 并行生成视频
    from concurrent.futures import ThreadPoolExecutor, as_completed
    
    obj_ids_to_process = sorted(obj_frame_counts.keys())
    
    # 使用线程池并行处理（ffmpeg 是独立进程，用线程池即可）
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(generate_video, obj_id) for obj_id in obj_ids_to_process]
        
        for future in tqdm(as_completed(futures), total=len(futures), desc="生成视频"):
            try:
                future.result()  # 等待完成，忽略返回值
            except Exception:
                pass
    
    # 统计实际生成的视频文件数量（最可靠的方式）
    video_count = sum(
        1 for obj_id in obj_ids_to_process
        if os.path.exists(os.path.join(output_subdir, str(obj_id), "video.mp4"))
    )
    
    print(f"  生成了 {video_count} 个视频, 耗时 {time.time() - start_time:.1f}s")
    
    # ========== Step 7: 渲染总视频 ==========
    tracking_video_path = os.path.join(output_subdir, "tracking_result.mp4")
    render_tracking_video(video_path, all_frame_bboxes, video_info, tracking_video_path)
    
    # ========== 统计信息 ==========
    print(f"\n{'=' * 60}")
    print(f"处理完成!")
    print(f"{'=' * 60}")
    print(f"输出目录: {output_subdir}")
    print(f"目标数量: {len(all_obj_ids)}")
    print(f"保存子图: {saved_count} 张")
    print(f"生成视频: {video_count + 1} 个 (含总视频)")
    print(f"\n各目标子图数量:")
    
    # 保存元数据（包含完整追踪信息，供前端渲染使用）
    # 将 all_frame_bboxes 转换为可 JSON 序列化的格式
    serializable_bboxes = {}
    for frame_idx, bboxes in all_frame_bboxes.items():
        serializable_bboxes[str(frame_idx)] = {
            str(obj_id): list(bbox) for obj_id, bbox in bboxes.items()
        }
    
    # 将 obj_crop_sizes 转换为可序列化格式
    serializable_crop_sizes = {
        str(obj_id): list(size) for obj_id, size in obj_crop_sizes.items()
    }
    
    metadata = {
        "source_json": json_path,
        "video_path": video_path,
        "video_info": video_info,  # fps, width, height 等
        "created_at": datetime.datetime.now().isoformat(),
        "num_objects": len(all_obj_ids),
        "num_frames": len(all_frame_bboxes),  # 总帧数（包含插值帧）
        "num_keyframes": len(keyframe_indices),
        "total_crops": saved_count,
        "keyframe_interval": keyframe_interval,
        "keyframe_indices": keyframe_indices,  # 关键帧索引列表
        "frame_bboxes": serializable_bboxes,  # 所有帧的 bbox（包含插值）
        "config": {
            "crop_scale": CROP_SCALE,
            "image_format": IMAGE_FORMAT,
        },
        "object_frame_counts": {str(k): v for k, v in obj_frame_counts.items()},
        "object_crop_sizes": serializable_crop_sizes,  # 每个目标的固定裁剪尺寸 [w, h]
    }
    
    metadata_path = os.path.join(output_subdir, "metadata.json")
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    
    print(f"\n元数据已保存: {metadata_path}")


if __name__ == "__main__":
    main()
