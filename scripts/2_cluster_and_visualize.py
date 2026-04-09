"""
SAM3 聚类后处理 (Stage 2) - 优化版

功能：读取 Stage 1 的 JSON，做聚类、插值、生成视频和子图
优化：多进程并行、JPEG压缩、流式视频写入、进度条
"""

import os

# 项目根目录（自动推导）
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys; sys.path.insert(0, PROJECT_ROOT)  # 优先使用项目内的 sam3 库
import json
import numpy as np
import cv2
import gc
import datetime
import time
from typing import Dict, List, Tuple, Optional
from PIL import Image, ImageDraw, ImageFont
from sklearn.cluster import KMeans
from multiprocessing import Pool, cpu_count
from functools import partial
from tqdm import tqdm

# ============ 配置 ============
# 输入：指定 JSON 文件路径，留空则自动选择 keyframe_data 目录下最新的
INPUT_JSON_PATH = ""  # 留空自动选择最新
KEYFRAME_DATA_DIR = os.path.join(PROJECT_ROOT, "output/1_tracking_json")

# 输出目录
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output/2_clustering")

# 聚类配置
NUM_CLUSTERS = 5
CLUSTER_PADDING = 30

# 输出分辨率
OUTPUT_SCALE = 1

# 标签字体
LABEL_FONT_SIZE = 8
LABEL_FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

# ========== 性能优化配置 ==========
NUM_WORKERS = 8                    # 并行进程数，0=自动(CPU核心数)
IMAGE_FORMAT = "jpg"               # 输出图片格式: "jpg"(快) 或 "png"(无损)
JPEG_QUALITY = 90                  # JPEG质量 (1-100)，仅当 IMAGE_FORMAT="jpg" 时有效
BATCH_SIZE = 50                    # 每批处理帧数
ENABLE_VIDEO_STREAMING = True      # 边处理边写视频（更快，省磁盘）
# ==================================


def get_latest_json(directory: str) -> Optional[str]:
    """获取目录下最新的 JSON 文件"""
    if not os.path.exists(directory):
        return None
    
    json_files = [f for f in os.listdir(directory) if f.endswith('.json')]
    if not json_files:
        return None
    
    # 按修改时间排序
    json_files_with_time = [
        (f, os.path.getmtime(os.path.join(directory, f)))
        for f in json_files
    ]
    json_files_with_time.sort(key=lambda x: x[1], reverse=True)
    
    return os.path.join(directory, json_files_with_time[0][0])


def load_keyframe_data(json_path: str) -> dict:
    """加载关键帧数据"""
    print(f"加载关键帧数据: {json_path}")
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 转换 key 回整数类型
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


def interpolate_bbox(bbox_a: Tuple, bbox_b: Tuple, t: float) -> Tuple:
    """线性插值两个 bbox"""
    x1 = int(bbox_a[0] * (1 - t) + bbox_b[0] * t)
    y1 = int(bbox_a[1] * (1 - t) + bbox_b[1] * t)
    x2 = int(bbox_a[2] * (1 - t) + bbox_b[2] * t)
    y2 = int(bbox_a[3] * (1 - t) + bbox_b[3] * t)
    return (x1, y1, x2, y2)


def reorder_bboxes_by_position(bboxes: Dict[int, Tuple]) -> Tuple[Dict[int, Tuple], Dict[int, int]]:
    """按 bbox 的 x 坐标从左到右重新分配 ID"""
    if not bboxes:
        return {}, {}
    
    sorted_items = sorted(bboxes.items(), key=lambda x: x[1][0])
    
    new_bboxes = {}
    id_mapping = {}
    
    for new_id, (old_id, bbox) in enumerate(sorted_items):
        new_bboxes[new_id] = bbox
        id_mapping[old_id] = new_id
    
    return new_bboxes, id_mapping


def get_bbox_center(bbox: Tuple) -> Tuple[float, float]:
    """获取 bbox 的中心点"""
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def cluster_bboxes(bboxes: Dict[int, Tuple], num_clusters: int = 5, padding: int = 30):
    """对 bbox 进行聚类"""
    if not bboxes or len(bboxes) < 2:
        return {}, np.array([])
    
    obj_ids = list(bboxes.keys())
    centers = np.array([get_bbox_center(bboxes[oid]) for oid in obj_ids])
    
    k = min(num_clusters, len(centers))
    if k < 2:
        return {}, np.array([])
    
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(centers)
    cluster_centers = kmeans.cluster_centers_
    
    cluster_bboxes_result = {}
    for cluster_id in range(k):
        cluster_obj_ids = [obj_ids[i] for i in range(len(obj_ids)) if labels[i] == cluster_id]
        
        if not cluster_obj_ids:
            continue
        
        all_x1 = [bboxes[oid][0] for oid in cluster_obj_ids]
        all_y1 = [bboxes[oid][1] for oid in cluster_obj_ids]
        all_x2 = [bboxes[oid][2] for oid in cluster_obj_ids]
        all_y2 = [bboxes[oid][3] for oid in cluster_obj_ids]
        
        cluster_bbox = (
            max(0, min(all_x1) - padding),
            max(0, min(all_y1) - padding),
            max(all_x2) + padding,
            max(all_y2) + padding
        )
        cluster_bboxes_result[cluster_id] = cluster_bbox
    
    return cluster_bboxes_result, cluster_centers


def match_clusters(centers_a: np.ndarray, centers_b: np.ndarray, clusters_b: Dict[int, Tuple]) -> Dict[int, Tuple]:
    """匹配两帧之间的聚类 ID"""
    if len(centers_a) == 0 or len(centers_b) == 0:
        return clusters_b
    
    dist_matrix = np.zeros((len(centers_a), len(centers_b)))
    for i, ca in enumerate(centers_a):
        for j, cb in enumerate(centers_b):
            dist_matrix[i, j] = np.sqrt((ca[0] - cb[0])**2 + (ca[1] - cb[1])**2)
    
    id_mapping = {}
    used_a_ids = set()
    
    matches = []
    for j in range(len(centers_b)):
        for i in range(len(centers_a)):
            matches.append((dist_matrix[i, j], i, j))
    matches.sort(key=lambda x: x[0])
    
    for dist, a_id, b_id in matches:
        if a_id in used_a_ids or b_id in id_mapping:
            continue
        id_mapping[b_id] = a_id
        used_a_ids.add(a_id)
    
    next_id = len(centers_a)
    for b_id in range(len(centers_b)):
        if b_id not in id_mapping:
            id_mapping[b_id] = next_id
            next_id += 1
    
    new_clusters = {}
    for old_id, bbox in clusters_b.items():
        new_id = id_mapping.get(old_id, old_id)
        new_clusters[new_id] = bbox
    
    return new_clusters


# ========== 并行处理函数 ==========

def init_worker(font_path, font_size, counter_font_size):
    """初始化 worker 进程的全局变量"""
    global G_PIL_FONT, G_COUNTER_FONT
    try:
        G_PIL_FONT = ImageFont.truetype(font_path, font_size)
    except:
        G_PIL_FONT = ImageFont.load_default()
    try:
        G_COUNTER_FONT = ImageFont.truetype(font_path, counter_font_size)
    except:
        G_COUNTER_FONT = ImageFont.load_default()


def process_single_frame(args):
    """处理单帧（用于多进程）"""
    (frame_idx, frame_data, bboxes, clusters, is_keyframe,
     frame_w, frame_h, scale, img_format, jpeg_quality,
     overlay_dir, keyframes_dir, keyframes_clusters_dir) = args
    
    global G_PIL_FONT, G_COUNTER_FONT
    
    PERSON_BBOX_COLOR = (255, 255, 255)
    PERSON_BBOX_THICKNESS = 1
    CLUSTER_THICKNESS = 3
    CLUSTER_COLORS = [
        (0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255),
        (0, 255, 255), (128, 255, 0), (255, 128, 0), (128, 0, 255), (0, 128, 255),
    ]
    
    # 从原始字节还原帧（无需解码，直接 reshape）
    frame = np.frombuffer(frame_data, dtype=np.uint8).reshape((frame_h, frame_w, 3)).copy()
    
    # 绘制人物框
    for obj_id, bbox in bboxes.items():
        x1, y1, x2, y2 = bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), PERSON_BBOX_COLOR, PERSON_BBOX_THICKNESS)
    
    # 绘制标签（PIL）- 一次性转换
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_pil = Image.fromarray(frame_rgb)
    draw = ImageDraw.Draw(frame_pil)
    
    used_label_rects = []
    all_person_bboxes = list(bboxes.values())
    
    for obj_id, bbox in bboxes.items():
        x1, y1, x2, y2 = bbox
        label = str(obj_id)
        
        text_bbox = draw.textbbox((0, 0), label, font=G_PIL_FONT)
        text_offset_x = text_bbox[0]
        text_offset_y = text_bbox[1]
        text_w = text_bbox[2] - text_bbox[0]
        text_h = text_bbox[3] - text_bbox[1]
        
        bg_padding = 2
        bg_w = text_w + bg_padding * 2
        bg_h = text_h + bg_padding * 2
        
        gap = 2
        candidates = [
            (x1, y1 - bg_h - gap),
            ((x1 + x2) // 2 - bg_w // 2, y1 - bg_h - gap),
            (x2 - bg_w, y1 - bg_h - gap),
            (x1, y2 + gap),
            ((x1 + x2) // 2 - bg_w // 2, y2 + gap),
            (x2 - bg_w, y2 + gap),
            (x1 - bg_w - gap, y1),
            (x1 - bg_w - gap, (y1 + y2) // 2 - bg_h // 2),
            (x1 - bg_w - gap, y2 - bg_h),
            (x2 + gap, y1),
            (x2 + gap, (y1 + y2) // 2 - bg_h // 2),
            (x2 + gap, y2 - bg_h),
        ]
        
        def check_overlap(rect, other_rects):
            rx1, ry1, rx2, ry2 = rect
            for ox1, oy1, ox2, oy2 in other_rects:
                if not (rx2 < ox1 or rx1 > ox2 or ry2 < oy1 or ry1 > oy2):
                    return True
            return False
        
        best_pos = candidates[0]
        for bg_x, bg_y in candidates:
            rect_x1 = bg_x
            rect_y1 = bg_y
            rect_x2 = bg_x + bg_w
            rect_y2 = bg_y + bg_h
            
            if rect_x1 < 0 or rect_y1 < 0 or rect_x2 > frame_w or rect_y2 > frame_h:
                continue
            
            check_rects = used_label_rects + [
                (bx1, by1, bx2, by2) for (bx1, by1, bx2, by2) in all_person_bboxes 
                if (bx1, by1, bx2, by2) != bbox
            ]
            
            if not check_overlap((rect_x1, rect_y1, rect_x2, rect_y2), check_rects):
                best_pos = (bg_x, bg_y)
                break
        
        bg_x, bg_y = best_pos
        rect_x1 = bg_x
        rect_y1 = bg_y
        rect_x2 = bg_x + bg_w
        rect_y2 = bg_y + bg_h
        
        text_x = bg_x + bg_padding - text_offset_x
        text_y = bg_y + bg_padding - text_offset_y
        
        used_label_rects.append((rect_x1, rect_y1, rect_x2, rect_y2))
        
        draw.rectangle([rect_x1, rect_y1, rect_x2, rect_y2], fill=(255, 255, 255))
        draw.text((text_x, text_y), label, font=G_PIL_FONT, fill=(0, 0, 0))
    
    # 添加帧计数
    counter_text = f"Frame: {frame_idx:05d}"
    text_bbox = draw.textbbox((0, 0), counter_text, font=G_COUNTER_FONT)
    text_w = text_bbox[2] - text_bbox[0]
    text_h = text_bbox[3] - text_bbox[1]
    text_offset_x = text_bbox[0]
    text_offset_y = text_bbox[1]
    
    margin = 5
    bg_padding = 3
    bg_x1 = margin
    bg_y1 = margin
    bg_x2 = margin + text_w + bg_padding * 2
    bg_y2 = margin + text_h + bg_padding * 2
    
    draw.rectangle([bg_x1, bg_y1, bg_x2, bg_y2], fill=(0, 0, 0))
    text_x = margin + bg_padding - text_offset_x
    text_y = margin + bg_padding - text_offset_y
    draw.text((text_x, text_y), counter_text, font=G_COUNTER_FONT, fill=(255, 255, 255))
    
    # 转回 OpenCV
    frame_with_labels = cv2.cvtColor(np.array(frame_pil), cv2.COLOR_RGB2BGR)
    frame_without_clusters = frame_with_labels.copy()
    
    # 缩放
    if scale != 1.0:
        frame_out = cv2.resize(frame_with_labels, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)
    else:
        frame_out = frame_with_labels
    
    # 保存 overlay
    ext = f".{img_format}"
    overlay_path = os.path.join(overlay_dir, f"frame_{frame_idx:05d}{ext}")
    if img_format == "jpg":
        cv2.imwrite(overlay_path, frame_out, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    else:
        cv2.imwrite(overlay_path, frame_out)
    
    result = {"frame_idx": frame_idx, "frame_for_video": frame_out}
    
    # 关键帧特殊处理
    if is_keyframe:
        # 绘制聚类框
        frame_with_clusters = frame_with_labels.copy()
        for cluster_id, cluster_bbox in clusters.items():
            x1, y1, x2, y2 = [int(v) for v in cluster_bbox]
            color = CLUSTER_COLORS[cluster_id % len(CLUSTER_COLORS)]
            cv2.rectangle(frame_with_clusters, (x1, y1), (x2, y2), color, CLUSTER_THICKNESS)
        
        if scale != 1.0:
            frame_keyframe_out = cv2.resize(frame_with_clusters, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)
        else:
            frame_keyframe_out = frame_with_clusters
        
        keyframe_path = os.path.join(keyframes_dir, f"keyframe_{frame_idx:05d}{ext}")
        if img_format == "jpg":
            cv2.imwrite(keyframe_path, frame_keyframe_out, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        else:
            cv2.imwrite(keyframe_path, frame_keyframe_out)
        
        # 聚类裁剪
        keyframe_subdir = os.path.join(keyframes_clusters_dir, f"keyframe_{frame_idx:05d}")
        os.makedirs(keyframe_subdir, exist_ok=True)
        
        for cluster_id, cluster_bbox in clusters.items():
            x1, y1, x2, y2 = [int(v) for v in cluster_bbox]
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(frame_w, x2)
            y2 = min(frame_h, y2)
            
            if x2 > x1 and y2 > y1:
                cluster_crop = frame_without_clusters[y1:y2, x1:x2].copy()
                
                # 计算裁剪区域内的人物 ID 标签位置（相对于裁剪区域）
                labels_in_crop = []
                for label_rect in used_label_rects:
                    lx1, ly1, lx2, ly2 = label_rect
                    # 检查标签是否与裁剪区域有交集
                    if lx2 > x1 and lx1 < x2 and ly2 > y1 and ly1 < y2:
                        # 转换为相对于裁剪区域的坐标
                        rel_lx1 = max(0, lx1 - x1)
                        rel_ly1 = max(0, ly1 - y1)
                        rel_lx2 = min(x2 - x1, lx2 - x1)
                        rel_ly2 = min(y2 - y1, ly2 - y1)
                        labels_in_crop.append((rel_lx1, rel_ly1, rel_lx2, rel_ly2))
                
                if scale != 1.0:
                    cluster_crop = cv2.resize(cluster_crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)
                    # 同步缩放标签位置
                    labels_in_crop = [
                        (int(l[0] * scale), int(l[1] * scale), int(l[2] * scale), int(l[3] * scale))
                        for l in labels_in_crop
                    ]
                
                # 添加聚类标签
                crop_pil = Image.fromarray(cv2.cvtColor(cluster_crop, cv2.COLOR_BGR2RGB))
                crop_draw = ImageDraw.Draw(crop_pil)
                cluster_label = f"Frame: {frame_idx:05d} Cluster: {cluster_id}"
                
                label_bbox = crop_draw.textbbox((0, 0), cluster_label, font=G_COUNTER_FONT)
                label_w = label_bbox[2] - label_bbox[0]
                label_h = label_bbox[3] - label_bbox[1]
                label_offset_x = label_bbox[0]
                label_offset_y = label_bbox[1]
                
                crop_h, crop_w = cluster_crop.shape[:2]
                margin = 5
                bg_padding = 3
                total_w = label_w + bg_padding * 2
                total_h = label_h + bg_padding * 2
                
                # 候选位置：左上、右上、左下、右下
                candidates = [
                    (margin, margin),  # 左上
                    (crop_w - total_w - margin, margin),  # 右上
                    (margin, crop_h - total_h - margin),  # 左下
                    (crop_w - total_w - margin, crop_h - total_h - margin),  # 右下
                ]
                
                def check_label_overlap(rect, other_rects):
                    """检查矩形是否与其他矩形重叠"""
                    rx1, ry1, rx2, ry2 = rect
                    for ox1, oy1, ox2, oy2 in other_rects:
                        if not (rx2 < ox1 or rx1 > ox2 or ry2 < oy1 or ry1 > oy2):
                            return True
                    return False
                
                # 选择不重叠的位置
                best_pos = candidates[0]
                for bg_x, bg_y in candidates:
                    # 确保不超出边界
                    if bg_x < 0 or bg_y < 0 or bg_x + total_w > crop_w or bg_y + total_h > crop_h:
                        continue
                    label_rect = (bg_x, bg_y, bg_x + total_w, bg_y + total_h)
                    if not check_label_overlap(label_rect, labels_in_crop):
                        best_pos = (bg_x, bg_y)
                        break
                
                bg_x, bg_y = best_pos
                crop_draw.rectangle([bg_x, bg_y, bg_x + total_w, bg_y + total_h], fill=(0, 0, 0))
                text_x = bg_x + bg_padding - label_offset_x
                text_y = bg_y + bg_padding - label_offset_y
                crop_draw.text((text_x, text_y), cluster_label, font=G_COUNTER_FONT, fill=(255, 255, 255))
                
                cluster_crop = cv2.cvtColor(np.array(crop_pil), cv2.COLOR_RGB2BGR)
                
                crop_path = os.path.join(keyframe_subdir, f"{cluster_id}{ext}")
                if img_format == "jpg":
                    cv2.imwrite(crop_path, cluster_crop, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
                else:
                    cv2.imwrite(crop_path, cluster_crop)
    
    return result


def process_clustering(
    video_path: str,
    keyframe_bboxes: Dict[int, Dict[int, Tuple]],
    keyframe_indices: List[int],
    output_dir: str,
    fps: float,
    num_clusters: int = 5,
    cluster_padding: int = 30,
    output_scale: float = 1.0,
    label_font_size: int = 8,
    num_workers: int = 0,
    img_format: str = "jpg",
    jpeg_quality: int = 90,
    batch_size: int = 50,
    enable_video_streaming: bool = True
):
    """聚类 + 插值 + 保存结果（优化版）"""
    
    total_start_time = time.time()
    
    os.makedirs(output_dir, exist_ok=True)
    overlay_dir = os.path.join(output_dir, "overlay")
    keyframes_dir = os.path.join(output_dir, "key_frames")
    keyframes_clusters_dir = os.path.join(output_dir, "key_frames_clusters")
    os.makedirs(overlay_dir, exist_ok=True)
    os.makedirs(keyframes_dir, exist_ok=True)
    os.makedirs(keyframes_clusters_dir, exist_ok=True)
    
    # ========== Step 1: 按空间位置重排 ID ==========
    step_start = time.time()
    print("\n[Step 1] 按空间位置重排 Object ID...")
    
    if 0 in keyframe_bboxes and keyframe_bboxes[0]:
        first_frame_bboxes, initial_mapping = reorder_bboxes_by_position(keyframe_bboxes[0])
        print(f"  第一帧 ID 映射: {len(initial_mapping)} 个目标")
        
        new_keyframe_bboxes = {0: first_frame_bboxes}
        
        for kf_seq_idx in range(1, len(keyframe_indices)):
            if kf_seq_idx in keyframe_bboxes:
                old_bboxes = keyframe_bboxes[kf_seq_idx]
                new_bboxes = {}
                for old_id, bbox in old_bboxes.items():
                    if old_id in initial_mapping:
                        new_id = initial_mapping[old_id]
                        new_bboxes[new_id] = bbox
                    else:
                        new_id = max(initial_mapping.values()) + 1 if initial_mapping else old_id
                        new_bboxes[new_id] = bbox
                        initial_mapping[old_id] = new_id
                new_keyframe_bboxes[kf_seq_idx] = new_bboxes
        
        keyframe_bboxes = new_keyframe_bboxes
    
    print(f"  耗时: {time.time() - step_start:.1f}s")
    
    # ========== Step 2: 关键帧聚类 ==========
    step_start = time.time()
    print("\n[Step 2] 关键帧聚类...")
    
    keyframe_clusters = {}
    prev_centers = None
    
    for kf_seq_idx in sorted(keyframe_bboxes.keys()):
        bboxes = keyframe_bboxes[kf_seq_idx]
        clusters, centers = cluster_bboxes(bboxes, num_clusters=num_clusters, padding=cluster_padding)
        
        if prev_centers is not None and len(centers) > 0:
            clusters = match_clusters(prev_centers, centers, clusters)
        
        keyframe_clusters[kf_seq_idx] = clusters
        
        if len(centers) > 0:
            max_id = max(clusters.keys()) if clusters else 0
            new_centers = np.zeros((max_id + 1, 2))
            for cluster_id, bbox in clusters.items():
                cx = (bbox[0] + bbox[2]) / 2
                cy = (bbox[1] + bbox[3]) / 2
                if cluster_id < len(new_centers):
                    new_centers[cluster_id] = [cx, cy]
            prev_centers = new_centers
    
    print(f"  处理了 {len(keyframe_bboxes)} 个关键帧")
    print(f"  耗时: {time.time() - step_start:.1f}s")
    
    # ========== Step 3: 插值中间帧 ==========
    step_start = time.time()
    print("\n[Step 3] 插值中间帧...")
    
    all_frame_bboxes = {}
    all_frame_clusters = {}
    
    for i in range(len(keyframe_indices) - 1):
        kf_a_seq = i
        kf_b_seq = i + 1
        frame_a = keyframe_indices[i]
        frame_b = keyframe_indices[i + 1]
        
        bboxes_a = keyframe_bboxes.get(kf_a_seq, {})
        bboxes_b = keyframe_bboxes.get(kf_b_seq, {})
        clusters_a = keyframe_clusters.get(kf_a_seq, {})
        clusters_b = keyframe_clusters.get(kf_b_seq, {})
        
        for frame_idx in range(frame_a, frame_b + 1):
            t = (frame_idx - frame_a) / max(1, frame_b - frame_a)
            
            frame_bboxes = {}
            all_ids_in_segment = set(bboxes_a.keys()) | set(bboxes_b.keys())
            for obj_id in all_ids_in_segment:
                bbox_a = bboxes_a.get(obj_id)
                bbox_b = bboxes_b.get(obj_id)
                if bbox_a is not None and bbox_b is not None:
                    frame_bboxes[obj_id] = interpolate_bbox(bbox_a, bbox_b, t)
            all_frame_bboxes[frame_idx] = frame_bboxes
            
            frame_clusters = {}
            all_cluster_ids = set(clusters_a.keys()) | set(clusters_b.keys())
            for cluster_id in all_cluster_ids:
                cluster_a = clusters_a.get(cluster_id)
                cluster_b = clusters_b.get(cluster_id)
                if cluster_a is not None and cluster_b is not None:
                    frame_clusters[cluster_id] = interpolate_bbox(cluster_a, cluster_b, t)
            all_frame_clusters[frame_idx] = frame_clusters
    
    last_kf_seq = len(keyframe_indices) - 1
    last_frame = keyframe_indices[-1]
    if last_frame not in all_frame_bboxes:
        all_frame_bboxes[last_frame] = keyframe_bboxes.get(last_kf_seq, {})
        all_frame_clusters[last_frame] = keyframe_clusters.get(last_kf_seq, {})
    
    total_frames = len(all_frame_bboxes)
    print(f"  生成了 {total_frames} 帧的数据")
    print(f"  耗时: {time.time() - step_start:.1f}s")
    
    # ========== Step 4: 并行保存结果 ==========
    step_start = time.time()
    print("\n[Step 4] 保存结果...")
    
    keyframe_set = set(keyframe_indices)
    scale = output_scale if output_scale > 0 else 1.0
    
    # 确定进程数
    if num_workers <= 0:
        num_workers = min(cpu_count(), 16)
    print(f"  并行进程数: {num_workers}")
    print(f"  图片格式: {img_format.upper()}" + (f" (质量: {jpeg_quality})" if img_format == "jpg" else ""))
    
    # 打开视频获取帧信息
    cap = cv2.VideoCapture(video_path)
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # 预读所有帧数据（原始字节，无需编码/解码，速度快）
    print("  预读视频帧...")
    preread_start = time.time()
    frame_data_dict = {}
    max_frame = max(all_frame_bboxes.keys())
    
    frame_idx = 0
    with tqdm(total=max_frame + 1, desc="  读取视频", unit="帧") as pbar:
        while True:
            ret, frame = cap.read()
            if not ret or frame_idx > max_frame:
                break
            if frame_idx in all_frame_bboxes:
                # 直接存原始帧字节（不编码，避免 CPU 开销）
                frame_data_dict[frame_idx] = frame.tobytes()
            frame_idx += 1
            pbar.update(1)
    cap.release()
    print(f"  预读耗时: {time.time() - preread_start:.1f}s")
    print(f"  内存占用: {sum(len(v) for v in frame_data_dict.values()) / 1024**3:.2f} GB")
    
    # 准备并行任务
    tasks = []
    sorted_frame_indices = sorted(all_frame_bboxes.keys())
    for frame_idx in sorted_frame_indices:
        if frame_idx not in frame_data_dict:
                    continue
        tasks.append((
            frame_idx,
            frame_data_dict[frame_idx],
            all_frame_bboxes[frame_idx],
            all_frame_clusters.get(frame_idx, {}),
            frame_idx in keyframe_set,
            frame_w, frame_h, scale, img_format, jpeg_quality,
            overlay_dir, keyframes_dir, keyframes_clusters_dir
        ))
    
    # 释放原始帧数据
    del frame_data_dict
    gc.collect()
    
    # 视频写入器（如果启用流式写入）
    video_writer = None
    output_video = os.path.join(output_dir, "clustering_result.mp4")
    if enable_video_streaming:
        out_w = int(frame_w * scale)
        out_h = int(frame_h * scale)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(output_video, fourcc, int(fps), (out_w, out_h))
    
    # 并行处理
    print(f"  处理 {len(tasks)} 帧...")
    process_start = time.time()
    
    # 按帧序号排序的结果缓存（用于视频写入）
    video_frame_buffer = {}
    next_video_frame = sorted_frame_indices[0] if sorted_frame_indices else 0
    
    with Pool(
        processes=num_workers,
        initializer=init_worker,
        initargs=(LABEL_FONT_PATH, label_font_size, 16)
    ) as pool:
        with tqdm(total=len(tasks), desc="  处理帧", unit="帧") as pbar:
            for result in pool.imap_unordered(process_single_frame, tasks, chunksize=max(1, len(tasks) // (num_workers * 4))):
                pbar.update(1)
                
                if enable_video_streaming and video_writer is not None:
                    frame_idx = result["frame_idx"]
                    video_frame_buffer[frame_idx] = result["frame_for_video"]
                    
                    # 按顺序写入视频
                    while next_video_frame in video_frame_buffer:
                        video_writer.write(video_frame_buffer[next_video_frame])
                        del video_frame_buffer[next_video_frame]
                        next_video_frame += 1
    
    # 写入剩余帧
    if enable_video_streaming and video_writer is not None:
        for frame_idx in sorted(video_frame_buffer.keys()):
            video_writer.write(video_frame_buffer[frame_idx])
        video_writer.release()
        print(f"  视频已保存: {output_video}")
    
    print(f"  处理耗时: {time.time() - process_start:.1f}s")
    print(f"  Step 4 总耗时: {time.time() - step_start:.1f}s")
    
    # 如果没有启用流式视频，用 ffmpeg 生成
    if not enable_video_streaming:
        print("\n[Step 5] 生成视频...")
        step_start = time.time()
        create_video_ffmpeg(overlay_dir, output_video, fps, img_format)
        print(f"  耗时: {time.time() - step_start:.1f}s")
    
    print(f"\n  关键帧保存到: {keyframes_dir} ({len(keyframe_set)} 帧)")
    print(f"  聚类裁剪保存到: {keyframes_clusters_dir}")
    
    total_time = time.time() - total_start_time
    print(f"\n{'='*50}")
    print(f"总耗时: {total_time:.1f}s ({total_time/60:.1f}分钟)")
    print(f"平均: {total_time/total_frames*1000:.1f}ms/帧")
    print(f"{'='*50}")
    
    print(f"\n完成！输出目录: {output_dir}")


def create_video_ffmpeg(frames_dir: str, output_path: str, fps: float, img_format: str = "jpg"):
    """用 ffmpeg 从帧目录创建视频"""
    import subprocess
    
    ext = img_format
    pattern = os.path.join(frames_dir, f'frame_%05d.{ext}')
    
    ffmpeg_cmd = [
        'ffmpeg', '-y',
        '-framerate', str(int(fps)),
        '-i', pattern,
        '-c:v', 'libx264',
        '-pix_fmt', 'yuv420p',
        '-crf', '23',
        output_path
    ]
    
    try:
        result = subprocess.run(ffmpeg_cmd, capture_output=True, text=True)
        if result.returncode == 0:
            print(f"  输出视频: {output_path}")
        else:
            print(f"  ffmpeg 失败，使用 OpenCV...")
            create_video_opencv(frames_dir, output_path, fps, img_format)
    except FileNotFoundError:
        print(f"  ffmpeg 未找到，使用 OpenCV...")
        create_video_opencv(frames_dir, output_path, fps, img_format)


def create_video_opencv(frames_dir: str, output_path: str, fps: float, img_format: str = "jpg"):
    """用 OpenCV 从帧目录创建视频"""
    ext = f".{img_format}"
    frame_files = sorted([f for f in os.listdir(frames_dir) if f.endswith(ext)])
    if not frame_files:
        print("  警告: 无帧文件")
        return
    
    first_frame = cv2.imread(os.path.join(frames_dir, frame_files[0]))
    h, w = first_frame.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, int(fps), (w, h))
    
    for f in tqdm(frame_files, desc="  写入视频", unit="帧"):
        out.write(cv2.imread(os.path.join(frames_dir, f)))
    out.release()
    print(f"  输出视频: {output_path}")


if __name__ == "__main__":
    print("=" * 60)
    print("SAM3 聚类后处理 (Stage 2) - 优化版")
    print("=" * 60)
    
    # 确定输入 JSON
    json_path = INPUT_JSON_PATH
    if not json_path or not os.path.exists(json_path):
        print(f"未指定 JSON 或文件不存在，自动查找最新...")
        json_path = get_latest_json(KEYFRAME_DATA_DIR)
        if not json_path:
            print(f"错误: {KEYFRAME_DATA_DIR} 中没有 JSON 文件")
            exit(1)
        print(f"  使用: {json_path}")
    
    # 加载数据
    data = load_keyframe_data(json_path)
    
    video_path = data["video_path"]
    video_info = data["video_info"]
    keyframe_indices = data["keyframe_indices"]
    keyframe_bboxes = data["keyframe_bboxes"]
    
    # 创建输出目录
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_output_dir = os.path.join(OUTPUT_DIR, timestamp)
    
    # 确定进程数
    actual_workers = NUM_WORKERS if NUM_WORKERS > 0 else min(cpu_count(), 16)
    
    print(f"\n配置:")
    print(f"  聚类数量: {NUM_CLUSTERS}")
    print(f"  输出缩放: {OUTPUT_SCALE}x")
    print(f"  字体大小: {LABEL_FONT_SIZE}")
    print(f"  并行进程: {actual_workers}")
    print(f"  图片格式: {IMAGE_FORMAT.upper()}" + (f" (质量: {JPEG_QUALITY})" if IMAGE_FORMAT == "jpg" else ""))
    print(f"  流式视频: {'是' if ENABLE_VIDEO_STREAMING else '否'}")
    print(f"  输出目录: {run_output_dir}")
    
    # 处理
    process_clustering(
        video_path=video_path,
        keyframe_bboxes=keyframe_bboxes,
        keyframe_indices=keyframe_indices,
        output_dir=run_output_dir,
        fps=video_info['fps'],
        num_clusters=NUM_CLUSTERS,
        cluster_padding=CLUSTER_PADDING,
        output_scale=OUTPUT_SCALE,
        label_font_size=LABEL_FONT_SIZE,
        num_workers=NUM_WORKERS,
        img_format=IMAGE_FORMAT,
        jpeg_quality=JPEG_QUALITY,
        batch_size=BATCH_SIZE,
        enable_video_streaming=ENABLE_VIDEO_STREAMING
    )
    
    print("\n" + "=" * 60)
    print("完成！")
    print("=" * 60)
