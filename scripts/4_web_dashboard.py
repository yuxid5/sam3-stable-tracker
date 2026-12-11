"""
SAM3 追踪结果可视化前端 (Stage 4)

功能：提供一个 Web 界面，展示追踪目标的子图和视频，以及行为分析结果
运行：python 4_app.py
访问：http://localhost:8080
"""

import os

# 项目根目录（自动推导）
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys; sys.path.insert(0, PROJECT_ROOT)  # 优先使用项目内的 sam3 库
import json
import random
from threading import Lock
from scripts.event_index import build_index, query_events, region_path, with_region, write_index
from scripts.region_analysis import validate_region
from flask import Flask, render_template_string, send_file, jsonify, send_from_directory, Response, request

# ============ 配置 ============
# 指定时间戳文件夹，留空则自动选择最新
TIMESTAMP_FOLDER = ""

# 数据目录
DATA_DIR = os.path.join(PROJECT_ROOT, "output/3_individuals")

# 服务器配置
HOST = "0.0.0.0"
PORT = 8080
NUM_THREADS = 32

# 弹窗尺寸配置
MODAL_WIDTH = "94vw"
MODAL_HEIGHT = "92vh"
MODAL_RIGHT_WIDTH_DEFAULT = 520  # 默认右侧面板宽度（像素）
MODAL_RIGHT_WIDTH_MIN = 350      # 最小宽度
MODAL_RIGHT_WIDTH_MAX = 800      # 最大宽度

# 卡片面板配置
CARD_PANEL_WIDTH = 480           # 卡片面板宽度（像素），调大则卡片封面更大
CARD_IMAGE_SCALE = 1.3           # 卡片封面图片缩放倍数（1.0=原始，1.3=放大30%居中裁剪）
# ================================

app = Flask(__name__)

# 全局变量
g_data_path = None
g_metadata = None
g_event_index = None
g_region_lock = Lock()
g_panorama_frames = {}
g_rendered_panorama = False
g_video_path = None
g_fps = 30.0
g_global_stats = None

# 徽章定义
BADGE_DEFINITIONS = {
    # === 运动表现类 ===
    "team_player": {"name": "Team Player", "icon": "🤝", "desc": "Participates in team activities >50% of time", "color": "#7c3aed"},
    "high_energy": {"name": "High Energy", "icon": "⚡", "desc": "Avg Intensity ≥ 6", "color": "#f59e0b"},
    "consistent_effort": {"name": "Consistent", "icon": "📈", "desc": "Stable intensity changes", "color": "#10b981"},
    "leader": {"name": "Leader", "icon": "👑", "desc": "Initiates or organizes team activities", "color": "#eab308"},
    "endurance": {"name": "Endurance", "icon": "🏃", "desc": "Sustained high intensity >30s", "color": "#ef4444"},
    "quick_recovery": {"name": "Quick Recovery", "icon": "💪", "desc": "Quickly returns to high intensity after rest", "color": "#06b6d4"},
    
    # === 球类运动类 ===
    "basketball_kid": {"name": "Basketball Whiz", "icon": "🏀", "desc": "Actively involved in basketball", "color": "#f97316"},
    "football_kid": {"name": "Soccer Star", "icon": "⚽", "desc": "Actively involved in soccer", "color": "#22c55e"},
    "volleyball_fan": {"name": "Volleyball Pro", "icon": "🏐", "desc": "Actively involved in volleyball", "color": "#0ea5e9"},
    "badminton_player": {"name": "Badminton Ace", "icon": "🏸", "desc": "Actively involved in badminton", "color": "#a855f7"},
    "table_tennis": {"name": "Ping Pong Master", "icon": "🏓", "desc": "Actively involved in table tennis", "color": "#dc2626"},
    
    # === 社交行为类 ===
    "social_butterfly": {"name": "Social Butterfly", "icon": "🦋", "desc": "Frequent social interactions", "color": "#ec4899"},
    "helper": {"name": "Helper", "icon": "🙋", "desc": "Proactively helps others", "color": "#14b8a6"},
    "encourager": {"name": "Cheerleader", "icon": "📣", "desc": "Cheers for classmates", "color": "#f43f5e"},
    
    # === 负面行为类 ===
    "troublemaker": {"name": "Troublemaker", "icon": "😈", "desc": "Rough play or pushing", "color": "#991b1b"},
    "rule_breaker": {"name": "Rule Breaker", "icon": "⚠️", "desc": "Disrupts class discipline", "color": "#b91c1c"},
    "distracted": {"name": "Distracted", "icon": "💭", "desc": "Lack of focus, often spacing out", "color": "#6b7280"},
    
    # === 消极状态类 ===
    "lazy_bones": {"name": "Slacker", "icon": "🦥", "desc": "Low participation, frequent resting", "color": "#9ca3af"},
    "wallflower": {"name": "Wallflower", "icon": "👀", "desc": "Watches from sidelines for long periods", "color": "#6b7280"},
    "loner": {"name": "Loner", "icon": "🚶", "desc": "Rarely interacts with others", "color": "#78716c"},
    "sleepy": {"name": "Sleepyhead", "icon": "😴", "desc": "Low energy state", "color": "#a1a1aa"},
    
    # === 积极特质类 ===
    "enthusiast": {"name": "Enthusiast", "icon": "🔥", "desc": "Fully engaged throughout", "color": "#ea580c"},
    "fast_learner": {"name": "Fast Learner", "icon": "🎯", "desc": "Quickly masters new moves", "color": "#8b5cf6"},
    "all_rounder": {"name": "All-Rounder", "icon": "🌟", "desc": "Active in multiple sports", "color": "#fbbf24"},
    "improver": {"name": "Improver", "icon": "📈", "desc": "Performance gradually improves", "color": "#34d399"},
    "focus_master": {"name": "Focus Master", "icon": "🎯", "desc": "Highly concentrated", "color": "#6366f1"},
}

# 活动类别定义
CATEGORY_DEFINITIONS = {
    "exercise": {"name": "Exercise", "icon": "🏃", "color": "#00d4aa"},
    "social": {"name": "Social", "icon": "💬", "color": "#7c3aed"},
    "rest": {"name": "Rest", "icon": "🧘", "color": "#3b82f6"},
    "transition": {"name": "Transition", "icon": "🚶", "color": "#f59e0b"},
}


def get_latest_folder(directory: str) -> str:
    if not os.path.exists(directory):
        return None
    folders = [f for f in os.listdir(directory) 
               if os.path.isdir(os.path.join(directory, f)) and f[0].isdigit()]
    if not folders:
        return None
    folders.sort(reverse=True)
    return folders[0]


def compute_global_stats():
    global g_global_stats
    
    all_intensities = []
    all_active_ratios = []
    all_grades = []
    badge_counts = {}
    
    grade_map = {'A': 4, 'B': 3, 'C': 2, 'D': 1}
    
    for obj_id in os.listdir(g_data_path):
        obj_dir = os.path.join(g_data_path, obj_id)
        if not os.path.isdir(obj_dir) or not obj_id.isdigit():
            continue
        
        analysis_path = os.path.join(obj_dir, "analysis.json")
        if os.path.exists(analysis_path):
            try:
                with open(analysis_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    summary = data.get("summary", {})
                    
                    if "avg_intensity" in summary:
                        all_intensities.append(summary["avg_intensity"])
                    if "active_ratio" in summary:
                        all_active_ratios.append(summary["active_ratio"])
                    if "participation_level" in summary:
                        grade = summary["participation_level"]
                        if grade in grade_map:
                            all_grades.append(grade_map[grade])
                    
                    for badge in data.get("badges", []):
                        badge_counts[badge] = badge_counts.get(badge, 0) + 1
            except:
                pass
    
    all_intensities.sort()
    all_active_ratios.sort()
    all_grades.sort()
    
    g_global_stats = {
        "intensities": all_intensities,
        "active_ratios": all_active_ratios,
        "grades": all_grades,
        "badge_counts": badge_counts,
        "total_with_analysis": len(all_intensities)
    }
    
    print(f"Global Stats: {len(all_intensities)} objects with analysis data")


def load_data():
    global g_data_path, g_metadata, g_video_path, g_fps
    global g_event_index, g_panorama_frames, g_rendered_panorama
    
    if TIMESTAMP_FOLDER:
        folder_name = TIMESTAMP_FOLDER
    else:
        folder_name = get_latest_folder(DATA_DIR)
    
    if not folder_name:
        raise RuntimeError(f"No data folder found in {DATA_DIR}")
    
    g_data_path = os.path.join(DATA_DIR, folder_name)
    metadata_path = os.path.join(g_data_path, "metadata.json")
    
    if not os.path.exists(metadata_path):
        raise RuntimeError(f"metadata.json not found: {metadata_path}")
    
    with open(metadata_path, 'r') as f:
        g_metadata = json.load(f)
    
    video_info = g_metadata.get("video_info")
    if video_info:
        g_fps = video_info.get("fps", 30.0)
    else:
        source_json = g_metadata.get("source_json", "")
        if source_json and os.path.exists(source_json):
            with open(source_json, 'r') as f:
                source_data = json.load(f)
                g_fps = source_data.get("video_info", {}).get("fps", 30.0)
    
    rendered_video = os.path.join(g_data_path, "tracking_result.mp4")
    
    if os.path.exists(rendered_video):
        g_video_path = rendered_video
    else:
        g_video_path = g_metadata.get("video_path", "")
        print(f"Warning: tracking_result.mp4 does not exist")
    
    print(f"\nLoading Data: {g_data_path}")
    print(f"Video Source: {g_video_path}")
    if os.path.exists(g_video_path):
        print(f"  File Size: {os.path.getsize(g_video_path) / 1024 / 1024:.1f} MB")
    print(f"FPS: {g_fps:.2f} fps")
    print(f"Tracked Objects: {g_metadata['num_objects']}")
    
    g_rendered_panorama = g_video_path == rendered_video
    g_panorama_frames = {
        frame: position for position, frame in enumerate(
            sorted(map(int, g_metadata.get("frame_bboxes", {})))
        )
    }
    try:
        g_event_index = build_index(g_data_path, g_metadata, g_fps)
    except (KeyError, OSError, TypeError, ValueError) as error:
        g_event_index = None
        print(f"Event index unavailable: {error}")
    compute_global_stats()


HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Tracking Analysis</title>
    <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Noto+Sans+SC:wght@400;500;600;700&display=swap" rel="stylesheet">
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        
        :root {
            --bg-primary: #0a0a0f;
            --bg-secondary: #12121a;
            --bg-card: #1a1a24;
            --bg-elevated: #22222e;
            --accent: #00d4aa;
            --accent-dim: #00a88a;
            --accent-glow: rgba(0, 212, 170, 0.2);
            --text-primary: #e8e8ec;
            --text-secondary: #8888a0;
            --text-muted: #5a5a70;
            --border: #2a2a3a;
            --border-light: #3a3a4a;
            --cat-exercise: #00d4aa;
            --cat-social: #7c3aed;
            --cat-rest: #3b82f6;
            --cat-transition: #f59e0b;
        }
        
        body {
            font-family: 'Noto Sans SC', -apple-system, BlinkMacSystemFont, sans-serif;
            background: var(--bg-primary);
            color: var(--text-primary);
            min-height: 100vh;
            overflow: hidden;
        }
        
        .container {
            display: flex;
            height: 100vh;
            gap: 1px;
            background: var(--border);
        }
        
        .video-panel {
            flex: 1;
            scrollbar-gutter: stable;
            min-width: 0;
            min-height: 0;
            overflow-y: auto;
            background: var(--bg-secondary);
            display: flex;
            flex-direction: column;
            padding: 24px;
        }
        
        .panel-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 20px;
        }
        
        .panel-title {
            font-size: 14px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 1.5px;
            color: var(--accent);
        }
        
        .stats { font-size: 12px; color: var(--text-secondary); }
        
        .video-container {
            flex: none;
            height: clamp(180px, 55vh, 680px);
            display: flex;
            align-items: center;
            justify-content: center;
            background: var(--bg-primary);
            border-radius: 12px;
            overflow: hidden;
            position: relative;
        }
        
        .video-container video {
            max-width: 100%;
            max-height: 100%;
            border-radius: 8px;
        }
        
        .video-container video { object-fit: contain; }
        .region-box {
            position: absolute;
            border: 2px solid #ffc45a;
            background: rgba(255, 196, 90, .12);
            cursor: grab;
            touch-action: none;
        }
        .region-box[data-dragging] { cursor: grabbing; }
        .region-drawing-layer {
            position: absolute;
            inset: 0;
            cursor: crosshair;
            touch-action: none;
        }
        .event-highlight {
            position: absolute;
            border: 3px solid #47ffe1;
            box-shadow: 0 0 0 1px #111;
            pointer-events: none;
        }
        .event-highlight span {
            position: absolute;
            top: 0;
            left: 0;
            background: #47ffe1;
            color: #111;
            padding: 2px 5px;
        }
        .event-panel { flex-shrink: 0; margin-top: 14px; }
        .analysis-tools {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(min(100%, 260px), 1fr));
            gap: 12px;
        }
        .analysis-tool {
            --tool-accent: var(--accent);
            min-width: 0;
            padding: 12px;
            border: 1px solid var(--border);
            border-top: 2px solid var(--tool-accent);
            border-radius: 10px;
            background: var(--bg-card);
        }
        .analysis-tool-region { --tool-accent: #ffc45a; }
        .analysis-tool .panel-title { color: var(--tool-accent); }
        .analysis-tool .event-controls:last-child { margin-bottom: 0; }
        .analysis-tool .stats:empty { display: none; }
        .event-output { margin-top: 12px; }
        .event-output-header {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            margin-bottom: 6px;
        }
        .event-output-header label { display: flex; align-items: center; gap: 5px; }
        .event-output[data-source="region"] .panel-title { color: #ffc45a; }
        .event-controls { display: flex; flex-wrap: wrap; gap: 8px; margin: 8px 0; }
        .event-controls label { display: flex; align-items: center; gap: 5px; }
        .event-panel button, .event-panel select {
            font: inherit;
            color: inherit;
            background: var(--bg-primary);
            border: 1px solid var(--text-secondary);
            border-radius: 6px;
            padding: 5px 8px;
        }
        .event-panel button, .event-panel summary { cursor: pointer; }
        .event-results { overflow-x: auto; }
        .analysis-log { margin-top: 12px; overflow-wrap: anywhere; }
        .analysis-log ul { margin: 6px 0 0; padding-left: 20px; }
        #eventTargetFilter[hidden] { display: none; }
        .event-extremes {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(min(100%, 180px), 1fr));
            gap: 8px;
            margin-top: 10px;
        }
        .event-extreme {
            min-width: 0;
            padding: 10px 12px;
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 8px;
            overflow-wrap: anywhere;
        }
        .event-extreme strong { display: block; margin-top: 4px; }
        .event-results details, .event-hit { margin-top: 8px; }
        .region-table {
            width: 100%;
            margin-top: 10px;
            border-collapse: collapse;
            font-variant-numeric: tabular-nums;
            font-size: 13px;
        }
        .region-table caption {
            padding-block: 4px;
            text-align: left;
            font-weight: 600;
        }
        .region-table th, .region-table td {
            border-bottom: 1px solid var(--border);
            padding: 6px;
            text-align: left;
        }
        .region-table thead th { color: var(--text-secondary); }
        .region-table .region-enter { color: var(--accent); }
        .region-table .region-exit { color: #ffc45a; }
        .region-table button { white-space: nowrap; }
        .region-table td { vertical-align: top; }
        .behavior-context { min-width: 5em; overflow-wrap: anywhere; }
        .event-results .behavior-context details { margin-top: 0; }
        .region-behavior-list {
            margin: 8px 0 12px 12px;
            padding-left: 12px;
            border-left: 2px solid var(--border);
        }
        .region-behavior-row { margin-top: 8px; }
        .region-behavior-row .behavior-context { margin-top: 4px; }
        .event-hit button { text-align: left; }
        .event-hit p { color: var(--text-secondary); margin: 4px 0; }
        .video-loading {
            position: absolute;
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 12px;
            color: var(--text-secondary);
        }
        
        .video-loading.hidden { display: none; }
        
        .cards-panel {
            width: {{ card_panel_width }}px;
            background: var(--bg-secondary);
            display: flex;
            flex-direction: column;
            padding: 24px;
        }
        
        .cards-scroll {
            flex: 1;
            overflow-y: auto;
            padding-right: 8px;
        }
        
        .cards-scroll::-webkit-scrollbar { width: 6px; }
        .cards-scroll::-webkit-scrollbar-track { background: var(--bg-primary); border-radius: 3px; }
        .cards-scroll::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
        
        .cards-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 16px;
        }
        
        .card {
            background: var(--bg-card);
            border-radius: 12px;
            overflow: hidden;
            cursor: pointer;
            transition: all 0.2s ease;
            border: 1px solid transparent;
        }
        
        .card:hover {
            transform: translateY(-4px);
            border-color: var(--accent);
            box-shadow: 0 8px 32px rgba(0, 212, 170, 0.15);
        }
        
        .card-image {
            width: 100%;
            aspect-ratio: 16/9;
            object-fit: cover;
            background: var(--bg-primary);
            transform: scale({{ card_image_scale }});
        }
        
        .card-info {
            padding: 12px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        
        .card-id { font-size: 16px; font-weight: 700; color: var(--accent); }
        .card-frames { font-size: 11px; color: var(--text-secondary); }
        
        /* Modal */
        .modal-overlay {
            display: none;
            position: fixed;
            top: 0; left: 0;
            width: 100%; height: 100%;
            background: rgba(0, 0, 0, 0.85);
            z-index: 1000;
            align-items: center;
            justify-content: center;
            backdrop-filter: blur(8px);
        }
        
        .modal-overlay.active { display: flex; }
        
        .modal {
            width: {{ modal_width }};
            height: {{ modal_height }};
            background: var(--bg-secondary);
            border-radius: 16px;
            display: flex;
            overflow: hidden;
            border: 1px solid var(--border);
            box-shadow: 0 32px 64px rgba(0, 0, 0, 0.5);
            position: relative;
        }
        
        .modal-left {
            flex: 1;
            padding: 24px;
            display: flex;
            flex-direction: column;
            min-width: 300px;
        }
        
        /* 可拖动分界线 */
        .modal-resizer {
            width: 6px;
            background: var(--border);
            cursor: col-resize;
            transition: background 0.2s;
            flex-shrink: 0;
        }
        
        .modal-resizer:hover,
        .modal-resizer.active {
            background: var(--accent);
        }
        
        .modal-right {
            width: {{ modal_right_width_default }}px;
            flex-shrink: 0;
            padding: 24px;
            display: flex;
            flex-direction: column;
            min-height: 0;
            min-width: {{ modal_right_width_min }}px;
            max-width: min({{ modal_right_width_max }}px, calc(100% - 306px));
        }
        
        .modal-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 20px;
            flex-shrink: 0;
        }
        
        .modal-title { font-size: 24px; font-weight: 700; }
        .modal-title span { color: var(--accent); }
        
        .close-btn {
            width: 40px; height: 40px;
            border-radius: 50%;
            background: var(--bg-card);
            border: 1px solid var(--border);
            color: var(--text-secondary);
            font-size: 20px;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            transition: all 0.2s;
        }
        
        .close-btn:hover {
            background: var(--accent);
            color: var(--bg-primary);
            border-color: var(--accent);
        }
        
        .modal-video-container {
            flex: 1;
            background: var(--bg-primary);
            border-radius: 12px;
            display: flex;
            align-items: center;
            justify-content: center;
            overflow: hidden;
            position: relative;
            min-height: 0;
        }
        
        .modal-video-container video {
            max-width: 100%;
            max-height: 100%;
            object-fit: contain;
            border-radius: 8px;
        }
        
        .loading-overlay {
            position: absolute;
            top: 0; left: 0;
            width: 100%; height: 100%;
            background: var(--bg-primary);
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            z-index: 10;
        }
        
        .loading-overlay.hidden { display: none; }
        
        .loading-spinner {
            width: 48px; height: 48px;
            border: 3px solid var(--border);
            border-top-color: var(--accent);
            border-radius: 50%;
            animation: spin 1s linear infinite;
        }
        
        @keyframes spin { to { transform: rotate(360deg); } }
        
        .loading-text { margin-top: 16px; color: var(--text-secondary); font-size: 14px; }
        
        /* 分析面板 */
        .analysis-panel {
            flex: 1;
            display: flex;
            flex-direction: column;
            overflow-y: auto;
            min-height: 0;
            overscroll-behavior-y: contain;
        }

        .analysis-panel > * { flex-shrink: 0; }
        
        .analysis-placeholder {
            flex: 1;
            background: var(--bg-card);
            border-radius: 12px;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            border: 2px dashed var(--border);
        }
        
        .placeholder-icon { font-size: 48px; margin-bottom: 16px; opacity: 0.3; }
        .placeholder-text { font-size: 14px; color: var(--text-secondary); text-align: center; line-height: 1.6; }
        
        /* 分析按钮 */
        .analyze-btn {
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 16px;
            padding: 40px 60px;
            background: var(--bg-card);
            border: 2px solid var(--border);
            border-radius: 20px;
            cursor: pointer;
            transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
            position: relative;
            overflow: hidden;
        }
        
        .analyze-btn::before {
            content: '';
            position: absolute;
            inset: 0;
            background: linear-gradient(135deg, rgba(0, 212, 170, 0.1), rgba(0, 212, 170, 0.05));
            opacity: 0;
            transition: opacity 0.4s;
        }
        
        .analyze-btn:hover {
            border-color: var(--accent);
            transform: translateY(-6px);
            box-shadow: 0 20px 60px rgba(0, 212, 170, 0.25);
        }
        
        .analyze-btn:hover::before {
            opacity: 1;
        }
        
        .analyze-btn:hover .analyze-btn-circle {
            background: var(--accent);
            transform: scale(1.1);
        }
        
        .analyze-btn:hover .analyze-btn-icon {
            color: var(--bg-primary);
        }
        
        .analyze-btn:active {
            transform: translateY(-3px);
        }
        
        .analyze-btn-circle {
            width: 72px;
            height: 72px;
            border-radius: 50%;
            background: var(--bg-elevated);
            border: 2px solid var(--border);
            display: flex;
            align-items: center;
            justify-content: center;
            transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
        }
        
        .analyze-btn-icon {
            width: 32px;
            height: 32px;
            color: var(--accent);
            transition: color 0.4s;
        }
        
        .analyze-btn-text {
            font-size: 20px;
            font-weight: 700;
            color: var(--text-primary);
            letter-spacing: 1px;
        }
        
        .analyze-btn-sub {
            font-size: 12px;
            color: var(--text-muted);
            letter-spacing: 0.5px;
            text-transform: uppercase;
        }
        
        /* 统计卡片 */
        .stats-cards {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 12px;
            margin-bottom: 16px;
            flex-shrink: 0;
        }
        
        .stat-card {
            background: var(--bg-card);
            border-radius: 12px;
            padding: 14px 12px;
            text-align: center;
            border: 1px solid var(--border);
            cursor: pointer;
            transition: all 0.2s;
            position: relative;
        }
        
        .stat-card:hover {
            border-color: var(--accent);
            box-shadow: 0 0 20px var(--accent-glow);
        }
        
        .stat-value {
            font-size: 26px;
            font-weight: 700;
            font-family: 'JetBrains Mono', monospace;
            color: var(--accent);
            line-height: 1.2;
        }
        
        .stat-value.grade { font-size: 28px; }
        .stat-value.grade-a { color: #22c55e; }
        .stat-value.grade-b { color: #84cc16; }
        .stat-value.grade-c { color: #eab308; }
        .stat-value.grade-d { color: #f97316; }
        
        .stat-label {
            font-size: 12px;
            color: var(--text-secondary);
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-top: 6px;
            font-weight: 500;
        }
        
        /* 统计卡片悬浮提示 - 向下弹出 */
        .stat-tooltip {
            position: absolute;
            top: calc(100% + 12px);
            left: 50%;
            transform: translateX(-50%);
            background: #1e1e2a;
            border: 2px solid var(--accent);
            border-radius: 12px;
            padding: 14px 18px;
            font-size: 14px;
            white-space: nowrap;
            opacity: 0;
            visibility: hidden;
            transition: all 0.25s ease;
            z-index: 9999;
            box-shadow: 0 12px 40px rgba(0, 0, 0, 0.6), 0 0 20px rgba(0, 212, 170, 0.3);
            pointer-events: none;
        }
        
        .stat-tooltip::before {
            content: '';
            position: absolute;
            bottom: 100%;
            left: 50%;
            transform: translateX(-50%);
            border: 10px solid transparent;
            border-bottom-color: var(--accent);
        }
        
        .stat-card:hover .stat-tooltip {
            opacity: 1;
            visibility: visible;
            transform: translateX(-50%) translateY(4px);
        }
        
        .tooltip-highlight {
            color: var(--accent);
            font-weight: 700;
            font-size: 22px;
            display: block;
            text-align: center;
        }
        
        .tooltip-desc {
            color: var(--text-secondary);
            font-size: 11px;
            margin-top: 6px;
            text-align: center;
        }
        
        /* 图表区域 - 两行布局 */
        .charts-section {
            display: flex;
            flex-direction: column;
            gap: 12px;
            margin-bottom: 16px;
            flex-shrink: 0;
        }
        
        .chart-container {
            background: var(--bg-card);
            border-radius: 12px;
            padding: 16px;
            border: 1px solid var(--border);
            position: relative;
        }
        
        .pie-container {
            width: 100%;
            padding-bottom: 5px;
        }
        
        .line-container {
            width: 100%;
        }
        
        .chart-title {
            font-size: 13px;
            color: var(--text-primary);
            font-weight: 600;
            margin-bottom: 0px;
        }
        
        /* 饼图 */
        .pie-chart-canvas {
            width: 160px;
            height: 160px;
            cursor: pointer;
        }
        
        .pie-chart-wrapper {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: flex-start;
            gap: 30px;
            padding: 0;
            padding-bottom: 0px;    
            margin-top: 8px;
        }
        
        /* 饼图悬浮提示 */
        .pie-tooltip {
            position: absolute;
            background: var(--bg-elevated);
            border: 1px solid var(--border-light);
            border-radius: 8px;
            padding: 10px 14px;
            font-size: 12px;
            white-space: nowrap;
            opacity: 0;
            visibility: hidden;
            transition: all 0.15s;
            z-index: 100;
            box-shadow: 0 8px 24px rgba(0,0,0,0.4);
            pointer-events: none;
        }
        
        .pie-tooltip.visible {
            opacity: 1;
            visibility: visible;
        }
        
        .pie-tooltip-icon { font-size: 16px; margin-right: 6px; }
        .pie-tooltip-name { font-weight: 600; color: var(--text-primary); }
        .pie-tooltip-value { color: var(--accent); font-weight: 700; margin-left: 8px; }
        .pie-tooltip-time { color: var(--text-secondary); font-size: 11px; margin-top: 4px; }
        
        /* 饼图图例 - 左侧2x2布局 */
        .pie-legend {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 24px 24px;
            flex-shrink: 0;
        }
        
        .pie-legend-item {
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 13px;
            color: var(--text-secondary);
            white-space: nowrap;
        }
        
        .pie-legend-dot {
            width: 14px;
            height: 14px;
            border-radius: 50%;
            flex-shrink: 0;
        }
        
        .pie-legend-percent {
            color: var(--accent);
            font-weight: 700;
            font-size: 15px;
            margin-left: 2px;
        }
        .pie-tooltip-value { color: var(--accent); font-weight: 700; margin-left: 8px; }
        .pie-tooltip-time { color: var(--text-secondary); font-size: 11px; margin-top: 4px; }
        
        /* 折线图 */
        .line-chart {
            height: 200px;
            position: relative;
        }
        
        .line-chart canvas {
            width: 100%;
            height: 100%;
            cursor: crosshair;
        }
        
        /* 折线图悬浮提示 */
        .line-tooltip {
            position: absolute;
            background: var(--bg-elevated);
            border: 1px solid var(--accent);
            border-radius: 8px;
            padding: 10px 14px;
            font-size: 12px;
            white-space: nowrap;
            opacity: 0;
            visibility: hidden;
            transition: opacity 0.15s;
            z-index: 100;
            box-shadow: 0 8px 24px rgba(0, 212, 170, 0.2);
            pointer-events: none;
            max-width: 250px;
        }
        
        .line-tooltip.visible {
            opacity: 1;
            visibility: visible;
        }
        
        .line-tooltip-time {
            font-family: 'JetBrains Mono', monospace;
            color: var(--accent);
            font-weight: 600;
            font-size: 14px;
        }
        
        .line-tooltip-intensity {
            display: flex;
            align-items: center;
            gap: 6px;
            margin: 6px 0;
        }
        
        .line-tooltip-badge {
            width: 20px; height: 20px;
            border-radius: 4px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 11px;
            font-weight: 700;
            color: white;
        }
        
        .line-tooltip-activity {
            color: var(--text-primary);
            font-size: 11px;
            line-height: 1.4;
            white-space: normal;
        }
        
        .line-tooltip-hint {
            color: var(--text-muted);
            font-size: 10px;
            margin-top: 6px;
            border-top: 1px solid var(--border);
            padding-top: 6px;
        }
        
        /* 时间线 */
        .section-label {
            font-size: 13px;
            color: var(--text-primary);
            font-weight: 600;
            margin-bottom: 12px;
            flex-shrink: 0;
        }
        
        .timeline-card {
            background: var(--bg-card);
            border-radius: 8px;
            padding: 12px;
            margin-bottom: 8px;
            border: 1px solid var(--border);
            cursor: pointer;
            transition: all 0.2s;
            position: relative;
            overflow: hidden;
        }
        
        .timeline-card:hover {
            border-color: var(--accent);
            transform: translateX(4px);
        }
        
        .timeline-card::before {
            content: '';
            position: absolute;
            left: 0; top: 0; bottom: 0;
            width: 3px;
        }
        
        .timeline-card.cat-exercise::before { background: var(--cat-exercise); }
        .timeline-card.cat-social::before { background: var(--cat-social); }
        .timeline-card.cat-rest::before { background: var(--cat-rest); }
        .timeline-card.cat-transition::before { background: var(--cat-transition); }
        
        .timeline-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 6px;
        }
        
        .timeline-time {
            display: flex;
            align-items: center;
            gap: 6px;
        }
        
        .timeline-icon { font-size: 14px; }
        
        .timeline-range {
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            color: var(--text-secondary);
        }
        
        .timeline-duration {
            font-size: 10px;
            color: var(--text-muted);
            background: var(--bg-elevated);
            padding: 2px 6px;
            border-radius: 4px;
        }
        
        .intensity-badge {
            width: 22px; height: 22px;
            border-radius: 5px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 11px;
            font-weight: 700;
            font-family: 'JetBrains Mono', monospace;
            color: white;
        }
        
        .timeline-activity {
            font-size: 12px;
            color: var(--text-primary);
            line-height: 1.4;
            margin-bottom: 6px;
        }
        
        .timeline-tags {
            display: flex;
            flex-wrap: wrap;
            gap: 4px;
        }
        
        .tag {
            font-size: 9px;
            padding: 2px 6px;
            background: var(--bg-elevated);
            border-radius: 3px;
            color: var(--text-muted);
        }
        
        /* 徽章 */
        .badges-section {
            margin-top: 12px;
            padding-top: 12px;
            border-top: 1px solid var(--border);
            flex-shrink: 0;
        }
        
        .badges-container {
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
        }
        
        .badge {
            display: flex;
            align-items: center;
            gap: 5px;
            padding: 6px 10px;
            background: var(--bg-card);
            border-radius: 16px;
            border: 1px solid var(--border);
            font-size: 11px;
            cursor: pointer;
            transition: all 0.2s;
            position: relative;
        }
        
        .badge:hover {
            transform: scale(1.05);
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3);
        }
        
        .badge-tooltip {
            position: absolute;
            bottom: calc(100% + 8px);
            left: 50%;
            transform: translateX(-50%) scale(0.9);
            background: var(--bg-elevated);
            border: 1px solid var(--border-light);
            border-radius: 8px;
            padding: 10px 14px;
            font-size: 12px;
            white-space: nowrap;
            opacity: 0;
            visibility: hidden;
            transition: all 0.2s ease;
            z-index: 200;
            box-shadow: 0 8px 24px rgba(0,0,0,0.4);
            pointer-events: none;
        }
        
        .badge-tooltip::after {
            content: '';
            position: absolute;
            top: 100%;
            left: 50%;
            transform: translateX(-50%);
            border: 6px solid transparent;
            border-top-color: var(--border-light);
        }
        
        .badge:hover .badge-tooltip {
            opacity: 1;
            visibility: visible;
            transform: translateX(-50%) scale(1);
        }
        
        .badge-icon { font-size: 14px; }
        .badge-name { color: var(--text-primary); font-weight: 500; }
        
        /* 强度颜色 */
        .int-1 { background: #3b82f6; }
        .int-2 { background: #06b6d4; }
        .int-3 { background: #10b981; }
        .int-4 { background: #22c55e; }
        .int-5 { background: #84cc16; }
        .int-6 { background: #eab308; }
        .int-7 { background: #f59e0b; }
        .int-8 { background: #f97316; }
        .int-9 { background: #ef4444; }
        .int-10 { background: #dc2626; }
        
        @media (max-width: 720px) {
            .container, .modal { flex-direction: column; }
            .video-panel, .cards-panel, .modal-left, .modal-right { padding: 12px; }
            .cards-panel { width: auto; flex: 0 0 32%; min-height: 0; }
            .modal-left { flex: 0 0 35%; min-width: 0; min-height: 0; }
            .modal-right { flex: 1; min-width: 0; max-width: none; width: auto !important; }
            .modal-resizer { display: none; }
            .pie-legend { gap: 12px; }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="video-panel">
            <div class="panel-header">
                <div class="panel-title">Detection Video</div>
            </div>
            <div class="video-container">
                <div class="video-loading" id="videoLoading">
                    <div class="loading-spinner"></div>
                    <span>Loading Video...</span>
                </div>
                <video id="mainVideo" controls preload="metadata">
                    <source src="/video" type="video/mp4">
                </video>
                <div class="region-box" id="regionBox" title="Drag to move region" hidden></div>
                <div class="region-drawing-layer" id="regionDrawingLayer" hidden></div>
                <div class="event-highlight" id="eventHighlight" hidden><span></span></div>
            </div>
            <div class="event-panel">
                <div class="analysis-tools">
                    <section class="analysis-tool analysis-tool-region" aria-labelledby="regionTitle">
                        <h2 class="panel-title" id="regionTitle">Region Analysis</h2>
                        <div class="event-controls">
                            <button type="button" id="drawRegion" disabled>Draw region</button>
                            <button type="button" id="deleteRegion" disabled>Delete region</button>
                        </div>
                        <div class="event-controls">
                            <button type="button" id="regionDuration">Who stayed longest?</button>
                            <button type="button" id="regionCrossings">Show entries and exits</button>
                        </div>
                        <p class="stats" id="regionStatus" role="status"></p>
                    </section>
                    <section class="analysis-tool" aria-labelledby="timelineSearchTitle">
                        <h2 class="panel-title" id="timelineSearchTitle">Timeline Event Search</h2>
                        <div class="event-controls">
                            <label>Event <select id="eventTag" {% if not event_tags %}disabled{% endif %}>
                                {% for tag in event_tags %}
                                <option value="{{ tag }}">{{ tag }}</option>
                                {% endfor %}
                            </select></label>
                            <label>View <select id="eventMode">
                                <option value="duration">Total duration</option>
                                <option value="moments">Event times</option>
                                <option value="count">Event count</option>
                            </select></label>
                            <button type="button" id="searchTimeline" {% if not event_tags %}disabled{% endif %}>Search timeline</button>
                            <button type="button" id="showEventStatistics" {% if not event_tags %}disabled{% endif %}>Show event statistics</button>
                        </div>
                    </section>
                </div>
                <section class="event-output" id="eventOutput" aria-labelledby="eventTitle">
                    <div class="event-output-header">
                        <h2 class="panel-title" id="eventTitle">Timeline Event Results</h2>
                        <label id="eventTargetFilter">Target <select id="eventTarget">
                            <option value="">All</option>
                            {% for object_id in event_targets %}
                            <option value="{{ object_id }}">#{{ object_id }}</option>
                            {% endfor %}
                        </select></label>
                    </div>
                    <p class="stats" id="eventStatus" role="status"></p>
                    <div class="event-results" id="eventResults"></div>
                    <details class="analysis-log stats" id="analysisLog" hidden>
                        <summary>Analysis log</summary>
                        <ul id="analysisLogEntries"></ul>
                    </details>
                </section>
            </div>
        </div>
        
        <div class="cards-panel">
            <div class="panel-header">
                <div class="panel-title">Tracked Objects</div>
                <div class="stats">Total {{ num_objects }}</div>
            </div>
            <div class="cards-scroll">
                <div class="cards-grid" id="cardsGrid"></div>
            </div>
        </div>
    </div>
    
    <div class="modal-overlay" id="modalOverlay">
        <div class="modal">
            <div class="modal-left">
                <div class="modal-header">
                    <div class="modal-title">Object <span id="modalObjectId">0</span></div>
                    <button class="close-btn" onclick="closeModal()">✕</button>
                </div>
                <div class="modal-video-container">
                    <div class="loading-overlay" id="loadingOverlay">
                        <div class="loading-spinner"></div>
                        <div class="loading-text">Loading</div>
                    </div>
                    <video id="modalVideo" controls loop preload="metadata"></video>
                </div>
            </div>
            <div class="modal-resizer" id="modalResizer"></div>
            <div class="modal-right" id="modalRight">
                <div class="modal-header">
                    <div class="modal-title">Behavior Analysis</div>
                </div>
                <div class="analysis-panel" id="analysisPanel" tabindex="0" role="region" aria-label="Behavior Analysis"></div>
            </div>
        </div>
    </div>
    
    <script>
        const objectData = {{ object_data | safe }};
        const dataVersion = '{{ data_version }}';
        const badgeDefinitions = {{ badge_definitions | safe }};
        const categoryDefinitions = {{ category_definitions | safe }};
        
        let currentObjectId = null;
        let analysisCache = {};
        let globalStats = null;
        let currentTimeline = null;  // 当前显示的时间线数据
        
        // 加载全局统计
        fetch('/global_stats').then(r => r.json()).then(data => {
            globalStats = data;
        });
        
        const mainVideo = document.getElementById('mainVideo');
        const eventTag = document.getElementById('eventTag');
        const eventTarget = document.getElementById('eventTarget');
        const eventMode = document.getElementById('eventMode');
        const eventStatus = document.getElementById('eventStatus');
        const eventResults = document.getElementById('eventResults');
        const analysisLog = document.getElementById('analysisLog');
        const analysisLogEntries = document.getElementById('analysisLogEntries');
        const eventHighlight = document.getElementById('eventHighlight');
        let currentRequest;
        let replaySelection;

        function videoGeometry() {
            if (!mainVideo.videoWidth) return null;
            const video = mainVideo.getBoundingClientRect();
            const container = mainVideo.parentElement.getBoundingClientRect();
            const scale = Math.min(video.width / mainVideo.videoWidth,
                                   video.height / mainVideo.videoHeight);
            if (!(scale > 0)) return null;
            const left = video.left + (video.width - mainVideo.videoWidth * scale) / 2;
            const top = video.top + (video.height - mainVideo.videoHeight * scale) / 2;
            return {left, top, x: left - container.left, y: top - container.top, scale};
        }

        function drawEventHighlight() {
            eventHighlight.hidden = true;
            if (!replaySelection || mainVideo.seeking || !mainVideo.videoWidth) return;
            const { event, fps } = replaySelection;
            if (Math.floor(mainVideo.currentTime * fps) !== Math.floor(event.replay_time * fps)) return;
            const geometry = videoGeometry();
            if (!geometry) return;
            const { x, y, scale } = geometry;
            const [x1, y1, x2, y2] = event.bbox;
            eventHighlight.style.left = x + x1 * scale + 'px';
            eventHighlight.style.top = y + y1 * scale + 'px';
            eventHighlight.style.width = (x2 - x1) * scale + 'px';
            eventHighlight.style.height = (y2 - y1) * scale + 'px';
            eventHighlight.firstElementChild.textContent = '#' + event.object_id;
            eventHighlight.hidden = false;
        }

        for (const name of ['seeking', 'seeked', 'timeupdate']) {
            mainVideo.addEventListener(name, drawEventHighlight);
        }
        const eventVideoResize = new ResizeObserver(() => {
            drawEventHighlight();
            drawRegionBox();
        });
        eventVideoResize.observe(mainVideo);
        eventVideoResize.observe(mainVideo.parentElement);

        function replayEvent(event, fps) {
            const selection = { event, fps };
            replaySelection = selection;
            const seek = () => {
                if (selection !== replaySelection) return;
                mainVideo.pause();
                mainVideo.scrollIntoView({block: 'nearest'});
                mainVideo.currentTime = event.replay_time;
                drawEventHighlight();
            };
            if (mainVideo.readyState) seek();
            else if (!mainVideo.error) mainVideo.addEventListener('loadedmetadata', seek, { once: true });
        }

        function renderBehaviorContext(behavior) {
            const context = document.createElement('div');
            context.className = 'behavior-context';
            const messages = {
                missing: 'No behavior analysis available',
                invalid: 'Behavior analysis could not be read',
                unknown: 'Behavior marked as unknown',
                uncovered: 'Outside the analyzed timeline',
            };
            const label = behavior.status === 'matched'
                ? behavior.tags.join(' · ') || 'Show description'
                : messages[behavior.status];
            if (typeof behavior.activity === 'string' && behavior.activity.trim()) {
                const details = document.createElement('details');
                const summary = document.createElement('summary');
                summary.textContent = label;
                const description = document.createElement('p');
                description.textContent = behavior.activity;
                details.append(summary, description);
                context.append(details);
            } else {
                context.textContent = label;
            }
            return context;
        }

        function renderEvent(event, fps) {
            const hit = document.createElement('div');
            hit.className = 'event-hit';
            const button = document.createElement('button');
            if (event.source === 'region') {
                const name = {enter: 'Entry', exit: 'Exit', dwell: 'Stay'}[event.tag];
                const time = event.tag === 'dwell'
                    ? event.start_sec.toFixed(2) + '–' + event.end_sec.toFixed(2) + ' s'
                    : event.start_sec.toFixed(2) + ' s';
                button.textContent = name + ' · #' + event.object_id + ' · ' + time;
                if (event.tag === 'dwell') button.textContent += ' · ' + ((event.end_sec - event.start_sec).toFixed(2)) + ' s inside';
            } else {
                button.textContent = '#' + event.object_id + ' · ' + event.start_sec.toFixed(2)
                    + '–' + event.end_sec.toFixed(2) + ' s · Replay';
            }
            button.addEventListener('click', () => replayEvent(event, fps));
            hit.append(button);
            if (event.tag === 'dwell' && event.source === 'region') {
                const boundaries = {
                    observation_start: 'Already inside at first observation',
                    tracking_resumed: 'Inside when tracking resumed',
                    observation_end: 'Still inside at end of observation',
                    tracking_gap: 'Tracking lost while inside',
                };
                const notes = [boundaries[event.start_reason], boundaries[event.end_reason]].filter(Boolean);
                if (notes.length) {
                    const description = document.createElement('p');
                    description.textContent = notes.join(' · ');
                    hit.append(description);
                }
            }
            if (event.behavior_segments?.length) {
                const list = document.createElement('div');
                list.className = 'region-behavior-list';
                const title = document.createElement('p');
                title.textContent = 'Behavior Inside the Region';
                list.append(title);
                for (const segment of event.behavior_segments) {
                    const row = document.createElement('div');
                    row.className = 'region-behavior-row';
                    const replay = document.createElement('button');
                    replay.type = 'button';
                    replay.textContent = segment.start_sec.toFixed(2) + '–' + segment.end_sec.toFixed(2)
                        + ' s · Time inside ' + segment.duration_sec.toFixed(2) + ' s · Replay';
                    replay.addEventListener('click', () => replayEvent(segment, fps));
                    row.append(replay, renderBehaviorContext(segment));
                    list.append(row);
                }
                hit.append(list);
            }
            for (const source of event.sources) {
                const description = document.createElement('p');
                description.textContent = source.activity;
                hit.append(description);
            }
            return hit;
        }

        function showAnalysisLog(data, analyzedCount) {
            const targets = Object.entries(data.targets);
            const lines = [analyzedCount + '/' + targets.length + ' targets analyzed'];
            if (data.mode === 'count') {
                lines.push(data.rows.length + '/' + targets.length + ' targets with observable behavior');
            }
            for (const [id, target] of targets) {
                if (target.status !== 'analyzed') {
                    lines.push('#' + id + ' · ' + (target.reason || 'Some periods are unknown'));
                }
            }
            for (const line of lines) {
                const entry = document.createElement('li');
                entry.textContent = line;
                analysisLogEntries.append(entry);
            }
            analysisLog.hidden = false;
        }

        async function refreshEvents() {
            currentRequest?.abort();
            const controller = new AbortController();
            currentRequest = controller;
            const params = regionQuery
                ? new URLSearchParams({ source: 'region', ...regionQuery })
                : new URLSearchParams({ tag: eventTag.value, mode: eventMode.value });
            const showingStatistics = !regionQuery && eventMode.value === 'count';
            document.getElementById('eventTargetFilter').hidden = showingStatistics;
            if (eventTarget.value && !showingStatistics) params.set('object_id', eventTarget.value);
            document.getElementById('eventOutput').dataset.source = regionQuery ? 'region' : 'behavior';
            document.getElementById('eventTitle').textContent = showingStatistics ? 'Timeline Event Statistics'
                : regionQuery ? 'Region Analysis Results' : 'Timeline Event Results';
            eventStatus.textContent = 'Searching…';
            eventResults.replaceChildren();
            analysisLog.open = false;
            analysisLog.hidden = true;
            analysisLogEntries.replaceChildren();
            try {
                const response = await fetch('/events?' + params, { signal: controller.signal });
                const data = await response.json();
                if (controller.signal.aborted) return;
                if (!response.ok) throw new Error(data.error || 'Search failed');
                if (data.source === 'region') {
                    renderRegionResults(data);
                    return;
                }
                const analyzedCount = Object.values(data.targets)
                    .filter(target => ['analyzed', 'partial'].includes(target.status)).length;
                showAnalysisLog(data, analyzedCount);
                if (data.mode === 'count') {
                    renderEventStatistics(data);
                    return;
                }
                let message = '';
                if (!data.label) message = 'No searchable event tags in this run';
                else if (!analyzedCount) message = 'No analyzed targets for this query.';
                else if (!data.rows.length) message = 'No ' + data.label + ' events found in the analyzed targets';
                eventStatus.textContent = message;
                for (const row of data.rows) {
                    if (data.mode === 'moments') {
                        eventResults.append(renderEvent(row, data.panorama_fps));
                        continue;
                    }
                    const details = document.createElement('details');
                    const heading = document.createElement('summary');
                    heading.textContent = 'Rank ' + row.rank + ' · #' + row.object_id
                        + ' · ' + row.duration_sec.toFixed(2) + ' s';
                    details.append(heading, ...row.events.map(event => renderEvent(event, data.panorama_fps)));
                    eventResults.append(details);
                }
            } catch (error) {
                if (!controller.signal.aborted) eventStatus.textContent = error.message;
            }
        }

        function searchTimeline() {
            regionQuery = null;
            refreshEvents();
        }

        for (const control of [eventTag, eventMode]) {
            control.addEventListener('change', searchTimeline);
        }
        document.getElementById('searchTimeline').addEventListener('click', searchTimeline);
        document.getElementById('showEventStatistics').addEventListener('click', () => {
            eventMode.value = 'count';
            searchTimeline();
        });
        eventTarget.addEventListener('change', refreshEvents);
        const regionBox = document.getElementById('regionBox');
        const drawingLayer = document.getElementById('regionDrawingLayer');
        const drawButton = document.getElementById('drawRegion');
        const deleteButton = document.getElementById('deleteRegion');
        const regionStatus = document.getElementById('regionStatus');
        let savedRegion = null;
        let regionQuery = null;
        let draftRegion = null;
        let regionGesture = null;
        let savingRegion = false;

        function drawRegionBox() {
            const region = draftRegion || savedRegion;
            const geometry = videoGeometry();
            regionBox.hidden = !region || !geometry;
            if (regionBox.hidden) return;
            const { x, y, scale } = geometry;
            regionBox.style.left = x + region.left * scale + 'px';
            regionBox.style.top = y + region.top * scale + 'px';
            regionBox.style.width = (region.right - region.left) * scale + 'px';
            regionBox.style.height = (region.bottom - region.top) * scale + 'px';
        }

        function createResultsTable(title, columns) {
            const table = document.createElement('table');
            table.className = 'region-table';
            table.createCaption().textContent = title;
            const header = table.createTHead().insertRow();
            for (const column of columns) {
                const cell = document.createElement('th');
                cell.scope = 'col';
                cell.textContent = column;
                header.append(cell);
            }
            eventResults.append(table);
            return table.createTBody();
        }

        function renderEventStatistics(data) {
            const {rows, label} = data;
            eventStatus.textContent = !label ? 'No searchable event tags in this run'
                : rows.length ? '' : 'No targets with observable behavior.';
            if (!rows.length) return;

            const extremes = document.createElement('div');
            extremes.className = 'event-extremes';
            for (const [heading, count] of [
                ['Most ' + label + ' events', rows[0].event_count],
                ['Fewest ' + label + ' events', rows[rows.length - 1].event_count],
            ]) {
                const card = document.createElement('div');
                card.className = 'event-extreme';
                const title = document.createElement('span');
                title.className = 'stats';
                title.textContent = heading;
                const targets = document.createElement('strong');
                targets.textContent = rows.filter(row => row.event_count === count)
                    .map(row => '#' + row.object_id).join(', ');
                const value = document.createElement('span');
                value.textContent = (count || 'No') + ' ' + label + (count === 1 ? ' event' : ' events');
                card.append(title, targets, value);
                extremes.append(card);
            }
            eventResults.append(extremes);

            const table = createResultsTable('Event Count Ranking', ['Rank', 'Target', label + ' events', 'Details']);
            for (const row of rows) {
                const entry = table.insertRow();
                entry.insertCell().textContent = row.rank;
                entry.insertCell().textContent = '#' + row.object_id;
                entry.insertCell().textContent = row.event_count;

                const toggle = document.createElement('button');
                toggle.type = 'button';
                toggle.textContent = 'View events';
                toggle.setAttribute('aria-label', 'View ' + label + ' events for #' + row.object_id);
                toggle.setAttribute('aria-expanded', 'false');
                const detailId = 'rank-events-' + row.object_id;
                toggle.setAttribute('aria-controls', detailId);
                entry.insertCell().append(toggle);

                const detail = table.insertRow();
                detail.id = detailId;
                detail.hidden = true;
                const cell = detail.insertCell();
                cell.colSpan = entry.cells.length;
                const toggleDetails = () => {
                    detail.hidden = !detail.hidden;
                    toggle.setAttribute('aria-expanded', String(!detail.hidden));
                    const action = detail.hidden ? 'View' : 'Hide';
                    toggle.textContent = action + ' events';
                    toggle.setAttribute('aria-label', action + ' ' + label + ' events for #' + row.object_id);
                    if (!detail.hidden && !cell.hasChildNodes()) {
                        if (row.events.length) {
                            for (const event of row.events) {
                                cell.append(renderEvent(event, data.panorama_fps));
                            }
                        } else {
                            cell.textContent = 'No ' + label + ' events for this target.';
                        }
                    }
                };
                toggle.addEventListener('click', toggleDetails);
            }
        }

        function renderCrossingTables(data) {
            const summary = createResultsTable('Crossings by Target', ['Target', 'Entries', 'Exits']);
            const targets = Object.entries(data.targets).sort(([a], [b]) => Number(a) - Number(b));
            for (const [id, target] of targets) {
                const row = summary.insertRow();
                row.insertCell().textContent = '#' + id;
                row.insertCell().textContent = target.enter_count;
                row.insertCell().textContent = target.exit_count;
            }

            if (!data.rows.length) return;
            const crossings = createResultsTable('Entry and Exit Details', ['Target', 'Action', 'Source Frame', 'Time / Replay', 'Behavior at Crossing']);
            for (const event of data.rows) {
                const row = crossings.insertRow();
                row.insertCell().textContent = '#' + event.object_id;
                const action = row.insertCell();
                action.textContent = event.tag === 'enter' ? 'Entry' : 'Exit';
                action.className = 'region-' + event.tag;
                row.insertCell().textContent = event.start_frame;
                const replay = document.createElement('button');
                replay.type = 'button';
                replay.textContent = event.start_sec.toFixed(2) + ' s';
                replay.setAttribute('aria-label', 'Replay #' + event.object_id + ' ' + action.textContent
                    + ', source frame ' + event.start_frame);
                replay.addEventListener('click', () => replayEvent(event, data.panorama_fps));
                row.insertCell().append(replay);
                row.insertCell().append(renderBehaviorContext(event.behavior));
            }
        }

        function renderRegionResults(data) {
            if (!data.region) {
                eventStatus.textContent = 'Draw a region first.';
                return;
            }
            if (regionQuery.tag === 'crossings') {
                eventStatus.textContent = data.rows.length
                    ? data.rows.length + (data.rows.length === 1 ? ' observed crossing' : ' observed crossings')
                    : 'No entries or exits observed.';
                renderCrossingTables(data);
                return;
            }
            eventStatus.textContent = data.rows.length ? data.label : 'No matching region events.';
            for (const row of data.rows) {
                if (data.mode === 'moments') {
                    eventResults.append(renderEvent(row, data.panorama_fps));
                    continue;
                }
                const details = document.createElement('details');
                const heading = document.createElement('summary');
                const target = data.targets[row.object_id];
                heading.textContent = '#' + row.object_id + ' · Rank ' + row.rank
                    + ' · ' + row.duration_sec.toFixed(2) + ' s'
                    + ' · ' + target.enter_count + ' entries · ' + target.exit_count + ' exits';
                details.append(heading, ...row.events.map(event => renderEvent(event, data.panorama_fps)));
                eventResults.append(details);
            }
        }

        function queryRegion(tag, mode) {
            regionQuery = {tag, mode};
            refreshEvents();
        }

        async function requestRegion(options) {
            const response = await fetch('/region', options);
            const data = await response.json();
            if (!response.ok || data.error) throw new Error(data.error || 'Could not load the region.');
            return data.region;
        }

        function finishDrawing() {
            const gesture = regionGesture;
            regionGesture = null;
            if (gesture?.element.hasPointerCapture(gesture.id)) {
                gesture.element.releasePointerCapture(gesture.id);
            }
            draftRegion = null;
            regionBox.removeAttribute('data-dragging');
            drawingLayer.hidden = true;
            drawButton.textContent = savedRegion ? 'Redraw region' : 'Draw region';
            regionStatus.textContent = '';
            drawRegionBox();
        }

        drawButton.addEventListener('click', () => {
            if (savingRegion) return;
            if (!drawingLayer.hidden) {
                finishDrawing();
                return;
            }
            mainVideo.pause();
            drawingLayer.hidden = false;
            drawButton.textContent = 'Cancel drawing';
            regionStatus.textContent = 'Drag from one corner to the opposite corner.';
            mainVideo.scrollIntoView({block: 'nearest'});
        });

        function originalPoint(event) {
            const geometry = videoGeometry();
            if (!geometry) return null;
            return {
                x: (event.clientX - geometry.left) / geometry.scale,
                y: (event.clientY - geometry.top) / geometry.scale,
            };
        }

        function clamp(value, min, max) {
            return Math.max(min, Math.min(value, max));
        }

        function startRegionGesture(event) {
            if (!event.isPrimary || event.button !== 0 || regionGesture || savingRegion) return;
            const point = originalPoint(event);
            if (!point || point.x < 0 || point.y < 0
                || point.x >= mainVideo.videoWidth || point.y >= mainVideo.videoHeight) return;
            const element = event.currentTarget;
            const moving = element === regionBox;
            regionGesture = {id: event.pointerId, element, point, moving};
            element.setPointerCapture(event.pointerId);
            if (moving) {
                mainVideo.pause();
                regionBox.setAttribute('data-dragging', '');
            }
        }

        function updateRegionGesture(event) {
            const point = originalPoint(event);
            if (!point) return;
            const {point: start, moving} = regionGesture;
            if (moving) {
                const width = savedRegion.right - savedRegion.left;
                const height = savedRegion.bottom - savedRegion.top;
                const left = clamp(savedRegion.left + point.x - start.x, 0,
                                   mainVideo.videoWidth - width);
                const top = clamp(savedRegion.top + point.y - start.y, 0,
                                  mainVideo.videoHeight - height);
                draftRegion = {left, top, right: left + width, bottom: top + height};
            } else {
                const x = clamp(point.x, 0, mainVideo.videoWidth);
                const y = clamp(point.y, 0, mainVideo.videoHeight);
                draftRegion = {left: Math.min(x, start.x), top: Math.min(y, start.y),
                               right: Math.max(x, start.x), bottom: Math.max(y, start.y)};
            }
            drawRegionBox();
        }

        async function saveRegionGesture(event) {
            if (event.pointerId !== regionGesture?.id) return;
            updateRegionGesture(event);
            const region = draftRegion;
            const moving = regionGesture.moving;
            finishDrawing();
            if (!region || region.right - region.left < 1 || region.bottom - region.top < 1) return;
            if (moving && region.left === savedRegion.left && region.top === savedRegion.top) return;
            savingRegion = true;
            draftRegion = region;
            drawRegionBox();
            drawButton.disabled = true;
            deleteButton.disabled = true;
            regionStatus.textContent = 'Saving region…';
            try {
                savedRegion = await requestRegion({
                    method: 'PUT',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify(region),
                });
                regionStatus.textContent = '';
                if (moving && regionQuery) refreshEvents();
                else queryRegion('dwell', 'duration');
            } catch (error) {
                regionStatus.textContent = error.message;
            } finally {
                savingRegion = false;
                draftRegion = null;
                drawButton.disabled = false;
                drawButton.textContent = savedRegion ? 'Redraw region' : 'Draw region';
                deleteButton.disabled = !savedRegion;
                drawRegionBox();
            }
        }

        deleteButton.addEventListener('click', async () => {
            if (!savedRegion || savingRegion) return;
            finishDrawing();
            savingRegion = true;
            drawButton.disabled = true;
            deleteButton.disabled = true;
            regionStatus.textContent = 'Deleting region…';
            try {
                await requestRegion({method: 'DELETE'});
                savedRegion = null;
                if (replaySelection?.event.source === 'region') {
                    replaySelection = null;
                    drawEventHighlight();
                }
                finishDrawing();
                if (regionQuery) refreshEvents();
                regionStatus.textContent = 'Region deleted.';
            } catch (error) {
                regionStatus.textContent = error.message;
            } finally {
                savingRegion = false;
                drawButton.disabled = !mainVideo.videoWidth;
                deleteButton.disabled = !savedRegion;
            }
        });

        for (const element of [drawingLayer, regionBox]) {
            element.addEventListener('pointerdown', startRegionGesture);
            element.addEventListener('pointermove', event => {
                if (event.pointerId === regionGesture?.id) updateRegionGesture(event);
            });
            element.addEventListener('pointerup', saveRegionGesture);
            for (const name of ['pointercancel', 'lostpointercapture']) {
                element.addEventListener(name, event => {
                    if (event.pointerId === regionGesture?.id) finishDrawing();
                });
            }
        }
        document.addEventListener('keydown', event => {
            if (event.key === 'Escape' && (regionGesture || !drawingLayer.hidden)) finishDrawing();
        });
        document.getElementById('regionDuration').addEventListener('click', () => queryRegion('dwell', 'duration'));
        document.getElementById('regionCrossings').addEventListener('click', () => queryRegion('crossings', 'moments'));
        mainVideo.addEventListener('loadedmetadata', drawRegionBox);
        requestRegion().then(region => {
            savedRegion = region;
            deleteButton.disabled = !region;
            drawButton.textContent = region ? 'Redraw region' : 'Draw region';
            drawRegionBox();
        }).catch(error => {
            regionStatus.textContent = error.message;
        }).finally(() => {
            if (mainVideo.videoWidth) drawButton.disabled = false;
            else mainVideo.addEventListener('loadedmetadata', () => { drawButton.disabled = false; }, {once: true});
        });

        refreshEvents();

        const videoLoading = document.getElementById('videoLoading');
        const modalVideo = document.getElementById('modalVideo');
        const loadingOverlay = document.getElementById('loadingOverlay');
        
        mainVideo.addEventListener('canplay', () => videoLoading.classList.add('hidden'));
        mainVideo.addEventListener('waiting', () => videoLoading.classList.remove('hidden'));
        mainVideo.addEventListener('playing', () => videoLoading.classList.add('hidden'));
        
        modalVideo.addEventListener('canplay', () => loadingOverlay.classList.add('hidden'));
        modalVideo.addEventListener('waiting', () => loadingOverlay.classList.remove('hidden'));
        modalVideo.addEventListener('playing', () => loadingOverlay.classList.add('hidden'));
        
        // ========== 可拖动分界线 ==========
        const modalResizer = document.getElementById('modalResizer');
        const modalRight = document.getElementById('modalRight');
        let isResizing = false;
        
        modalResizer.addEventListener('mousedown', (e) => {
            isResizing = true;
            modalResizer.classList.add('active');
            document.body.style.cursor = 'col-resize';
            document.body.style.userSelect = 'none';
        });
        
        document.addEventListener('mousemove', (e) => {
            if (!isResizing) return;
            
            const modal = document.querySelector('.modal');
            const modalRect = modal.getBoundingClientRect();
            const newWidth = modalRect.right - e.clientX;
            
            const minWidth = {{ modal_right_width_min }};
            const maxWidth = {{ modal_right_width_max }};
            
            if (newWidth >= minWidth && newWidth <= maxWidth) {
                modalRight.style.width = newWidth + 'px';
            }
        });
        
        document.addEventListener('mouseup', () => {
            if (isResizing) {
                isResizing = false;
                modalResizer.classList.remove('active');
                document.body.style.cursor = '';
                document.body.style.userSelect = '';
            }
        });
        
        // ========== 工具函数 ==========
        function getPercentile(value, sortedArray) {
            if (!sortedArray || sortedArray.length === 0) return null;
            let count = 0;
            for (let v of sortedArray) {
                if (v < value) count++;
            }
            return Math.round((count / sortedArray.length) * 100);
        }
        
        function getIntensityColor(intensity) {
            const colors = {
                1: '#3b82f6', 2: '#06b6d4', 3: '#10b981', 4: '#22c55e', 5: '#84cc16',
                6: '#eab308', 7: '#f59e0b', 8: '#f97316', 9: '#ef4444', 10: '#dc2626'
            };
            return colors[Math.max(1, Math.min(10, Math.round(intensity)))] || '#3b82f6';
        }
        
        function seekToTime(seconds) {
            if (modalVideo && modalVideo.duration) {
                modalVideo.currentTime = seconds;
                modalVideo.play();
            }
        }
        
        // ========== 渲染函数 ==========
        function renderAnalyzeButton() {
            return `
                <div class="analysis-placeholder">
                    <button class="analyze-btn" onclick="loadAnalysis(currentObjectId)">
                        <div class="analyze-btn-circle">
                            <svg class="analyze-btn-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                                <path d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z"/>
                            </svg>
                        </div>
                        <span class="analyze-btn-text">Analyze</span>
                        <span class="analyze-btn-sub">Behavior Analysis</span>
                    </button>
                </div>
            `;
        }
        
        function renderPlaceholder() {
            return `
                <div class="analysis-placeholder">
                    <div class="placeholder-icon">📊</div>
                    <div class="placeholder-text">
                        No Analysis Data<br><br>
                        Please add<br>
                        <code style="color: var(--accent);">analysis.json</code>
                        to target folder
                    </div>
                </div>
            `;
        }
        
        // 渲染统计卡片
        function renderStatsCards(summary) {
            const avgIntensity = summary.avg_intensity || 0;
            const activeRatio = summary.active_ratio || 0;
            const grade = summary.participation_level || '-';
            
            let gradeClass = '';
            if (grade === 'A') gradeClass = 'grade-a';
            else if (grade === 'B') gradeClass = 'grade-b';
            else if (grade === 'C') gradeClass = 'grade-c';
            else if (grade === 'D') gradeClass = 'grade-d';
            
            let intensityPercentile = null;
            let activePercentile = null;
            let gradePercentile = null;
            if (globalStats && globalStats.intensities && globalStats.intensities.length > 0) {
                intensityPercentile = getPercentile(avgIntensity, globalStats.intensities);
                activePercentile = getPercentile(activeRatio, globalStats.active_ratios);
                // 评级转数字：A=4, B=3, C=2, D=1
                const gradeMap = {'A': 4, 'B': 3, 'C': 2, 'D': 1};
                const gradeNum = gradeMap[grade] || 0;
                if (globalStats.grades && globalStats.grades.length > 0) {
                    gradePercentile = getPercentile(gradeNum, globalStats.grades);
                }
            }
            
            return `
                <div class="stats-cards">
                    <div class="stat-card">
                        <div class="stat-value">${avgIntensity.toFixed(1)}</div>
                        <div class="stat-label">Avg Intensity</div>
                        ${intensityPercentile !== null ? `
                            <div class="stat-tooltip">Top <span class="tooltip-highlight">${intensityPercentile}%</span></div>
                        ` : ''}
                    </div>
                    <div class="stat-card">
                        <div class="stat-value">${Math.round(activeRatio * 100)}%</div>
                        <div class="stat-label">Active Duration</div>
                        ${activePercentile !== null ? `
                            <div class="stat-tooltip">Top <span class="tooltip-highlight">${activePercentile}%</span></div>
                        ` : ''}
                    </div>
                    <div class="stat-card">
                        <div class="stat-value grade ${gradeClass}">${grade}</div>
                        <div class="stat-label">Overall Rating</div>
                        ${gradePercentile !== null ? `
                            <div class="stat-tooltip">Top <span class="tooltip-highlight">${gradePercentile}%</span></div>
                        ` : ''}
                    </div>
                </div>
            `;
        }
        
        // 渲染饼图（Canvas版本，支持交互）
        function renderPieChart(timeline, containerId) {
            const categories = {};
            const catDetails = {};
            
            timeline.forEach(t => {
                const duration = t.end - t.start + 1;
                categories[t.category] = (categories[t.category] || 0) + duration;
                if (!catDetails[t.category]) {
                    catDetails[t.category] = { segments: [], totalDuration: 0 };
                }
                catDetails[t.category].segments.push(t);
                catDetails[t.category].totalDuration += duration;
            });
            
            const total = Object.values(categories).reduce((a, b) => a + b, 0) || 1;
            const catInfo = {
                exercise: { name: 'Exercise', icon: '🏃', color: '#00d4aa' },
                social: { name: 'Social', icon: '💬', color: '#7c3aed' },
                rest: { name: 'Rest', icon: '🧘', color: '#3b82f6' },
                transition: { name: 'Transition', icon: '🚶', color: '#f59e0b' }
            };
            
            // 存储扇区数据供交互使用
            window.pieData = {
                categories, catDetails, total, catInfo,
                sectors: []
            };
            
            setTimeout(() => {
                const canvas = document.getElementById(containerId);
                if (!canvas) return;
                
                const ctx = canvas.getContext('2d');
                const dpr = window.devicePixelRatio || 1;
                
                // 饼图尺寸 210px
                const size = 210;
                canvas.width = size * dpr;
                canvas.height = size * dpr;
                canvas.style.width = size + 'px';
                canvas.style.height = size + 'px';
                ctx.scale(dpr, dpr);
                
                const cx = size / 2, cy = size / 2, radius = size * 0.42, innerRadius = size * 0.22;
                let startAngle = -Math.PI / 2;
                
                window.pieData.sectors = [];
                
                Object.entries(categories).forEach(([cat, duration]) => {
                    const info = catInfo[cat] || { name: cat, icon: '📍', color: '#666' };
                    const percent = duration / total;
                    const endAngle = startAngle + percent * Math.PI * 2;
                    
                    // 存储扇区信息
                    window.pieData.sectors.push({
                        category: cat,
                        startAngle, endAngle,
                        percent, duration,
                        info
                    });
                    
                    // 绘制扇区
                    ctx.beginPath();
                    ctx.arc(cx, cy, radius, startAngle, endAngle);
                    ctx.arc(cx, cy, innerRadius, endAngle, startAngle, true);
                    ctx.closePath();
                    ctx.fillStyle = info.color;
                    ctx.fill();
                    
                    startAngle = endAngle;
                });
                
                // 添加鼠标事件
                canvas.onmousemove = (e) => {
                    const rect = canvas.getBoundingClientRect();
                    const x = e.clientX - rect.left - cx;
                    const y = e.clientY - rect.top - cy;
                    const dist = Math.sqrt(x * x + y * y);
                    
                    const tooltip = document.getElementById('pieTooltip');
                    
                    if (dist >= innerRadius && dist <= radius) {
                        let angle = Math.atan2(y, x);
                        if (angle < -Math.PI / 2) angle += Math.PI * 2;
                        
                        const sector = window.pieData.sectors.find(s => 
                            angle >= s.startAngle && angle < s.endAngle
                        );
                        
                        if (sector) {
                            const detail = catDetails[sector.category];
                            tooltip.innerHTML = `
                                <span class="pie-tooltip-icon">${sector.info.icon}</span>
                                <span class="pie-tooltip-name">${sector.info.name}</span>
                                <span class="pie-tooltip-value">${Math.round(sector.percent * 100)}%</span>
                                <div class="pie-tooltip-time">Total ${sector.duration}s (${detail.segments.length} segments)</div>
                            `;
                            tooltip.style.left = (e.clientX - rect.left + 10) + 'px';
                            tooltip.style.top = (e.clientY - rect.top - 60) + 'px';
                            tooltip.classList.add('visible');
                            return;
                        }
                    }
                    tooltip.classList.remove('visible');
                };
                
                canvas.onmouseleave = () => {
                    document.getElementById('pieTooltip').classList.remove('visible');
                };
                
            }, 50);
            
            // 图例 - 显示全部4个类别，无数据显示0%
            const allCategories = ['exercise', 'social', 'rest', 'transition'];
            const legendItems = allCategories.map(cat => {
                const info = catInfo[cat];
                const duration = categories[cat] || 0;
                const percent = total > 0 ? Math.round((duration / total) * 100) : 0;
                return `<div class="pie-legend-item">
                    <div class="pie-legend-dot" style="background: ${info.color}"></div>
                    <span>${info.name}</span>
                    <span class="pie-legend-percent">${percent}%</span>
                </div>`;
            }).join('');
            
            return `
                <div class="pie-chart-wrapper">
                    <div class="pie-legend">${legendItems}</div>
                    <div style="position:relative;flex-shrink:0;">
                        <canvas id="${containerId}" class="pie-chart-canvas"></canvas>
                        <div id="pieTooltip" class="pie-tooltip"></div>
                    </div>
                </div>
            `;
        }
        
        // 渲染折线图（Canvas版本，支持交互）
        function renderLineChart(timeline, canvasId) {
            setTimeout(() => {
                const canvas = document.getElementById(canvasId);
                if (!canvas) return;
                
                const ctx = canvas.getContext('2d');
                const dpr = window.devicePixelRatio || 1;
                const rect = canvas.getBoundingClientRect();
                
                canvas.width = rect.width * dpr;
                canvas.height = rect.height * dpr;
                ctx.scale(dpr, dpr);
                
                const w = rect.width;
                const h = rect.height;
                const padding = { top: 15, right: 15, bottom: 25, left: 30 };
                const chartW = w - padding.left - padding.right;
                const chartH = h - padding.top - padding.bottom;
                
                const maxTime = Math.max(...timeline.map(t => t.end));
                
                // 生成数据点
                const points = [];
                for (let sec = 0; sec <= maxTime; sec++) {
                    const segment = timeline.find(t => sec >= t.start && sec <= t.end);
                    if (segment) {
                        points.push({ x: sec, y: segment.intensity, segment });
                    }
                }
                
                if (points.length < 2) return;
                
                // 存储用于交互
                window.lineChartData = { points, maxTime, padding, chartW, chartH, w, h };
                
                function draw(highlightTime = null) {
                    ctx.clearRect(0, 0, w, h);
                    
                    // 绘制网格
                    ctx.strokeStyle = '#2a2a3a';
                    ctx.lineWidth = 1;
                    for (let i = 0; i <= 10; i += 2) {
                        const y = padding.top + chartH - (i / 10) * chartH;
                        ctx.beginPath();
                        ctx.moveTo(padding.left, y);
                        ctx.lineTo(w - padding.right, y);
                        ctx.stroke();
                    }
                    
                    // Y轴标签
                    ctx.fillStyle = '#5a5a70';
                    ctx.font = '10px JetBrains Mono';
                    ctx.textAlign = 'right';
                    [0, 5, 10].forEach(v => {
                        const y = padding.top + chartH - (v / 10) * chartH;
                        ctx.fillText(v.toString(), padding.left - 6, y + 3);
                    });
                    
                    // X轴标签
                    ctx.textAlign = 'center';
                    const xLabels = [0, Math.round(maxTime / 2), maxTime];
                    xLabels.forEach(sec => {
                        const x = padding.left + (sec / maxTime) * chartW;
                        ctx.fillText(sec + 's', x, h - 6);
                    });
                    
                    // 渐变区域
                    const gradient = ctx.createLinearGradient(0, padding.top, 0, h - padding.bottom);
                    gradient.addColorStop(0, 'rgba(0, 212, 170, 0.3)');
                    gradient.addColorStop(1, 'rgba(0, 212, 170, 0)');
                    
                    ctx.beginPath();
                    ctx.moveTo(padding.left, padding.top + chartH);
                    
                    points.forEach((p, i) => {
                        const x = padding.left + (p.x / maxTime) * chartW;
                        const y = padding.top + chartH - (p.y / 10) * chartH;
                        ctx.lineTo(x, y);
                    });
                    
                    ctx.lineTo(padding.left + chartW, padding.top + chartH);
                    ctx.closePath();
                    ctx.fillStyle = gradient;
                    ctx.fill();
                    
                    // 曲线
                    ctx.beginPath();
                    ctx.strokeStyle = '#00d4aa';
                    ctx.lineWidth = 2;
                    ctx.lineJoin = 'round';
                    ctx.lineCap = 'round';
                    
                    points.forEach((p, i) => {
                        const x = padding.left + (p.x / maxTime) * chartW;
                        const y = padding.top + chartH - (p.y / 10) * chartH;
                        if (i === 0) ctx.moveTo(x, y);
                        else ctx.lineTo(x, y);
                    });
                    ctx.stroke();
                    
                    // 高亮当前时间点
                    if (highlightTime !== null) {
                        const hx = padding.left + (highlightTime / maxTime) * chartW;
                        
                        // 垂直线
                        ctx.beginPath();
                        ctx.strokeStyle = 'rgba(0, 212, 170, 0.5)';
                        ctx.lineWidth = 1;
                        ctx.setLineDash([4, 4]);
                        ctx.moveTo(hx, padding.top);
                        ctx.lineTo(hx, padding.top + chartH);
                        ctx.stroke();
                        ctx.setLineDash([]);
                        
                        // 高亮点
                        const point = points.find(p => p.x === highlightTime);
                        if (point) {
                            const py = padding.top + chartH - (point.y / 10) * chartH;
                            
                            ctx.beginPath();
                            ctx.arc(hx, py, 8, 0, Math.PI * 2);
                            ctx.fillStyle = 'rgba(0, 212, 170, 0.3)';
                            ctx.fill();
                            
                            ctx.beginPath();
                            ctx.arc(hx, py, 5, 0, Math.PI * 2);
                            ctx.fillStyle = getIntensityColor(point.y);
                            ctx.fill();
                            ctx.strokeStyle = '#fff';
                            ctx.lineWidth = 2;
                            ctx.stroke();
                        }
                    }
                }
                
                draw();
                
                // 鼠标事件
                const tooltip = document.getElementById('lineTooltip');
                
                canvas.onmousemove = (e) => {
                    // 每次都重新获取rect，以处理resize后的情况
                    const currentRect = canvas.getBoundingClientRect();
                    const scaleX = currentRect.width / w;
                    const scaleY = currentRect.height / h;
                    
                    const mx = (e.clientX - currentRect.left) / scaleX;
                    const my = (e.clientY - currentRect.top) / scaleY;
                    
                    if (mx < padding.left || mx > w - padding.right ||
                        my < padding.top || my > h - padding.bottom) {
                        tooltip.classList.remove('visible');
                        draw();
                        return;
                    }
                    
                    const time = Math.round(((mx - padding.left) / chartW) * maxTime);
                    const point = points.find(p => p.x === time);
                    
                    if (point) {
                        draw(time);
                        
                        const seg = point.segment;
                        tooltip.innerHTML = `
                            <div class="line-tooltip-time">${time}s</div>
                            <div class="line-tooltip-intensity">
                                Intensity:
                                <div class="line-tooltip-badge" style="background: ${getIntensityColor(seg.intensity)}">${seg.intensity}</div>
                            </div>
                            <div class="line-tooltip-activity">${seg.activity}</div>
                            <div class="line-tooltip-hint">Click to jump to video</div>
                        `;
                        
                        let tx = e.clientX - rect.left + 15;
                        let ty = e.clientY - rect.top - 80;
                        
                        // 防止超出右边界
                        if (tx + 200 > w) tx = e.clientX - rect.left - 220;
                        if (ty < 0) ty = e.clientY - rect.top + 15;
                        
                        tooltip.style.left = tx + 'px';
                        tooltip.style.top = ty + 'px';
                        tooltip.classList.add('visible');
                    }
                };
                
                canvas.onmouseleave = () => {
                    tooltip.classList.remove('visible');
                    draw();
                };
                
                canvas.onclick = (e) => {
                    const rect = canvas.getBoundingClientRect();
                    const mx = e.clientX - rect.left;
                    
                    if (mx >= padding.left && mx <= w - padding.right) {
                        const time = Math.round(((mx - padding.left) / chartW) * maxTime);
                        seekToTime(time);
                    }
                };
                
            }, 100);
        }
        
        // 渲染完整分析面板
        function renderAnalysis(data) {
            const summary = data.summary || {};
            const timeline = data.timeline || [];
            const badges = data.badges || [];
            
            currentTimeline = timeline;
            
            const pieCanvasId = 'pieChart_' + Date.now();
            const lineCanvasId = 'lineChart_' + Date.now();
            
            // 时间线卡片
            const timelineCards = timeline.map(t => {
                const catInfo = categoryDefinitions[t.category] || { icon: '📍', name: 'Unknown' };
                // 优先使用 JSON 中的 icon，否则使用 category 默认 icon
                const icon = t.icon || catInfo.icon;
                const tags = (t.tags || []).map(tag => `<span class="tag">#${tag}</span>`).join('');
                const intensityColor = getIntensityColor(t.intensity);
                const duration = t.end - t.start + 1;
                
                return `
                    <div class="timeline-card cat-${t.category}" onclick="seekToTime(${t.start})">
                        <div class="timeline-header">
                            <div class="timeline-time">
                                <span class="timeline-icon">${icon}</span>
                                <span class="timeline-range">${t.start}s ~ ${t.end}s</span>
                                <span class="timeline-duration">${duration}s</span>
                            </div>
                            <div class="intensity-badge" style="background: ${intensityColor};">${t.intensity}</div>
                        </div>
                        <div class="timeline-activity">${t.activity}</div>
                        <div class="timeline-tags">${tags}</div>
                    </div>
                `;
            }).join('');
            
            // 徽章
            const badgeElements = badges.map(badgeId => {
                const badge = badgeDefinitions[badgeId];
                if (!badge) return '';
                const count = globalStats?.badge_counts?.[badgeId] || 0;
                const total = globalStats?.total_with_analysis || 1;
                const percent = Math.round((count / total) * 100);
                
                return `
                    <div class="badge" style="border-color: ${badge.color}40; background: ${badge.color}15;">
                        <span class="badge-icon">${badge.icon}</span>
                        <span class="badge-name">${badge.name}</span>
                        <div class="badge-tooltip">
                            ${badge.desc}<br>
                            <span style="color: var(--accent); font-weight: 700; font-size: 18px;">${percent}%</span> earned this badge
                        </div>
                    </div>
                `;
            }).join('');
            
            const result = `
                ${renderStatsCards(summary)}
                
                <div class="charts-section">
                    <div class="chart-container pie-container">
                        <div class="chart-title">Activity Distribution</div>
                        <div id="pieChartContainer">${renderPieChart(timeline, pieCanvasId)}</div>
                    </div>
                    <div class="chart-container line-container">
                        <div class="chart-title">Intensity Curve <span style="color:var(--text-muted);font-size:10px;font-weight:normal;">(Click to jump to video)</span></div>
                        <div class="line-chart">
                            <canvas id="${lineCanvasId}"></canvas>
                            <div id="lineTooltip" class="line-tooltip"></div>
                        </div>
                    </div>
                </div>
                
                <div class="timeline-section">
                    <div class="section-label">Activity Timeline Cards <span style="color:var(--text-muted);font-size:10px;font-weight:normal;">(Click to jump to video)</span></div>
                    ${timelineCards}
                </div>
                
                ${badges.length > 0 ? `
                    <div class="badges-section">
                        <div class="section-label">Badges Earned</div>
                        <div class="badges-container">${badgeElements}</div>
                    </div>
                ` : ''}
            `;
            
            setTimeout(() => renderLineChart(timeline, lineCanvasId), 150);
            
            return result;
        }
        
        async function loadAnalysis(objId) {
            const panel = document.getElementById('analysisPanel');
            
            panel.innerHTML = `
                <div class="analysis-placeholder">
                    <div class="loading-spinner"></div>
                    <div class="placeholder-text" style="margin-top: 16px;">Analyzing...</div>
                </div>
            `;
            
            if (analysisCache[objId]) {
                panel.innerHTML = renderAnalysis(analysisCache[objId]);
                return;
            }
            
            try {
                const response = await fetch(`/analysis/${objId}?v=${dataVersion}`);
                const data = await response.json();
                
                if (data.has_analysis) {
                    analysisCache[objId] = data.analysis;
                    panel.innerHTML = renderAnalysis(data.analysis);
                } else {
                    panel.innerHTML = renderPlaceholder();
                }
            } catch (error) {
                console.error('Failed to load analysis data:', error);
                panel.innerHTML = renderPlaceholder();
            }
        }
        
        function initCards() {
            const grid = document.getElementById('cardsGrid');
            grid.innerHTML = '';
            
            const sortedIds = Object.keys(objectData).map(Number).sort((a, b) => a - b);
            
            sortedIds.forEach(objId => {
                const info = objectData[objId];
                const card = document.createElement('div');
                card.className = 'card';
                card.onclick = () => openModal(objId);
                
                card.innerHTML = `
                    <img class="card-image" src="/thumbnail/${objId}?v=${dataVersion}" alt="Object ${objId}" loading="lazy">
                    <div class="card-info">
                        <span class="card-id">#${objId}</span>
                    </div>
                `;
                
                grid.appendChild(card);
            });
        }
        
        function openModal(objId) {
            currentObjectId = objId;
            
            document.getElementById('modalObjectId').textContent = objId;
            document.getElementById('modalOverlay').classList.add('active');
            
            loadingOverlay.classList.remove('hidden');
            
            modalVideo.src = `/object_video/${objId}?v=${dataVersion}`;
            modalVideo.load();
            
            // 显示分析按钮，而不是直接加载分析
            const panel = document.getElementById('analysisPanel');
            panel.innerHTML = renderAnalyzeButton();
            panel.scrollTop = 0;
        }
        
        function closeModal() {
            document.getElementById('modalOverlay').classList.remove('active');
            modalVideo.pause();
            modalVideo.src = '';
            currentObjectId = null;
        }
        
        document.getElementById('modalOverlay').addEventListener('click', function(e) {
            if (e.target === this) closeModal();
        });
        
        document.addEventListener('keydown', function(e) {
            if (!currentObjectId) return;
            
            if (e.key === ' ') {
                e.preventDefault();
                modalVideo.paused ? modalVideo.play() : modalVideo.pause();
            } else if (e.key === 'Escape') {
                closeModal();
            } else if (e.key === 'ArrowLeft') {
                modalVideo.currentTime = Math.max(0, modalVideo.currentTime - 1);
            } else if (e.key === 'ArrowRight') {
                modalVideo.currentTime = Math.min(modalVideo.duration, modalVideo.currentTime + 1);
            }
        });
        
        initCards();
    </script>
</body>
</html>
'''


@app.route('/')
def index():
    video_name = os.path.basename(g_video_path) if g_video_path else "Unknown"
    
    object_data = {}
    frame_counts = g_metadata.get("object_frame_counts", {})
    
    for obj_id, count in frame_counts.items():
        object_data[obj_id] = {"frame_count": count}
    
    data_version = g_metadata.get("created_at", "").replace(":", "").replace("-", "").replace("T", "")[:14]
    
    return render_template_string(
        HTML_TEMPLATE,
        video_name=video_name,
        num_objects=g_metadata.get("num_objects", 0),
        object_data=json.dumps(object_data),
        fps=g_fps,
        data_version=data_version,
        modal_width=MODAL_WIDTH,
        modal_height=MODAL_HEIGHT,
        modal_right_width_default=MODAL_RIGHT_WIDTH_DEFAULT,
        modal_right_width_min=MODAL_RIGHT_WIDTH_MIN,
        modal_right_width_max=MODAL_RIGHT_WIDTH_MAX,
        badge_definitions=json.dumps(BADGE_DEFINITIONS),
        category_definitions=json.dumps(CATEGORY_DEFINITIONS),
        card_panel_width=CARD_PANEL_WIDTH,
        card_image_scale=CARD_IMAGE_SCALE,
        event_tags=g_event_index["tags"] if g_event_index else [],
        event_targets=sorted(object_data, key=int),
    )


@app.route('/region', methods=['GET', 'PUT', 'DELETE'])
def region():
    global g_event_index
    if g_event_index is None:
        return jsonify(error="The event index is unavailable."), 503
    if request.method == 'GET':
        return jsonify(region=g_event_index.get("region"), error=g_event_index.get("region_error"))

    if request.method == 'DELETE':
        with g_region_lock:
            index = with_region(g_event_index, g_metadata, None)
            try:
                region_path(index["run_id"]).unlink(missing_ok=True)
            except OSError:
                app.logger.exception("Could not delete region")
                return jsonify(error="Could not delete the region."), 500
            g_event_index = index
        return jsonify(region=None)

    try:
        rectangle = validate_region(request.get_json(silent=True), g_metadata)
    except ValueError as error:
        return jsonify(error=str(error)), 400
    with g_region_lock:
        index = with_region(g_event_index, g_metadata, rectangle)
        try:
            write_index(rectangle, region_path(index["run_id"]))
        except OSError:
            app.logger.exception("Could not save region")
            return jsonify(error="Could not save the region."), 500
        g_event_index = index
    return jsonify(region=rectangle)


@app.route('/events')
def get_events():
    index = g_event_index
    if index is None:
        return jsonify(error="The event index is unavailable for this run."), 503
    source = request.args.get("source", "behavior")
    mode = request.args.get("mode", "moments")
    target = request.args.get("object_id")
    if source == "region":
        tag = request.args.get("tag", "dwell")
        targets = index.get("region_targets", {})
        if tag not in {"dwell", "enter", "exit", "crossings"} or (
            mode != "moments" and (mode != "duration" or tag != "dwell")
        ):
            return jsonify(error="Invalid region query."), 400
    elif source == "behavior":
        tags = index["tags"]
        tag = request.args.get("tag") or next(iter(tags), None)
        targets = index["targets"]
        if (tag is not None and tag not in tags) or mode not in {"moments", "duration", "count"}:
            return jsonify(error="Invalid event type or query mode."), 400
    else:
        return jsonify(error="Invalid event source."), 400
    if target is not None:
        if target not in index["targets"] and target not in targets:
            return jsonify(error="Invalid target ID."), 400
        targets = {target: targets[target]} if target in targets else {}

    def with_replay(event):
        frame = event["start_frame"]
        box = g_metadata["frame_bboxes"][str(frame)][str(event["object_id"])]
        if g_rendered_panorama:
            replay_time = (g_panorama_frames[frame] + 0.5) / int(g_fps)
        else:
            replay_time = (frame + 0.5) / g_fps
        result = dict(event, replay_time=replay_time, bbox=box)
        if "behavior_segments" in event:
            result["behavior_segments"] = [
                with_replay(dict(segment, object_id=event["object_id"], source="region"))
                for segment in event["behavior_segments"]
            ]
        return result

    rows = query_events(index, tag, int(target) if target is not None else None, mode, source)
    if mode in {"duration", "count"}:
        rows = [dict(row, events=[with_replay(event) for event in row["events"]]) for row in rows]
    elif mode == "moments":
        rows = [with_replay(event) for event in rows]
    return jsonify(
        label={"crossings": "Observed entries and exits", "dwell": "Time inside the region"}.get(tag, tag)
        if source == "region" else tag,
        mode=mode, rows=rows, targets=targets, source=source, region=index.get("region"),
        panorama_fps=int(g_fps) if g_rendered_panorama else g_fps,
    )


@app.route('/global_stats')
def get_global_stats():
    if g_global_stats:
        return jsonify(g_global_stats)
    return jsonify({})


@app.route('/analysis/<int:obj_id>')
def get_analysis(obj_id):
    obj_dir = os.path.join(g_data_path, str(obj_id))
    analysis_path = os.path.join(obj_dir, "analysis.json")
    
    if os.path.exists(analysis_path):
        try:
            with open(analysis_path, 'r', encoding='utf-8') as f:
                analysis_data = json.load(f)
            return jsonify({"has_analysis": True, "analysis": analysis_data})
        except Exception as e:
            print(f"Failed to read analysis data: {e}")
    return jsonify({"has_analysis": False})


def get_range_header(range_header, file_size):
    if not range_header:
        return 0, file_size - 1
    range_match = range_header.replace('bytes=', '').split('-')
    start = int(range_match[0]) if range_match[0] else 0
    end = int(range_match[1]) if range_match[1] else file_size - 1
    return start, min(end, file_size - 1)


@app.route('/video')
def serve_video():
    if not g_video_path or not os.path.exists(g_video_path):
        return "Video not found", 404
    
    file_size = os.path.getsize(g_video_path)
    range_header = request.headers.get('Range')
    
    if range_header:
        start, end = get_range_header(range_header, file_size)
        length = end - start + 1
        
        def generate():
            with open(g_video_path, 'rb') as f:
                f.seek(start)
                remaining = length
                while remaining > 0:
                    chunk_size = min(1024 * 1024, remaining)
                    data = f.read(chunk_size)
                    if not data:
                        break
                    remaining -= len(data)
                    yield data
        
        response = Response(generate(), status=206, mimetype='video/mp4', direct_passthrough=True)
        response.headers['Content-Range'] = f'bytes {start}-{end}/{file_size}'
        response.headers['Accept-Ranges'] = 'bytes'
        response.headers['Content-Length'] = length
        return response
    else:
        return send_file(g_video_path, mimetype='video/mp4')


@app.route('/thumbnail/<int:obj_id>')
def serve_thumbnail(obj_id):
    obj_dir = os.path.join(g_data_path, str(obj_id))
    
    if not os.path.exists(obj_dir):
        return "Object not found", 404
    
    images = sorted([f for f in os.listdir(obj_dir) if f.endswith(('.jpg', '.png'))])
    
    if not images:
        return "No images", 404
    
    mid = len(images) // 2
    range_start = max(0, mid - len(images) // 4)
    range_end = min(len(images), mid + len(images) // 4)
    selected = random.choice(images[range_start:range_end]) if range_start < range_end else images[mid]
    
    response = send_file(os.path.join(obj_dir, selected), mimetype='image/jpeg')
    response.headers['Cache-Control'] = 'public, max-age=3600'
    return response


@app.route('/frames/<int:obj_id>')
def get_frames(obj_id):
    obj_dir = os.path.join(g_data_path, str(obj_id))
    
    if not os.path.exists(obj_dir):
        return jsonify({"frames": []})
    
    images = sorted([f for f in os.listdir(obj_dir) if f.endswith(('.jpg', '.png'))])
    return jsonify({"frames": images})


@app.route('/image/<int:obj_id>/<filename>')
def serve_image(obj_id, filename):
    obj_dir = os.path.join(g_data_path, str(obj_id))
    response = send_from_directory(obj_dir, filename)
    response.headers['Cache-Control'] = 'public, max-age=86400'
    return response


@app.route('/object_video/<int:obj_id>')
def serve_object_video(obj_id):
    obj_dir = os.path.join(g_data_path, str(obj_id))
    video_path = os.path.join(obj_dir, "video.mp4")
    
    if not os.path.exists(video_path):
        return "Video not found", 404
    
    file_size = os.path.getsize(video_path)
    range_header = request.headers.get('Range')
    
    if range_header:
        start, end = get_range_header(range_header, file_size)
        length = end - start + 1
        
        def generate():
            with open(video_path, 'rb') as f:
                f.seek(start)
                remaining = length
                while remaining > 0:
                    chunk_size = min(1024 * 1024, remaining)
                    data = f.read(chunk_size)
                    if not data:
                        break
                    remaining -= len(data)
                    yield data
        
        response = Response(generate(), status=206, mimetype='video/mp4', direct_passthrough=True)
        response.headers['Content-Range'] = f'bytes {start}-{end}/{file_size}'
        response.headers['Accept-Ranges'] = 'bytes'
        response.headers['Content-Length'] = length
        response.headers['Cache-Control'] = 'public, max-age=86400'
        return response
    else:
        response = send_file(video_path, mimetype='video/mp4')
        response.headers['Cache-Control'] = 'public, max-age=86400'
        return response


def run_with_waitress():
    try:
        from waitress import serve
        print(f"Using Waitress server (threads={NUM_THREADS})")
        serve(app, host=HOST, port=PORT, threads=NUM_THREADS)
    except ImportError:
        print("Waitress not installed, using built-in Flask server")
        app.run(host=HOST, port=PORT, debug=False, threaded=True)


if __name__ == '__main__':
    print("=" * 60)
    print("SAM3 Tracking Visualization")
    print("=" * 60)
    
    load_data()
    
    print(f"\nStarting server: http://{HOST}:{PORT}")
    print("Press Ctrl+C to stop\n")
    
    run_with_waitress()
