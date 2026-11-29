# SAM3 Stable Tracker

基于 SAM3 (Segment Anything Model 3) 的长视频多人物追踪与行为分析系统。

**核心贡献**: 修复了 SAM3 官方库的 4 个内存泄漏 bug，使其能稳定处理任意长度视频（原版在几千帧后 GPU/CPU OOM 崩溃）。

## 项目结构

```
sam3-stable-tracker/
│
├── sam3/                                 # 修改后的 SAM3 库（修复了长视频 OOM）
│
├── scripts/                              # 运行脚本（按编号顺序执行）
│   ├── 1_detect_and_track.py             #   Stage 1: SAM3 检测+追踪 → bbox JSON
│   ├── 2_cluster_and_visualize.py        #   Stage 2: 空间聚类+可视化视频
│   ├── 3_crop_individuals.py             #   Stage 3: 按人裁剪子图和视频
│   ├── 4_web_dashboard.py                #   Stage 4: Web 展示界面
│   └── alternatives/                     #   备用方案
│       ├── detect_track_multigpu.py      #     多卡并行（各卡处理不同目标）
│       └── detect_track_segmented.py     #     分段并行（视频切段各卡独立跑）
│
├── input/                                # 输入视频放这里
│
├── output/                               # 各阶段输出（编号对应脚本）
│   ├── 1_tracking_json/                  #   Stage 1 产出: 每帧每人的 bbox
│   ├── 2_clustering/                     #   Stage 2 产出: 聚类标注视频
│   └── 3_individuals/                    #   Stage 3 产出: 每人的子图+视频
│
├── docs/                                 # 文档
│   ├── SAM3_长视频修复说明.md              #   SAM3 源码修复详解
│   └── 行为分析说明/                       #   个体行为分析相关
│       ├── prompt.txt                    #     LLM 分析 prompt
│       └── schema.json                   #     analysis.json 格式定义
│
└── README.md
```

## 快速开始

### 1. 环境准备

```bash
# 安装依赖（需要 CUDA 环境）
pip install torch torchvision opencv-python scikit-learn flask tqdm

# 下载 SAM3 模型权重（约 2.7GB）
# 放到任意目录，在脚本中配置 MODEL_DIR 指向该目录
```

本项目已包含修复后的 SAM3 源码，脚本会自动优先使用项目内的 `sam3/` 库，无需另外安装。

### 2. 运行流水线

```
输入视频 → [Stage 1] → bbox JSON → [Stage 2] → 聚类视频
                                  → [Stage 3] → 每人子图/视频 → [手动分析] → [Stage 4] Web 展示
```

```bash
# Stage 1: 检测+追踪（修改脚本顶部 VIDEO_PATH 指向你的视频）
python scripts/1_detect_and_track.py

# Stage 2: 聚类+可视化
python scripts/2_cluster_and_visualize.py

# Stage 3: 个体裁剪
python scripts/3_crop_individuals.py

# Stage 4: Web 展示
python scripts/4_web_dashboard.py
```

### 3. Stage 1 配置参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| VIDEO_PATH | - | 输入视频路径（必改） |
| TEXT_PROMPT | "person" | 检测提示词 |
| KEYFRAME_INTERVAL | 3 | 每 N 帧处理 1 帧 |
| MAX_FRAMES | 18000 | 最大处理帧数 |
| MAX_NUM_OBJECTS | 20 | 最多追踪人数 |
| OFFLOAD_STATE_TO_CPU | **False** | **必须为 False**，否则长视频卡死 |

### 4. 行为分析（手动）

目前尚未实现自动化批量分析。当前流程：

1. 从 Stage 3 输出中取出某个学生的裁剪视频
2. 上传到 Gemini 网页端（API 有文件大小限制）
3. 把 `docs/行为分析说明/prompt.txt` 的内容作为 prompt 发给 Gemini
4. 将返回的 JSON 保存为该学生文件夹下的 `analysis.json`（格式见 `docs/行为分析说明/schema.json`）
5. Stage 4 Web 界面会自动展示分析结果

## SAM3 修复说明

原版 SAM3 (v0.1.2) 处理长视频时有 4 个内存泄漏导致 OOM，本项目已全部修复：

| 修复 | 问题 | 效果 |
|------|------|------|
| 禁用 `_add_output_per_object` | tensor slice 引用阻止 GC | GPU 显存不再线性增长 |
| `_trim_past_out` 只留 obj_ptr | 旧帧 pred_masks 未释放 | GPU 显存恒定 ~18-23GB |
| 禁用 `.cpu()` offload | 无效的 CPU offload 拖慢速度 | 速度 +33% |
| 禁用 `cached_frame_outputs` | 全分辨率 mask 缓存撑满内存 | CPU 内存恒定 ~38.5GB |

详细说明见 [docs/SAM3_长视频修复说明.md](docs/SAM3_长视频修复说明.md)。

## 硬件需求

- **GPU 显存**: 实测 ~18-23 GB（在 96GB 卡上测试），理论上 24-32GB 的卡应该够用，尚未在小显存卡上实测
- **CPU 内存**: ~38.5 GB（恒定）

## 性能参考

测试视频: 排球课 1280×720, 29.97fps, 20人

- 处理速度: ~3.3 fps
- 已验证稳定处理 6001 帧（10 分钟），理论无上限

## 最新更新 · 2026-11-28 · 方向 4 事件检索

在共同原型的追踪、人物裁片和行为分析展示基础上，本阶段新增了从个人时间线提取事件、检索和全景回看。

- **场景化分析**。用原型 prompt 作为范例，让 Gemini 根据场景描述和检索问题生成篮球分析 prompt。用同一版 prompt 逐人生成五份 `analysis.json`，保留 Dashboard 所需的行为摘要、强度、活动类别和徽章，通过 `timeline[].tags` 提供事件标签。[手动分析流程](docs/方向4事件检索/手动分析流程.md) · [篮球分析 prompt](docs/篮球prompt/prompt.txt)
- **事件索引**。读取个人时间线和裁片帧号，将行为的起止位置换算到原视频。归并同一目标的连续同类事件，在追踪缺口处拆段，仅累计有轨迹支持的帧。结果写入 `output/4_events/<运行目录>/events.json`，保留事件来源和各目标的分析覆盖情况。[索引脚本](scripts/event_index.py)
- **查询和回看**。Dashboard 支持按事件标签和目标筛选，查询所有出现时刻或按累计时长排名。筛选项直接使用当前运行中的原始标签，运行目录对应的可选配置可提供快捷问题，以及当前未检出但需要查询的标签。点击结果会暂停全景、跳到事件首帧并高亮目标。短窗口可以滚动查看主页面的事件结果和分析弹窗里的时间线。[Dashboard](scripts/4_web_dashboard.py) · [篮球演示配置](output/4_events/20261127_163658/event_config.json)

### 在 Mac 上复现篮球演示

准备现有的 Stage 3 运行目录 `output/3_individuals/20261127_163658/`，其中包含全景视频、元数据、五人的裁片帧和分析结果。从仓库根目录运行：

```bash
python3 scripts/event_index.py output/3_individuals/20261127_163658
uv run --with flask python scripts/4_web_dashboard.py
```

打开 [本地 Dashboard](http://localhost:8080)，使用 **Who rested longest?** 和 **Show all defense events**。Dashboard 启动时沿用 Stage 4 的运行目录选择方式。如有更新的裁片目录，可在脚本中将 `TIMESTAMP_FOLDER` 设为 `20261127_163658` 来打开该篮球片段。

### 阶段验收

| 检查 | 结果 |
| --- | --- |
| 休息排名 | #1 排第一，316 帧，约 10.53 秒 |
| 防守时刻 | 两条，#0 为 4.80 秒，#2 为 4.50 秒 |
| #0 休息与追踪缺口 | 两段合计 290 帧。原帧 319–332 共 14 帧排除在外 |
| 全景回看 | 在 Chrome 核对 #0 两段休息分别跳到原帧 144 和 333，且高亮 #0 |
| 防守投篮查询 | 五份分析中未检出 `contest_shot` |
| 短窗口滚动 | Chrome 在 1500×790、1100×390 和 390×540 三种窗口尺寸下均能滚到最后一条时间线并点击回看 |

以上验收核对了索引、计时、查询和回放与输入时间线的一致性。Gemini 行为标签的准确性待用独立全景人工标注对照评估。
