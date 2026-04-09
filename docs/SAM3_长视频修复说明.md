# SAM3 长视频修复说明

Meta 发布的 SAM3 库（v0.1.2）仅适用于短视频演示，处理长视频（数千帧以上）时会因多个内存泄漏导致 GPU OOM 和 CPU OOM。

本文档记录了我们对 SAM3 源码所做的 4 项修改，使其能稳定处理任意长度的视频。

## 修复效果

| 指标 | 修复前 | 修复后 |
|------|--------|--------|
| 最大可处理帧数 | ~3500 帧（GPU OOM）/ ~4500 帧（CPU OOM） | **6001+ 帧，无上限** |
| GPU 显存 | 线性增长至崩溃 | **恒定 ~18-23 GB** |
| CPU 内存 | 线性增长至 110GB 崩溃 | **恒定 ~38.5 GB** |
| 处理速度 | ~2.7 fps | **~3.3 fps** |

测试条件: 排球视频 1280×720, 29.97fps, 20 个追踪目标, 96GB GPU。

## SAM3 源码位置

```
/root/miniconda3/lib/python3.12/site-packages/sam3/model/
```

所有修改前的文件均有备份:
```
sam3_tracker_base.py.bak.before_opt
sam3_video_base.py.bak.before_opt
sam3_tracking_predictor.py.bak.before_opt
sam3_video_inference.py.bak.before_cache_fix
```

---

## 修复 1: 禁用 `_add_output_per_object`（GPU OOM 根因）

**文件**:
- `sam3_video_base.py`（line ~1512）
- `sam3_tracking_predictor.py`（lines ~708, ~864, ~1281）

**问题**: `_add_output_per_object` 为每个追踪目标创建 tensor slice，与 `output_dict` 共享底层 storage。`_trim_past_out` 删除 `output_dict` 中的大 tensor 后，这些 slice 引用仍然存在，阻止 GC 回收。结果是 `maskmem_features`（~17.6 MB/帧，20 个目标）永远无法释放，GPU 显存线性增长。

**修复**: 注释掉所有 4 处 `_add_output_per_object` 调用。

**影响**: 丧失交互式标注功能（按需选择单个目标重新标注），批量追踪不需要此功能。

---

## 修复 2: `_trim_past_out` 只保留 `obj_ptr`（GPU 显存优化）

**文件**: `sam3_tracker_base.py`（line ~1072）

**问题**: 原始 `_trim_past_out` 裁剪旧帧时仍保留了 `pred_masks`（~6.3 MB/帧），导致显存或内存持续线性增长。

**修复**: trim 后只保留 `obj_ptr`（256 维向量，极小）和 `object_score_logits`:

```python
def _trim_past_out(past_out, current_out):
    if past_out is None:
        return None
    return {
        "obj_ptr": past_out["obj_ptr"],
        "object_score_logits": past_out["object_score_logits"],
    }
```

**原理**: 超过 `num_maskmem=7` 帧的旧帧，只需要 `obj_ptr` 参与 memory attention 的 cross-attention。空间特征 `maskmem_features` 已经从 FIFO 队列中淘汰，`pred_masks` 等其他数据也不再需要。

---

## 修复 3: 禁用 `.cpu()` offload（速度优化）

**文件**: `sam3_tracker_base.py`（line ~1050）

**问题**: `offload_output_to_cpu_for_eval` 逻辑把每帧的输出 tensor 拷贝到 CPU。这既没有减少总内存占用（CPU 端同样会累积），又额外消耗了 GPU→CPU 拷贝时间。

**修复**: 注释掉 `.cpu()` offload 调用，让 tensor 留在 GPU 上，由修复 2 的 trim 逻辑统一管理生命周期。

**效果**: 速度从 ~2.7 fps 提升到 ~3.6 fps（+33%）。

---

## 修复 4: 禁用 `cached_frame_outputs`（CPU OOM 根因）

**文件**: `sam3_video_inference.py`（lines 359-366, 417, 797）

**问题**: `_cache_frame_outputs` 每帧都把所有目标的全分辨率 mask 缓存到 CPU，用于交互式 refinement（`_build_tracker_output` 需要读取此缓存）。

内存开销: 20 目标 × (1, 720, 1280) bool = **~18.4 MB/帧**。6001 帧 = **~110 GB**，直接撑满 CPU 内存。

**修复**: 注释掉 propagation 路径上的 3 处 `_cache_frame_outputs` 调用:
- lines 359-366: yield 循环中的 cache（注释标记 `# [batch-opt]`）
- line 417: 替换为 `pass  # [batch-opt] cache disabled for batch tracking`
- line 797: 替换为 `pass  # [batch-opt] cache disabled`

交互式 refinement 路径（lines 1192, 1619）保持不变。

**影响**: 丧失交互式 refinement 功能，批量追踪不需要。

---

## 相关配置

`model_builder.py` line 460 已设置 `trim_past_non_cond_mem_for_eval=True`，确保 `_trim_past_out` 在推理时生效。

## 另外一个已知问题: OFFLOAD_STATE_TO_CPU 卡死

这不是我们的修复，而是 SAM3 的已知缺陷: 当 `OFFLOAD_STATE_TO_CPU=True` 时，所有历史帧的 state 累积存储在 CPU 内存中。处理到 ~1300 帧后，大量非顺序内存访问触发 major page fault 风暴，每帧耗时从 ~0.5s 暴增到数分钟，表现为"卡死"。

**解决方案**: 保持 `OFFLOAD_STATE_TO_CPU=False`（脚本默认配置）。
