# StreamDiffusionV2 延迟&闪烁调优记录


# e2e 延迟组成分析

根据代码，一次完整的 pipeline 调用包含以下主要阶段：

| 阶段 | 耗时占比 | 说明 |
|------|---------|------|
| **队列缓冲等待** | **~400-500ms** | `input_size = num_frame_per_block × vae_temporal_downsample = 3×4 = 12帧`，输入30fps需等 ~400ms |
| **VAE encode（视频→latent）** | **~100-200ms** | 将12帧视频编码为 latent |
| **Transformer 去噪** | ~100-150ms/step | 1.3B 模型单次 forward |
| **VAE decode（latent→视频）** | **~100-200ms** | 解码 latent 回像素 |
| **其他（text encode, 预处理等）** | ~50ms | |

# 延时&闪烁 优化记录
## 1. steps步数从2降到1，效果：没有明显差异，延时保持在1000ms左右（gpu双卡）

核心原因：**Transformer forward pass（去噪）并不是 E2E 延迟的主要瓶颈。**

## 2. 启用 lightvae （已支持，75%剪枝版），效果：延迟没有差异，但画质和闪烁情况严重变差

## 3. num_frame_per_block 从默认值 1 调到 2，效果：延时提高一倍，1000ms涨到2000ms，闪烁情况解决了，不闪烁了


kvcache存储已经编码rope位置信息的key，改成存储rawkey 不含rope，attn时动态计算正确的位置编码。每一步推理时，只对 query 应用 RoPE；key 以原始形式 (k) 存入 cache ；新增 frame_start 字段追踪 evict 累计偏移量；Attention 前，对 cache 中的 key 分区动态应用 RoPE；Evict 移位后，下次 attention 会重新计算所有 key 的 RoPE，位置自动正确

## 4. kv cache 动态编码，rope编码key 改成 raw key，效果：闪烁没有改善（也没有影响延时）


# 延时优化关键发现

## 1. `input_size = 12`

`model.yaml` 中 `num_frame_per_block=3`, `vae_temporal_downsample_factor=4`

- 30fps 输入下，需要积累 12 帧 = **400ms 等待时间**
- 这是最大的固定延迟，与 steps 无关

## 2. VAE encode + decode 耗时很大

- 对 12 帧做时空压缩/解压，耗时可能 200-400ms
- 同样与去噪步数无关

## 3. 去噪只占总延迟的 ~15%

- 2步→1步：只节省了 ~100-150ms
- 但总延迟 ~1000ms，节省的比例很小，加上测量波动，几乎感受不到差异

## 真正的瓶颈排序

```
队列等待(400ms) > VAE encode+decode(200-400ms) > 去噪(100-150ms/step) > 其他(50ms)
```


## 要显著降低延迟，应该优化 TODO：

1. **减小 `input_size`**：需要修改模型架构（`num_frame_per_block` 或 `vae_temporal_downsample_factor`），影响质量
2. **VAE 加速**：使用 `lightvae`（已支持，75%剪枝版）或将 VAE 放到第二卡并行
3. **降低分辨率**：VAE 和 Transformer 都会加速。当前LongLive、StreamDiffusionV2 分辨率 512x512
4. **流水线并行**：当前帧的 VAE decode 与下一帧的队列积累重叠
