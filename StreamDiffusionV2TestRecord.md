# StreamDiffusionV2 延迟调优记录


# e2e 延迟组成分析

根据代码，一次完整的 pipeline 调用包含以下主要阶段：

| 阶段 | 耗时占比 | 说明 |
|------|---------|------|
| **队列缓冲等待** | **~400-500ms** | `input_size = num_frame_per_block × vae_temporal_downsample = 3×4 = 12帧`，输入30fps需等 ~400ms |
| **VAE encode（视频→latent）** | **~100-200ms** | 将12帧视频编码为 latent |
| **Transformer 去噪** | ~100-150ms/step | 1.3B 模型单次 forward |
| **VAE decode（latent→视频）** | **~100-200ms** | 解码 latent 回像素 |
| **其他（text encode, 预处理等）** | ~50ms | |


# steps步数从2降到1，没有明显差异，延时保持在1000ms左右（gpu双卡）

核心原因：**Transformer forward pass（去噪）并不是 E2E 延迟的主要瓶颈。**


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
