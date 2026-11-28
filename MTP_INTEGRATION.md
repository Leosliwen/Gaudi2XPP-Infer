# GaudiInfer Flash Next 原生 MTP 接入核查

2026-11-28，在服务器上核对了当前 v8s 双卡服务、FP8 原始检查点和本机的 DFlash2 草稿权重。

## 当前硬件和文件

| 项目 | 实测 |
|---|---|
| 在运行的服务 | `/nvme/GaudiInfer-FlashNext/build/g2fn_server`，PP24/24，端口 18128，`--max-ctx 262144`。 |
| 活跃权重包 | `packs/flashnext-fp8-pp24-v8s/stage0.g2w` 和 `stage1.g2w`。分别覆盖层 0–23 和 24–47，约 59.805 / 59.165 GiB。逐包解析 G2EW 头部，未发现 MTP 或其他草稿张量。 |
| 原生 MTP | `/nvme/models/Qwen3.8-Flash-Next-FP8` 的 `text_config.mtp_num_hidden_layers=1`，`mtp_use_dedicated_embeddings=false`。从索引找到 28 个分片里的 3,101 个 `mtp.*` 张量，逐项验证实际 safetensors 头部、键名和数据范围。权重净大小 2,698,026,496 字节，约 2.51 GiB。包括 1,536 个 FP8 专家矩阵、对应的 block scale、输入投影、HyperConnection、全注意力层和共享专家。 |
| DFlash2 | `/nvme/strata-gaudi2/models/qwen3.8-flash-next-dflash2` 声明 `DFlash2DraftModel`，5 层 BF16、草稿块大小 8，使用目标模型层 `[5, 15, 25, 35, 45]` 的特征。文件的 81 个张量包含候选选择器和动态卷积。 |

内置 MTP 和 DFlash2 是两种草稿方式。当前 FP8 原始检查点已包含所需的原生 MTP 权重。DFlash2 需要自己的草稿模型运行器、目标多层特征和验证器。发布方的示例使用带特征捕获补丁的 SGLang。[Inco AI DFlash2 模型卡](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) · [Qwen FP8 检查点](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8)

## 当前 GaudiInfer 的缺口

- `tools/convert_flash_next.py` 当前只遍历主干的 `model.language_model.layers.*`，再打包嵌入和输出头。原生 MTP 需要从本地 `mtp.*` 转成额外 Gaudi 权重包，沿用现有 FP8 block scale 解码和专家重定标。
- `src/flash_next.cpp` 的 Stage 1 当前对最后一个有效位置执行 LM head。原生 MTP 宜放在 Stage 1，使用该卡上的主干 pre-head 四路 HyperConnection 残差和共享 LM head，并从主干嵌入权重取得对齐到下一位置的 token embedding。草稿层需要独立 KV 状态。若在 Stage 1 复制 embedding，需计入 HBM。
- 两卡需要短窗候选验证。当前 `decode_step` 每次消费一个 token，批量预填充最小图尺寸为 64，现有 P2P mailbox 只返回最后一个位置的 argmax 或 logits。首个验收目标是 2–4 token 的验证窗、每位置 argmax，以及提交通过的前缀。候选不匹配时，恢复两卡 GDN/PLE 状态及 QSA 有效位置，处理跨 4-token 分组的压缩索引，再继续解码。已有前缀 checkpoint 可作为基础，现实现只保存 GDN/PLE 状态。
- 贪心模式先验收。用现有单 token v8s 作为基线，覆盖完全接受、部分接受、首个候选被拒绝、EOS、重复请求和稀疏 QSA 长上下文。短窗图改用了不同计算形状时，验收必须比较实际 token ID。逐位 logits 一致性单独测量。采样模式需要正规的概率接受与拒绝修正。
- 当前服务在 262K 配置下，`hl-smi` 对两张卡均报告 98,304 MiB 已用。该值不能代替 SynapseAI 可用分配量。MTP 权重、draft KV、embedding 和验证工作区应在实验实例实测，先以较短上下文隔离验证。

本机 `/nvme/strata-gaudi2/build-release/strata-hpu --help` 已列出 `--mtp RUNTIME_DIR` 和 `--spec T`。对应实现位于 `/nvme/strata-gaudi2/source/hpu/src/mtp.cpp`、`mtp_weights.cpp` 和 `mtp_window_flow.cpp`。该参数接收 Strata 自身的 MTP 权重格式，可参考其 Gaudi2 实现。当前 v8s 的 `g2fn_server --help` 没有该选项。

## 本轮记录

保存本核查记录。通过 safetensors 和 G2EW 头部核查现有张量，通过两个可执行文件的帮助选项确认开关，并检查 18128 的健康端点。当前进程仍在运行。本轮没有部署或验收 MTP 运行时。
