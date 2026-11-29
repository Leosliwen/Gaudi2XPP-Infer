# Gaudi2XPP-Infer

在两张 Gaudi2 PCIe 卡上运行 Qwen3.8-Flash-Next-FP8 的 C++ / SynapseAI 文本推理服务。模型按 24/24 层切成两个流水线阶段，激活通过 PCIe P2P 直接从第一张卡的 HBM 传到第二张卡。HTTP 服务提供 OpenAI 兼容的普通和 SSE 流式聊天接口。

## 已实现的优化

- **PP2 与 PCIe P2P**。Stage 0 运行输入嵌入、PLE 和语言层 0–23。Stage 1 运行语言层 24–47 和 LM head。长提示按块预填充，两个阶段可处理相邻分块。中间分块跳过 LM head。
- **v8s FP8 路径**。两卡使用转换后的 FP8 权重包和融合的逐层解码图。QSA 按上下文长度选择稠密或稀疏注意力路径，各会话保留独立的 QSA KV、索引和 GDN 状态。
- **原生 MTP**。从原始检查点提取草稿层，在 Stage 1 本地生成最多三个连续候选。两张卡在同一个短窗口里验证 seed 和候选。窗口内的路由专家去重，验证后只提交接受的前缀。启用 `--mtp` 后，省略 `temperature` 时默认使用 `0`，显式使用非零温度时走普通采样。
- **NUMA 本地 PLE**。`--ple-local-copy` 在启动时预读 128 个 FP8 PLE 分片。CPU 查表后只上传本次需要的 BF16 向量。部署通过启动命令指定 CPU 和内存节点，实测 47.684 GiB 的 PLE 数据页都在两张 Gaudi2 所在的 NUMA 0。
- **动态 KV 预算与主机前缀缓存**。两卡按共同的 token 预算接纳请求。当前部署使用 1,310,720 个预留 token 和 32 GiB 主机缓存。空闲槽位被覆盖或驱逐时，可保存主模型及 MTP 的前缀状态，按 token 匹配回载。一个 6,487 token 请求在驱逐后重放，实测从主机回载 6,144 个 token，生成结果保持一致。

## 当前并发模式（“伪 8 并发”）

`--slots 8` 允许 8 个请求同时持有会话和显存状态。它们共用一条双卡流水线，**每个解码步骤只处理一个会话，8 个会话按步骤轮转**。当前预填充按请求提交，同一请求内仍有两卡分块重叠。日志里的单路 decode tok/s 包含等待其他会话使用引擎的时间。

实测峰值达到 8 个活动槽位。1,310,720 token 的预算可为 5 个会话各预留 256K，实际并发取决于提示加最大生成量向上取整后的 KV 容量。验收覆盖 8 路短请求和单路近满 256K。8 路生成结果、停止原因和 token 计数均与原单槽 MTP 服务一致。

## 实测速度

测试平台为两张 HL-225 Gaudi2，各 96 GiB HBM，PP24/24、PCIe P2P、NUMA 0。下表是 `690d6bd` 版本的单行 MTP 基线，单个 SSE 请求前缀未命中，每次生成 128 token。decode 速率采用服务日志口径，用首 token 之后生成的 token 数除以解码墙钟时间。

| 输入 token | Prefill 耗时（ms） | Prefill（tok/s） | Decode（tok/s） |
| ---: | ---: | ---: | ---: |
| 512 | 287.0 | 1,784.2 | 110.6 |
| 1,024 | 391.6 | 2,615.1 | 108.4 |
| 2,048 | 624.4 | 3,279.9 | 100.0 |
| 4,096 | 949.4 | 4,314.5 | 104.1 |
| 8,192 | 1,652.0 | 4,958.9 | 103.0 |
| 16,384 | 3,002.3 | 5,457.1 | 77.4 |
| 32,768 | 6,296.5 | 5,204.2 | 98.3 |
| 65,536 | 12,998.9 | 5,041.6 | 76.8 |
| 131,072 | 37,685.0 | 3,478.1 | 95.1 |

- **MTP 对照**。同一单流代码用例输入 32 token、生成 48 token。普通解码 **89.3 tok/s**，开启 MTP 后 **111.9 tok/s**，贪心输出一致。该用例接受了 23/23 个候选，实际加速随接受率变化。
- **8 路轮转**。每路输入 1,024 token、生成 128 token 时，单路 **10.6–13.4 tok/s**。另一次 8 路短请求验收共生成 407 token，客户端整批耗时 4.94 秒，端到端聚合输出约 **82.4 tok/s**，含预填充。
- **近满 256K**。262,107 token 输入中从主机回载 2,048 token，新预填充 260,059 token，日志速率 **2,621.7 tok/s**，端到端 **99.59 秒**，生成 1 token。该用例用于验证长上下文。

线上测速日志为 `packs/native-mtp/live-current.log`，并发与回载验收为 `packs/native-mtp/slots-fifo-validation.log`，长上下文验收为 `packs/native-mtp/slots-256k-validation.log`。日志、模型、权重包和编译缓存留在部署机。

V9 整窗验证用相同的 38 token 代码提示生成 160 token。普通贪心解码为 **80.78 tok/s**，K=3 验证图热态为 **98.45 tok/s**，首次生成该组验证图时为 **73.54 tok/s**。端到端文本逐字节一致。独立的 HTTP 对拍涵盖代码、散文、SSE 和 2,757 token 的稀疏 QSA 前缀回放。实测及与 Strata 的实现对照见 [V9 验证记录](MTP_INTEGRATION.md#v9-多-token-验证)。

## 构建与启动

在装有 Gaudi 驱动、SynapseAI SDK、`tpc-clang`、`objcopy`、C++20 编译器、CMake 3.24+ 和 `numactl` 的 Linux 主机上构建。下面用当前部署的节点和权重路径举例。

```bash
cmake -S . -B build-slots -DCMAKE_BUILD_TYPE=Release
cmake --build build-slots --target g2fn_server -j 8

model=/nvme/models/Qwen3.8-Flash-Next-FP8
pack=/nvme/GaudiInfer-FlashNext/packs/flashnext-fp8-pp24-v8s
draft="$PWD/packs/native-mtp/mtp.g2w"

# 已有原生 MTP 权重包时可跳过此命令。转换需要 Python 和 NumPy。
python3 tools/convert_flash_next.py "$model" "$(dirname "$draft")" --stages mtp --workers 5

OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE G2E_RECIPE_CACHE="$PWD/recipe_cache" \
numactl --cpunodebind=0 --membind=0 ./build-slots/g2fn_server \
  --model-dir "$model" \
  --stage0 "$pack/stage0.g2w" --stage1 "$pack/stage1.g2w" --ple-meta "$pack/ple_meta.json" \
  --pci0 0000:02:00.0 --pci1 0000:03:00.0 --host 127.0.0.1 --port 18128 \
  --max-ctx 262144 --ple-local-copy --verify-p2p --mtp "$draft" --mtp-k 3 \
  --slots 8 --kv-pool-tokens 1310720 --kv-offload-gib 32 --kv-offload-min-tokens 1024
```

```bash
curl -fsS http://127.0.0.1:18128/health
curl -fsS http://127.0.0.1:18128/stats
tail -F /nvme/GaudiInfer-FlashNext/runs/codex-mtp-git/packs/native-mtp/live-current.log
```

`/stats` 显示当前与峰值活动槽位、KV 预算、主机缓存容量和回载命中数。服务日志中的 `[REQ]`、`[MTP]` 和 `[KV]` 分别记录推理速度、候选接受和前缀卸载与回载。

## 下一目标：8 路批量并行解码

让调度器每轮收集最多 8 个活跃会话的待解码 token，两张 Gaudi2 按同一批次完成各自的 PP 阶段，并用 PCIe P2P 传输批量激活。各路独立维护 KV、QSA 索引和 GDN 状态，并分别提交或回滚 MTP 候选。将长提示的预填充按块调度，减少对正在解码请求的阻塞。

验收使用相同提示和生成长度，对比当前轮转版和批量版在 1、2、4、8 路下的聚合输出吞吐、单路 decode 速率、首 token 延迟及后续 token 间隔的 P50/P95。用贪心回放检查输出一致性，用长短混跑检查调度延迟和显存峰值。

实现细节和历史验收见 [PP2 变更记录](CHANGELOG_PP2.md) 与 [MTP、NUMA 和 KV 缓存记录](MTP_INTEGRATION.md)。
