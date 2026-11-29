# GaudiInfer Flash Next 原生 MTP 接入核查

2026-11-28，在服务器上核对了当时的 v8s 双卡服务、FP8 原始检查点和本机的 DFlash2 草稿权重。本文保留各阶段的开发和验收记录，当前功能与启动说明见 [README](README.md)。

## 当前硬件和文件

| 项目 | 实测 |
|---|---|
| 在运行的服务 | `/nvme/GaudiInfer-FlashNext/build/g2fn_server`，PP24/24，端口 18128，`--max-ctx 262144`。 |
| 活跃权重包 | `packs/flashnext-fp8-pp24-v8s/stage0.g2w` 和 `stage1.g2w`。分别覆盖层 0–23 和 24–47，约 59.805 / 59.165 GiB。逐包解析 G2EW 头部，未发现 MTP 或其他草稿张量。 |
| 原生 MTP | `/nvme/models/Qwen3.8-Flash-Next-FP8` 的 `text_config.mtp_num_hidden_layers=1`，`mtp_use_dedicated_embeddings=false`。从索引找到 28 个分片里的 3,101 个 `mtp.*` 张量，逐项验证实际 safetensors 头部、键名和数据范围。权重净大小 2,698,026,496 字节，约 2.51 GiB。包括 1,536 个 FP8 专家矩阵、对应的 block scale、输入投影、HyperConnection、全注意力层和共享专家。 |
| DFlash2 | `/nvme/strata-gaudi2/models/qwen3.8-flash-next-dflash2` 声明 `DFlash2DraftModel`，5 层 BF16、草稿块大小 8，使用目标模型层 `[5, 15, 25, 35, 45]` 的特征。文件的 81 个张量包含候选选择器和动态卷积。 |

内置 MTP 和 DFlash2 是两种草稿方式。当前 FP8 原始检查点已包含所需的原生 MTP 权重。DFlash2 需要自己的草稿模型运行器、目标多层特征和验证器。发布方的示例使用带特征捕获补丁的 SGLang。[Inco AI DFlash2 模型卡](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) · [Qwen FP8 检查点](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8)

## v8s 基线的缺口

- `tools/convert_flash_next.py` 当前只遍历主干的 `model.language_model.layers.*`，再打包嵌入和输出头。原生 MTP 需要从本地 `mtp.*` 转成额外 Gaudi 权重包，沿用现有 FP8 block scale 解码和专家重定标。
- `src/flash_next.cpp` 的 Stage 1 当前对最后一个有效位置执行 LM head。原生 MTP 宜放在 Stage 1，使用该卡上的主干 pre-head 四路 HyperConnection 残差和共享 LM head，并从主干嵌入权重取得对齐到下一位置的 token embedding。草稿层需要独立 KV 状态。若在 Stage 1 复制 embedding，需计入 HBM。
- 两卡需要短窗候选验证。当前 `decode_step` 每次消费一个 token，批量预填充最小图尺寸为 64，现有 P2P mailbox 只返回最后一个位置的 argmax 或 logits。首个验收目标是 2–4 token 的验证窗、每位置 argmax，以及提交通过的前缀。候选不匹配时，恢复两卡 GDN/PLE 状态及 QSA 有效位置，处理跨 4-token 分组的压缩索引，再继续解码。已有前缀 checkpoint 可作为基础，现实现只保存 GDN/PLE 状态。
- 贪心模式先验收。用现有单 token v8s 作为基线，覆盖完全接受、部分接受、首个候选被拒绝、EOS、重复请求和稀疏 QSA 长上下文。短窗图改用了不同计算形状时，验收必须比较实际 token ID。逐位 logits 一致性单独测量。采样模式需要正规的概率接受与拒绝修正。
- 当前服务在 262K 配置下，`hl-smi` 对两张卡均报告 98,304 MiB 已用。该值不能代替 SynapseAI 可用分配量。MTP 权重、draft KV、embedding 和验证工作区应在实验实例实测，先以较短上下文隔离验证。

本机 `/nvme/strata-gaudi2/build-release/strata-hpu --help` 已列出 `--mtp RUNTIME_DIR` 和 `--spec T`。对应实现位于 `/nvme/strata-gaudi2/source/hpu/src/mtp.cpp`、`mtp_weights.cpp` 和 `mtp_window_flow.cpp`。该参数接收 Strata 自身的 MTP 权重格式，可参考其 Gaudi2 实现。当前 v8s 的 `g2fn_server --help` 没有该选项。

## 初始核查记录

保存本核查记录。通过 safetensors 和 G2EW 头部核查现有张量，通过两个可执行文件的帮助选项确认开关，并检查 18128 的健康端点。当前进程仍在运行。初始核查阶段尚未部署 MTP。后续改动和验收记录见下方。

## 原生 MTP 开发

v8s 基线提交为 `b731b07`。本节更新的是 `codex/native-mtp` 分支。源码提交和运行文件分开管理，模型、权重包、recipe 缓存与测量日志均通过 `.gitignore` 留在部署环境。实验工作区为 `/nvme/GaudiInfer-FlashNext/runs/codex-mtp-git`。

| 提交 | 改动 |
|---|---|
| `c6de15e` | `convert_flash_next.py --stages mtp` 从原始 FP8 checkpoint 单独打包 draft layer。复用专家 FP8 重定标，保留 BF16 嵌入和投影，复用 Stage 1 的 LM head。实机生成 31 个打包条目，数据约 3.70 GiB。 |
| `38049e8` | 增加 Gaudi2 MTP 草稿计算，使用目标 residual 与共享 embedding，运行草稿 attention、HC、FP8 MoE 和共享 LM head。独立 probe 验证了 248,320 个有限 logits，连续预测两个候选，并在回滚后逐字节复现 logits。 |
| `364354e` | 首轮 CLI 实验以 64 行预填充图验证两个有效位置。代码样例的贪心文本逐字节一致，12/12 个候选被接受，但解码仅为 26.17 tokens/s。 |
| `625a4ed` | 切换为单 token 图上的 PP 重叠验证。Stage 1 计算当前真实 token 时，Stage 0 先计算草稿候选。候选匹配后才把激活传到 Stage 1。拒绝时仅回滚 Stage 0 到已确认位置，Stage 1 始终使用原有单 token 图。 |
| `915a36d` | 增加 HTTP 服务的 `--mtp` 参数，贪心路径支持普通和 SSE 流式响应。已保存的前缀检查点附带 MTP 草稿行位置和末行残差，继续复用目标前缀。 |
| `2b3f727` | 增加 `tools/verify_mtp.py`，对照普通解码与原生 MTP，校验生成文本、SSE、token 用量、前缀复用和长上下文。 |

单流代码样例，32 token 输入、48 token 生成。选用生产 v8s 的 24/24 pack，两个运行的贪心输出逐字节一致。普通解码为 89.30 tokens/s，MTP 重叠版为 111.90 tokens/s，约 1.25 倍，接受 23/23，实测阶段重叠 127.70 ms。这是单条代码用例，性能取决于候选接受率。

批量预填充提交为 `fd6a6fc` 和 `6a21f18`。已知前缀批量写入草稿 K/V，验证修复了批量 RoPE 固页缓冲区大小。最终 HTTP 验收在 `packs/native-mtp/mtp-http-wfl3rueh`，普通和 SSE 生成的内容、停止原因、输入输出 token 数全部匹配。共接受 71/82 个候选，覆盖 11 次拒绝。2,757 token 稀疏 QSA 重放复用了 2,048 个前缀 token。同一重放的预填充耗时是普通模式 480.5 ms、MTP 490.0 ms。首次长请求为 961.0 ms 和 1,404.9 ms，包含新 MTP recipe 的首次编译。最终 HTTP 中，代码流式解码为 94.2 → 112.1 tokens/s，故事流式为 93.9 → 98.7 tokens/s。

已在原端口 18128 以 `--max-ctx 262144` 启动 MTP 分支。短代码请求显示实际候选被接受。9,125 token 长请求生成 `Paris`，另有普通采样请求通过。262K 是服务启动配置，端到端已测最长请求为 9,125 token。部署的进程与测试结果保存在 `packs/native-mtp/live-mtp.pid`、`live-mtp-final.log` 和 `live-validation.json`。原 v8s 启动参数保存在 `packs/native-mtp/v8s-service.json`。

### 启动与复现

以下为实验工作区命令。原服务部署目录和工作区路径不同。

```bash
base=/nvme/GaudiInfer-FlashNext
cd "$base/runs/codex-mtp-git"
model=/nvme/models/Qwen3.8-Flash-Next-FP8
pack="$base/packs/flashnext-fp8-pp24-v8s"
export G2E_RECIPE_CACHE="$PWD/recipe_cache"

# 此步骤已有产物时可跳过。
OPENBLAS_NUM_THREADS=1 /nvme/GaudiInfer/.venv/bin/python \
  tools/convert_flash_next.py "$model" packs/native-mtp --stages mtp --workers 5
cmake -S . -B build
cmake --build build --target g2fn_cli g2fn_server g2fn_mtp_probe -j 8
./build/g2fn_mtp_probe packs/native-mtp/mtp.g2w "$pack/stage1.g2w" 0000:03:00.0

./build/g2fn_server --model-dir "$model" --stage0 "$pack/stage0.g2w" \
  --stage1 "$pack/stage1.g2w" --ple-meta "$pack/ple_meta.json" \
  --host 127.0.0.1 --port 18128 --max-ctx 4096 --mtp packs/native-mtp/mtp.g2w
```

HTTP 服务启动时指定 `--mtp` 后，省略 `temperature` 的请求默认采用 `0`，因此客户端可直接使用贪心候选验证。显式传入非零温度则沿用普通采样。未配置 MTP 的服务默认仍为 `0.6`。验收脚本用显式贪心基线对照开启 MTP 后省略温度的请求，保持目标权重、上下文上限及提示一致。如需回退，可使用 `b731b07` 的 v8s 基线或按已保存的参数启动原可执行文件。

## NUMA、并发与主机前缀缓存

- 两张 Gaudi2 都挂在 NUMA 0。部署通过 `numactl --cpunodebind=0 --membind=0` 绑定两个 PP 进程及其线程。
- `--ple-local-copy` 启动时把 128 个 PLE FP8 分片复制到按进程内存策略分配的匿名内存，随后释放文件映射。实机核对 47.684 GiB PLE 页全部位于 NUMA 0。CPU 查表后继续向卡 0 上传 BF16 向量。
- `--slots 8 --kv-pool-tokens 1310720` 为两张卡统一做容量准入。每个槽位按输入和最大生成量预留 KV 容量，容量向上取到 QSA 所用的 4K 至 256K 桶。权重、工作区和检查点缓冲区由槽位共用。每个会话独立保存 QSA、GDN、PLE 和 MTP 状态。预填充仍使用原来的双卡流水线，解码按请求轮换。
- `--kv-offload-gib 32 --kv-offload-min-tokens 1024` 在空闲槽位被覆盖或驱逐时把可复用的提示前缀移入主机缓存。缓存同时保存两段的 BF16 KV、QSA 索引、GDN/PLE 状态和 MTP 草稿 KV、末行残差。按 token 精确匹配，回载前缀后继续预填充。主机缓存按最近使用时间驱逐。
- `GET /stats` 返回槽位、峰值并发、已预留 KV 容量、主机缓存字节数和回载命中数。服务日志的 `[REQ]`、`[MTP]` 和 `[KV]` 分别记录生成、草稿接受和前缀缓存活动。

在 `/nvme/GaudiInfer-FlashNext` 下可用以下命令启动当前部署。

```bash
run=/nvme/GaudiInfer-FlashNext/runs/codex-mtp-git
p=packs/flashnext-fp8-pp24-v8s
OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE G2E_MEMSTAT=1 \
G2E_RECIPE_CACHE="$run/recipe_cache" \
G2E_TPC_LIB=/nvme/GaudiInfer-FlashNext/build/tpc/flashinfer_gaudi/libflashinfer_gaudi_kernels.so \
numactl --cpunodebind=0 --membind=0 "$run/build-slots/g2fn_server" \
  --model-dir /nvme/models/Qwen3.8-Flash-Next-FP8 \
  --stage0 "$p/stage0.g2w" --stage1 "$p/stage1.g2w" --ple-meta "$p/ple_meta.json" \
  --host 0.0.0.0 --port 18128 --max-ctx 262144 --ple-local-copy --verify-p2p \
  --mtp "$run/packs/native-mtp/mtp.g2w" --slots 8 --kv-pool-tokens 1310720 \
  --kv-offload-gib 32 --kv-offload-min-tokens 1024
```

`/nvme/GaudiInfer-FlashNext/runs/codex-mtp-git/packs/native-mtp/live-current.log` 指向当前服务日志。原单槽版本的可执行文件仍在同一工作树的 `build/g2fn_server`，原日志是 `live-default-verified-1.log`。

实机验收混合了 4 条普通 HTTP 请求和 4 条 SSE 请求，峰值活动槽位为 8，8 条输出、停止原因和生成 token 数都与原单槽 MTP 服务一致。用不同请求驱逐显存槽位后，6,487 token 的 SSE 重放从主机回载了 6,144 个前缀 token，输出仍与原服务一致。另验收了非零温度和 41,627 token 稀疏预填充。验证日志保存在 `packs/native-mtp/slots-fifo-validation.log` 和 `packs/native-mtp/slots-long-validation.log`。

单路 262,107 token 请求完成生成，命中 2,048 个主机前缀 token，新预填充 260,059 个 token。两卡均分配了 5.00 GiB 的 256K QSA 预填充工作区，MTP 接受 1 个候选，结果为 `Paris`。该请求总耗时 99.59 秒，记录在 `packs/native-mtp/slots-256k-validation.log`。总容量可以预留五个 256K 槽位，验收覆盖一路接近满长和八路短请求。

## V9 多 token 验证

继续开发时，Linux 工作树已有未提交的 V9 实现。它在卡 1 上生成多步草稿链，两张卡用一个短验证窗口计算目标模型，校验每个位置的 argmax，并按连续接受的长度提交 GDN、PLE 和草稿状态。现有日志中的一个短提示在原型上输出逐字节一致，解码为 39.98 tok/s。原型源码快照和原始算子测试结果保存在部署机的 `packs/native-mtp/v9-initial-snapshot` 和 `packs/native-mtp/v9-operator-baseline.log`。

| 改动 | 实现 |
| --- | --- |
| 专家路由 | 每个专家使用一个 32 位路由字记录专家 ID 和各 token 的路由槽，Gate/Up 和 Down 共用这份设备端路由表。同一专家的权重块由路由到它的多行共同使用。 |
| Gate/Up 精度 | 输入在验证图上统一重排为 TPC 的偶列、奇列顺序，去重算子保持完整输入宽度的累加和原 SiLU 实现。分割输入轴的实验更快，但散文样例产生分岔。 |
| Down 归并 | 批量投影先输出各专家的 FP32 贡献，再用每行原始 Top-K 的槽位顺序和 FMA 归并。这样共享权重读取仍成立，归并的运算顺序与逐行基线一致。 |
| 草稿 staging | token ID 和 RoPE 使用两份固页 staging。每次上传后记录 DMA 完成事件，CPU 等到该槽位的 DMA 完成才写入下一批。观测确认行时可以连续入队。 |
| 草稿注意力 | 草稿层保留 2,048 token 的局部窗口。短提示和完整窗口的 BF16 mask 在启动时一次性上传到卡 1，预测时直接选行。目标模型的上下文和验证规则沿用原配置。 |
| 回滚提交 | 跨进程 mailbox 增加接受长度通知。卡 1 算出接受长度后，卡 0 开始提交本地状态，卡 1 同时提交本地状态并准备下一组草稿。 |
| 稀疏 QSA | 稠密验证图绑定预计算因果 mask。稀疏验证图使用 gather 算子生成 mask，跳过查找不存在的 `qsa_mask` 输入。 |
| GDN 访存 | 32 行值向量分块先加载 BF16 向量，再从本地向量组广播需要的 lane。用非零输入比较验证窗口和接受长度 1–4 的提交，输出与状态哈希均一致。四行验证从 135.6 降到 112.2 µs，提交三行从 71.8 降到 55.1 µs。 |
| 启动参数 | 配置 `--mtp` 后默认 `--mtp-k 3`，使用一个 seed 和最多三个草稿 token 的 V9 验证窗口。 |

参考部署机上 Strata `c0c2933` 的 `hpu/tpc/gdn_step_rows4.c` 和 `hpu/tpc/fp8_gemv_colpair.c`。前者展示如何减少 TPC 的标量全局读取，促成了上面的路由字改动。后者按输入列对重排 FP8 权重，让每个 SIMD lane 对应一个输出行，省去横向求和。采用列对布局需要同时适配权重转换以及各解码和预填充路径的读取方式。

单卡 Gate/Up 微基准中，原始四行专家去重为 855 µs。仅展平索引空间为 1,022 µs，输入分区实验为 563 µs，打包路由和预取后该分区实验为 314 µs。完整输入宽度的独立非零输入对拍中，四行去重输出的 25,600 个 BF16 元素全部与逐行参考一致。原始和定位阶段日志保存在 `packs/native-mtp/v9-continuation`。

最终整窗版在独立 Down 对拍中也通过，10,240 个 BF16 元素全部一致。双卡用 38 token 同一提示生成 160 token，普通贪心 80.78 tok/s，K=3 首次运行 73.54 tok/s，热态 98.45 tok/s，输出逐字节一致，热态接受 116/129 个草稿。HTTP 用例覆盖普通请求、SSE、散文、2,757 token 稀疏 QSA 和前缀回放，输出、结束原因和 token 用量全部一致，总计接受 110/166 个候选。对应日志为 `dedup-ordered*.log`、`operators-exact-{gu,down}.log` 和 `http-k3-ordered.log`。
