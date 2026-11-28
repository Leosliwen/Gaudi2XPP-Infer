# 双卡 Gaudi2 运行 Qwen3.8 Flash Next FP8

2026 年 11 月 28 日，在 `/nvme/GaudiInfer-FlashNext` 原有 C++ / SynapseAI 实现上完成，检查点位于 `/nvme/models/Qwen3.8-Flash-Next-FP8`。原目录没有 Git 元数据。工作前保存了源码快照，`source.patch` 记录从用户基线到交付版本的完整差异。

## 拓扑与数据路径

| 阶段 | 设备 BDF | 权重和计算 |
|---|---|---|
| Stage 0 | `0000:02:00.0` | 输入嵌入、PLE、语言层 0–23 |
| Stage 1 | `0000:03:00.0` | 语言层 24–47、HyperConnection 汇合、LM head |

两卡均为 HL-225 96 GiB，位于 NUMA 节点 0，经同一 PCIe 根总线上的两个根端口连接。sysfs 实测当前链路 **8 GT/s ×16，即 Gen3 ×16**。端点报告最大链路为 Gen4 ×16。驱动为 `1.24.1-b336d5e`。详见 `runs/codex-pp2-20261128/topology.log`。

Stage 1 导出接收 HBM 的 DMA-BUF，进程间 Unix socket 只传递描述符。Stage 0 导入后，通过 SynapseAI `DRAM_TO_DRAM` 把激活直接推到对侧 HBM。共享内存负责请求通知、argmax 和按需读取的 logits。64 token 预填充分块支持 Stage 0 计算下一块和 Stage 1 计算上一块重叠。重用对侧接收缓冲区前会等上一块完成。单请求 decode 受自回归依赖约束，按 Stage 0、传输、Stage 1 顺序执行。

## 改动文件

| 文件 | 改动 |
|---|---|
| `include/g2fn/p2p_comm.hpp`、`src/p2p_comm.cpp` | 将提交与回收分开，保留一个在途请求。分别控制计算 LM head 和复制 logits。添加两种实际激活尺寸的 PCIe 逐字节验证、DMA-BUF 错误详情、worker 退出检测、限时等待与清理。在设备关闭前解除导入映射。 |
| `include/g2fn/flash_next.hpp`、`src/flash_next.cpp` | 实现预填充分块重叠和串行对照。验证权重配置、层范围、设备及上下文。中间分块跳过 LM head。修正 QSA 固定分桶的 K/V 容量、稀疏查询暂存覆盖和临时 Q 缓冲区生命周期。 |
| `src/graph.cpp` | 共享 workspace 增长时先同步设备，再释放旧存储。 |
| `src/weights.cpp` | 检查权重头、数据区及各张量的文件边界。 |
| `include/g2fn/ple_host.hpp`、`src/ple_host.cpp` | 要求完整 PLE 分片并校验形状和映射范围。缺片或非法行索引时直接报错。 |
| `tools/convert_flash_next.py` | 生成 PLE 元数据时验证 safetensors 索引与文件范围，验证后原子替换元数据。 |
| `apps/g2fn_cli.cpp`、`apps/g2fn_server.cpp` | 接入 P2P 验证和请求长度检查。CLI 增加串行对照，报告预填充重叠时间，并正确显示零次 decode。 |
| `tools/verify_pp2.py` | 验证真实模型的短文本和 logits 数量、有限性、argmax，检查两种 P2P payload。可选记录串行与重叠的时间和 logit 差异。 |

源码构建通过。一次临时诊断开启了 SynapseAI 节点的确定性属性。纯串行仍能复现数值波动，因此该实验开关已撤回，日志保留在 `fixture-*-deterministic-*.log` 和 `deterministic-logit-differences.log`。

## 复现

```bash
cd /nvme/GaudiInfer-FlashNext
export G2E_RECIPE_CACHE="$PWD/recipe_cache"
cmake --build build --target g2fn_cli g2fn_server -j 6
model=/nvme/models/Qwen3.8-Flash-Next-FP8
pack=packs/flashnext-fp8-pp24

./build/g2fn_cli --model-dir "$model" \
  --stage0 "$pack/stage0.g2w" --stage1 "$pack/stage1.g2w" \
  --ple-meta "$pack/ple_meta.json" --verify-p2p \
  --prompt '中国的首都是哪里？只回答城市名。' --max-tokens 32

./build/g2fn_server --model-dir "$model" \
  --stage0 "$pack/stage0.g2w" --stage1 "$pack/stage1.g2w" \
  --ple-meta "$pack/ple_meta.json" --host 127.0.0.1 --port 8000
```

完整 pack 保存在上述目录。重新转换时可使用已安装 NumPy 的 Python 向一个新目录生成。

```bash
OPENBLAS_NUM_THREADS=1 /nvme/GaudiInfer/.venv/bin/python \
  tools/convert_flash_next.py "$model" packs/flashnext-fp8-pp24-new \
  --split-layer 24 --workers 12
```

路由专家沿用项目原有转换策略，从检查点的块级 E4M3 及 scale 解码，再转成 Gaudi2 FP8 和逐行 scale。其余适用的文本权重保留 BF16，PLE n-gram 表映射在主机。验收范围是文本生成。视觉编码和 MTP 推测解码未接入本次双卡运行。

## 验收记录

日志目录为 `/nvme/GaudiInfer-FlashNext/runs/codex-pp2-20261128`。检查点的 131 个 safetensors 分片和 152,089 个索引条目通过文件范围检查，实际运行映射了 128/128 个 PLE 分片。上下文超限、缺少必要 PLE 元数据和无效第二张卡均覆盖了失败路径。

| 检查 | 结果 |
|---|---|
| 完整权重 | 两个阶段各加载 24 层。Stage 0 文件 65,565,265,920 字节，Stage 1 文件 65,512,714,240 字节。 |
| PCIe P2P | Stage 0 → Stage 1 的设备内存传输分别通过 20,480 字节和 1,310,720 字节逐字节检查，对应 1 和 64 个 token 的激活。 |
| 完整模型 CLI | 英文首都题生成 `Paris`，使用聊天模板的算术题生成 `4`。两题各得到 248,320 个有限 logits。英文首都题的 15 个解码 token 耗时 487.4 ms，约 30.8 tokens/s。 |
| 完整模型 HTTP | `/health` 和 `/v1/models` 通过。中文聊天返回 `北京`。英文 SSE 返回 `Paris` 和 `[DONE]`。超过服务上下文上限 3,072 token 的请求被拒绝。 |
| 稀疏注意力 | 四层包先通过 2,190 token 输入和 2 token 解码。随后用完整模型对 2,608 token 输入执行稀疏 QSA，HTTP 端到端 7.783 秒，返回 `Paris`。 |
| 229 token 预填充 | 两次重叠运行分别为 1,048.0 ms 和 1,032.6 ms，218.5–221.8 tokens/s。两次串行分别为 1,760.1 ms 和 1,776.5 ms，128.9–130.1 tokens/s。实测阶段重叠分别为 745.07 ms 和 714.69 ms。 |

229 token 对照采用同一提示和两个相同权重包，预填充加速约 1.68–1.72 倍。四次运行的 248,320 个 logits 均为有限值，首选 token ID 均为 271。首轮串行和重叠的最大绝对 logit 差为 1.886。串行自身重复差为 1.961，重叠自身重复差为 2.238。原始未修改的串行 CLI 在 360 token 四层样例上也能复现波动，最大绝对差 0.213。诊断在 Stage 0 第一层、首次跨卡传输前已观测到差异。第一轮的逐位一致性验收未通过。修复和复测结果见后文。

初次把算术题作为裸文本续写时，模型输出了重复的算式。使用检查点的聊天模板后返回 `4`。原始结果保留在 `real-validation.log`。服务验收使用本机临时端口，结束后测试进程已退出。

下列命令运行 P2P 和短问答验收。追加 `--compare-prefill` 可重现串行与重叠的性能和数值对照。该选项默认要求 logits 完全相同。第一轮的失败记录保留在原日志目录，修复后的复测见下节。

```bash
python3 tools/verify_pp2.py --cli ./build/g2fn_cli \
  --model-dir "$model" --stage0 "$pack/stage0.g2w" \
  --stage1 "$pack/stage1.g2w" --ple-meta "$pack/ple_meta.json" \
  --pci0 0000:02:00.0 --pci1 0000:03:00.0 \
  --output-dir runs/codex-pp2-20261128
```

主要日志包括 `build-final.log`、`convert-pp24.log`、`real-validation-chat.log`、`real-http-validation.log`、`real-repeat-comparison.log`、`baseline-original-logit-differences.log` 和 `negative-tests.log`。每次的命令、输出和对照数据保存在 `verify-pp2-yyruwk3d`。最终源码差异和 12 个改动文件的校验清单位于日志目录下的 `source.patch` 和 `source.sha256`。

## 数值一致性修复

**2026-11-28 第二轮。** 复用原 24/24 权重包。四层包的首个 64 token 分块上，输入、零初始化的 SSM 和卷积状态，以及卷积输出在重复进程间逐字节一致。随后的 GDN SSM 输出和 `hyper_mid` 首先出现差异，发生位置在第一次 PCIe 传输前。进程级确定性设置、关闭 MME common-dimension 并行、单独关闭 TPC 广播融合均未解决该测试的重复差异。关闭整个 TPC 图融合可得到稳定 logits，但完整模型 229 token 重叠预填充耗时上升到约 1.75–1.78 秒，短问答解码约 21–22 tokens/s。只关闭 `fn_gdn_pre_64` 的 TPC 图融合也能消除测试中的差异，因此交付采用这一范围更小的方案。GDN 仍由 Gaudi2 执行。

| 文件 | 本轮改动 |
|---|---|
| `include/g2fn/graph.hpp` | 增加 recipe 编译时的 TPC 融合选项，默认使用当前编译器配置。 |
| `src/graph.cpp` | 在进程内串行配置和编译，按需临时关闭 TPC 融合，完成或失败后恢复配置。新的 recipe 缓存键包含实际融合状态。移除 `G2E_REUSE_PREFILL_CACHE` 的同名回退，防止取到旧融合 recipe。 |
| `src/flash_next.cpp` | 在两张卡上，只为 64 token GDN 预填充图关闭 TPC 融合。 |
| `tools/verify_pp2.py` | 新增 `--repeat-prefill N` 和 `--prefill-prompt-file PATH`。每次运行和首次串行比较，零容差下直接比较 F32 文件字节，并记录每次 argmax、差值与耗时。 |

测试与源码差异保存在 `runs/codex-pp2-consistency-20261128`。其中 `probe` 是本轮隔离诊断的源码副本，`add-tracing.py` 记录临时逐张量探针，`decode_replay.cpp` 记录解码回放方法。项目根目录的正式应用无需探针即可启用修复。使用前面的 Python 验收命令追加 `--compare-prefill --repeat-prefill 2` 可复测。诊断长输入在该日志目录的 `sparse-prompt.txt`。首次运行会编译新缓存键的 recipe。

正式构建使用默认参数启动，验收结果如下。

| 测试 | 结果 |
|---|---|
| 229 token 预填充 | 两次串行和两次流水线，每次 248,320 个 FP32 logits 逐字节相同，最大绝对差值 `0`，argmax 均为 271。流水线 1,045.0–1,058.5 ms，串行 1,784.2–1,794.3 ms，加速约 1.69–1.72 倍。 |
| 12 步解码回放 | 对 229 token 输入比较首行和每一步的 248,320 个 FP32 logits。两种调度的 13 行逐字节一致。每种调度还插入另一个请求，然后重置并回放，13 行仍一致。 |
| 2,533 token 稀疏 QSA | 两种调度的预填充 logits 和 8 个生成 token 的文本逐字节一致。流水线预填充 7.103 秒，串行 13.906 秒，约 1.96 倍。该裸提示在前 8 个 token 内输出推理开头，因此这里以序列一致性验收。 |
| 问答与 PCIe | 英文首都题生成 `Paris`，聊天模板算术题生成 `4`。短问答的 15 步解码为 32.00 tokens/s。两种 PCIe P2P payload 再次通过逐字节检查。 |
| HTTP 同进程回放 | 关闭思考并使用贪心解码，202 token 的中文问答在插入另一个请求后重放，两次均返回 `北京`，token 用量一致。见 `final/http-replay.json`。 |

复测日志为 `final/verify.log`、`final/verify-pp2-mtoqd39i/prefill-comparison.json`、`final/decode.log` 和 `final/sparse.log`。本轮 4 个文件的完整差异和校验清单为 `consistency.patch` 和 `consistency.sha256`，基线是上一轮的交付版本。
