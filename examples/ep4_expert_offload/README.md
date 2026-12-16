# 四卡 910B2 上的 DeepSeek-V4-Flash-0731 W8A8 专家卸载

这是单机 TP4/EP4、单并发的离线实验。启动脚本只在示例目录生成隔离的插件副本，仓库原有的推理入口和默认行为保持不变。原型沿用 MRV2 和原生 W8A8 动态量化。默认使用 Eager，可选单 token Decode ACL Graph。

复现实验使用 4 张 64 GiB 的 910B2，主存配额 256 GiB。软件版本为 vLLM `62d4bc3`、vLLM-Ascend `c8832bffa`、CANN 9.3.0.P257、PyTorch 2.10.0 和 torch_npu 2.10.0.post7。请使用已编译且版本匹配的插件，运行时会校验补丁插入点。

在一次 33 个输入 token、128 个输出 token 的中文单流对照中，43 层 Eager 与图回放生成的 128 个 token 和各步前三名对数概率一致。纯解码吞吐分别为 2.25 和 1.68 tok/s。图模式的 127 个解码步全部回放，每层仍等待主机回调完成专家交换。该结果只代表这一组输入和硬件配置。

## 在相同镜像中运行

从仓库根目录进入示例目录。确认四张 NPU 空闲、主存充足，并预先准备完整的 Eco-Tech 0731 W8A8 权重。`P4_ASCEND` 指向包含已编译扩展的 `vllm_ascend` 包目录。每次运行使用新名称，同一工作目录只启动一个任务。

```bash
cd examples/ep4_expert_offload
export P4_ASCEND=/vllm-workspace/vllm-ascend/vllm_ascend
export P4_MODEL=/data/models/DeepSeek-V4-Flash-0731-w8a8
mkdir -p runs
python -m unittest discover -s tests -v

# 独立的 DMA 与真实专家 NZ 字节往返测试
OMP_NUM_THREADS=4 HCCL_BUFFSIZE=256 torchrun --standalone --nproc-per-node 4 src/bench_dma.py
python src/analyze.py --dma runs

# 仅用前四层验证链路。截断模型的生成内容和速度没有整模意义
P4_LAYERS=4 P4_CHECK=1 P4_CASES=pool:3,swap:3 bash src/run.sh smoke

# 完整 43 层。第一次整层对照会包含冷启动开销
P4_LAYERS=43 P4_UTIL=0.9 P4_CHECK=1 P4_AUDIT=1 P4_CONTEXT=8192 \
P4_CASES=pool:6,pool:6,static:16,swap:16,heat:16,heat:64 bash src/run.sh full
python src/analyze.py runs/full

# 新进程，固定初始驻留，关闭额外对照副本，中文补全
P4_LAYERS=43 P4_UTIL=0.9 P4_CHECK=0 P4_AUDIT=1 P4_CONTEXT=8192 \
P4_CASES=heat:128 P4_PROMPT='请用中文解释大语言模型在推理时为什么要保存 KV Cache，说明它对生成速度和显存占用的影响，并举一个具体的计算例子。

回答：' bash src/run.sh cold
python src/analyze.py runs/cold
```

每次运行的配置、日志和逐层统计分别由启动命令、`runs/<名称>/engine.log` 和 `trace0.jsonl` 至 `trace3.jsonl` 提供。生成结果保存在 `results.jsonl`。若要观察进程资源，可在运行时另开终端执行 `python src/monitor.py <启动脚本进程号> runs/<名称>`，该采样工具按当前容器的 cgroup v1 和四张 64 GiB 卡解析。

## 权重与缓存

[stage.py](src/stage.py) 从已安装插件复制一份隔离的运行目录到 `overlay/`。只在这份副本中接入装载、W8A8 后处理和分发后换入。代码检查插入点是否唯一，启动时检查插件实际路径。更换上游版本时应在新的工作目录重新生成副本。

[p4runtime.py](src/p4runtime.py) 延迟加载路由专家，每次只把一个本地层的 64 个专家交给原生权重加载器与 NZ 后处理。两个矩阵以原生 NZ 的连续物理字节搬运。每个专家的矩阵共 24 MiB，所有本地专家的静态量化参数保留在 NPU，逐 token 的量化参数由原生计算产生。注意力、共享专家、原生路由和跨卡通信沿用框架实现。

每层每卡 24 份矩阵驻留 NPU、40 份驻留锁页主存。两处合计恰好 64 份。四卡 43 层的主机矩阵净载荷为 161.25 GiB，设备常驻矩阵净载荷每卡 24.1875 GiB。每卡另有一个跨层共用的 1.5 GiB 本地整层池。分配器取整、上下文、KV 和临时权重不计在净载荷里。

| 模式 | 每层的执行方式 |
| --- | --- |
| `pool` | 把 24 个卡上专家和 40 个主机专家全部写入整层池，作为同拓扑参考 |
| `static` | 仅组装活跃行，固定原有常驻集合，缺失直接从主机写入池 |
| `swap` | 保护当前命中的槽，按槽号替换。先把缺失行从主机复制到池，旧槽内容写回同一块主机内存，再把池中该行复制到槽 |
| `heat` | 同样的双向交换，按每步去重热度选择替换对象，热度衰减系数 0.99 |

对多行输入和超容分组回退到整层组装。单行路径在本地分发之后取专家计数，支持 count 和 cumsum 两种格式。各层串行复用一个池，异步调度关闭。部分复制失败后立即停止使用该缓存，需要重新启动 worker。未实现进程内回滚。

## 复现 Graph 与 Eager 对照

在同一目录中分别启动两个全新进程，确保第一轮结束且 NPU 空闲后再运行第二轮。以下使用上一节的模型目录。启动脚本和分析脚本均在 `examples/ep4_expert_offload` 下运行。

```bash
export P4_LAYERS=43 P4_UTIL=0.9 P4_CHECK=0 P4_AUDIT=1 P4_CONTEXT=8192 P4_CASES=heat:128
export P4_PROMPT='请用中文解释大语言模型在推理时为什么要保存 KV Cache，说明它对生成速度和显存占用的影响，并举一个具体的计算例子。

回答：'
P4_GRAPH=1 bash src/run.sh graph_test
python src/analyze.py runs/graph_test
P4_GRAPH=0 bash src/run.sh eager_test
python src/analyze.py runs/eager_test
python src/compare_graph.py runs/eager_test runs/graph_test
```

`P4_GRAPH=1` 仅捕获单请求、单 token 的完整 Decode 图，Prefill 保持非回放路径。该模式关闭第一层的额外常驻检查，使用 `P4_AUDIT=1` 比较跨卡路由和实际分组。图模式仍使用分发后的计数、锁页内存和专用搬运流。每个图内回调完成专家交换后才允许当前层计算。追踪记录最后一项是实际执行路径 `graph` 或 `eager`。比较脚本适用于单请求、完整路由审计、完全相同的提示和设置，须使用同一个命令环境。它核对输出与路径，并在检测到回退时拒绝生成成功对照。

## 单卡诊断

在空闲的逻辑设备 0 上运行 `python src/probe_graph.py`，可检查回放时主机回调是否读取了更新后的路由并等待拷贝完成。`python src/bench_callbacks.py` 单独测量计数回传、回调和同步开销。两者均不加载整模。

## 如何解读结果

- 默认关闭前缀缓存、投机和异步调度，使用固定短提示、贪心生成、忽略 EOS，返回前三个对数概率。不同模式按顺序共用同一实例和常驻集合，后面的请求可能受前面请求预热影响。应在相同初始状态、同一提示集、多次重复下做策略归因。
- `P4_CHECK=1` 额外保存第一层的原生 NZ 权重，在有 1–128 个有效本地行时使用同一次分发和相同量化参数重算第一层路由 MLP，逐元素比较有效输出。检查增加约 1.5 GiB 每卡和额外等待。逐层路由跟踪也会增加耗时。
- `output_tps` 包括 Prefill 和客户端返回，`decode_tps` 使用请求首末 token 时间差。分析脚本适用于单个 Prefill 分块、并发 1、没有额外请求的完整运行。每层各卡最慢搬运时间的和仅作诊断。
- `trace*.jsonl` 中的每个层记录依次为层号、模式、本地分派行数、活跃专家数、设备读取专家数、H2D 专家数、D2H 专家数、是否整层组装、获取计数的耗时和搬运墙钟耗时，时间单位均为毫秒。
- `P4_AUDIT=1` 对不超过 128 行的批次额外记录每个 rank 的原始 Top‑6 ID 和实际活跃的本地专家 ID。分析脚本检查四卡的 Top‑6 是否相同、全机分派数是否等于真实行数乘 6、实际本地 ID 与连续分片是否相符。失败时仍打印统计，进程以非零状态退出。未开启审计的运行只能核对总数，须同时查看 `id_audit_layers`。
