# RSI V2 四步实施与烟雾报告（2026-12-09，北京时间）

Step 1 → Step 2 → Step 3 → Step 4 已按顺序实施；GPU 一致性与真实烟雾通过，主仓库完成全量测试和基线对照。

## Step 1：实现与零 API 测试

GPU 工作目录 `/home/lsyedith/RSI_v2`，解释器 `/home/lsyedith/rsi_v2_venv/bin/python`。
27 项针对性测试通过，包括批量左填充、逐样本首停止符、全词表熵、V2 三模式与 V1/随机消融、AST/超时/规则数校验、四池一致、final 冻结读取、反事实阻断及最多一次修复、API 持久预算与脱敏。Step 1 API 用量为 0。

新增 TaskPolicy 双层候选、Matpool 客户端、可执行 Meta 策略、采用前验证循环、四池接口与封存接口；保留全部失败/拒绝/影子候选及模型原始回执。

## Step 2：批推理与历史重放

模型 Qwen2.5-7B-Instruct，4090 GPU 0；贪婪生成上限 256，左填充，多停止符。
历史 smoke 前 12 题，batch=1 耗时 13.2502s，batch=4 耗时 7.1369s，吞吐提速 **1.8566×**。
标准化答案一致率 **100.0%**，answer_span_entropy 平均绝对差 **0.00134361**，通过 ≥90% / <0.005 一致性验收。实测提速低于预期的 2.5×。

最终推理 dtype 为 FP16，熵在 FP32 上按全词表精确计算。原 BF16 默认 SDPA、显式 eager、统一填充和数学 SDPA 四次检查的失败记录均保留为 `batch_equivalence_attempt*.json`；统一填充后熵差仍超标，因此最终选择 FP16，保留显式 dtype 参数。该精度选择与同学 A 计划中的 BF16 不同，跨模型正式实验需显式对齐并重新校验。

同一次 run_batch 调用内使用公共左填充宽度。计时包含 tokenize、生成、熵计算和评分，排除加载及各形状相同的短预热。对比双方使用相同输入、模型和配置。

历史重放结果（所有门控选题过程无标签；标签仅用于算召回）：

| 策略 | k | 退步总数 | V1 召回 | V2 召回 | 随机均值 |
|---|---:|---:|---:|---:|---:|
| P1 | 4 | 3 | 0.0% | 66.7% | 14.3% |
| P1 | 6 | 3 | 0.0% | 100.0% | 18.8% |
| P1 | 8 | 3 | 0.0% | 100.0% | 26.3% |
| P2 | 4 | 6 | 16.7% | 50.0% | 14.3% |
| P2 | 6 | 6 | 33.3% | 83.3% | 19.9% |
| P2 | 8 | 6 | 33.3% | 83.3% | 27.1% |
| P3 | 4 | 3 | 0.0% | 100.0% | 14.2% |
| P3 | 6 | 3 | 0.0% | 100.0% | 21.3% |
| P3 | 8 | 3 | 0.0% | 100.0% | 27.7% |

五组消融的选题 ID、召回、错题精确率及退步精确率均在 `gate_v2_replay.json`。随机基线采用 200 次、seed=20261202 的同上限预算抽查。Step 2 API 用量为 0。

## Step 3：真实 Matpool + Qwen 一轮闭环

冻结 36 题，全部来自三域 train split。每域 6 学习 + 6 开发拆为 Task 学习 4 / Meta 学习 2 / Task 开发 4 / Meta 开发 2。B0、B1、B2、B3、M(fixed)、M(self) 四个开发池和空 final 池 ID 与 SHA 完全一致。官方 final 未创建、未读取。三独立种子接口接受 43/44/45；此次只执行 seed=43 一轮。

首个 Task 候选在 12 题 dev_task 上从父版本 4/12 降至 3/12，2 题退步、1 题改善。域分数：HotpotQA 1/4→2/4，2Wiki 1/4→1/4，GSM8K 2/4→0/4。跨域退步阻断触发了唯一一次定向修复；修复仍为 3/12，未通过逐题零退步门槛，父 Task 保留。

规则级 Leave-one-out 在候选自己的原始草稿上执行，未找到“关一条规则即可恢复正确”的证据。此次阻断由域退步证据触发；GSM8K 的部分输出达到 256 token 上限。Meta 自改理由中关于后处理规则致错的判断属于模型解释，控制器没有将其当作已验证因果归因。

新 Meta 源码 AST/子进程校验通过，并与旧 Meta 在互不重叠的 6 学习/6 开发 Meta 探针上各获一次相同修改机会。从相同 seed Task 出发，两个影子分支的提议均未通过采用门槛，回退后的有效结果持平，新 Meta 未晋级。所有 Task/Meta 源码与模型响应逐字核对一致，未人工改补丁。

B0/B1/B3/M 在此次选择中保留 seed_task；B2 按其独立规则选择见 `selection.before-final.json`。M(fixed)/M(self) 的本轮 Task 共用自改前 Meta；自改只有晋级后才会影响后续轮次。

实际 **5 次 API 调用**，硬上限 6；输入 **34,239 tokens**，输出 **5,244 tokens**，总计 **39,483 tokens**，缓存 **0**，供应商请求累计延迟 **36.326s**。没有重试。五次用途依次为 Task 提议、定向修复、Meta 自改、旧 Meta 影子提议、新 Meta 影子提议。

请求模型 `DeepSeek-V4-Flash`，实际回执名 `deepseek-v4-1-flash-260910`。每次 temperature=0、thinking disabled、max_tokens=3000、max_retries=0，所有输入 <60,000 字符。Key 仅经关闭回显输入注入进程环境，规则/Meta 子进程不继承凭据。原始请求脱敏，响应、token/cache、模型名、请求 ID、延迟分项保存；扫描无密钥命中。

## Step 4：同步、测试与保护

同步目标 `/home/lsy/RSI_deeplearning`，起始 main `053261c`。同步前 228 份历史保护文件哈希全部一致，用户原有 myidea.md 哈希已单独保存供同步后核验。

主仓库课程研究测试 **96 passed、2 skipped**；两个跳过项依赖 GPU 推理库，均已在 GPU 机的 27 项测试中通过。

全仓库 pytest（含上游 FlashRSI）为 **4,209 passed、65 failed、3 errors、51 skipped**。独立 `053261c` 基线副本同条件复测为 4,186 passed、66 failed、3 errors、49 skipped；本次所有 65 个失败和 3 个错误均在原基线复现，**新增失败集合为空**。基线额外一个 launcher 测试失败单列于 `step4_test_comparison.json`。原始两份全量日志与课程研究测试日志均归档，不将全仓库测试表述为全部通过。

同步后 228 份受保护文件哈希全部一致；`要求以及参考论文/myidea.md` 哈希不变且继续未跟踪。源码及候选与回执完全一致，密钥扫描无命中。GPU 原目录已有的 macOS `._*` 资源叉记录作为元数据单列，未同步或提交；API 前源码冻结原文件保留。提交仅包含 V2 代码、指定设计文档和轻量验证证据。正式 1,080 题基准与 24–30 候选多轮实验留待后续运行；本次交付包含独立四池冻结接口、可复用一轮控制函数和已验证的一轮烟雾入口。正式数据冻结时须使用全仓库曝光账本；此次烟雾清单单列其历史 GPU smoke 曝光范围。

## 证据入口

- `batch_equivalence.json`、`gate_v2_replay.json`：Step 2 全量数字与逐题结果。
- `pre_api_source_freeze.json`：真实 API 运行前源码哈希。
- `smoke_frozen_36/`：冻结的四池、题目、来源与哈希。
- `matpool_round_20261209/candidates_pool.json`：全部真实 Task 候选、原始 JSON、评估与证据。
- `matpool_round_20261209/RSI_ITERATIONS.md`：真实 diff、模型理由、门控、反事实和采用决定。
- `matpool_round_20261209/meta_candidate.py`、`meta_shadow_validation.json`、`meta_self_update.json`：模型自改与配对验证。
- `matpool_round_20261209/api/`、`usage_receipt.json`：原始请求/响应和实际用量。
- `gpu_post_smoke_audit.json`：预算、源码原文、四池、脱敏核验。
