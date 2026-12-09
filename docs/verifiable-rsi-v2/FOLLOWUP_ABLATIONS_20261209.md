# E0 后续六项消融：执行与复现说明

本次沿用 `FOLLOWUP_EXPERIMENT_PLAN.md` 的 A1–A6，复用已完成 E0 的真实候选，不追加最终测试选优。Task 主实验仍为本地 Qwen2.5-7B-Instruct FP16；新增收费调用只用于机制诊断/修复，Meta 为 DeepSeek-V4.1-Flash。

- A1：五种聚合排序及 α/λ 敏感性，使用相同严格安全门槛。E0 最终成绩已经拆封，所以本次新增变体仅报告开发选择，不追加新的 final 声称。A6 同样只报告开发接纳反事实，不对未事前冻结的新选择追补 final 成绩。
- A2：父熵加权双信号、两种单信号、不加权 V1、随机抽查。ε∈{.01,.05,.1}，k∈{5,10,12,15,20,30}；随机每点200次，分别匹配最大预算和实际检查数。输入只来自开发配对日志，标签仅用于检出评分。
- A5：复用真实固定/自改 Meta 轨迹，记录自改、old/new 影子调用及额外成本，不重复发请求。
- A6：在相同实际 parent 上删除零退步门槛，但保留正净改善、域退步和规则反事实否决。`inspect_candidate` 曾将任何逐题退步并入 `blocked`，因此须从保存的域变化和 LOO 证据重建原始独立否决；直接沿用合并后的 `blocked` 会把本应移除的门槛保留下来。另列删除全部否决的 score-only 整体对照。

A1/A2/A6 以18个已评估候选机会为主口径（15个不同提示词/后处理源码），另有10个无效或未评估候选。相同源码的重复机会和共享父策略有依赖，不声称18次独立实验。

## A3/A4：机制生成对照

12族×4条件×6输入=48修改单元/288独特输入。4族学习素材保留但没有加入本轮 Meta 提示，2族开发，6族本轮留出；“留出”不代表此前研究中从未出现。条件为有害过度概括、有害顺序变动、有益、未触发。每单元前三条用于诊断，后三条只用于评分；隐藏样本替换实体/数字，仍共享模板，不是跨模板泛化。

Full、A3（无规则关闭干预）、A4（无详细执行轨迹）分别独立生成，不能共享或人工改写模型补丁。第一请求输出诊断和待干预规则，第二请求基于实际可见证据选择保留或完整源码修复；两次机会始终保留。A3 不执行干预，A4 保留最小规则关闭结果，不提供逐步轨迹。父/子代码、固定草稿、可见输入、最终输出及正确性在三组间一致，参考机制与隐藏输入均不进入请求。

这是固定草稿的构造机制实验，不是新增 Qwen 生成实验。代码仅处理纯字符串，全部在 CPU 沙箱中执行；vLLM 无需停机。

预算为开发48次（8单元×3组×2）、正式432次（24单元×3组×3次重复×2），机制总上限480次。持久化全局分阶段计数和每运行2次上限，发出前记账；失败保留且不自动重试。请求从已有本地 `.env` 的环境变量加载，经 SSH stdin 注入服务器进程，不写入 Git 或服务器凭据文件。最多4个互不依赖单元并发，每单元诊断后才修复。

temperature=0，thinking关闭，最多3000输出tokens，模型与主实验一致。三次重复请求可能相同，并非三种随机采样温度。开发结束后不根据成绩修改提示/门槛，协议哈希和套件哈希在正式留出前冻结。诊断/修复失败均纳入分母，不能只算有效补丁。正式统计按6个族聚类配对 Bootstrap 10000次；族数与模板难度限制结论。

## 运行与数据边界

在服务器现有 `.venv-study` 中执行，不需要安装另一套 GPU 依赖。完整原始数据和请求在 `results/qwen2.5-7b-followup-ablations-private/`，已忽略；公开汇总在 `results/qwen2.5-7b-followup-ablations-public/`。

```bash
source /home/ubuntu/vllm-deploy/activate.sh
.venv-study/bin/python -m pytest -q tests/test_followup_ablations.py tests/test_followup_main.py tests/test_verifiable_rsi_v2.py
.venv-study/bin/python scripts/run_followup_log_ablations.py
.venv-study/bin/python scripts/run_followup_mechanism_ablation.py --phase validate
# 下面两步会使用收费 API；仅在明确授权的本次480次协议内运行。
.venv-study/bin/python scripts/run_followup_mechanism_ablation.py --phase dev
.venv-study/bin/python scripts/run_followup_mechanism_ablation.py --phase test
.venv-study/bin/python scripts/report_followup_ablations.py
# 本地已有 matplotlib 时，仅从公开聚合结果画三张矢量 PDF。
python3 scripts/report_followup_ablations.py --plot-only
```

有本地私有主实验日志时，A1/A2/A5/A6可独立重放；公开库不分发正式benchmark题面/金答案。机制输入可用源码确定性生成，实际生成文件仍只保留私有目录。断点恢复只复用已保存请求，不重新付费重试同一purpose。

[六项消融实际结果](../../results/qwen2.5-7b-followup-ablations-public/REPORT_CN.md)

## 已完成结果与结论边界

A2默认k=12：父熵加权双信号检出74.29%的自然候选退步；仅熵暴涨38.10%，仅低熵分歧28.57%，不加权V1 38.10%，同预算随机均值9.92%。默认最大预算下Full实际检查数均为12；两个单信号的实际数略少，另有按实际m匹配的随机结果。

A6默认接纳0个候选，移除逐题门槛后接纳6个有退步候选；score-only整体对照放行11个。A1全部相同严格门槛变体保留原策略；A5三次自改均未晋级，Meta自改与影子生成额外9次API，输入61140、输出12128 tokens，未观察到下游收益。此处成本不包含额外Task GPU推理。

A3/A4实际完成开发48次、正式432次请求。Full/去反事实/去轨迹隐藏有害恢复率为100%/100%/97.22%，有益修改均100%保留。去反事实与Full持平，说明本套件未显示反事实接口增量收益。Full相对去轨迹的隐藏总体准确率差1.39个百分点，6族聚类95%区间[0,4.17]包含零，不宣称显著优势。

唯一未恢复的运行是 temporal_override/harmful_order 的去轨迹组第3次生成：诊断正确指出有害顺序，但修复仍保留 r17→r43→r86，使旧时点覆盖新时点的行为继续存在，3条隐藏输入均未恢复。这个单次失败不能单独证明轨迹的因果收益。原始响应和代码留在私有目录。

39项相关测试通过；全部240个开发/正式单元独立复算、480个请求字段检查通过；隐藏上下文泄漏0、控制器夹带被删除证据0、人工改写有效模型修复0。LaTeX表格已实际编译，三张矢量PDF已逐张渲染检查。
