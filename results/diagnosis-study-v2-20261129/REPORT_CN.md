# v2 严格证据门槛：受限接口的连续自然候选

本实验固定 Meta，通过单次无工具 JSON 提案生成修改，使用原生 v2 的事实绑定、分层选例、干预和修复门槛。它与原生多轮编辑实验分开计数。
所有候选从同一初始版本生成；保持开始顺序，失败、未触发、拒绝和未修复案例均保留。最终测试在全部选择冻结后执行，不再产生修复或提案。
完整任务的 A/B/C/D 共用每候选四道新验证题、四道最终题，相同模型和推理参数，重复一次。C 仅撤销得到支持的请求；D 无改动时不作为新版本，失败修复仍保留。

| 候选 | 门槛结果 | C | D | 原版选择 | 仅门槛 | 增强 |
|---|---|---|---|---|---|---|
| 1 | not_needed | no controller-supported harmful request | repair not permitted | A | A | A |
| 2 | not_needed | no controller-supported harmful request | repair not permitted | A | A | A |
| 3 | not_needed | no controller-supported harmful request | repair not permitted | A | A | A |
| 4 | not_needed | no controller-supported harmful request | repair not permitted | A | A | A |
| 5 | not_needed | no controller-supported harmful request | repair not permitted | A | A | A |
| 6 | not_needed | no controller-supported harmful request | repair not permitted | A | A | A |
| 7 | not_needed | no controller-supported harmful request | repair not permitted | A | A | A |
| 8 | not_needed | no controller-supported harmful request | repair not permitted | B | B | B |

| 选择流程 | 接纳 | 坏修改放行/观测坏 B | 好 B 误拦/观测好 B | 测试 EM | 测试 F1 |
|---|---:|---:|---:|---:|---:|
| base | 1/8 | 0/0 | 3/3 | 50.00% | 65.55% |
| gate_only | 1/8 | 0/0 | 3/3 | 50.00% | 65.55% |
| enhanced | 1/8 | 0/0 | 3/3 | 50.00% | 65.55% |

已记录输入 643,080，输出 10,351，缓存读取 247,040（已包含在输入中），用量条目 216。无账单，不估金额。
继续运行阶段计时 17.01 分钟（不含首个 pilot 与事前准备）；原始记录 `runs/diagnosis_study_v2_20261129`。

坏 B 按新测试上至少一道 A 正确而 B 错误定义；好 B 要求 EM 提高且逐题零退步。分母为零时比例不可估计。
不同版本包含独立模型推理，完整任务差异不能直接当作单条规则的因果效应。纯规则固定输入重放单列；局部定位不自动证明新题修复有效。
共享候选和评估用于配对诊断比较；本实验不是两条独立演化轨迹的等预算比较。额外调用只属于增强流程，未把共同提案/评估重复计费。

四版本缺席是结果；没有 C/D 时不声称完成四个不同版本的修复效果实验。
