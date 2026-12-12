# V2.2 困难机制套件实施状态

此目录目前实现验收器与三组证据接口，尚未构建或运行40单元的正式困难套件，不能据此报告机制实验已完成。

- `validate_hard_suite.py`：检查40单元/10族、4开发族与6留出族、真实来源与生成收据、final排除ID/题干哈希、可见/隐藏文章与模板隔离、5–6条规则、混合效应、删除基线、条件参考修复、双规则交互以及正常对照。任何验收失败均不能进入正式请求。
- `evidence.py`：只读取每单元6条visible；Full保留轨迹与单规则/成对干预，A3不含任何开关结果，A4不含逐步轨迹；参考修复、真凶标签和隐藏输入不进入返回对象。
- 默认公共沙箱仍限制4条规则，只有本套件显式设置 `max_rules=6`，且上限不得超过6；文件、网络、导入和资源限制继续生效。正式沙箱要求Linux，macOS无法设置原地址空间限制的测试明确跳过，不关闭限制。

下一步需要先获取公开数据、保留原始来源文件、生成真实Qwen草稿，再构造满足混合收益与交互条件的代码单元。还必须独立审查来源收据是否对应原始公开行、代码复杂度是否由有效逻辑而非填空行构成、模板分组是否可靠、标识随机化是否由声明种子生成。验收器对输入账本的一致性检查不能代替对原始公开来源的核对。

`experiment.py` 与 `scripts/run_v22_hard_mechanism.py` 已实现528次阶段预算、可恢复两阶段请求及失败记账；真实套件尚未完成，尚未发出正式请求。按族Bootstrap和独立复算仍需在正式结果产生后完成。禁止直接套用旧套件的480次预算和不超过4条规则提示。

```bash
python -m research.mechanism_suite_v2_hard.validate_hard_suite \
  --suite PRIVATE/suite.json --receipt-root PRIVATE \
  --exclusions PRIVATE/final_exclusions.json --output PRIVATE/validation.json
```

上例使用待准备的私有路径，不是已经完成的运行记录。统计口径与阶段预算见 `docs/verifiable-rsi-v2/EXECUTION_PLAN_V2_2_20261212.md`。
