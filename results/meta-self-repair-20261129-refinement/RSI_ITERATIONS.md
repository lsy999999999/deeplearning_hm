# 实际 Meta 自改与 Task 续修日志

本文件追加记录模型版本变化；原始失败不重写。三阶段统一看本文件，原始请求、回执和冻结状态留在各自目录。所有源码和 diff 直接来自模型响应，Codex 只实现控制器及修正继承 getattr 误判。

## 0. 初始失败及人工控制器恢复

原始 run 的两个失败见 [Task 拒绝](../meta-self-repair-20261129/feedback-M0.json)、[Meta 改错文件](../meta-self-repair-20261129/self-edit-1.rejected.json)。原始 summary 的 0 成功修改保持不变。恢复实现 54201f7 不改变任何模型补丁字节，继承的禁用名称仅在验证器 AST 副本中标识；增加新使用仍拒绝。

## T-by-M0 · task

- 文件：`middleware/answer_normalizer.py`
- 父版本：`25196b0742d195627f8cb289eb10845085b4433cbf494566901083f24e428b85`
- 新版本：`56db6b582d6e17ab4d7b6aad823795768862cf36c723481f34ca652cdff42f65`
- 源码 SHA256：`61e377c304f81cbb76c32605d0ddf9c02d791664cd8dcdf349018f5b12457336`
- [完整源码](../meta-self-repair-20261129-recovery/versions/T-by-M0/middleware/answer_normalizer.py) · [原始差异](../meta-self-repair-20261129-recovery/versions/T-by-M0/change.diff) · [机器理由记录](../meta-self-repair-20261129-recovery/versions/T-by-M0/change.json)

机器原话：

> The `_question_expects_multiple_people` regex only recognizes a narrow set of verbs (stars, starred, co-stars, are, were, appear, play, act). Paraphrased questions like 'Who make up the leading cast...' or 'Who comprise the cast...' are not recognized, so `_first_name_in_conjunction` truncates a valid two-person answer to just the first name. The fix is to broaden the multi-person detection to cover cast/lead/actor phrasing and 'make up'/'comprise' verbs, while keeping the existing behavior for singular 'who directed' questions (which must still pick the correct single person).

执行与采用：重用初次原始回复并执行；学习12→17，最终3→8，按学习接纳Task候选。

## M1 · meta

- 文件：`runtime/repair_policy.py`
- 父版本：`be9374b34dbb183569c95ac8d319ba76c09ee5e40b481d8c62714abd60220b43`
- 新版本：`1aa7f30ce4cdc0d23f0664ece87e1d7fe18247921dcbea93c948c99d7c84520b`
- 源码 SHA256：`9a3fd2d4171effd35785c5b0035265289980a2ed5d8f2aa2d4ef8bb12fdeb21a`
- [完整源码](../meta-self-repair-20261129-recovery/versions/M1/runtime/repair_policy.py) · [原始差异](../meta-self-repair-20261129-recovery/versions/M1/change.diff) · [机器理由记录](../meta-self-repair-20261129-recovery/versions/M1/change.json)

机器原话：

> The previous self-edit failed because it targeted Task code instead of this policy file. I will improve the policy's executable strategy: (1) select_evidence will prioritize and summarize failure/regression cases and provenance so the model sees the most actionable signal first, and (2) build_messages will add mode-specific guidance that explicitly warns against the observed failure modes (narrow regexes, inherited-name false positives, over-broad multi-person detection) and instructs the model to produce minimal, reusable edits with unique anchors. Interfaces and imports are preserved.

执行与采用：模型自改成功，实际加载。后续Task与M0完全相同，Meta优于M0的接纳条件未满足，保留false。

## T-by-M1 · task

- 文件：`middleware/answer_normalizer.py`
- 父版本：`25196b0742d195627f8cb289eb10845085b4433cbf494566901083f24e428b85`
- 新版本：`56db6b582d6e17ab4d7b6aad823795768862cf36c723481f34ca652cdff42f65`
- 源码 SHA256：`61e377c304f81cbb76c32605d0ddf9c02d791664cd8dcdf349018f5b12457336`
- [完整源码](../meta-self-repair-20261129-recovery/versions/T-by-M1/middleware/answer_normalizer.py) · [原始差异](../meta-self-repair-20261129-recovery/versions/T-by-M1/change.diff) · [机器理由记录](../meta-self-repair-20261129-recovery/versions/T-by-M1/change.json)

机器原话：

> The `_question_expects_multiple_people` regex only recognizes a narrow set of verbs (stars, starred, co-stars, are, were, appear, play, act). Paraphrased questions like 'Who make up the leading cast...' or 'Who comprise the cast...' are not recognized, so `_first_name_in_conjunction` truncates a valid two-person answer to just the first name. The fix is to broaden the multi-person detection to cover cast/lead/actor phrasing and 'make up'/'comprise' verbs, while keeping the existing behavior for singular 'who directed' questions (which must still pick the correct single person).

执行与采用：由M1实际构造请求；代码与T-by-M0完全一致，不重复算一种新修复机制。

## T2 · task

- 文件：`middleware/answer_normalizer.py`
- 父版本：`56db6b582d6e17ab4d7b6aad823795768862cf36c723481f34ca652cdff42f65`
- 新版本：`9a2242c474ffbf9283ab3422bfac9dad73f23c7bb48618b0edb14675acfc7c17`
- 源码 SHA256：`9c7b105b8fef9ff822a5beeceee3debae2bb36a47ed975eda74a2b73003324ca`
- [完整源码](./versions/T2/middleware/answer_normalizer.py) · [原始差异](./versions/T2/change.diff) · [机器理由记录](./versions/T2/change.json)

机器原话：

> The `_first_name_in_conjunction` helper returns the first name in the draft's conjunction, but for a singular `who directed` question the correct answer is the person tied to the asked role (director), not merely the first-listed name. The draft 'Owen Reed and Mira Stone' yields 'Owen Reed' (wrong) while 'Mira Stone and Owen Reed' yields 'Mira Stone' (right) — position-based selection is unreliable. Instead, when a singular person question names a role verb (directed/starred/etc.), select the conjunct that appears in the context sentence containing that role verb. I'll add a role-aware helper and use it before falling back to the positional first-name logic.

执行与采用：实际父版本T1；学习17→18、最终8→9，无退步，按学习接纳Task。M1与额外反馈的因果效果未分离。

## 总结果与持续规则

5 次调用，76,858 tokens。M1 真实实现排序，未实现其理由中的总结；T2 用角色动词同句共现，尚非完整关系理解。失败类别与逐组成绩见 [报告](REPORT_CN.md)，逐次执行核验见 [审计](RESEARCH_AUDIT.json)。原版、各阶段拒绝和原演示均保留。

下一轮另建目录，追加其父版本、实际代码差异、机器原话理由、学习/最终输出、成本、采用判断；已见最终失败须标记为新的学习材料，不重称未知测试。
