# Meta角色修复：逐项代码—机器理由—执行日志

2026-11-29。本轮三次调用均完成；保留上一轮结果与示例。人工实验实现7139ce5：新冻结驱动、相同Task机会对照及新检查题；新增允许修改上轮模型引入的角色helper，未修改历史验证器。下列三份候选全部来自模型原始回复，未人工补写。

## M2 · meta

文件：`runtime/repair_policy.py`。父Snapshot：`1aa7f30ce4cdc0d23f0664ece87e1d7fe18247921dcbea93c948c99d7c84520b`。新Snapshot：`43142d52bbba235059e7790c62f853e4d32eaecbb14ec62ae2a22e134105452f`。源码SHA256：`2a0e2545fedeb77b2dd8807bd76265c99c7a8a23790f62ce2a5ba97109e7f7af`。

[源码](versions/M2/runtime/repair_policy.py) · [精确diff](versions/M2/change.diff) · [原始理由](versions/M2/change.json)

模型原话：

> The previous self-edit failed because it targeted Task code rather than this policy file. I will improve the policy's executable strategy: (1) select_evidence will rank cases by actionable repair signal, explicitly surfacing the singular-vs-multi-person selection failure (draft lists two names but expected is one, or vice versa) and truncation/over-selection cases, and (2) build_messages will add mode-specific guidance that names the concrete failure classes seen in feedback (role-aware conjunct selection, over-broad multi-person detection, inherited-name false positives, truncation) and instructs minimal reusable edits with unique anchors. Interfaces and imports are preserved.

实际执行与决定：实际加载并生成递归组Task；学习28/41小于固定组29/41，不提升为默认Meta。

## fixed-M1 · task

文件：`middleware/answer_normalizer.py`。父Snapshot：`9a2242c474ffbf9283ab3422bfac9dad73f23c7bb48618b0edb14675acfc7c17`。新Snapshot：`02df7c3b2d002267550e4bfdba5f59701d65e9db7b0dcf77174dac09cc8ba717`。源码SHA256：`3a446a4aba714617c1aa654514f2bb4ed0708bd05c64719a9f1e554d0e21fb66`。

[源码](versions/fixed-M1/middleware/answer_normalizer.py) · [精确diff](versions/fixed-M1/change.diff) · [原始理由](versions/fixed-M1/change.json)

模型原话：

> The role-aware helper is too weak: it only matches the exact question verb stem in a context sentence, so paraphrased role verbs (e.g. 'directed' vs 'was directed by', or 'stars' vs 'starred') and negation/attribution cases fall through to the positional first-name fallback, which picks the wrong conjunct. Also, when the context genuinely attributes the role to both conjuncts (e.g. 'directed by A and B'), the helper returns None and the positional fallback wrongly truncates a legitimate multi-person answer. Fix: broaden the role helper to (1) match the role verb by a shared stem/prefix against context words, (2) reject sentences where the role is negated for a candidate, and (3) return a sentinel indicating 'both are valid' so the caller keeps the full conjunction. Keep the positional fallback only when no role evidence exists.

实际执行与决定：学习27→29/41，0退步，学习候选接纳；新人工检查14→20/32，但有2退步，保留研究候选。

## recursive-M2 · task

文件：`middleware/answer_normalizer.py`。父Snapshot：`9a2242c474ffbf9283ab3422bfac9dad73f23c7bb48618b0edb14675acfc7c17`。新Snapshot：`1b6cd86fa8306c9ec66ea3e150af5538b233d21232f7bc496c500eddeed561ea`。源码SHA256：`9580d85c5c6139f6e8a0a316ba60a72d494b1a8084be18666daf8a947e626fa1`。

[源码](versions/recursive-M2/middleware/answer_normalizer.py) · [精确diff](versions/recursive-M2/change.diff) · [原始理由](versions/recursive-M2/change.json)

模型原话：

> The role helper only matches the exact question verb stem against context sentences, so paraphrased role phrasing (passive 'was directed by', 'the director of X was', 'directed by' vs 'director') fails and it falls back to positional first-name selection. Also, when the context genuinely attributes the role to both names ('directed by A and B'), the singular-question path wrongly truncates to one name. I will (1) broaden the role predicate to recognize role-verb variants and role nouns (director/directed, star/starred, etc.) and to handle passive/attributive phrasing, and (2) add a guard so that when the context attributes the role to both conjuncts together, the full conjunction is preserved. The multi-person detector is also broadened to catch paraphrased plural cast phrasing.

实际执行与决定：学习27→28/41，0退步，学习候选接纳；新人工检查14→16/32，但有2退步，保留研究候选。

## 本轮结论与后续记录

固定M1与自改M2各一次Task修复、同一起点与相同学习材料；M2另用一次自改请求。首次得到不同Task补丁，但自改组更弱。两组共同新增“同句不同角色却保留双人”的错误，完整路径见[EVIDENCE_AUDIT](EVIDENCE_AUDIT.json)，不删除失败。

3次请求36,638tokens，已停止调用。下一轮另建目录，将当前检查转学习、冻结新的关系组合检查，仍让Meta自身生成策略和补丁。[完整报告](REPORT_CN.md) · [复核指南](../../docs/meta-role-repair.zh-CN.md)。
