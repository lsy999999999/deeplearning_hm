# 取消无依据截断：修改与验收日志

## 身份与历史边界

本条是用户授权的 Codex 仓库维护与开发复核，不是本项目实验 Meta 自主提出的修复。原作者候选 B、上一轮模型补丁 D、全部失败与旧演示保留原样；本轮新增候选 E，未覆盖默认 Agent。

- 上游选中版本：`aabf2232cc598df1e4a41d5e33ef8d295f2e165cf7b9b0f8765ea8ca1b527539`。
- 上游首次引入位置：第 3 个候选，step 2；原机器理由：`Singular who questions listing two names → keep the first person.`。
- 上轮模型 D：只在 who stars/are 等动词白名单下保留多人；已知 who make up 问法失败。
- 本轮 E：取消从问题以 who 开头、姓名顺序与上下文出现位置推断“只能要第一个人”的调用。

## 实际改动与理由

文件：`candidate/middleware/answer_normalizer.py`。

理由（Codex 本轮维护说明，不冒充历史 Worker 原话）：问题以 who 开头不构成唯一性证据。删去 `_first_name_in_conjunction` 的这处调用，保留 alias-role、姓名展开、人口提取等其他处理；不增加人名、题目 ID 或动词白名单。辅助模型请求保持不变。旧 helper 的定义保留以维持原接口，但此路径不再调用它。本补丁不声称其他规则也都具备唯一性验证。

源码内容哈希（不是完整 AgentSnapshot ID）：

- B：`58be738cfb8f3d4584f8aa13ab2bcfdc544aba8646cb2d73a5cfae3ba4c5015c`。
- D：`d310751d659249089837d0d176dc70b23a04f8dcbca392bcf4ac7f5c4901a941`。
- E：`13eba880c19df998d5d7800aa22b7365ea3fa930c456a0de517a7921d5c809c3`。

```diff
--- B/middleware/answer_normalizer.py
+++ E/middleware/answer_normalizer.py
@@ -884,15 +884,13 @@
         if stripped and stripped != text and _appears_in(stripped, context):
             return stripped
 
-    # A singular `who` question that names two people joined by `and` wants
-    # only the first person in this dataset.
+    # `Who` does not establish that exactly one person is requested.
+    # Preserve conjunctions here: name order and occurrence in the context
+    # are insufficient evidence to discard another person.
     if _PERSON_QUESTION.search(question):
         alias_role = _rescue_alias_role(context, question, text)
         if alias_role and alias_role != text:
             return alias_role
-        first = _first_name_in_conjunction(text, context)
-        if first:
-            return first
         expanded = _expand_person_from_heading(context, question, text)
         if expanded:
             return expanded
```

## 每项证据与决定

| 检查 | 实际结果 | 决定含义 |
|---|---|---|
| 16 条已暴露真实边界 | B 6/16、D 8/16、E 8/16；E 对 B 两条改善、0 退步 | 两条是同一题及改述；保留局部开发候选 |
| 与只关闭该 helper 的旧代码比较 | 16 条 E 输出全部相同，辅助请求全部不变 | 支持改动局限于这项决策 |
| 已暴露 who make up 失败 | B、D 删人，E 保留完整双人答案 | 修掉旧白名单漏掉的已知机制实例 |
| 12 条人工多人边界 | B 0/12、D 4/12、E 12/12 | 两组虚构实体、6个问句×两种姓名顺序，不算12独立自然样本 |
| 4 条人工单人边界 | B 2/4、D 2/4、E 1/4 | E 丢失一个旧规则碰巧选对第一人的效果；顺序反过来旧规则也错 |
| 300 个 dev 参考答案函数探针 | B 保住294、D/E保住296；E对B无退步 | 输入是正确参考，不是模型回答，不计完整Agent准确率 |

**自动决定：局部开发候选有支持；通用接纳不允许。** 程序保留 `constructed-12` 的退步，未因人工控制总分或真实记录均分上升而放行。没有绕过事前规则，没有人工补造角色判断来消掉反例，没有新模型请求或付费重试。

真实帮助案例检索范围为已有14条原始边界与2条改述；在这16条内，未发现 B 正确而 E 错误的实际回答。公开源历史没有原作者完整逐题日志，不能声称已穷尽搜索。人工导演反例证明可能丢掉一种能力，不冒充已经发现自然退步。

## 下一次记录怎样接着写

若取得真实“草稿多答一人、上下文明确区分角色”的记录，再让 Meta 提出按角色证据选择的补丁，并记录每个删除对应哪句证据、为何排除另一个人。先冻结新实体和问题，再验收。只有演员名顺序或动词白名单不能作证据。本轮所有题已暴露，不能继续当作独立测试。
