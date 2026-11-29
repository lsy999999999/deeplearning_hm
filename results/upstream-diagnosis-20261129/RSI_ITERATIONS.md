# 原作者真实修改与开发修复日志

候选代码由原作者实验中的 Worker 生成；本轮人工选择分析对象、增加观测和定义干预，模型生成修复。完整原作者历史输出未公开，不能重造其逐题结果。

## 机制首次出现：第3个候选（step 2）

候选版本：`00b49f86bde82f3f3af283bfa5e17b592895e3ef10df431dc00024867425cbf9`；文件：`middleware/answer_normalizer.py`。

机器当时的理由摘录：

> Singular `who` questions listing two names → keep the first person.

实际代码对 who 开头的问题尝试截断双人答案，未证明题目只要求一个人。本轮同一真实答案边界重放：前2个候选没有这项 rescue；从第3个至第10个候选均只留下第一位演员。这是函数边界重放，不是当年完整 Agent 每轮的答案记录。

## 第一阶段：保留未修复结果

事前划分的7条学习输入没有提供受支持的有害预测，模型返回无问题，未生成D。真实受损的双人题位于当时检查集。本结果完整保留，没有改写成一次盲测成功。

## 第二阶段：公开错误后的开发修复

原作者选中版本：`aabf2232cc598df1e4a41d5e33ef8d295f2e165cf7b9b0f8765ea8ca1b527539`。

源码内容哈希：`58be738cfb8f3d4584f8aa13ab2bcfdc544aba8646cb2d73a5cfae3ba4c5015c` → `d310751d659249089837d0d176dc70b23a04f8dcbca392bcf4ac7f5c4901a941`；该内容哈希不是新建的完整 AgentSnapshot ID。

模型修改理由（原文）：

The `_first_name_in_conjunction` rescue truncates legitimate multi-person answers for plural 'who' questions (e.g. 'Who stars'). Restrict it so it only fires when the question clearly asks for a single person, not when it is plural (stars/co-starred/are/etc.).

```diff
--- B/middleware/answer_normalizer.py
+++ D/middleware/answer_normalizer.py
@@ -166,6 +166,17 @@
     return None
 
 
+def _question_expects_multiple_people(question: str) -> bool:
+    """Return True when a `who` question plausibly asks for several people."""
+    return bool(
+        re.search(
+            r"\bwho\s+(?:stars|starred|co-?stars?|co-?starred|are|were|appear|appeared|play|played|act|acted)\b",
+            question,
+            re.IGNORECASE,
+        )
+    )
+
+
 def _expand_comparison_person(
     context: str, question: str, text: str
 ) -> str | None:
@@ -890,9 +901,10 @@
         alias_role = _rescue_alias_role(context, question, text)
         if alias_role and alias_role != text:
             return alias_role
-        first = _first_name_in_conjunction(text, context)
-        if first:
-            return first
+        if not _question_expects_multiple_people(question):
+            first = _first_name_in_conjunction(text, context)
+            if first:
+                return first
         expanded = _expand_person_from_heading(context, question, text)
         if expanded:
             return expanded

```

事前预测和控制器执行：

```json
[
  {
    "request": {
      "case_id": "5abef05f5542993fe9a41dab",
      "disable": [
        "first_name"
      ],
      "predicted_output": "Uhm Jung-hwa and Song Seung-heon",
      "claim": "The first_name conjunction rescue incorrectly truncates the plural 'Who stars' answer to a single name; disabling it should preserve the full two-person answer.",
      "falsified_if": "With first_name disabled, the output is still 'Uhm Jung-hwa' or otherwise not 'Uhm Jung-hwa and Song Seung-heon'."
    },
    "status": "prediction_supported_on_frozen_input",
    "observed_output": "Uhm Jung-hwa and Song Seung-heon",
    "original_output": "Uhm Jung-hwa",
    "removal_quality_effect": 1,
    "error_attribution_supported": true,
    "interpretation": "disabling improved quality"
  }
]
```

学习集选择：

```json
{
  "valid": true,
  "n": 8,
  "before_score": 0.625,
  "after_score": 0.75,
  "regressions": []
}
```

选择是否接受：True。选择后才执行D在新问法上的检查，结果没有反馈给修复模型。

|新问法单元|原代码 B EM|修复 D EM|
|---|---:|---:|
|5abef05f5542993fe9a41dab-paraphrase|0.0|1.0|
|5abc03025542993f40c73c47-paraphrase|0.0|0.0|

## 失败仍然保留

另一道新问法仍答错；它的原始模型草稿已经漏人，不能算此截断规则新造成的错误。另在看过补丁后以新的复数问法做零API函数边界探针，D仍截掉第二个人，说明白名单修复尚未覆盖其他表达。没有再人工修补或追加付费重试。

后续应检查是否真的有唯一答案依据，不能把未识别为复数直接当成单数；同时保留原规则真正有用的反例，再使用新题和新问法评估。
