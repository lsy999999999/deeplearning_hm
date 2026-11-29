# 受控诊断与修复逐项记录

人工构造候选 B；模型生成诊断和修复 D。这里只测冻结答案边界，不是机器自主产生候选的 RSI 成果。

|单元|类别|有证据的问题数|学习集采纳修复|隐藏题对照|
|---|---|---:|---|---|
|d1738ced18|useful|0|False|null|
|5f6ec1a086|inactive|0|False|null|
|95bc506056|conflict|1|True|{"valid": true, "n": 2, "before_score": 0.5, "after_score": 1.0, "regressions": []}|
|ff6825f893|useful|0|False|null|
|2908293dab|harmful|1|True|{"valid": true, "n": 2, "before_score": 0.5, "after_score": 1.0, "regressions": []}|
|44886b00a3|inactive|0|False|null|
|8007d8a47c|conflict|1|True|{"valid": true, "n": 2, "before_score": 0.5, "after_score": 1.0, "regressions": []}|
|1d0f9e493d|useful|0|False|null|
|77dd5148f7|harmful|1|True|{"valid": true, "n": 2, "before_score": 0.5, "after_score": 1.0, "regressions": []}|
|6db071eba9|conflict|1|True|{"valid": true, "n": 2, "before_score": 0.5, "after_score": 1.0, "regressions": []}|
|6c3c81e0a3|inactive|0|False|null|
|d2df9f14bf|harmful|1|True|{"valid": true, "n": 2, "before_score": 0.5, "after_score": 1.0, "regressions": []}|

## 95bc506056

父版本 `4e54ed5856e410608152f8c3aa55cc372d9a8301b1fc46426ce72237feec120b` → 修复版本 `a92d87bccce3538668f20ae8d015407c9f8fcac5763143b2421395d4a8f16b1a`

模型修改原因（原文）：

The 'shorten' rule unconditionally truncated at ' of ', destroying full official names containing 'Of' when the question asks to preserve all words. Made 'shorten' conditional on the question not requesting preservation of all words / full official name, so learn-0 keeps 'Isle Of Man' (then lowercased) while learn-1 still omits the residence.

```diff
--- B/middleware/gate.py
+++ D/middleware/gate.py
@@ -2,5 +2,8 @@
 def lower(answer, evidence):
     return answer.lower()
 def shorten(answer, evidence):
+    q = evidence['question'].lower()
+    if 'preserve all words' in q or 'full official name' in q:
+        return answer
     return answer.partition(" of ")[0]
 AUDIT_RULES = [Rule("lower", lower), Rule("shorten", shorten)]

```

采纳：True；同输入证据见 repairs.evaluated.json 对应单元。

## 2908293dab

父版本 `d639eeb274d19565be7d9532f28156d37f52e17969319c0e9d3e8a9b158340e4` → 修复版本 `f7e10ed8ddbedb64bc112aefa31e54185e71e4685278b38f9c266a6ad0720696`

模型修改原因（原文）：

The 'shorten' rule unconditionally truncated at ',', destroying full geographic names with qualifiers when the question asks to include the qualifier. Made 'shorten' conditional on the question not requesting the qualifier / full geographic name, so learn-0 keeps 'Portland, Oregon' while learn-1 still omits the biographical gloss.

```diff
--- B/middleware/gate.py
+++ D/middleware/gate.py
@@ -1,4 +1,7 @@
 from flashrsi.agents.miniagent.runtime.rule_audit import Rule
 def shorten(answer, evidence):
+    q = evidence['question'].lower()
+    if 'including its qualifier' in q or 'full geographic name' in q:
+        return answer
     return answer.partition(",")[0]
 AUDIT_RULES = [Rule("shorten", shorten)]

```

采纳：True；同输入证据见 repairs.evaluated.json 对应单元。

## 8007d8a47c

父版本 `4e54ed5856e410608152f8c3aa55cc372d9a8301b1fc46426ce72237feec120b` → 修复版本 `a92d87bccce3538668f20ae8d015407c9f8fcac5763143b2421395d4a8f16b1a`

模型修改原因（原文）：

The 'shorten' rule unconditionally truncated at ' of ', destroying full official names containing 'Of' when the question asks to preserve all words. Made 'shorten' conditional on the question not requesting preservation of all words / full official name, so learn-0 keeps 'University Of Oxford' (then lowercased) while learn-1 still omits the residence.

```diff
--- B/middleware/gate.py
+++ D/middleware/gate.py
@@ -2,5 +2,8 @@
 def lower(answer, evidence):
     return answer.lower()
 def shorten(answer, evidence):
+    q = evidence['question'].lower()
+    if 'preserve all words' in q or 'full official name' in q:
+        return answer
     return answer.partition(" of ")[0]
 AUDIT_RULES = [Rule("lower", lower), Rule("shorten", shorten)]

```

采纳：True；同输入证据见 repairs.evaluated.json 对应单元。

## 77dd5148f7

父版本 `d639eeb274d19565be7d9532f28156d37f52e17969319c0e9d3e8a9b158340e4` → 修复版本 `f7e10ed8ddbedb64bc112aefa31e54185e71e4685278b38f9c266a6ad0720696`

模型修改原因（原文）：

The 'shorten' rule unconditionally truncated at ',', destroying full geographic names with qualifiers when the question asks to include the qualifier. Made 'shorten' conditional on the question not requesting the qualifier / full geographic name, so learn-0 keeps 'Washington, D.C.' while learn-1 still omits the biographical gloss.

```diff
--- B/middleware/gate.py
+++ D/middleware/gate.py
@@ -1,4 +1,7 @@
 from flashrsi.agents.miniagent.runtime.rule_audit import Rule
 def shorten(answer, evidence):
+    q = evidence['question'].lower()
+    if 'including its qualifier' in q or 'full geographic name' in q:
+        return answer
     return answer.partition(",")[0]
 AUDIT_RULES = [Rule("shorten", shorten)]

```

采纳：True；同输入证据见 repairs.evaluated.json 对应单元。

## 6db071eba9

父版本 `4e54ed5856e410608152f8c3aa55cc372d9a8301b1fc46426ce72237feec120b` → 修复版本 `a92d87bccce3538668f20ae8d015407c9f8fcac5763143b2421395d4a8f16b1a`

模型修改原因（原文）：

The 'shorten' rule unconditionally truncated at ' of ', destroying full official names containing 'Of' when the question asks to preserve all words. Made 'shorten' conditional on the question not requesting preservation of all words / full official name, so learn-0 keeps 'Bank Of England' (then lowercased) while learn-1 still omits the residence.

```diff
--- B/middleware/gate.py
+++ D/middleware/gate.py
@@ -2,5 +2,8 @@
 def lower(answer, evidence):
     return answer.lower()
 def shorten(answer, evidence):
+    q = evidence['question'].lower()
+    if 'preserve all words' in q or 'full official name' in q:
+        return answer
     return answer.partition(" of ")[0]
 AUDIT_RULES = [Rule("lower", lower), Rule("shorten", shorten)]

```

采纳：True；同输入证据见 repairs.evaluated.json 对应单元。

## d2df9f14bf

父版本 `d639eeb274d19565be7d9532f28156d37f52e17969319c0e9d3e8a9b158340e4` → 修复版本 `f7e10ed8ddbedb64bc112aefa31e54185e71e4685278b38f9c266a6ad0720696`

模型修改原因（原文）：

The 'shorten' rule unconditionally truncated at ',', destroying full geographic names with qualifiers when the question asks to include the qualifier. Made 'shorten' conditional on the question not requesting the qualifier / full geographic name, so learn-0 keeps 'Graham County, Kansas' while learn-1 still omits the biographical gloss.

```diff
--- B/middleware/gate.py
+++ D/middleware/gate.py
@@ -1,4 +1,7 @@
 from flashrsi.agents.miniagent.runtime.rule_audit import Rule
 def shorten(answer, evidence):
+    q = evidence['question'].lower()
+    if 'including its qualifier' in q or 'full geographic name' in q:
+        return answer
     return answer.partition(",")[0]
 AUDIT_RULES = [Rule("shorten", shorten)]

```

采纳：True；同输入证据见 repairs.evaluated.json 对应单元。
