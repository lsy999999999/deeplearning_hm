# Formal benchmark provenance and license audit

Dataset-card metadata captured at the frozen revision; source license scope must be read with each linked card.

- hotpotqa: [hotpotqa/hotpot_qa](https://huggingface.co/datasets/hotpotqa/hotpot_qa), revision `1908d6afbbead072334abe2965f91bd2709910ab`, card license `['cc-by-sa-4.0']`.
- twowiki: [framolfese/2WikiMultihopQA](https://huggingface.co/datasets/framolfese/2WikiMultihopQA), revision `fe713bfbd1afbca1a65246741a75890405d56a3a`, card license `None`.
- gsm8k: [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k), revision `740312add88f781978c0658806c59bc2815b9866`, card license `['mit']`.

## Upstream manual verification (2026-12-09)

2Wiki card metadata omitted the license field. The upstream repository LICENSE identifies Apache-2.0: https://github.com/Alab-NII/2wikimultihop/blob/main/LICENSE . The mirror README explicitly states the same redistribution license: https://huggingface.co/datasets/framolfese/2WikiMultihopQA/blob/main/README.md . Metadata absence is not interpreted as no license. Wikipedia/Wikidata source-content attribution remains separate from code/distribution licensing.
