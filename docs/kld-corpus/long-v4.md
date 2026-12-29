# KLD corpus `long-v4`

Single continuous **262,144-token** sequence (`long_v4.mixed.0`) split into four 64k quarters (`Q1`–`Q4`), balanced across 4 categories (65,536 tokens / 25% each): `science_tech`, `code_struct`, `agentic_prose`, and `multilingual` (10 languages, 7 scripts).

## Long-range design

This long-context corpus is designed to stress-test attention quantization together with the rest of the model's capabilities across diverse domains. Coherent long documents and codebases are split into non-overlapping parts interleaved across quarters to force 65k–200k attention spans. 

- **~200k span:** `arXiv:2612.41440` (`cs.DS` LaTeX) — Q1 → Q2 → Q4
- **~130k span:** `RFC 9700` (OAuth 2.0 Security BCP) — threat model (Q1) → mitigations (Q3)
- **~130k span:** Codebases (`zalify/offdesk` Rust, `jmars125/xcx-recomp` C++, `FootprintAI/Containarium` Go + diffs) — core (Q1–Q2) → dependents & diffs (Q3–Q4)
- **~130k span:** Regulatory & issue threads (`FedReg 2026-26340`, `digitalis-io/pulsusdb` #510 → #548) — Q1–Q2 → Q3–Q4
- **~65k span:** `arXiv:2612.41425` (`quant-ph` LaTeX) — Q2 → Q3
- **Every quarter:** Multilingual blocks (`zh/ja`, `ru/ko`, `de/fr/es`, `ar/hi/he`) test KV stability at all depths and act as cross-domain distractors.

## Blocks

| Q | Block | Category | Tokens | Source |
|---|---|---|---:|---|
| Q1 | `q1.science.arxiv-cs.part1` | `science_tech` | 10,000 | `arXiv:2612.41440` (`cs.DS`, 1/3) |
| Q1 | `q1.tech.rfc9700.part1` | `science_tech` | 8,000 | IETF RFC 9700 (1/2) |
| Q1 | `q1.code.rust-core.part1` | `code_struct` | 16,384 | `zalify/offdesk` (Rust, 1/2) + `ParthJadhav/Rust_Search` |
| Q1 | `q1.pro.fedreg-hazmat.part1` | `agentic_prose` | 16,384 | FedReg `2026-26340` DOT Hazmat (1/2) |
| Q1 | `q1.multi.zh-ja` | `multilingual` | 14,768 | Chinese + Japanese (Global Voices p2–4) |
| Q2 | `q2.science.arxiv-cs.part2` | `science_tech` | 10,000 | `arXiv:2612.41440` (`cs.DS`, 2/3) |
| Q2 | `q2.science.arxiv-physics.part1` | `science_tech` | 7,000 | `arXiv:2612.41425` (`quant-ph`, 1/2) |
| Q2 | `q2.code.cpp-go-py.part1` | `code_struct` | 16,384 | `xcx-recomp` (C++, 1/2) + `Containarium` (Go, 1/2) + `Scavenger` (Py) |
| Q2 | `q2.agentic.pulsusdb-510` | `agentic_prose` | 16,384 | `digitalis-io/pulsusdb#510` (1/2) + `zackees/running-process#242` |
| Q2 | `q2.multi.ru-ko` | `multilingual` | 15,768 | Russian + Korean (Global Voices p2–4) |
| Q3 | `q3.tech.rfc9700.part2` | `science_tech` | 8,000 | IETF RFC 9700 (2/2, ~130k after Q1) |
| Q3 | `q3.science.arxiv-physics.part2` | `science_tech` | 7,536 | `arXiv:2612.41425` (`quant-ph`, 2/2) |
| Q3 | `q3.code.rust-cpp-sql.part2` | `code_struct` | 16,384 | `offdesk` (Rust, 2/2) + `xcx-recomp` (C++, 2/2) + `pg_graphql` SQL |
| Q3 | `q3.pro.fedreg-hazmat.part2` | `agentic_prose` | 16,384 | FedReg `2026-26340` CFR amendments (2/2) |
| Q3 | `q3.multi.de-fr-es` | `multilingual` | 17,232 | German + French + Spanish (Global Voices p2–3) |
| Q4 | `q4.science.arxiv-cs.part3` | `science_tech` | 10,000 | `arXiv:2612.41440` (`cs.DS`, 3/3, ~200k after Q1) |
| Q4 | `q4.tech.rfc-extra` | `science_tech` | 5,000 | IETF RFC 9740 + RFC 9760 |
| Q4 | `q4.code.go-ts-struct-diff.part2` | `code_struct` | 16,384 | `Containarium` (Go 2/2 + diffs) + `OpenTerminalUI` (TS) + OpenAPI/GraphQL |
| Q4 | `q4.agentic.pulsusdb-548-prose` | `agentic_prose` | 16,384 | `digitalis-io/pulsusdb#548` (2/2) + English essays (Global Voices p2–4) |
| Q4 | `q4.multi.ar-hi-he` | `multilingual` | 17,768 | Arabic + Hindi + Hebrew (Global Voices p2–3) |
