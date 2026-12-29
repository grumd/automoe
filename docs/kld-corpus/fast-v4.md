# KLD corpus `fast-v4`

**65,536 tokens** (65,520 scored) across **16 sequences** (`1×12k, 2×8k, 5×4k, 8×2k`), split evenly across 4 categories (16,384 tokens / 25% each): `code_struct`, `science_tech`, `agentic_prose`, and `multilingual` (10 languages, 7 scripts).

- **Anti-contamination:** 2025–2026 primary sources only (Dec 2026 arXiv LaTeX, 2025 IETF RFCs, Dec 2026 Federal Register, niche 2026 OSS repos, Global Voices CC-BY 3.0). No Wikipedia, WikiText, Gutenberg, top-100 calibration GitHub repos.
- **Disjoint from `long-v4`:** zero shared docs, repos, issues, or articles.

## Sequences

| Sequence | Category | Tokens | Source |
|---|---|---:|---|
| `v4.code.systems-rust-cpp.0` | `code_struct` | 8,192 | `perfree/deskglaze` (4k Rust) + `Spidermonkey1234/gleam-os` (4k C/C++) |
| `v4.code.polyglot-diff.0` | `code_struct` | 4,096 | Python (`pydantic-resolve`), TS (`openapi.tools`), Go (`grove`), SQL (`pg_graphql`), git diffs |
| `v4.struct.openapi-config.0` | `code_struct` | 4,096 | OpenAPI 3.1 JSON/YAML (`aress31/openapi-parser`) + K8s YAML (`ai-dynamo/grove`) |
| `v4.tech.rfc-spec.0` | `science_tech` | 8,192 | IETF RFC 9750 (*MLS Architecture*, 2025) |
| `v4.science.arxiv-math.0` | `science_tech` | 4,096 | `arXiv:2612.41414` (`math.NA`, Dec 2026 LaTeX) |
| `v4.science.biomed-qbio.0` | `science_tech` | 4,096 | `arXiv:2612.41316` (`q-bio.QM`, Dec 2026 LaTeX) |
| `v4.agentic.oss-session.0` | `agentic_prose` | 12,288 | JSON tool-call debug trace + GitHub issue `dbuddha/alpine-gpui#533` |
| `v4.pro.regulatory-legal.0` | `agentic_prose` | 2,048 | Dec 2026 Federal Register `2026-26331` (FCC) & `2026-26344` |
| `v4.prose.modern-essay.0` | `agentic_prose` | 2,048 | English journalism & essays (Global Voices p1) |
| `v4.multi.zh.0` | `multilingual` | 4,096 | Chinese (Global Voices `zhs` p1) |
| `v4.multi.ja.0` | `multilingual` | 2,048 | Japanese (Global Voices `jp` p1) |
| `v4.multi.ko.0` | `multilingual` | 2,048 | Korean (Global Voices `ko` p1) |
| `v4.multi.ru.0` | `multilingual` | 2,048 | Russian (Global Voices `ru` p1) |
| `v4.multi.ar.0` | `multilingual` | 2,048 | Arabic (Global Voices `ar` p1) |
| `v4.multi.eu.0` | `multilingual` | 2,048 | German + French + Spanish (Global Voices `de`/`fr`/`es` p1) |
| `v4.multi.hi-he.0` | `multilingual` | 2,048 | Hindi (Devanagari) + Hebrew (Global Voices `hi`/`he` p1) |
