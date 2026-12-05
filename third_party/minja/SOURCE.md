# minja

- Repo: https://github.com/google/minja
- Commit: 021c2293c187789ef13d56c6cfd89c9b134fd80f (main, 2025-09-22)
- Files: `include/minja/minja.hpp` -> `minja/minja.hpp`, `LICENSE`. `chat-template.hpp` is not copied: `text`
  builds the template context itself, the way llama-server does.
- License: MIT (`LICENSE`)

Owned copy. Changes, each marked `automoe:` in the file:

- A `sort` filter (Jinja's `sort(reverse, case_sensitive, attribute)`, stable). The Qwen4 template sorts tool
  results with it, and upstream minja has none.
- Macros hold their defining context weakly. The strong capture was a reference cycle that leaked the contexts
  of every render that defines a macro.

Used by `text` only, as a private system include.
