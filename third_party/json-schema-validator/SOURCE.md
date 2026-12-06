# json-schema-validator

- Repo: https://github.com/pboettch/json-schema-validator
- Release: 2.4.1
- Commit: 9abddfa905bb4889cc4ae55f87adcaa71dd3bc23
- Files: `src/nlohmann/json-schema.hpp`, `src/json-patch.{hpp,cpp}`, `src/json-schema-draft7.json.cpp`,
  `src/json-uri.cpp`, `src/json-validator.cpp`, `src/smtp-address-validator.{hpp,cpp}`,
  `src/string-format-check.cpp`, `LICENSE`
- License: MIT (`LICENSE`)

Unmodified. Used by `server` only: validates OpenAI API requests against a draft-07 JSON
Schema. Built as its own static library without automoe's warning flags, linked privately by `server` with
headers as a system include.
