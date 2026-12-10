# stb_image

- Repo: https://github.com/nothings/stb
- Release: v2.34
- Source: llama.cpp `vendor/stb/stb_image.h` at commit
  `c59af87cb91392d754ec61674829e3cd2644682c` (upstream sync commit `f6621d0ad`)
- Files: `stb_image.h`
- License: public domain / MIT (dual, the MIT option is at the end of `stb_image.h`)

Unmodified. Used by `model/vision` only, to decode image bytes to RGB8. The implementation is
compiled in `src/model/vision/vision_image.cpp`; no other stb header is copied.