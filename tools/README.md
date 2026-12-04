# tools

Developer scripts: GGUF inventory, reference fixture generation, plots. Python is allowed here and only here. Run scripts with `python -I`. Large outputs go to `$AUTOMOE_TEST_DATA`, never into the repo.

`fixtures/manifest.sha256` lists the SHA-256 of every fixture, with paths relative to `$AUTOMOE_TEST_DATA`. Check it with `cd $AUTOMOE_TEST_DATA && sha256sum -c <repo>/tools/fixtures/manifest.sha256`.

- `gguf_dump.py <name> <model.gguf> [companion ...]`: the gguf-py summary that the `gguf_parity` test compares against (`fixtures/gguf/<name>.txt`).
