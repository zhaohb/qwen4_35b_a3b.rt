# Third-party code and references

qwen4_35b_a3b.rt is licensed under the Apache License 2.0 (`LICENSE`). It contains or builds on the following
third-party work.

## c0ven (MIT)

Source: c0ven @1d3a73c. Ported or closely following it (the source comments name c0ven at each place): the GDN prefill scan, the
Q8_0 8-bit KV cache layout, the fp16 DPAS prompt attention used with 8-bit KV, and MTP catch-up. Files:
`crates/runtime/src/engine.rs`, `crates/runtime/src/prefill.rs`, `crates/kernels/build.rs`, `crates/server/src/lib.rs`,
`crates/cli/src/main.rs`, `kernels/prefill/qwen4p.cl`, `kernels/include/q4common.h`.

```
MIT License

Copyright (c) 2026 avra-m3

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Q4RT Studio (`studio/`)

Modelled on Strata (MIT) and bundling the DeepSeek Harness (MIT); see `studio/THIRD_PARTY.md`.

## Rust crates

The crates listed in `Cargo.lock` are used under their own licenses (mostly MIT and/or Apache-2.0).

## References (no code copied)

- vLLM 0.34.0 (Apache-2.0): cross-reference for the model implementation and tool-call parsing.
- transformers 5.26.0 (Apache-2.0): the golden oracle in `tools/oracle/` runs it; it is not part of the engine.
- intel-arc-inference-server (AGPL): design ideas only.

The model weights are not part of this repository; they are used under their own licenses.
