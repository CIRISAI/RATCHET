# ABG-1 amendment 1 (2026-12-08, before any object is fitted for it and before any result)

Two changes, neither moving a bit of any output.

1. **Visibility only, in `experiments/trace_engine/src/lib.rs`.** Six functions become `pub` (`sum_dot`, `splitmix`, `ln`,
   `tanh_`, `gelu`, `Engine::trace`) so that Holon's GoldWorm-lane referee can import one source instead of a
   transcription. No other character changes. The frozen digest was `fb03659e768fc250492938a7e2d198c8995a0d0d8d7046589d1704961ff878ba`; it is now `ce888a5e3c1f2939e1a1ed9d43fc83eceb6009ab89d1fe8c77b140f2731c8eb0`. Checked: the native
   build's logits on the smoke core over 256 bytes are byte-identical before and after (`cmp`), and the WebAssembly build
   still agrees with native on all 65,536 logits, 0 bit differences. ABG-1 runs this new digest.

2. **Wording.** The preregistration says the engine's exp and tanh are "defined in the engine from add, multiply, floor and
   an exponent write". `tanh_` also uses one IEEE division (`1 - 2 / (exp(2y) + 1)`); a correctly rounded IEEE division
   gives the same bits on every conforming build, as add and multiply do. Read the sentence as "from add, multiply,
   division, floor and an exponent write". Found by Holon's review of its GoldWorm lane spec.
