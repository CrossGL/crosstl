GLSL's `uaddCarry`, `usubBorrow`, `umulExtended`, `imulExtended`, `modf` and `frexp` can write their second result into a block member in HLSL, Slang and Metal output, which was invalid before.
