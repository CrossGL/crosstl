The translation matrix now checks `memoryBarrierAtomicCounter` in both directions between GLSL and GLSL ES on llvmpipe. It verifies the original stores and a separate two-lane exchange on each API.
