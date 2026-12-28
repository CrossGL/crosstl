WGSL and WebGL output reads a 64-bit integer that follows an odd number of 32-bit values in an HLSL constant buffer from its own bytes. It was read 4 bytes too early.
