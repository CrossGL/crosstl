- A uniform with a binding, such as WGSL's `@group(1) @binding(3) var<uniform> params: Params;`, becomes a constant
  buffer with that register in HLSL output, laid out by std140. It was a plain global, which lost the register and
  packed the structure by HLSL's rules.
- A module variable that a function writes is `static` in HLSL output. DXC rejected the write to it as a constant.
