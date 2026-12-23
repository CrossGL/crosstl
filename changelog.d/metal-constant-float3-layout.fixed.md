Metal import keeps MSL's member offsets for a `constant` struct reference
wherever another target's constant-buffer rules would move a member, such as a
`float` after a `float3`. HLSL, GLSL and SPIR-V output of `translate` used to
read those members at other bytes than the host wrote. If you repacked such a
struct for the translated shader, bind the Metal struct unchanged again.
`translate-project` keeps the target's own layout, which its runtime manifest
reports to the host (#5447).
