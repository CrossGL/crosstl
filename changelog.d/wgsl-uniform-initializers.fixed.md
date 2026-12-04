WGSL output now writes a CrossGL `var<uniform>` with an initializer, such as
the one CUDA's `__constant__ float KC = 4.0f;` imports to, as a module-scope
`const` with that value. It used to write a bare `var<uniform> KC: f32;`, so the
kernel read the host's buffer instead of 4.0 (#3558). A GLSL-style uniform
default, which WGSL cannot declare, is refused instead of losing the value, and
every target except CUDA and HIP refuses an initialized module-scope
`var<storage>` variable, whose initializer the buffer forms used to drop.
