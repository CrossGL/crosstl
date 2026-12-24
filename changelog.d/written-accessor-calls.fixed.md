A write through a function that returns a reference (`device float& at(device float* p, uint i)`, `at(p, 2) = 1.0`) now
writes the element. HLSL, GLSL, WGSL and Metal output assigned the call's result, which no compiler accepts; a call that
cannot be replaced is refused with `project.translate.written-call`.
