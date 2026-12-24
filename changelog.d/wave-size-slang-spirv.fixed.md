Slang output keeps HLSL's and Slang's `[WaveSize(N)]` on a compute entry point, and SPIR-V output returns from the
entry point unless it runs with subgroups of N invocations, as GLSL output does. Both used to refuse the attribute as
a return semantic. The forms neither can express, such as a range of wave sizes, are refused by name (#3154).
