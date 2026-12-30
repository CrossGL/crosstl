- Metal's `visible_function_table` is translated. CrossGL keeps the signature of the functions behind its name, which
  Metal output states again. HLSL, GLSL, SPIR-V, WGSL, Slang and the other targets read a buffer of numbers, and the call
  goes to the `[[visible]]` function that a number stands for. The output's first line and `functionTables` in the
  project's host reflection list the functions.
