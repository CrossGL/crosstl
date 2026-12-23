CUDA and Slang output declare one struct per instance of a CrossGL generic struct, such as
`struct Box_float { float x; };` for `Box<float>`, and name the instance by it, as HIP, Metal, HLSL and GLSL output
do. They used to declare `struct Box { T x; };` and write `Box<float>`, which nvcc and slangc reject (#4002).
