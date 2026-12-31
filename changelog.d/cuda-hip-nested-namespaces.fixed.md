CUDA and HIP imports resolve members of C++17 nested namespace definitions such as `namespace a::b { ... }`, including when a global declaration has the same name as the member.
