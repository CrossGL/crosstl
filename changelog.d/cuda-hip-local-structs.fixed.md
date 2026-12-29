A structure that a CUDA or HIP device function declares keeps its member functions, constructors, bases and initial values. They were dropped, so `struct V { int a = 4; }; V v{};` gave zeros.
