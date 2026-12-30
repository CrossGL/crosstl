A `static` local variable of a CUDA or HIP device function keeps its value between calls and is shared by every thread, as `static __device__` ones are. It was a new variable in each call.
