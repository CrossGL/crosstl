A level-0 read through a sampler whose state the source fixes, such as an OpenCL C sampler with pixel coordinates, is now written as exact texel fetches on targets that cannot declare that sampler.
