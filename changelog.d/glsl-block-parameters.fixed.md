GLSL output accepts functions that take a buffer block: each block they are called with gets a copy that names it. The output declared a parameter of the block, which GLSL compilers reject.
