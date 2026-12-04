Vulkan SPIR-V output expands scalar elements of matrix array constructors into
diagonal matrices, including in shader-scope constants. Short constructors fill
omitted elements with zero matrices (#3675).
