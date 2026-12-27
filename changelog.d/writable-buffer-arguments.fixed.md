A function that takes a read-only buffer can be called with a writable one in HLSL and Slang output. It gets a copy for writable buffers: the compilers have no conversion between the two.
