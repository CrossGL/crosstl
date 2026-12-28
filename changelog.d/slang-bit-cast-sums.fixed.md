Slang output adds an 8- or 16-bit integer and a `float` read from the words of a buffer as `float`. `(*(short*)p + *(float*)(p + 4)) + 1` lost the fraction.
