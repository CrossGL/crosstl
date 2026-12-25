SPIR-V output of byte-address buffer accesses counts bytes. `buffer.Load(12)` read word 12 instead of word 3, and stores went to the wrong place in the same way.
