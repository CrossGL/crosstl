`ByteAddressBuffer` and `RWByteAddressBuffer` loads and stores of `float16_t`, `int16_t` and `uint16_t`, their vectors,
arrays and structures with such members translate to every target. Invocations that store the two halves of one word do
not overwrite each other.
