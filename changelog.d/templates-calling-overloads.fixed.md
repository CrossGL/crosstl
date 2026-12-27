HLSL output no longer refuses a template that calls overloads for `unsigned` and `unsigned char` in a program whose functions take pointers, as candle's `relu_fwd` does.
