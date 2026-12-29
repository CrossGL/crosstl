DirectX passes widened byte buffers directly to helpers with matching element types, avoiding a second translation of CUDA modules such as Candle's convolution kernels.
