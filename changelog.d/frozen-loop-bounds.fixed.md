Skip zero-trip helper loops when every direct caller passes a frozen zero count, so inactive FFT passes do not require larger private arrays.
