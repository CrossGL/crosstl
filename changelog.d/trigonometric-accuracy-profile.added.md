The Metal source option `binary32_trigonometric_accuracy_profile = "portable"`
computes `sin`, `cos` and `sincos`, in the default and `fast` namespaces, with the
portable implementation `metal::precise` already uses. Direct3D's own functions
can be off by 0.0008, which is too much for the twiddle factors of an FFT.
The importer also infers the result of a built-in function whose argument has a
type named by `decltype` in a template.
