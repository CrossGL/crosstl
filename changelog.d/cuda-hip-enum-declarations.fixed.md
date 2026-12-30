CUDA and HIP sources may declare a variable right after its `enum` (`enum Mode { Off, On } mode = On;`) and name the type `enum Mode` anywhere. CUDA lost such variables, and HIP refused both.
