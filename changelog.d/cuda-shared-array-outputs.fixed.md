CUDA to SPIR-V translation now follows fixed shared arrays returned through pointer output arguments of simple device helpers. Repeated calls keep the same workgroup storage.
