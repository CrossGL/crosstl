OpenCL C emission now collects referenced buffers once per helper call edge, reducing the cost of deep call chains while keeping kernel argument order unchanged.
