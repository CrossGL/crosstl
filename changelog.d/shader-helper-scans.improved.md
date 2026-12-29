Translation reuses the call graph for stage helpers and the module's buffer declarations across kernels. It skips caller scans when no helper needs a null check.
