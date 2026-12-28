SPIR-V compute entries with different workgroup sizes now pass their own size to shared helpers that read `gl_WorkGroupSize`, including through nested calls.
