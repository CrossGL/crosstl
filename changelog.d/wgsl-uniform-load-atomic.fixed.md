WGSL output passes a workgroup variable that atomic built-ins also update to `workgroupUniformLoad` as `&counter`,
the pointer to its `atomic<T>` declaration. It used to write `workgroupUniformLoad(&atomicLoad(&counter))`, which
naga rejects because a function result is not a reference.
