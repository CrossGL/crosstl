WGSL output writes a helper that takes a `buffer T*` parameter once for each
module-scope buffer its calls pass, and the copy names that buffer directly.
It used to pass a `ptr<storage, array<T>, read_write>` parameter, which core
WGSL does not allow and naga rejected; a buffer argument that is not a whole
module-scope buffer is now refused (#5252).
