Metal casts such as `bool(mask[i])` now select the conversion operator for the
pointed-to object's address space and qualifiers, including a read-only device
mask in a masked matrix multiplication kernel.
