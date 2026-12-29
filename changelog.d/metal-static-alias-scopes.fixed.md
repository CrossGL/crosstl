Metal kernels that reuse a local type alias now read their own static constants after structure methods are moved. One kernel could take a different kernel’s value or lose a threadgroup array bound.
