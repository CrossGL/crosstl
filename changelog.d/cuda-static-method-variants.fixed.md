CUDA and HIP imports now omit unused variants of identically named static
methods after resolving calls to their records. An unsupported operation in
another tile shape no longer prevents importing an otherwise valid kernel.
