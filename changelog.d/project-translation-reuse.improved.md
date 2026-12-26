Translating a project is faster: the targets of a Metal kernel share its instantiated templates, and a source file is
read once for its constants and its translation. Selecting a kernel that is not a template leaves the instantiations of
the other kernels in its file alone.
