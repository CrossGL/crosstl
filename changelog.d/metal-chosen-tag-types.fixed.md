- Overloads chosen by an empty Metal structure get the right one when a condition picks its type, as in
  `tag(v, typename Chosen<(N > 4)>::type())`, and when the argument is `Yes{}`. WGSL called the wrong overload, other
  targets refused the kernel. OpenCL output accepts the unnamed parameters of such functions.
