- Metal output: a template function that takes a value from a buffer (`T x` called with a `constant int&` or with `*p`)
  is written with a plain value parameter. It got `constant int x`, which Apple's compiler rejects, or a pointer.
- Metal output: members of an imageblock structure whose attachments an enumeration numbers keep `[[color(n)]]`. They
  got `[[attribute(n)]]`.
