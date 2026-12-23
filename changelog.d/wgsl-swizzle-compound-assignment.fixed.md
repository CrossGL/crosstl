WGSL output reads the whole right side of a compound assignment to several
components, such as `v.zx *= v.xz`, before it writes the first one, and finds an
assigned object such as `data[next()]` once. It used to read components it had
already written. It also accepts `v.xy *= m` with a matrix, and assignments to
several components in a `for` header (#5468).
