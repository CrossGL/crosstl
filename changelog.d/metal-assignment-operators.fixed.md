- An assignment to a Metal structure runs the `operator=` that the structure defines. It was written as a plain
  assignment, which copied the members or did not compile. `operator+=` and its kin may take a `const` reference, also
  to the object itself (`a += a`), and a defaulted `operator=` no longer stops conversions through a constructor.
