- Metal functions that end their own recursion with `if constexpr`, structures whose static constants name a smaller
  instance of themselves, and constructors that call another constructor of the structure translate.
- Metal functions may be chosen by an empty structure (`pick(Tag1{}, x)`), and may leave parameters without a name.
- Metal variable templates keep their partial and full specializations, arrays and vectors.
