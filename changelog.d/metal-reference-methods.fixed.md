- Metal methods that return a reference (`thread float& at(int i) thread`) now read and write the object that they name
  when they return one of several members, are called on another call's result (`m.row(1).at(0)`), through a pointer or on
  an `auto` variable, when their result is bound to a reference, and when an argument has an effect. An overload is chosen
  by the object's `const` and address space, so `x.at(i)` of a mutable object no longer takes the value of the `const` one.
- A Metal structure's own `operator[]` can be used in the same places, also twice in a row (`m[1][0] += x`).
- Metal structures that keep a pointer and return `p[i]` or `*(p + i)` by reference translate.
