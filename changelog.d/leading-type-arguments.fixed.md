A generic CrossGL call whose first arguments name its type arguments, `sel(Foo, f)`, calls the overload that takes the
other arguments, as `sel<Foo>(f)` does. With several overloads the type reached every target as a value (#3549, #4430).
