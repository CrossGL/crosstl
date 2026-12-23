Mojo output ends the `switch` at a `break` nested in an `if` or a `{ }` block of
a case. It used to write a plain Mojo `break`, which left the loop around the
switch, or did not compile when there was none (#5500).
