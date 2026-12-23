Mojo output runs a `switch` by C rules: case labels in a row share the body
after them, and a case without `break` runs on into the next one. It used to
give each label its own branch, so `case 0: case 1:` ran nothing for 0 and
fall-through was lost (#5362).
