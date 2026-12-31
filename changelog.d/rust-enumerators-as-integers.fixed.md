Rust output converts enumerators where a program uses them as integers, as in `int k = Mode::FAST;`, and increments several components at once (`m[k].xy++`).
