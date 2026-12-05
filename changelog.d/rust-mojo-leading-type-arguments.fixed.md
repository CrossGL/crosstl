Rust and Mojo output now treat CrossGL's leading type arguments of a generic
call, as in `bump(vec2, w, w)` for `void bump<T>(inout T value, T step)`, as
the call's type arguments. Rust writes them as a turbofish
(`bump::<Vec2>(&mut w, w)`) and Mojo calls the specialization, instead of
passing the type name as a value argument.
