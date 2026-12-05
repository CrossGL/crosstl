Slang and WGSL output now drop the leading type arguments of a generic call
such as `bump(vec2, w, w)` and call the specialization with the value
arguments only. Slang used to pass the type as a value, `bump_vec2(vec2, w, w)`,
and WGSL refused the call because it read `vec2` as an argument of unknown type
(#3549).
