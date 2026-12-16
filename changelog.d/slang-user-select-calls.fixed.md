Slang input that defines its own `select` imports each call to the built-in
`select(cond, t, f)` in CrossGL's order, `select(f, t, cond)`, and renames the
source's function, for example to `select_1`. These calls used to be copied
unchanged, so they reached every target with the condition first. A call whose
argument types do not show which `select` it calls raises
`SlangSelectOverloadError` (#4587).
