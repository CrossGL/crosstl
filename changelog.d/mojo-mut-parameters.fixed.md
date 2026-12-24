Mojo input now imports a `mut` parameter as `inout`. The convention was dropped, so `def bump(mut a: Float32)` became a function whose changes the caller never saw.
