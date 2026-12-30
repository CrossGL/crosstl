WGSL output passes two elements of one array to `inout` parameters, as in `swap(t[i], t[j])`, through copies. It also evaluates the condition of `next() > 5 ? 1 : count` before it reads `count`.
