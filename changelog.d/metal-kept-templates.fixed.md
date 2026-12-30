- Metal templates keep their meaning in CrossGL and Metal output. Overloaded templates, `IsWide<T>::value`, functors such
  as `Op()(a, b)`, `power<N - 1>(x)` and defaults such as `typename H = typename Half<F>::type` are instantiated there now, as for every other target. Overloads silently became
  calls of another function before, and the others were refused or left names that nothing declares.
