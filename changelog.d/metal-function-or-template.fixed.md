- A Metal function for one type of a structure template, such as `Pair<float> f(Pair<float>)`, is called instead of the
  template `Pair<U> f(Pair<U>)`, and a function beside a template also from an instance of a kernel template. Both calls
  silently reached the template.
- A Metal program whose only call goes to the function beside a template is translated instead of asking for template
  arguments that nothing needs.
- A template that shares its name with a SIMD-group function, such as `simd_shuffle_down(T, int)`, no longer takes the
  calls that the library function fits better. A call that Metal calls ambiguous is refused for every target.
- A `static_assert` anywhere in a Metal file no longer hides the static method templates of its structures.
