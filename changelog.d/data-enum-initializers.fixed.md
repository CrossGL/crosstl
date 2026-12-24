An empty brace list for a CrossGL enumeration whose variants carry data, `Shape s = {};`, is refused on every target.
Most targets took the first variant, and HLSL and Rust output did not compile (#3819).
