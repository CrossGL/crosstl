Metal shaders translate when they pass a member of an argument buffer to a
template function, declare argument buffers they never use, take sizeof of an
array whose size comes from its initializer, call length_squared and
distance_squared, or give a sampler's lod_clamp the largest float by name.
