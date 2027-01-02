Metal calls to a helper that shares its name with an enum now keep the
helper's result. Earlier enum conversions and conversions through an alias
still use the enum's underlying type.
