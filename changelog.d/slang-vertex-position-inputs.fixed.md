Slang output writes a vertex input bound to `SV_Position` as the `Position` vertex attribute, for structure members and
entry point parameters. It used to refuse the parameter and keep `SV_Position` on the member, which slangc rejects on a
vertex input. An `inout` position parameter and a structure shared with an output are refused (#3082).
