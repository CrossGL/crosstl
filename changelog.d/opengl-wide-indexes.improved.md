`crosstl.translate` writes 64-bit subscripts and pointer offsets in OpenGL output instead of refusing the program when
it cannot prove their range; `index_ranges="proved"` refuses them as before. Projects still ask for a proof or an
assertion unless `target_options` sets `index_ranges = "assumed"`.
