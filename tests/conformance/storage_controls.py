"""Check fixed-texel stores on each Mesa driver with the same GLSL source mutations."""

MUTATIONS = [
    ("storage-image", "vec4(fin[i])", "vec4(vec3(fin[i]), -5.0)"),
    ("storage-image-1d", "imageStore(img, 0,", "imageStore(img, 1,"),
    ("storage-image-3d", "ivec3(0, 0, 0)", "ivec3(0, 0, 1)"),
    ("storage-image-array", "ivec3(0, 0, 1)", "ivec3(0, 0, 0)"),
    ("storage-texel-buffer", "imageStore(", "if (fin[i] > 100.0) imageStore("),
    ("integer-storage-image", "uint(fin[i])", "uint(fin[i]) + 1u"),
    ("unorm-storage-image", "vec4(fin[i])", "vec4(0.5)"),
    ("read-write-image", "imageLoad(img, ivec2(0, 0))", "imageLoad(img, ivec2(1, 0))"),
    ("array-of-images", "imageLoad(img[0]", "imageLoad(img[1]"),
    ("array-of-images", "imageStore(img[1]", "imageStore(img[0]"),
    ("array-of-images", "imageStore(", "if (fin[i] > 100.0) imageStore("),
    (
        "array-of-images",
        "outp[i]",
        "imageStore(img[0], ivec2(3, 3), vec4(2.0)); outp[i]",
    ),
    # Retain the intended write but change an otherwise untouched texel.
    (
        "storage-image",
        "outp[i]",
        "imageStore(img, ivec2(1, 0), vec4(1.0)); outp[i]",
    ),
]


def compare_writes(run, name, before, after):
    from tests.coverage.construct_grammar import construct_feature
    from tools.coverage import probes

    source = probes.build(construct_feature("glsl", name), "glsl").source
    assert before in source
    same = run(source, source.replace("binding = 4", "binding = 7"), storage=name)
    assert same.outcome == "supported", same
    other = run(source, source.replace(before, after), storage=name)
    assert other.outcome == "wrong", other
    assert "Storage resource differs at byte" in other.detail, other.detail
