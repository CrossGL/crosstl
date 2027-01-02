"""A Metal method can reference an element without reading the class's static constants."""

from crosstl.backend.Metal.preprocessor import MetalPreprocessor

TABLE = """
struct Table {
    static constexpr uint first = 1;
    static constexpr uint last = first + 1;
    float samples[3];

    thread float& at(uint i) { return samples[i]; }
    float read() const { return samples[last]; }
    float from(uint first) const { return samples[first]; }
};
"""


def test_resolve_static_members_only_for_a_possible_use(monkeypatch):
    preprocessor = MetalPreprocessor()
    (table,) = preprocessor._find_concrete_struct_definitions(TABLE)
    methods = {method.name: method for method in table.methods}
    resolve = preprocessor._resolved_static_data_member_initializers
    requests = []

    def track(struct):
        requests.append(struct.name)
        return resolve(struct)

    monkeypatch.setattr(
        preprocessor, "_resolved_static_data_member_initializers", track
    )
    rewrite = preprocessor._rewrite_method_body
    assert rewrite(table, methods["at"]).strip() == "return self.samples[i];"
    assert requests == []
    assert rewrite(table, methods["read"]).strip() == "return self.samples[(2)];"
    assert requests == ["Table"]
    assert rewrite(table, methods["from"]).strip() == "return self.samples[first];"


def test_shared_constants_belong_to_one_call_scan(monkeypatch):
    preprocessor = MetalPreprocessor()
    resolve = preprocessor._resolved_static_data_member_initializers
    requests = []

    def track(struct):
        values = resolve(struct)
        if preprocessor._call_argument_rewriters:
            requests.append((struct.name, values["stride"]))
        return values

    monkeypatch.setattr(
        preprocessor, "_resolved_static_data_member_initializers", track
    )
    source = """
struct Bank {
    static constexpr uint width = WIDTH;
    static constexpr uint stride = width + 1;
    int values[12];
    thread int& cell(uint i) { return values[i * stride]; }
};
kernel void access(device int* outp [[buffer(0)]]) {
    Bank bank;
    bank.cell(1u) = 5;
    bank.cell(2u) = 7;
    outp[0] = bank.cell(2u) + bank.cell(1u);
}
"""
    for width in (2, 4, 2):
        text = preprocessor._lower_struct_member_functions(
            source.replace("WIDTH", str(width))
        )
        stride = str(width + 1)
        for index in (1, 2):
            assert text.count(f"bank.values[({index}u) * ({stride})]") == 2
        assert requests == [("Bank", stride)]
        requests.clear()


TAG = """
struct Tag { static constexpr constant int count = 7; int payload; };
struct Other { int count; };
"""


def test_only_object_uses_of_static_members_need_receiver_types(monkeypatch):
    preprocessor = MetalPreprocessor()
    collect = preprocessor._collect_local_variable_types
    sources = []

    def track(code, *args, **kwargs):
        sources.append(code)
        return collect(code, *args, **kwargs)

    monkeypatch.setattr(preprocessor, "_collect_local_variable_types", track)
    elide = preprocessor._elide_used_resolved_static_data_members
    qualified = TAG + """
// t.count
template<typename T> int read(T t) { return t.count; }
int f(Tag t) { return Tag::count + t.payload; }
"""
    assert "return 7 + t.payload;" in elide(qualified, {"Tag"})
    assert not sources

    accessed = TAG + """
int f(Tag t, device Tag* p) {
    int n = t.count;
    { Other t; n += t.count; }
    return n + t.count + p -> count;
}
"""
    result = elide(accessed, {"Tag"})
    assert sources == [accessed]
    assert "int n = 7;" in result
    assert "{ Other t; n += t.count; }" in result
    assert "return n + 7 + 7;" in result
    assert "static constexpr" not in result

    other = TAG + "int g(Other t) { return t.count + Tag::count; }"
    assert "return t.count + 7;" in elide(other, {"Tag"})
    assert sources == [accessed, other]


def test_unresolved_receiver_retains_the_static_member():
    source = TAG + "int g(Tag t) { auto u = t; return t.count + u.count; }"
    result = MetalPreprocessor()._elide_used_resolved_static_data_members(
        source, {"Tag"}
    )
    assert "static constexpr constant int count = 7;" in result
    assert "return 7 + u.count;" in result


def test_hoisted_static_member_avoids_existing_names():
    source = TAG + """
constant int _crosstl_metal_static_Tag_count = 3;
constant int* read(Tag t) { return &t.count; }
"""
    result = MetalPreprocessor()._elide_used_resolved_static_data_members(
        source, {"Tag"}
    )
    assert "constant int _crosstl_metal_static_Tag_count = 3;" in result
    assert "constant int _crosstl_metal_static_Tag_count_2 = 7;" in result
    assert "return &_crosstl_metal_static_Tag_count_2;" in result
