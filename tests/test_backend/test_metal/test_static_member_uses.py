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
