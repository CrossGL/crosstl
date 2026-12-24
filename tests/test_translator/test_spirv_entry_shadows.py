"""An entry point's resource parameter with the name of a module variable hides it in that entry point alone."""

import re

import crosstl

SOURCE = """shader names {
    RWStructuredBuffer<float> o @binding(5);
    compute first { layout(local_size_x = 1) in; void main(RWStructuredBuffer<float> o @binding(0)) { o[0] = 1.0; } }
    compute second { layout(local_size_x = 1) in; void main() { o[0] = 2.0; } }
}
"""


def test_the_next_entry_point_uses_the_module_variable(tmp_path):
    path = tmp_path / "names.cgl"
    path.write_text(SOURCE)
    code = crosstl.translate(str(path), backend="vulkan", format_output=False)
    bindings = dict(re.findall(r"OpDecorate (%\S+) Binding (\d+)", code))
    stores = re.findall(r"OpAccessChain %\S+ (%\S+) %\S+ %\S+\n", code)
    assert [bindings[name] for name in stores] == ["0", "5"]
