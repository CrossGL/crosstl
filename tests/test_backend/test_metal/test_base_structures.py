"""A Metal structure whose base has data is refused: its CrossGL structure would lack the members of the base."""

import pytest

import crosstl
from crosstl.backend.import_refusals import ImportRefused

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"


def _translate(tmp_path, source, target="directx"):
    path = tmp_path / "k.metal"
    path.write_text(HEADER + source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", ["metal", "directx", "opengl"])
@pytest.mark.parametrize(
    "declarations, element, message",
    [
        (
            "struct Light { float3 at; }; struct Lamp : Light { float range; };",
            "Lamp",
            "'Lamp' inherits the members of 'Light'",
        ),
        (
            "struct Light { float3 at; }; struct Empty : public Light {}; struct Lamp : private Empty { float range; };\n"
            "struct Room { Lamp lamp; float range; };",
            "Room",
            "'Lamp' inherits the members of 'Light'",
        ),
        (
            "template <typename T> struct Box { T value; }; template <typename T> struct Tagged : Box<T> { float range; };",
            "Tagged<int>",
            "'Tagged_int' inherits the members of 'Box_int'",
        ),
    ],
)
def test_inherited_data_is_refused(tmp_path, declarations, element, message, target):
    source = (
        f"{declarations}\nkernel void k(device const {element}* a [[buffer(0)]], device float* o [[buffer(1)]]) "
        "{ o[0] = a[1].range; }\n"
    )
    with pytest.raises(ImportRefused, match=message):
        _translate(tmp_path, source, target)


def test_a_base_without_data_and_an_unused_structure_are_kept(tmp_path):
    code = _translate(
        tmp_path,
        """struct Light { float3 at; };
struct Unused : Light { float range; };
struct Scope : Light { typedef float Number; float range; };
struct Tag { static constexpr constant uint kSize = 3; };
struct Item : Tag { float x; };
template <typename T> struct IsWide : metal::false_type {};
template <> struct IsWide<float> : metal::true_type {};
kernel void k(device const Item* a [[buffer(0)]], device float* o [[buffer(1)]]) {
    Scope::Number one = 1.0f;
    o[0] = a[1].x + (IsWide<float>::value ? one : 0.0f);
}
""",
    )
    assert "a[1].x" in code
