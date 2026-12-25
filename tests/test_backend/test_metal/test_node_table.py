"""Types that the Metal importer keeps for single nodes stay with these nodes."""

from crosstl.backend.Metal.array_pointers import _FunctionRows
from crosstl.backend.Metal.MetalAst import VariableNode
from crosstl.backend.Metal.node_table import NodeTable


def test_a_new_node_never_takes_the_entry_of_a_node_that_is_gone():
    table = NodeTable()
    for number in range(100):
        # Without the table each of these nodes is freed at once, and the next one gets its address.
        table[VariableNode("float", f"member{number}")] = "float"
    later = [VariableNode("complex_t_half", f"local{number}") for number in range(1000)]
    assert {table.get(node, node.vtype) for node in later} == {"complex_t_half"}


def test_an_entry_belongs_to_one_node():
    table = NodeTable()
    first, second = VariableNode("T", "value"), VariableNode("T", "value")
    table[first] = "half"
    assert table.get(first) == "half"
    assert table.get(second) is None


def test_array_pointer_results_belong_to_the_containers_they_were_made_from():
    rows = _FunctionRows(None, {}, {}, {})
    for number in range(1000):
        # Each container is a new one, often at the address of the last.
        assert rows.value((number, str(number))) == (number, str(number))
        assert rows.statements(tuple([number, number + 1])) == [number, number + 1]
