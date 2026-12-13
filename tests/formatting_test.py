from pint import UnitRegistry

from absolute_unit.bot import format_quantity


def test_quantity_format(unit_registry: UnitRegistry):
    quantity = unit_registry.Quantity("12345.07885 km")
    formatted = format_quantity(quantity, 3)
    assert formatted == "12,345.079km"
