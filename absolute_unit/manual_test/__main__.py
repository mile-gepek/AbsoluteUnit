from result import Err
from rich.pretty import pprint

from absolute_unit import conversion
from absolute_unit.bot import format_quantity
from absolute_unit.conversion import get_unit_registry
from absolute_unit.currencies import CurrencyApiResponse, define_exchange_rates

unit_registry = get_unit_registry()
with open("tests/mock_currency_data.json", "r") as mock_currency_data_file:
    mock_currency_data = mock_currency_data_file.read()
    mock_currency_data_model = CurrencyApiResponse.model_validate_json(
        mock_currency_data
    )
    define_exchange_rates(
        unit_registry,
        mock_currency_data_model.base_currency,
        mock_currency_data_model.exchange_rates_to_base,
    )


if __name__ == "__main__":
    while inp := input("Expression:\n").rstrip():
        expr_res = conversion.parse_input(inp, unit_registry)
        if isinstance(expr_res, Err):
            print(expr_res.err())
            continue
        expr = expr_res.ok()

        eval_res = conversion.evaluate_expression(expr, unit_registry)
        if isinstance(eval_res, Err):
            print(eval_res.err())
            continue
        eval = eval_res.ok()

        target = input("Target:\n") or None
        if target is None:
            target_unit_res = conversion.infer_target_unit(eval, unit_registry)
        else:
            target_unit_res = conversion.get_target_unit(target, unit_registry)
        if isinstance(target_unit_res, Err):
            print(target_unit_res.err())
            continue
        target_unit = target_unit_res.ok()

        converted_res = conversion.convert(eval, target_unit)
        if isinstance(converted_res, Err):
            print(converted_res.err())
            continue

        converted = converted_res.ok()
        formatted = format_quantity(converted, 3)
        print("-------------")
        pprint(expr)
        print(expr, "=", converted, "=", formatted, sep="\n")
