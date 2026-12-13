import logging
from asyncio import AbstractEventLoop, Task
from collections.abc import Sequence
from datetime import UTC, datetime, time
from typing import Annotated, Any

import disnake
from aiohttp import ClientSession
from disnake.ext import commands, tasks
from pint import UnitRegistry
from pint.util import UnitsContainer
from pydantic import (
    AliasPath,
    BaseModel,
    BeforeValidator,
    Field,
    ValidationError,
)

from absolute_unit import parsing

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

midnight = time(0, 0, 1, tzinfo=UTC)


def clear_ureg_cached_currencies(
    unit_registry: UnitRegistry, units: Sequence[str]
) -> None:
    """
    The current version of pint has a bug where redefining units does not clear their cached ratios.

    This is a problem for currencies as they have to be redefined because of variable exchange rates.
    """
    # unit_registry should have a cache, but whatever
    if not hasattr(unit_registry, "_cache"):
        return
    cache = unit_registry._cache  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType, reportPrivateUsage]
    for unit in units:
        unit = unit.lower()
        invalid_root_unit_keys: list[UnitsContainer] = []
        for key in cache.root_units:  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
            if isinstance(key, UnitsContainer) and unit in key:
                invalid_root_unit_keys.append(key)
        for unit_container in invalid_root_unit_keys:
            del cache.root_units[unit_container]  # pyright: ignore[reportUnknownMemberType]

        invalid_conversion_keys: list[tuple[UnitsContainer, UnitsContainer]] = []
        for key in cache.conversion_factor:  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
            left, right = key  # pyright: ignore[reportUnknownVariableType]
            if unit in left or unit in right:
                invalid_conversion_keys.append(key)  # pyright: ignore[reportUnknownArgumentType]
        for unit_container in invalid_conversion_keys:
            del cache.conversion_factor[unit_container]  # pyright: ignore[reportUnknownMemberType]


def clear_currencies(unit_registry: UnitRegistry, base_currency: str):
    """
    If the api removes certain currencies they will be left in the registry.
    This is potentially invalid if a currency's old exchange rate is still stored, but the API doesn't update it.
    """
    units = unit_registry._units  # pyright: ignore[reportPrivateUsage]
    currency_list = [
        name
        for name, definition in units.items()
        if definition.reference in ("[currency]", base_currency)
    ]
    for currency in currency_list:
        del units[currency]


def extract_exchange_rates(currencies: dict[str, Any]) -> dict[str, float]:  # pyright: ignore[reportExplicitAny]
    # The data that currencyapi.com gives is stupid.
    # Example: `{"USD": {"code": "USD", value: 0.789}}`
    # why is this a thing
    for currency in currencies:
        currencies[currency] = currencies[currency]["value"]
    return currencies


class CurrencyApiResponse(BaseModel):
    last_updated_at: datetime = Field(
        validation_alias=AliasPath("meta", "last_updated_at")
    )
    base_currency: str
    exchange_rates_to_base: Annotated[
        dict[str, float], BeforeValidator(extract_exchange_rates)
    ] = Field(alias="data")


async def get_exchange_rates(
    api_key: str,
    base_currency: str,
    loop: AbstractEventLoop,
) -> CurrencyApiResponse | None:
    headers = {"apikey": api_key}
    currencyapi_session = ClientSession(
        loop=loop,
        base_url="https://api.currencyapi.com/v3/",
        headers=headers,
    )
    async with currencyapi_session as session:
        params = {"base_currency": base_currency}
        async with session.get("latest", params=params) as resp:
            if resp.status != 200:
                logger.warning(resp.reason)
                return
            resp_json = await resp.json()  # pyright: ignore[reportAny]

    try:
        response_model = CurrencyApiResponse(**resp_json, base_currency=base_currency)
        return response_model
    except ValidationError as e:
        logger.info(f'Call to currencyapi endpoint "latest" is missing key: "{e}"')


def define_exchange_rates(
    unit_registry: UnitRegistry, base_currency: str, exchange_rates: dict[str, float]
) -> None:
    clear_ureg_cached_currencies(unit_registry, tuple(exchange_rates.keys()))
    clear_currencies(unit_registry, base_currency)

    currency_symbol = parsing.currency_code_map.get(base_currency.upper())
    base_currency_definition = f"{base_currency.lower()} = [currency] = "
    if currency_symbol is not None:
        base_currency_definition += f"{currency_symbol} = "
    base_currency_definition += f"{base_currency.upper()}"
    unit_registry.define(base_currency_definition)

    for currency, exchange_rate in exchange_rates.items():
        if currency == base_currency:
            continue
        if currency in unit_registry or currency.lower() in unit_registry:
            continue
        # The api gives back rates for converting the base currency into the target one,
        # so to define the target currency we take the reciprocal
        reverse_exchange_rate = 1 / exchange_rate

        currency_symbol = parsing.currency_code_map.get(currency.upper())
        currency_definition = (
            f"{currency.lower()} = {reverse_exchange_rate} * {base_currency} = "
        )
        if currency_symbol is not None:
            currency_definition += f"{currency_symbol} = "
        currency_definition += f"{currency.upper()}"
        unit_registry.define(currency_definition)


class CurrencyCog(commands.Cog):
    def __init__(
        self,
        disnake_client: disnake.Client,
        api_key: str,
        unit_registry: UnitRegistry,
        # euros because Europe is better
        base_currency: str = "EUR",
    ):
        self._disnake_client: disnake.Client = disnake_client
        self._api_key: str = api_key
        self._last_refresh_datetime: datetime | None = None
        self._ureg: UnitRegistry = unit_registry
        self.base_currency: str = base_currency
        logger.info("Starting currency exchange rate refresh task.")
        self.refresh_task: Task[None] = self.refresh_currency_exchange_rates.start()

    @property
    def last_refresh_datetime(self) -> datetime | None:
        return self._last_refresh_datetime

    @tasks.loop(time=midnight)
    async def refresh_currency_exchange_rates(self) -> None:
        await self._refresh_impl()

    async def _refresh_impl(self) -> None:
        response = await get_exchange_rates(
            self._api_key,
            self.base_currency,
            self._disnake_client.loop,
        )
        if response is None:
            return
        self._last_refresh_datetime = response.last_updated_at
        define_exchange_rates(
            self._ureg, self.base_currency, response.exchange_rates_to_base
        )

    @refresh_currency_exchange_rates.before_loop
    async def before(self) -> None:
        await self._refresh_impl()
        await self._disnake_client.wait_until_ready()
