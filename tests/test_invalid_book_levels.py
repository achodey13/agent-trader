"""Corrupt recorded liquidity must not create fills or corrupt portfolio cash."""

import math
from dataclasses import replace

import pytest

from backtester.execution import ExecutionEngine
from backtester.portfolio import Portfolio
from backtester.strategy import Order, OrderBookLevel, OrderBookSnapshot, Side, Token
from tests.conftest import MARKET_5M_SLUG


def execute(sample_market_view, levels, side, token=Token.YES, sizes=(10,), limit=None):
    book = OrderBookSnapshot(bids=tuple(levels), asks=tuple(levels))
    view = replace(sample_market_view, yes_book=book, no_book=book)
    markets = {MARKET_5M_SLUG: view}
    portfolio = Portfolio(starting_cash=100)
    position = portfolio.get_position(MARKET_5M_SLUG)
    if side == Side.SELL:
        position.yes_shares = position.no_shares = sum(sizes)
    engine = ExecutionEngine()
    orders = [Order(MARKET_5M_SLUG, token, side, size, limit) for size in sizes]
    queued, rejected = engine.queue_orders(
        orders, 100, portfolio.cash, portfolio.positions, markets
    )
    assert len(queued) == len(orders)
    assert not rejected
    fills = engine.execute_pending(101, markets, {MARKET_5M_SLUG: 101})
    for fill in fills:
        portfolio.apply_fill(fill)
    return fills, portfolio, engine


@pytest.mark.parametrize("token", [Token.YES, Token.NO])
@pytest.mark.parametrize("side", [Side.BUY, Side.SELL])
@pytest.mark.parametrize("bad_level", [
    OrderBookLevel(math.nan, 20),
    OrderBookLevel(math.inf, 20),
    OrderBookLevel(-math.inf, 20),
    OrderBookLevel(-0.1, 20),
    OrderBookLevel(1.1, 20),
    OrderBookLevel(0.5, math.nan),
    OrderBookLevel(0.5, math.inf),
    OrderBookLevel(0.5, -math.inf),
    OrderBookLevel(0.5, 0),
    OrderBookLevel(0.5, -1),
])
def test_only_valid_liquidity_changes_cash(sample_market_view, token, side, bad_level):
    fills, portfolio, _ = execute(
        sample_market_view, [bad_level, OrderBookLevel(0.5, 3)], side, token
    )

    assert len(fills) == 1
    assert fills[0].size == 3
    assert fills[0].avg_price == 0.5
    assert fills[0].cost == 1.5
    assert portfolio.cash == (98.5 if side == Side.BUY else 101.5)
    position = portfolio.get_position(MARKET_5M_SLUG)
    shares = position.yes_shares if token == Token.YES else position.no_shares
    assert shares == (3 if side == Side.BUY else 7)


@pytest.mark.parametrize("side,bad_level,limit", [
    (Side.BUY, OrderBookLevel(1.1, 20), 0.6),
    (Side.SELL, OrderBookLevel(-0.1, 20), 0.4),
    (Side.BUY, OrderBookLevel(0.9, 0), 0.6),
    (Side.SELL, OrderBookLevel(0.1, math.inf), 0.4),
])
def test_invalid_levels_cannot_stop_limit_matching(
    sample_market_view, side, bad_level, limit
):
    fills, _, _ = execute(
        sample_market_view, [bad_level, OrderBookLevel(0.5, 3)], side, limit=limit
    )
    assert len(fills) == 1
    assert fills[0].size == 3
    assert fills[0].cost == 1.5


@pytest.mark.parametrize("side", [Side.BUY, Side.SELL])
def test_entirely_invalid_book_has_no_fill(sample_market_view, side):
    fills, portfolio, engine = execute(
        sample_market_view,
        [OrderBookLevel(math.nan, 20), OrderBookLevel(0.5, math.inf)],
        side,
    )
    assert fills == []
    assert portfolio.cash == 100
    assert engine.total_rejected == 1
    assert "no liquidity" in engine.rejected_orders[0].reason


@pytest.mark.parametrize("side", [Side.BUY, Side.SELL])
def test_valid_levels_still_deplete_across_orders(sample_market_view, side):
    fills, portfolio, _ = execute(
        sample_market_view,
        [OrderBookLevel(math.nan, 100), OrderBookLevel(0.5, 3),
         OrderBookLevel(0.5, math.inf), OrderBookLevel(0.5, 3)],
        side, sizes=(4, 4),
    )
    assert [fill.size for fill in fills] == [4, 2]
    assert sum(fill.cost for fill in fills) == 3
    assert portfolio.cash == (97 if side == Side.BUY else 103)


@pytest.mark.parametrize("price", [0.0, 1.0])
@pytest.mark.parametrize("side", [Side.BUY, Side.SELL])
def test_documented_boundary_prices_remain_tradeable(sample_market_view, side, price):
    fills, portfolio, _ = execute(sample_market_view, [OrderBookLevel(price, 10)], side)
    assert len(fills) == 1
    assert fills[0].size == 10
    assert fills[0].avg_price == price
    assert portfolio.cash == 100 + (1 if side == Side.SELL else -1) * 10 * price


@pytest.mark.parametrize("side,price,limit", [
    (Side.BUY, 0.7, 0.6),
    (Side.SELL, 0.3, 0.4),
])
def test_valid_levels_outside_limit_remain_unfilled(sample_market_view, side, price, limit):
    fills, portfolio, _ = execute(
        sample_market_view, [OrderBookLevel(price, 10)], side, limit=limit
    )
    assert fills == []
    assert portfolio.cash == 100
