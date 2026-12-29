# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A small shop codebase of sixteen functions: pricing, a basket, text
handling and an audit trail, in one module. `FUNCTIONS` lists them in
order."""

_LOG = []


def line_total(qty: float, price: float) -> float: return qty * price


def discount(amount: float, rate: float) -> float: return amount * (1 - rate)


def with_vat(net: float, rate: float) -> float: return net * (1 + rate)


def unit_price(total: float, qty: float) -> float:
    if qty == 0:
        raise ZeroDivisionError("qty")
    return total / qty


def clamp_rate(rate: float) -> float: return max(0.0, min(1.0, rate))


def subtotal(amounts: list[float]) -> float:
    t = 0.0
    for a in amounts:
        t += a
    return t


def average_line(amounts: list[float]) -> float: return subtotal(amounts) / len(amounts)


def invoice_total(amounts: list[float], vat: float) -> float: return with_vat(subtotal(amounts), vat)


def parse_qty(t: str) -> int: return int(t.strip())


def label(t: str) -> str: return t.strip().title()


def squeeze(t: str) -> str: return " ".join(t.split())


def record_sale(amount: float) -> float:
    _LOG.append(amount)
    return amount


def countdown(n: int) -> int: return 0 if n <= 0 else countdown(n - 1)


def order_total(order: dict) -> float: return order["qty"] * order["price"]


def unaccounted_text(report) -> str:
    found = getattr(report, "unaccounted", None) or []
    return "".join(f"; {text}" for text in found)


def add(a, b): return a + b


FUNCTIONS = (line_total, discount, with_vat, unit_price, clamp_rate,
             subtotal, average_line, invoice_total, parse_qty, label,
             squeeze, record_sale, countdown, order_total,
             unaccounted_text, add)
