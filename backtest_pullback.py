"""
Backtest for pullback.py (H1 200 EMA + RSI pullback).

Usage (same folder as pullback.py):
    python backtest_pullback.py              # all symbols, default levels
    python backtest_pullback.py CRASH900     # one symbol
    python backtest_pullback.py --sweep      # compare RSI levels 35/40/45

Rules:
  - Signal on a closed candle, entry at the NEXT candle's open
  - Stop = recent swing -/+ 1 ATR, target = RR * risk (from pullback.py)
  - If SL and TP are both hit inside one candle, the SL is assumed first
  - Trade closes at market after MAX_HOLD candles if neither is hit
  - Results are in R (1R = the distance to the stop)
"""
import json
import sys

import websocket

import pullback as pb

HISTORY_CANDLES = 15000   # about 20 months of H1
MAX_HOLD = 48
COST_R = 0.0              # cost per trade in R (set e.g. 0.05 for forex spread)


# ---------- data ----------
def fetch_history(symbol, total=HISTORY_CANDLES):
    candles, end = [], "latest"
    ws = pb.connect()
    try:
        while len(candles) < total:
            ws.send(json.dumps({
                "ticks_history": symbol, "adjust_start_time": 1,
                "count": 5000, "end": end,
                "granularity": pb.GRANULARITY, "style": "candles",
            }))
            data = json.loads(ws.recv())
            if "error" in data:
                raise RuntimeError(data["error"]["message"])
            batch = [
                {k: float(c[k]) for k in ("open", "high", "low", "close")} | {"epoch": c["epoch"]}
                for c in data["candles"]
            ]
            if not batch:
                break
            candles = batch + candles
            end = batch[0]["epoch"] - 1
            if len(batch) < 5000:
                break
    finally:
        ws.close()
    seen, out = set(), []
    for c in candles:
        if c["epoch"] not in seen:
            seen.add(c["epoch"])
            out.append(c)
    return out[:-1]  # drop forming candle


# ---------- simulation ----------
def atr_series(candles, period):
    out = [None] * len(candles)
    trs = [0.0]
    for i in range(1, len(candles)):
        h, l, pc = candles[i]["high"], candles[i]["low"], candles[i - 1]["close"]
        trs.append(max(h - l, abs(h - pc), abs(l - pc)))
    if len(candles) <= period:
        return out
    a = sum(trs[1:period + 1]) / period
    out[period] = a
    for i in range(period + 1, len(candles)):
        a = (a * (period - 1) + trs[i]) / period
        out[i] = a
    return out


def run(candles, rule, buy_lvl, sell_lvl):
    closes = [c["close"] for c in candles]
    e = pb.ema(closes, pb.EMA_PERIOD)
    r = pb.rsi(closes, pb.RSI_PERIOD)
    a = atr_series(candles, pb.ATR_PERIOD)
    trades = []
    i = pb.EMA_PERIOD + 5
    while i < len(candles) - 2:
        if r[i] is None or r[i - 1] is None or a[i] is None:
            i += 1
            continue
        side = None
        if closes[i] > e[i] and r[i - 1] < buy_lvl <= r[i] and rule in ("both", "buy"):
            side = "BUY"
        elif closes[i] < e[i] and r[i - 1] > sell_lvl >= r[i] and rule in ("both", "sell"):
            side = "SELL"
        if not side:
            i += 1
            continue

        recent = candles[i - pb.SWING_LOOKBACK + 1:i + 1]
        entry = candles[i + 1]["open"]
        if side == "BUY":
            sl = min(c["low"] for c in recent) - a[i]
            risk = entry - sl
            tp = entry + pb.RR * risk
        else:
            sl = max(c["high"] for c in recent) + a[i]
            risk = sl - entry
            tp = entry - pb.RR * risk
        if risk <= 0:
            i += 1
            continue

        result, exit_i = None, min(i + 1 + MAX_HOLD, len(candles) - 1)
        for j in range(i + 1, exit_i + 1):
            hi, lo = candles[j]["high"], candles[j]["low"]
            if side == "BUY":
                if lo <= sl:
                    result, exit_i = -1.0, j
                    break
                if hi >= tp:
                    result, exit_i = pb.RR, j
                    break
            else:
                if hi >= sl:
                    result, exit_i = -1.0, j
                    break
                if lo <= tp:
                    result, exit_i = pb.RR, j
                    break
        if result is None:
            px = candles[exit_i]["close"]
            result = (px - entry) / risk if side == "BUY" else (entry - px) / risk
        trades.append(result - COST_R)
        i = exit_i + 1  # one trade at a time
    return trades


def stats(trades):
    if not trades:
        return None
    wins = [t for t in trades if t > 0]
    losses = [t for t in trades if t <= 0]
    eq = peak = dd = 0.0
    for t in trades:
        eq += t
        peak = max(peak, eq)
        dd = max(dd, peak - eq)
    gross_l = abs(sum(losses))
    return {
        "n": len(trades),
        "win%": 100 * len(wins) / len(trades),
        "avgR": sum(trades) / len(trades),
        "totalR": sum(trades),
        "PF": (sum(wins) / gross_l) if gross_l else float("inf"),
        "maxDD_R": dd,
    }


def line(name, s):
    if not s:
        return f"{name:<11} no trades"
    return (f"{name:<11} n={s['n']:<4} win={s['win%']:5.1f}%  avgR={s['avgR']:+.2f}  "
            f"totR={s['totalR']:+7.1f}  PF={s['PF']:.2f}  maxDD={s['maxDD_R']:.1f}R")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sweep = "--sweep" in sys.argv
    symbols = {s: pb.SYMBOLS[s] for s in args} if args else pb.SYMBOLS
    levels = [(35, 65), (40, 60), (45, 55)] if sweep else [(pb.RSI_BUY_LEVEL, pb.RSI_SELL_LEVEL)]

    for buy_lvl, sell_lvl in levels:
        print(f"\n=== RSI levels buy<{buy_lvl} / sell>{sell_lvl} | RR {pb.RR} | cost {COST_R}R ===")
        all_trades = []
        for sym, rule in symbols.items():
            try:
                candles = fetch_history(sym)
            except Exception as ex:
                print(f"{sym:<11} error - {ex}")
                continue
            t = run(candles, rule, buy_lvl, sell_lvl)
            all_trades += t
            print(line(sym, stats(t)))
        print("-" * 70)
        print(line("ALL", stats(all_trades)))


if __name__ == "__main__":
    main()
