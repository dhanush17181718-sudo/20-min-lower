#!/usr/bin/env python3
"""
NSE 5-min "repeated day-low / day-high" signal scanner -> Telegram.
Universe: NSE F&O (derivatives) stocks.

SELL setup (downside, uses lows):
  1. 09:30-10:00  stock prints a new day low                          (L1)
  2. At/after 10:30 it prints another, lower day low                  (L2)
  3. Bounce candle: green candle closing above the low candle's HIGH
     (wick included), or a bullish engulfing, or an inside bar
  4. Within the next 4 candles (20 min) it makes a lower low          (L3)
  5. Another bounce candle (same test against the L3 candle)
  6. Within the next 4 candles it breaks that low again  ->  SELL signal

BUY setup (upside, exact mirror using HIGHS):
  1. 09:30-10:00  stock prints a new day high                         (H1)
  2. At/after 10:30 it prints another, higher day high                (H2)
  3. Pullback candle: red candle closing below the high candle's LOW
     (wick included), or a bearish engulfing, or an inside bar
  4. Within the next 4 candles it makes a higher high                 (H3)
  5. Another pullback candle (same test against the H3 candle)
  6. Within the next 4 candles it breaks that high again  ->  BUY signal

Only completed 5-min candles are used. Run every 5 min from GitHub Actions.

Usage:
  python signal_scanner.py                  # live scan (market hours only)
  python signal_scanner.py --force          # live scan outside market hours
  python signal_scanner.py --no-telegram    # print only, don't send
  python signal_scanner.py --backtest       # replay ALL available data (~59 days), print only
  python signal_scanner.py --backtest max   # same as above
  python signal_scanner.py --backtest 10    # replay last ~10 days, print only
"""
import argparse
import html
import io
import json
import os
from datetime import time as dtime
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# ------------------------------ CONFIG ------------------------------------
TZ = "Asia/Kolkata"
CANDLE_MIN = 5
DAY_START = 9 * 60 + 30        # first day low/high (L1/H1) window starts (minutes from midnight)
L1_END = 10 * 60               # ...and ends here (09:30-10:00)
LEG2_START = 10 * 60 + 30      # second low must come at/after this time...
LEG2_GRACE_MIN = 30            # ...and within this many minutes of it
WINDOW = 4                     # candles (4 x 5m = 20 min) allowed after each bounce
USE_INSIDE_BAR = True          # treat an inside bar as a valid bounce candle
MAX_BACKTEST_DAYS = 59         # Yahoo only serves 5m candles for the last ~60 days
NIFTY100_URL = "https://niftyindices.com/IndexConstituent/ind_nifty100list.csv"
FNO_URL = "https://nsearchives.nseindia.com/content/fo/fo_mktlots.csv"   # NSE F&O lot-size file
FNO_INDEXES = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50"}  # not stocks
HERE = Path(__file__).resolve().parent
STATE_FILE = HERE / "sent_signals.json"
# --------------------------------------------------------------------------


def is_bounce(o, h, l, c, i, ref):
    """Candle i bounces off the low candle `ref` (arrays are in SELL orientation)."""
    green = c[i] > o[i]
    if green and c[i] > h[ref]:                       # closes above low candle's high
        return True
    body_lo, body_hi = min(o[ref], c[ref]), max(o[ref], c[ref])
    if green and o[i] <= body_lo and c[i] >= body_hi:  # bullish engulfing
        return True
    if USE_INSIDE_BAR and h[i] <= h[ref] and l[i] >= l[ref]:  # inside bar
        return True
    return False


def detect(o, h, l, c, tmin):
    """SELL-orientation pattern search. Returns dict or None (first signal only)."""
    n = len(l)
    if n < 6:
        return None
    prev_min = np.full(n, np.inf)
    prev_min[1:] = np.minimum.accumulate(l)[:-1]
    new_low = l < prev_min
    new_low[0] = False

    i1 = np.where(new_low & (tmin >= DAY_START) & (tmin < L1_END))[0]
    if not len(i1):
        return None
    i2c = np.where(new_low & (tmin >= LEG2_START) & (tmin <= LEG2_START + LEG2_GRACE_MIN))[0]
    if not len(i2c):
        return None
    i2 = int(i2c[0])

    # stage 0: wait bounce after L2 | 1: wait new low (L3) | 2: wait bounce after L3 | 3: wait break
    stage, ref, ref_low, deadline = 0, i2, l[i2], -1
    legs = [int(i1[-1]), i2]
    for i in range(i2 + 1, n):
        if stage in (0, 2):
            if is_bounce(o, h, l, c, i, ref):
                ref_low = min(ref_low, l[i])
                stage += 1
                deadline = i + WINDOW
            elif l[i] < ref_low:          # still sliding, move the reference candle
                ref, ref_low = i, l[i]
        else:
            if l[i] < ref_low:
                if stage == 3:
                    return {"trigger": i, "ref": ref, "level": ref_low, "legs": legs}
                ref, ref_low, stage = i, l[i], 2
                legs.append(i)
            elif i >= deadline:           # window expired -> wait for a fresh bounce
                stage -= 1
    return None


def scan_symbol(sym, d):
    """d = completed 5m candles of one session. Returns list of signal dicts."""
    if len(d) < 16:
        return []
    O, H, L, C = (d[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    idx = d.index
    tmin = np.array([t.hour * 60 + t.minute for t in idx.time])
    out = []
    for side in ("SELL", "BUY"):
        if side == "SELL":
            r = detect(O, H, L, C, tmin)
        else:  # mirror: highs become lows
            r = detect(-O, -L, -H, -C, tmin)
        if not r:
            continue
        t, ref = r["trigger"], r["ref"]
        entry = C[t]
        if side == "SELL":
            level, sl = r["level"], H[ref:t + 1].max()
        else:
            level, sl = -r["level"], L[ref:t + 1].min()
        risk = abs(sl - entry)
        sign = -1 if side == "SELL" else 1
        out.append({
            "symbol": sym, "side": side, "date": str(idx[t].date()),
            "time": idx[t].strftime("%H:%M"), "entry": float(entry),
            "level": float(level), "sl": float(sl), "risk": float(risk),
            "t1": float(entry + sign * risk), "t2": float(entry + sign * 2 * risk),
            "legs": [idx[k].strftime("%H:%M") for k in r["legs"]],
        })
    return out


def build_message(s):
    icon = "🔴" if s["side"] == "SELL" else "🟢"
    lvl = "low" if s["side"] == "SELL" else "high"
    pct = s["risk"] / s["entry"] * 100 if s["entry"] else 0
    return (
        f"{icon} <b>{s['side']}</b> — <b>{html.escape(s['symbol'])}</b> (5m)\n"
        f"Trigger candle closed: {s['time']} IST\n"
        f"Entry ≈ {s['entry']:.2f}  (broke {lvl} {s['level']:.2f})\n"
        f"SL {s['sl']:.2f}  (risk {pct:.2f}%)\n"
        f"T1 {s['t1']:.2f} (1R) | T2 {s['t2']:.2f} (2R)\n"
        f"{lvl.capitalize()}s formed: {' → '.join(s['legs'])}"
    )


def send_telegram(text):
    token, chat = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat:
        print("Telegram secrets not set - printing only.")
        return False
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat, "text": text, "parse_mode": "HTML",
                  "disable_web_page_preview": True},
            timeout=15,
        )
        if not r.ok:
            print("Telegram error:", r.status_code, r.text[:200])
        return r.ok
    except requests.RequestException as e:   # don't print e: the URL contains the token
        print("Telegram request failed:", type(e).__name__)
        return False


def _get(url):
    r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
    r.raise_for_status()
    return r.text


def parse_fno_csv(text):
    """NSE fo_mktlots.csv -> list of F&O stock symbols (index contracts removed)."""
    df = pd.read_csv(io.StringIO(text), skipinitialspace=True)
    df.columns = [str(c).strip().upper() for c in df.columns]
    col = "SYMBOL" if "SYMBOL" in df.columns else df.columns[1]
    syms = df[col].dropna().astype(str).str.strip().str.upper()
    return [x for x in dict.fromkeys(syms) if x and x != "NAN" and x != "SYMBOL"
            and x not in FNO_INDEXES]


def parse_nifty100_csv(text):
    return pd.read_csv(io.StringIO(text))["Symbol"].astype(str).str.strip().tolist()


def load_universe():
    """UNIVERSE env: fno (default) | nifty100 | fno_nifty100 (stocks in both) | file."""
    mode = os.getenv("UNIVERSE", "fno").lower()
    try:
        if mode == "fno":
            syms = parse_fno_csv(_get(FNO_URL))
            if len(syms) >= 100:
                return syms
        elif mode == "nifty100":
            syms = parse_nifty100_csv(_get(NIFTY100_URL))
            if len(syms) >= 50:
                return syms
        elif mode == "fno_nifty100":
            both = set(parse_fno_csv(_get(FNO_URL))) & set(parse_nifty100_csv(_get(NIFTY100_URL)))
            if len(both) >= 30:
                return sorted(both)
    except Exception as e:
        print(f"{mode} list unavailable, using symbols.txt:", type(e).__name__)
    lines = (HERE / "symbols.txt").read_text().splitlines()
    return [x.strip() for x in lines if x.strip() and not x.startswith("#")]


def fetch(symbols, period):
    import yfinance as yf
    out = {}
    for k in range(0, len(symbols), 40):
        chunk = symbols[k:k + 40]
        tick = [s + ".NS" for s in chunk]
        try:
            raw = yf.download(tick, period=period, interval="5m", group_by="ticker",
                              auto_adjust=False, progress=False, threads=True)
        except Exception as e:
            print("download failed:", type(e).__name__)
            continue
        for s, t in zip(chunk, tick):
            try:
                df = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
                df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
            except KeyError:
                continue
            if df.empty:
                continue
            ix = df.index
            ix = ix.tz_localize("UTC") if ix.tz is None else ix
            df.index = ix.tz_convert(TZ)
            out[s] = df
    return out


def load_state(today):
    try:
        st = json.loads(STATE_FILE.read_text())
        if st.get("date") == today:
            return st
    except Exception:
        pass
    return {"date": today, "keys": []}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backtest", nargs="?", const="max", default=None, metavar="DAYS|max",
                    help="replay history and print signals; no value or 'max' = all data "
                         f"Yahoo provides (~{MAX_BACKTEST_DAYS} days)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-telegram", action="store_true")
    a = ap.parse_args()

    symbols = load_universe()
    now = pd.Timestamp.now(tz=TZ)
    print(f"{now:%Y-%m-%d %H:%M} IST | {len(symbols)} symbols")

    if a.backtest is not None:
        bt = str(a.backtest).strip().lower()
        if bt in ("max", "all"):
            days = MAX_BACKTEST_DAYS
        else:
            try:
                days = int(bt)
            except ValueError:
                ap.error("--backtest expects a number of days or 'max'")
            if days < 1:
                ap.error("--backtest days must be >= 1")
            days = min(days, MAX_BACKTEST_DAYS)
        print(f"Backtest window: last {days} days (Yahoo 5m limit ~{MAX_BACKTEST_DAYS}d)")
        data = fetch(symbols, f"{days}d")
        if not data:
            print("No data downloaded.")
            return
        first = min(df.index[0] for df in data.values())
        last = max(df.index[-1] for df in data.values())
        print(f"Data covers {first:%Y-%m-%d} to {last:%Y-%m-%d} for {len(data)} symbols")
        total = {"SELL": 0, "BUY": 0}
        days_seen = set()
        for sym, df in data.items():
            df = df[df.index + pd.Timedelta(minutes=CANDLE_MIN) <= now]   # completed candles only
            for date in sorted(set(df.index.date)):
                d = df[df.index.date == date]
                t0 = d.index[0].hour * 60 + d.index[0].minute
                if t0 > 9 * 60 + 20:     # session doesn't start at the open (window edge/data gap)
                    continue
                days_seen.add(date)
                for s in scan_symbol(sym, d):
                    total[s["side"]] += 1
                    print(f"{s['date']} {s['time']} {s['side']:4} {sym:12} "
                          f"entry {s['entry']:.2f} sl {s['sl']:.2f} legs {s['legs']}")
        print(f"\nSessions tested: {len(days_seen)} | signals: {total['SELL'] + total['BUY']} "
              f"(SELL {total['SELL']}, BUY {total['BUY']})")
        return

    today = str(now.date())
    state = load_state(today)
    if not a.force and (now.weekday() >= 5 or not dtime(9, 20) <= now.time() <= dtime(15, 35)):
        print("Outside market hours.")
        STATE_FILE.write_text(json.dumps(state))
        return

    data = fetch(symbols, "1d")
    sessions = 0
    for sym, df in data.items():
        d = df[df.index.date == now.date()]
        d = d[d.index + pd.Timedelta(minutes=CANDLE_MIN) <= now]   # completed candles only
        if d.empty:
            continue
        sessions += 1
        for s in scan_symbol(sym, d):
            key = f"{s['date']}|{sym}|{s['side']}"
            if key in state["keys"]:
                continue
            msg = build_message(s)
            print(msg, "\n")
            if not a.no_telegram and send_telegram(msg):
                state["keys"].append(key)
    if not sessions:
        print("No candles for today (holiday or data lag).")
    STATE_FILE.write_text(json.dumps(state))


if __name__ == "__main__":
    main()
