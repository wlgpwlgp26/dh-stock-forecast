"""Generate static JSON forecast files into docs/data/ for 100% GitHub Pages hosting."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from src.data_loader import (
    PRESET_STOCKS,
    fetch_m2_and_korea_exports,
    fetch_market_macros,
    fetch_stock_ohlcv,
)
from src.features import build_feature_dataset
from src.model import train_and_forecast

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "docs" / "data"


def _safe_name(ticker: str) -> str:
    return ticker.replace("^", "_").replace("/", "_")


def _clean_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        if np.isnan(f) or np.isinf(f):
            return None
        return round(f, 4)
    except Exception:
        return None


def build_payload_with_shared_macros(
    ticker: str,
    stock_df: pd.DataFrame,
    resolved_ticker: str,
    display_name: str,
    market_macros: pd.DataFrame,
    monthly_macros: Dict[str, pd.Series],
    all_sources: Dict[str, str],
    horizon: int,
) -> Dict[str, Any]:
    dataset, feature_cols, macro_monitor = build_feature_dataset(
        stock_df=stock_df,
        market_macros=market_macros,
        monthly_macros=monthly_macros,
        horizon=horizon,
    )
    result = train_and_forecast(
        dataset=dataset,
        feature_cols=feature_cols,
        horizon=horizon,
    )

    recent = stock_df.tail(90).copy()
    ma20 = stock_df["Close"].rolling(20).mean().reindex(recent.index)
    ma60 = stock_df["Close"].rolling(60).mean().reindex(recent.index)

    future_dates = pd.bdate_range(start=result.as_of_date, periods=horizon + 1)[1:]
    steps = len(future_dates)
    cone = []
    for i, dt in enumerate(future_dates, start=1):
        frac = i / steps
        cone.append(
            {
                "date": dt.strftime("%Y-%m-%d"),
                "low": _clean_float(
                    result.current_price + (result.target_price_low - result.current_price) * frac
                ),
                "mid": _clean_float(
                    result.current_price + (result.target_price_mid - result.current_price) * frac
                ),
                "high": _clean_float(
                    result.current_price + (result.target_price_high - result.current_price) * frac
                ),
            }
        )

    price_series = [
        {
            "date": dt.strftime("%Y-%m-%d"),
            "close": _clean_float(row["Close"]),
            "ma20": _clean_float(ma20.loc[dt]),
            "ma60": _clean_float(ma60.loc[dt]),
        }
        for dt, row in recent.iterrows()
    ]

    macro_sub = macro_monitor.tail(520).resample("W-FRI").last().dropna(how="all")
    macro_series = {
        "dates": [dt.strftime("%Y-%m-%d") for dt in macro_sub.index],
        "close": [_clean_float(v) for v in macro_sub["Close"]] if "Close" in macro_sub else [],
        "kr_exports_yoy": (
            [_clean_float(v) for v in macro_sub["kr_exports_yoy"]]
            if "kr_exports_yoy" in macro_sub
            else []
        ),
        "kr_m2_yoy": (
            [_clean_float(v) for v in macro_sub["kr_m2_yoy"]]
            if "kr_m2_yoy" in macro_sub
            else []
        ),
        "us_m2_yoy": (
            [_clean_float(v) for v in macro_sub["us_m2_yoy"]]
            if "us_m2_yoy" in macro_sub
            else []
        ),
        "usdkrw": (
            [_clean_float(v) for v in macro_sub["usdkrw"]]
            if "usdkrw" in macro_sub
            else []
        ),
    }

    bt_df = result.backtest_df
    bt_equity = []
    bt_recent = []
    if not bt_df.empty:
        bt_sampled = bt_df.iloc[:: max(1, len(bt_df) // 60)]
        bt_equity = [
            {
                "date": dt.strftime("%Y-%m-%d"),
                "strategy": _clean_float(row["strat_equity"]),
                "buy_hold": _clean_float(row["bh_equity"]),
            }
            for dt, row in bt_sampled.iterrows()
        ]
        for dt, row in bt_df.tail(15).iloc[::-1].iterrows():
            bt_recent.append(
                {
                    "date": dt.strftime("%Y-%m-%d"),
                    "close": _clean_float(row["close"]),
                    "pred_prob": round(float(row["pred_prob"]) * 100.0, 1),
                    "pred_low": round(float(row["pred_low"]), 1),
                    "pred_high": round(float(row["pred_high"]), 1),
                    "actual_return": round(float(row["actual_return"]), 2),
                    "correct": bool(row["correct"]),
                }
            )

    prev_ret = _clean_float(dataset["ret_1d"].iloc[-1]) if "ret_1d" in dataset.columns else 0.0
    is_krw = resolved_ticker.endswith(".KS") or resolved_ticker.endswith(".KQ")

    return {
        "ticker": resolved_ticker,
        "display_name": display_name,
        "currency": "KRW" if is_krw else ("INDEX" if resolved_ticker.startswith("^") else "USD"),
        "horizon": horizon,
        "as_of_date": result.as_of_date.strftime("%Y-%m-%d"),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "feature_count": len(feature_cols),
        "sources": all_sources,
        "summary": {
            "current_price": _clean_float(result.current_price),
            "prev_day_return": prev_ret,
            "up_probability": round(result.up_probability * 100.0, 1),
            "signal_label": result.signal_label,
            "expected_return_low": round(result.expected_return_low, 2),
            "expected_return_mid": round(result.expected_return_mid, 2),
            "expected_return_high": round(result.expected_return_high, 2),
            "target_price_low": _clean_float(result.target_price_low),
            "target_price_mid": _clean_float(result.target_price_mid),
            "target_price_high": _clean_float(result.target_price_high),
        },
        "price_series": price_series,
        "forecast_cone": cone,
        "category_importance": [
            {"category": row["category"], "importance": round(float(row["importance"]), 1)}
            for _, row in result.category_importance.iterrows()
        ],
        "feature_importance": [
            {
                "label": row["label"],
                "category": row["category"],
                "importance": round(float(row["importance"]), 1),
            }
            for _, row in result.feature_importance.head(10).iterrows()
        ],
        "macro_series": macro_series,
        "backtest": {
            "metrics": {k: round(float(v), 1) for k, v in result.backtest_metrics.items()},
            "equity_curve": bt_equity,
            "recent_log": bt_recent,
        },
    }


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ecos_key = os.getenv("ECOS_API_KEY", "").strip()
    years = 8
    start_date = (datetime.today() - timedelta(days=365 * years + 120)).strftime("%Y-%m-%d")

    print("Fetching shared market macros & M2/Korea exports...")
    market_macros, market_sources = fetch_market_macros(start_date)
    monthly_macros, macro_sources = fetch_m2_and_korea_exports(start_date, ecos_api_key=ecos_key)
    all_sources = {**market_sources, **macro_sources}
    print("Loaded macro sources:", list(all_sources.keys()))

    available_presets = []
    for label, ticker in PRESET_STOCKS.items():
        try:
            print(f"Processing {label} ({ticker})...")
            stock_df, resolved_ticker, display_name = fetch_stock_ohlcv(ticker, years=years)
            safe = _safe_name(resolved_ticker)
            for horizon in (5, 20):
                payload = build_payload_with_shared_macros(
                    ticker=ticker,
                    stock_df=stock_df,
                    resolved_ticker=resolved_ticker,
                    display_name=display_name,
                    market_macros=market_macros,
                    monthly_macros=monthly_macros,
                    all_sources=all_sources,
                    horizon=horizon,
                )
                out_path = DATA_DIR / f"{safe}_{horizon}.json"
                out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            available_presets.append({"label": label, "ticker": resolved_ticker, "file_key": safe})
        except Exception as exc:
            print(f"  [WARN] Skipped {ticker}: {exc}")

    meta = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "presets": available_presets,
    }
    (DATA_DIR / "presets.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Done! Generated forecasts for {len(available_presets)} stocks in {DATA_DIR}")


if __name__ == "__main__":
    main()
