"""FastAPI backend serving the Android-ready Mobile PWA and Stock Forecast API."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.data_loader import (
    PRESET_STOCKS,
    fetch_m2_and_korea_exports,
    fetch_market_macros,
    fetch_stock_ohlcv,
)
from src.features import build_feature_dataset
from src.model import train_and_forecast

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
PWA_DIR = BASE_DIR / "pwa"

app = FastAPI(
    title="DH주가전망 PWA API",
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Simple in-memory TTL cache (30 minutes)
_CACHE: Dict[Tuple[str, int, int, str], Tuple[float, Dict[str, Any]]] = {}
CACHE_TTL_SECONDS = 1800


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


def _build_forecast_payload(
    ticker: str,
    horizon: int,
    years: int,
    ecos_api_key: str,
) -> Dict[str, Any]:
    stock_df, resolved_ticker, display_name = fetch_stock_ohlcv(ticker, years=years)
    start_date = stock_df.index.min().strftime("%Y-%m-%d")
    market_macros, market_sources = fetch_market_macros(start_date)
    monthly_macros, macro_sources = fetch_m2_and_korea_exports(
        start_date, ecos_api_key=ecos_api_key
    )
    all_sources = {**market_sources, **macro_sources}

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

    # Recent 90 trading days for mobile price chart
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

    # Macro monitor (weekly sampled over ~2 years for snappy mobile charts)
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

    # Backtest equity curve & recent log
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


@app.get("/api/health")
def health():
    return {"status": "ok", "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}


@app.get("/api/presets")
def get_presets():
    return {
        "presets": [{"label": k, "ticker": v} for k, v in PRESET_STOCKS.items()]
    }


@app.get("/api/forecast")
def get_forecast(
    ticker: str = Query("005930.KS", description="종목 티커 (예: 005930, NVDA)"),
    horizon: int = Query(5, ge=5, le=20, description="전망 기간 (5 또는 20)"),
    years: int = Query(8, ge=5, le=10, description="학습 기간 (년)"),
    refresh: bool = Query(False, description="캐시 무시하고 최신 데이터 재조회"),
    x_ecos_key: Optional[str] = Header(default=""),
):
    ecos_key = (x_ecos_key or "").strip()
    cache_key = (ticker.strip().upper(), horizon, years, ecos_key[:6])
    now = time.time()

    if not refresh and cache_key in _CACHE:
        ts, payload = _CACHE[cache_key]
        if now - ts < CACHE_TTL_SECONDS:
            return JSONResponse(content={**payload, "cached": True})

    try:
        payload = _build_forecast_payload(ticker, horizon, years, ecos_key)
        _CACHE[cache_key] = (now, payload)
        return JSONResponse(content={**payload, "cached": False})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"예측 처리 중 오류가 발생했습니다: {exc}")


# Serve PWA files
@app.get("/")
def serve_index():
    return FileResponse(PWA_DIR / "index.html")


@app.get("/manifest.json")
def serve_manifest():
    return FileResponse(PWA_DIR / "manifest.json", media_type="application/manifest+json")


@app.get("/sw.js")
def serve_sw():
    return FileResponse(PWA_DIR / "sw.js", media_type="application/javascript")


if PWA_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(PWA_DIR)), name="static")
