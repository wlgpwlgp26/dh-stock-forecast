"""Data collection for stock OHLCV, market indices, M2 money supply, and Korea exports."""

from __future__ import annotations

import io
import os
import shutil
import tempfile
from datetime import datetime, timedelta
from typing import Dict, Optional, Tuple

import certifi


def _ensure_ascii_ca_bundle() -> None:
    """Fix libcurl/curl_cffi SSL error 77 when project path contains non-ASCII (Korean) characters."""
    src_ca = certifi.where()
    try:
        src_ca.encode("ascii")
        return
    except UnicodeEncodeError:
        pass
    dst_ca = os.path.join(tempfile.gettempdir(), "cacert_stock_forecast.pem")
    if not os.path.exists(dst_ca) or os.path.getsize(dst_ca) != os.path.getsize(src_ca):
        shutil.copyfile(src_ca, dst_ca)
    os.environ["CURL_CA_BUNDLE"] = dst_ca
    os.environ["SSL_CERT_FILE"] = dst_ca
    os.environ["REQUESTS_CA_BUNDLE"] = dst_ca


_ensure_ascii_ca_bundle()

import numpy as np
import pandas as pd
import requests
import yfinance as yf

PRESET_STOCKS: Dict[str, str] = {
    "삼성전자 (005930.KS)": "005930.KS",
    "SK하이닉스 (000660.KS)": "000660.KS",
    "현대차 (005380.KS)": "005380.KS",
    "기아 (000270.KS)": "000270.KS",
    "NAVER (035420.KS)": "035420.KS",
    "셀트리온 (068270.KS)": "068270.KS",
    "LG에너지솔루션 (373220.KS)": "373220.KS",
    "한화에어로스페이스 (012450.KS)": "012450.KS",
    "NVIDIA (NVDA)": "NVDA",
    "Apple (AAPL)": "AAPL",
    "Tesla (TSLA)": "TSLA",
    "Microsoft (MSFT)": "MSFT",
    "KOSPI 지수 (^KS11)": "^KS11",
    "S&P 500 (^GSPC)": "^GSPC",
}

MARKET_MACRO_TICKERS: Dict[str, str] = {
    "usdkrw": "KRW=X",
    "kospi": "^KS11",
    "sp500": "^GSPC",
    "sox": "^SOX",
    "vix": "^VIX",
    "us10y": "^TNX",
}


def normalize_ticker(raw: str) -> str:
    """Normalize user input ticker (e.g., 005930 -> 005930.KS)."""
    ticker = raw.strip().upper()
    if ticker.isdigit() and len(ticker) == 6:
        return f"{ticker}.KS"
    return ticker


def _flatten_yf_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    out.index = pd.to_datetime(out.index).tz_localize(None)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


def fetch_stock_ohlcv(
    raw_ticker: str, years: int = 8
) -> Tuple[pd.DataFrame, str, str]:
    """Fetch daily OHLCV for a stock. Automatically tries .KQ if 6-digit .KS is empty."""
    ticker = normalize_ticker(raw_ticker)
    start_date = (datetime.today() - timedelta(days=365 * years + 90)).strftime("%Y-%m-%d")

    df = _flatten_yf_df(
        yf.download(ticker, start=start_date, auto_adjust=True, progress=False)
    )

    if df.empty and ticker.endswith(".KS") and ticker[:6].isdigit():
        alt_ticker = f"{ticker[:6]}.KQ"
        df = _flatten_yf_df(
            yf.download(alt_ticker, start=start_date, auto_adjust=True, progress=False)
        )
        if not df.empty:
            ticker = alt_ticker

    if df.empty:
        raise ValueError(
            f"종목 '{raw_ticker}' 데이터를 불러올 수 없습니다. 티커를 확인해 주세요 (예: 005930, NVDA)."
        )

    required_cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    df = df[required_cols].dropna(subset=["Close"])

    # Try to fetch display name
    display_name = ticker
    for label, preset_code in PRESET_STOCKS.items():
        if preset_code == ticker:
            display_name = label
            break
    else:
        try:
            info = yf.Ticker(ticker).fast_info
            if info and getattr(info, "currency", None):
                display_name = f"{ticker} ({info.currency})"
        except Exception:
            pass

    return df, ticker, display_name


def fetch_market_macros(start_date: str) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Fetch daily global/Korean market macro series via yfinance."""
    series_map: Dict[str, pd.Series] = {}
    status: Dict[str, str] = {}

    for col, yf_symbol in MARKET_MACRO_TICKERS.items():
        try:
            raw = _flatten_yf_df(
                yf.download(yf_symbol, start=start_date, auto_adjust=True, progress=False)
            )
            if not raw.empty and "Close" in raw.columns:
                series_map[col] = raw["Close"].astype(float)
                status[col] = f"Yahoo Finance ({yf_symbol})"
        except Exception:
            continue

    if not series_map:
        return pd.DataFrame(), status
    return pd.DataFrame(series_map).sort_index(), status


def fetch_fred_series(series_id: str, start_date: str) -> Optional[pd.Series]:
    """Fetch a public FRED CSV time series without requiring an API key."""
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd={start_date}"
    try:
        resp = requests.get(
            url,
            timeout=12,
            headers={"User-Agent": "Mozilla/5.0 (compatible; StockForecastApp/1.0)"},
        )
        if resp.status_code != 200 or not resp.text.strip():
            return None
        df = pd.read_csv(io.StringIO(resp.text))
        if df.shape[1] < 2:
            return None
        date_col, val_col = df.columns[0], df.columns[1]
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
        df = df.dropna(subset=[date_col, val_col]).set_index(date_col).sort_index()
        if df.empty:
            return None
        return df[val_col].astype(float)
    except Exception:
        return None


def fetch_ecos_series(
    api_key: str,
    stat_code: str,
    cycle: str,
    start_ym: str,
    end_ym: str,
    item_code1: str,
) -> Optional[pd.Series]:
    """Fetch monthly economic series from Bank of Korea ECOS Open API."""
    if not api_key:
        return None
    url = (
        f"https://ecos.bok.or.kr/api/StatisticSearch/{api_key}/json/kr/1/500/"
        f"{stat_code}/{cycle}/{start_ym}/{end_ym}/{item_code1}"
    )
    try:
        resp = requests.get(url, timeout=12)
        if resp.status_code != 200:
            return None
        payload = resp.json()
        rows = payload.get("StatisticSearch", {}).get("row", [])
        if not rows:
            return None
        records = []
        for row in rows:
            t_str = str(row.get("TIME", "")).strip()
            v_str = str(row.get("DATA_VALUE", "")).replace(",", "").strip()
            if len(t_str) == 6 and v_str:
                try:
                    dt = pd.to_datetime(t_str + "01", format="%Y%m%d")
                    records.append((dt, float(v_str)))
                except Exception:
                    continue
        if not records:
            return None
        ser = pd.Series(dict(records)).sort_index()
        return ser
    except Exception:
        return None


def fetch_m2_and_korea_exports(
    start_date: str, ecos_api_key: Optional[str] = None
) -> Tuple[Dict[str, pd.Series], Dict[str, str]]:
    """
    Fetch US M2, Korea M2, Korea Monthly Exports, and Korea Imports.
    Uses Bank of Korea ECOS API when a key is provided, and falls back seamlessly
    to public FRED official macro datasets (no key required).
    """
    api_key = (ecos_api_key or os.getenv("ECOS_API_KEY", "")).strip()
    start_dt = pd.to_datetime(start_date) - pd.DateOffset(months=15)
    fetch_start = start_dt.strftime("%Y-%m-%d")
    start_ym = start_dt.strftime("%Y%m")
    end_ym = datetime.today().strftime("%Y%m")

    series_dict: Dict[str, pd.Series] = {}
    sources: Dict[str, str] = {}

    # 1) US M2 Money Supply (FRED M2SL)
    us_m2 = fetch_fred_series("M2SL", fetch_start)
    if us_m2 is not None:
        series_dict["us_m2"] = us_m2
        sources["us_m2"] = "FRED 공식 (M2SL - 미국 M2 통화량)"

    # 2) Korea M2 Money Supply (ECOS first, then FRED fallback)
    kr_m2 = None
    if api_key:
        for stat_code, item_code in [("101Y004", "BBHA00"), ("101Y003", "BBHS00")]:
            kr_m2 = fetch_ecos_series(api_key, stat_code, "M", start_ym, end_ym, item_code)
            if kr_m2 is not None:
                sources["kr_m2"] = f"한국은행 ECOS 공식 ({stat_code} - 한국 M2 광의통화)"
                break
    if kr_m2 is None:
        for fred_id, label in [
            ("MYAGM2KRM189N", "FRED/IMF (MYAGM2KRM189N - 한국 M2 통화량)"),
            ("MABMM301KRM189S", "FRED/OECD (MABMM301KRM189S - 한국 광의통화)"),
        ]:
            kr_m2 = fetch_fred_series(fred_id, fetch_start)
            if kr_m2 is not None:
                sources["kr_m2"] = label
                break
    if kr_m2 is not None:
        series_dict["kr_m2"] = kr_m2

    # 3) Korea Monthly Exports (ECOS first, then FRED OECD fallback)
    kr_exports = None
    if api_key:
        for stat_code, item_code in [("901Y118", "T002"), ("403Y001", "*AA")]:
            kr_exports = fetch_ecos_series(api_key, stat_code, "M", start_ym, end_ym, item_code)
            if kr_exports is not None:
                sources["kr_exports"] = f"한국은행 ECOS 공식 ({stat_code} - 한국 총수출)"
                break
    if kr_exports is None:
        for fred_id, label in [
            ("XTEXVA01KRM667S", "FRED/OECD (XTEXVA01KRM667S - 한국 월간 수출액)"),
            ("XTEXVA01KRM664S", "FRED/OECD (XTEXVA01KRM664S - 한국 월간 수출액)"),
        ]:
            kr_exports = fetch_fred_series(fred_id, fetch_start)
            if kr_exports is not None:
                sources["kr_exports"] = label
                break
    if kr_exports is not None:
        series_dict["kr_exports"] = kr_exports

    # 4) Korea Monthly Imports (for Trade Balance calculation)
    kr_imports = fetch_fred_series("XTIMVA01KRM667S", fetch_start)
    if kr_imports is not None:
        series_dict["kr_imports"] = kr_imports
        sources["kr_imports"] = "FRED/OECD (XTIMVA01KRM667S - 한국 월간 수입액)"

    # 5) Korea Base Rate (optional ECOS)
    if api_key:
        kr_rate = fetch_ecos_series(api_key, "722Y001", "M", start_ym, end_ym, "0101000")
        if kr_rate is not None:
            series_dict["kr_base_rate"] = kr_rate
            sources["kr_base_rate"] = "한국은행 ECOS 공식 (722Y001 - 한국 기준금리)"

    return series_dict, sources
