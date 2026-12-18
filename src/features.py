"""Feature engineering combining technical indicators, market macros, M2 money supply, and Korea exports."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

FEATURE_METADATA: Dict[str, Tuple[str, str]] = {
    # Technical
    "ret_1d": ("1일 수익률", "기술적 지표"),
    "ret_5d": ("5일 수익률", "기술적 지표"),
    "ret_10d": ("10일 수익률", "기술적 지표"),
    "ret_20d": ("20일 수익률", "기술적 지표"),
    "ret_60d": ("60일 수익률", "기술적 지표"),
    "ma5_ratio": ("5일 이동평균 이격도", "기술적 지표"),
    "ma20_ratio": ("20일 이동평균 이격도", "기술적 지표"),
    "ma60_ratio": ("60일 이동평균 이격도", "기술적 지표"),
    "ma120_ratio": ("120일 이동평균 이격도", "기술적 지표"),
    "ma5_20_cross": ("5일/20일 이평선 배열", "기술적 지표"),
    "rsi_14": ("RSI (14일)", "기술적 지표"),
    "macd_hist": ("MACD 히스토그램", "기술적 지표"),
    "bb_pos": ("볼린저밴드 내 위치", "기술적 지표"),
    "bb_width": ("볼린저밴드 폭(변동성)", "기술적 지표"),
    "atr_14_pct": ("ATR 변동성 비율(14일)", "기술적 지표"),
    "vol_ratio_20": ("20일 대비 거래량 비율", "기술적 지표"),
    "vol_trend_5_20": ("거래량 단기/중기 추세", "기술적 지표"),
    # Market & Macro
    "usdkrw_ret_5d": ("원/달러 환율 5일 변화율", "환율·글로벌 거시"),
    "usdkrw_ret_20d": ("원/달러 환율 20일 변화율", "환율·글로벌 거시"),
    "usdkrw_ma60_ratio": ("원/달러 환율 60일 이격도", "환율·글로벌 거시"),
    "kospi_ret_5d": ("코스피 5일 수익률", "환율·글로벌 거시"),
    "kospi_ret_20d": ("코스피 20일 수익률", "환율·글로벌 거시"),
    "sp500_ret_5d": ("S&P500 5일 수익률", "환율·글로벌 거시"),
    "sp500_ret_20d": ("S&P500 20일 수익률", "환율·글로벌 거시"),
    "sox_ret_5d": ("필라델피아 반도체(SOX) 5일 수익률", "환율·글로벌 거시"),
    "sox_ret_20d": ("필라델피아 반도체(SOX) 20일 수익률", "환율·글로벌 거시"),
    "vix_level": ("VIX 공포지수", "환율·글로벌 거시"),
    "vix_ret_5d": ("VIX 5일 변화율", "환율·글로벌 거시"),
    "us10y_level": ("미국 10년물 국채금리", "환율·글로벌 거시"),
    "us10y_diff_20d": ("미 10년물 금리 20일 변화폭", "환율·글로벌 거시"),
    "rel_strength_kospi_20d": ("코스피 대비 20일 상대강도", "환율·글로벌 거시"),
    # Money Supply (M2)
    "us_m2_yoy": ("미국 M2 통화량 YoY (%)", "통화량(M2)"),
    "us_m2_mom": ("미국 M2 통화량 MoM (%)", "통화량(M2)"),
    "us_m2_3m_accel": ("미국 M2 3개월 가속도", "통화량(M2)"),
    "kr_m2_yoy": ("한국 M2 통화량 YoY (%)", "통화량(M2)"),
    "kr_m2_mom": ("한국 M2 통화량 MoM (%)", "통화량(M2)"),
    "kr_m2_3m_accel": ("한국 M2 3개월 가속도", "통화량(M2)"),
    "kr_base_rate": ("한국은행 기준금리 (%)", "통화량(M2)"),
    # Korea Exports
    "kr_exports_yoy": ("한국 총수출 YoY (%)", "한국 수출"),
    "kr_exports_mom": ("한국 총수출 MoM (%)", "한국 수출"),
    "kr_exports_3m_trend": ("한국 수출 3개월 모멘텀", "한국 수출"),
    "kr_trade_balance_ratio": ("한국 무역수지 비율 (수출/수입-1)", "한국 수출"),
}


def _compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def _align_monthly_with_lag(
    monthly_series: pd.Series,
    daily_index: pd.DatetimeIndex,
    lag_days: int,
) -> pd.DataFrame:
    """
    Compute YoY, MoM, and 3M acceleration on monthly macro data, shift by realistic
    publication lag (to prevent look-ahead bias), and forward-fill onto daily trading dates.
    """
    ser = monthly_series.dropna().sort_index()
    if len(ser) < 14:
        return pd.DataFrame(index=daily_index)

    # Ensure month-end alignment + publication lag
    df_m = pd.DataFrame({"val": ser})
    df_m["yoy"] = df_m["val"].pct_change(12) * 100.0
    df_m["mom"] = df_m["val"].pct_change(1) * 100.0
    df_m["trend_3m"] = df_m["val"].pct_change(3) * 100.0
    df_m["accel_3m"] = df_m["yoy"] - df_m["yoy"].shift(3)

    # Shift index forward by publication lag so future releases never leak into past days
    df_m.index = df_m.index + pd.Timedelta(days=lag_days)
    df_daily = df_m.reindex(daily_index.union(df_m.index)).sort_index().ffill()
    return df_daily.reindex(daily_index)


def build_feature_dataset(
    stock_df: pd.DataFrame,
    market_macros: pd.DataFrame,
    monthly_macros: Dict[str, pd.Series],
    horizon: int = 5,
) -> Tuple[pd.DataFrame, List[str], pd.DataFrame]:
    """
    Build ML-ready feature matrix, feature column list, and macro monitoring dataframe.
    """
    df = stock_df.copy().sort_index()
    close = df["Close"].astype(float)
    high = df["High"].astype(float) if "High" in df.columns else close
    low = df["Low"].astype(float) if "Low" in df.columns else close
    volume = df["Volume"].astype(float) if "Volume" in df.columns else pd.Series(0.0, index=df.index)

    feat = pd.DataFrame(index=df.index)

    # 1) Technical features
    for d in (1, 5, 10, 20, 60):
        feat[f"ret_{d}d"] = close.pct_change(d) * 100.0

    ma5 = close.rolling(5).mean()
    ma20 = close.rolling(20).mean()
    ma60 = close.rolling(60).mean()
    ma120 = close.rolling(120).mean()

    feat["ma5_ratio"] = (close / ma5 - 1.0) * 100.0
    feat["ma20_ratio"] = (close / ma20 - 1.0) * 100.0
    feat["ma60_ratio"] = (close / ma60 - 1.0) * 100.0
    feat["ma120_ratio"] = (close / ma120 - 1.0) * 100.0
    feat["ma5_20_cross"] = (ma5 / ma20 - 1.0) * 100.0

    feat["rsi_14"] = _compute_rsi(close, 14)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    feat["macd_hist"] = ((macd - macd_signal) / close) * 100.0

    std20 = close.rolling(20).std()
    bb_upper = ma20 + 2.0 * std20
    bb_lower = ma20 - 2.0 * std20
    bb_span = (bb_upper - bb_lower).replace(0, np.nan)
    feat["bb_pos"] = (close - bb_lower) / bb_span
    feat["bb_width"] = (bb_span / ma20) * 100.0

    tr = pd.concat(
        [
            (high - low),
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    feat["atr_14_pct"] = (tr.rolling(14).mean() / close) * 100.0

    vol_ma20 = volume.rolling(20).mean().replace(0, np.nan)
    vol_ma5 = volume.rolling(5).mean()
    if (volume > 0).sum() > 30:
        feat["vol_ratio_20"] = volume / vol_ma20
        feat["vol_trend_5_20"] = vol_ma5 / vol_ma20

    # 2) Daily market & global macro features
    macro_monitor = pd.DataFrame(index=df.index)
    macro_monitor["Close"] = close

    if market_macros is not None and not market_macros.empty:
        mm = market_macros.reindex(df.index.union(market_macros.index)).sort_index().ffill().reindex(df.index)
        if "usdkrw" in mm.columns:
            macro_monitor["usdkrw"] = mm["usdkrw"]
            feat["usdkrw_ret_5d"] = mm["usdkrw"].pct_change(5) * 100.0
            feat["usdkrw_ret_20d"] = mm["usdkrw"].pct_change(20) * 100.0
            feat["usdkrw_ma60_ratio"] = (mm["usdkrw"] / mm["usdkrw"].rolling(60).mean() - 1.0) * 100.0
        if "kospi" in mm.columns:
            feat["kospi_ret_5d"] = mm["kospi"].pct_change(5) * 100.0
            feat["kospi_ret_20d"] = mm["kospi"].pct_change(20) * 100.0
            feat["rel_strength_kospi_20d"] = feat["ret_20d"] - feat["kospi_ret_20d"]
        if "sp500" in mm.columns:
            feat["sp500_ret_5d"] = mm["sp500"].pct_change(5) * 100.0
            feat["sp500_ret_20d"] = mm["sp500"].pct_change(20) * 100.0
        if "sox" in mm.columns:
            macro_monitor["sox"] = mm["sox"]
            feat["sox_ret_5d"] = mm["sox"].pct_change(5) * 100.0
            feat["sox_ret_20d"] = mm["sox"].pct_change(20) * 100.0
        if "vix" in mm.columns:
            feat["vix_level"] = mm["vix"]
            feat["vix_ret_5d"] = mm["vix"].pct_change(5) * 100.0
        if "us10y" in mm.columns:
            feat["us10y_level"] = mm["us10y"]
            feat["us10y_diff_20d"] = mm["us10y"] - mm["us10y"].shift(20)

    # 3) Money Supply (M2) features (35-day publication lag)
    if "us_m2" in monthly_macros:
        us_m2_df = _align_monthly_with_lag(monthly_macros["us_m2"], df.index, lag_days=35)
        if not us_m2_df.empty:
            feat["us_m2_yoy"] = us_m2_df["yoy"]
            feat["us_m2_mom"] = us_m2_df["mom"]
            feat["us_m2_3m_accel"] = us_m2_df["accel_3m"]
            macro_monitor["us_m2_yoy"] = us_m2_df["yoy"]

    if "kr_m2" in monthly_macros:
        kr_m2_df = _align_monthly_with_lag(monthly_macros["kr_m2"], df.index, lag_days=40)
        if not kr_m2_df.empty:
            feat["kr_m2_yoy"] = kr_m2_df["yoy"]
            feat["kr_m2_mom"] = kr_m2_df["mom"]
            feat["kr_m2_3m_accel"] = kr_m2_df["accel_3m"]
            macro_monitor["kr_m2_yoy"] = kr_m2_df["yoy"]

    if "kr_base_rate" in monthly_macros:
        kr_rate_ser = monthly_macros["kr_base_rate"].dropna().sort_index()
        if not kr_rate_ser.empty:
            kr_rate_daily = kr_rate_ser.reindex(df.index.union(kr_rate_ser.index)).sort_index().ffill().reindex(df.index)
            feat["kr_base_rate"] = kr_rate_daily

    # 4) Korea Exports & Trade Balance features (15-day publication lag)
    if "kr_exports" in monthly_macros:
        exp_df = _align_monthly_with_lag(monthly_macros["kr_exports"], df.index, lag_days=15)
        if not exp_df.empty:
            feat["kr_exports_yoy"] = exp_df["yoy"]
            feat["kr_exports_mom"] = exp_df["mom"]
            feat["kr_exports_3m_trend"] = exp_df["trend_3m"]
            macro_monitor["kr_exports_yoy"] = exp_df["yoy"]

            if "kr_imports" in monthly_macros:
                imp_df = _align_monthly_with_lag(monthly_macros["kr_imports"], df.index, lag_days=15)
                if not imp_df.empty and "val" in imp_df.columns:
                    ratio = (exp_df["val"] / imp_df["val"].replace(0, np.nan) - 1.0) * 100.0
                    feat["kr_trade_balance_ratio"] = ratio
                    macro_monitor["kr_trade_balance_ratio"] = ratio

    # Drop columns that are mostly NaN (>40%)
    valid_feature_cols = [
        c for c in feat.columns if feat[c].notna().mean() > 0.60
    ]
    feat = feat[valid_feature_cols].replace([np.inf, -np.inf], np.nan)

    # Target columns (future horizon trading-day return)
    dataset = feat.copy()
    dataset["Close"] = close
    dataset["target_return"] = (close.shift(-horizon) / close - 1.0) * 100.0
    dataset["target_up"] = (dataset["target_return"] > 0.0).astype(float)
    dataset.loc[dataset["target_return"].isna(), "target_up"] = np.nan

    return dataset, valid_feature_cols, macro_monitor


def get_feature_label(col: str) -> Tuple[str, str]:
    """Return Korean display name and category for a feature."""
    return FEATURE_METADATA.get(col, (col, "기타"))
