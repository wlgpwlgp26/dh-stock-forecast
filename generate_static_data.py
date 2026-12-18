"""Generate static JSON forecast files into docs/data/ for 100% GitHub Pages hosting.
Supports 5 forecast horizons: 5d (1주), 20d (1개월), 60d (3개월), 120d (6개월), 250d (1년),
plus rich Korean trend diagnostics and 4-pillar forecast rationale.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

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

HORIZONS = [
    {"days": 5, "label": "1주일"},
    {"days": 20, "label": "1개월"},
    {"days": 60, "label": "3개월"},
    {"days": 120, "label": "6개월"},
    {"days": 250, "label": "1년"},
]

HORIZON_LABELS = {h["days"]: h["label"] for h in HORIZONS}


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


def _get_latest(df: pd.DataFrame, col: str) -> Optional[float]:
    if col not in df.columns:
        return None
    ser = df[col].dropna()
    if ser.empty:
        return None
    return _clean_float(ser.iloc[-1])


def build_trend_and_rationale(
    stock_df: pd.DataFrame,
    dataset: pd.DataFrame,
    macro_monitor: pd.DataFrame,
    result: Any,
    horizon: int,
) -> Dict[str, Any]:
    """Generate structured Toss/증권플러스-style trend diagnostics and 4-pillar AI rationale."""
    close = stock_df["Close"].astype(float)
    curr = float(close.iloc[-1])

    # 52-week high/low & position
    w52 = close.tail(252)
    high_52w = float(w52.max())
    low_52w = float(w52.min())
    pos_52w = ((curr - low_52w) / (high_52w - low_52w) * 100.0) if high_52w > low_52w else 50.0

    # Returns across periods
    def _ret(days: int) -> Optional[float]:
        if len(close) <= days:
            return None
        return round((curr / float(close.iloc[-1 - days]) - 1.0) * 100.0, 2)

    ma5 = float(close.rolling(5).mean().iloc[-1])
    ma20 = float(close.rolling(20).mean().iloc[-1])
    ma60 = float(close.rolling(60).mean().iloc[-1])
    ma120 = float(close.rolling(120).mean().iloc[-1]) if len(close) >= 120 else ma60

    if curr > ma20 > ma60:
        ma_status = "정배열 상승 추세"
        ma_tone = "positive"
    elif curr < ma20 < ma60:
        ma_status = "역배열 하락 추세"
        ma_tone = "negative"
    elif curr > ma20:
        ma_status = "단기 반등 · 추세 전환 시도"
        ma_tone = "neutral"
    else:
        ma_status = "박스권 조정 · 숨 고르기"
        ma_tone = "neutral"

    rsi_val = _get_latest(dataset, "rsi_14")
    if rsi_val is not None:
        if rsi_val >= 70:
            rsi_desc = f"RSI {rsi_val:.1f} (단기 과매수 · 차익실현 주의)"
            rsi_tone = "negative"
        elif rsi_val <= 30:
            rsi_desc = f"RSI {rsi_val:.1f} (과매도 구간 · 기술적 반등 여력)"
            rsi_tone = "positive"
        elif rsi_val >= 55:
            rsi_desc = f"RSI {rsi_val:.1f} (매수세 우위)"
            rsi_tone = "positive"
        else:
            rsi_desc = f"RSI {rsi_val:.1f} (중립 구간)"
            rsi_tone = "neutral"
    else:
        rsi_desc = "RSI 계산 불가"
        rsi_tone = "neutral"

    vol_ratio = _get_latest(dataset, "vol_ratio_20")
    bb_pos = _get_latest(dataset, "bb_pos")
    atr_pct = _get_latest(dataset, "atr_14_pct")

    trend_summary = {
        "high_52w": _clean_float(high_52w),
        "low_52w": _clean_float(low_52w),
        "pos_52w": round(pos_52w, 1),
        "ret_1w": _ret(5),
        "ret_1m": _ret(20),
        "ret_3m": _ret(60),
        "ret_6m": _ret(120),
        "ret_1y": _ret(250),
        "ma_status": ma_status,
        "ma_tone": ma_tone,
        "ma20_gap": round((curr / ma20 - 1.0) * 100.0, 2),
        "ma60_gap": round((curr / ma60 - 1.0) * 100.0, 2),
        "ma120_gap": round((curr / ma120 - 1.0) * 100.0, 2),
        "rsi_14": round(rsi_val, 1) if rsi_val is not None else None,
        "rsi_desc": rsi_desc,
        "vol_ratio_20": round(vol_ratio, 2) if vol_ratio is not None else None,
        "atr_14_pct": round(atr_pct, 2) if atr_pct is not None else None,
    }

    # Extract latest macro values for 4-pillar rationale
    kr_exp_yoy = _get_latest(dataset, "kr_exports_yoy")
    kr_exp_3m = _get_latest(dataset, "kr_exports_3m_trend")
    kr_tb = _get_latest(dataset, "kr_trade_balance_ratio")
    us_m2_yoy = _get_latest(dataset, "us_m2_yoy")
    kr_m2_yoy = _get_latest(dataset, "kr_m2_yoy")
    usdkrw_val = _get_latest(macro_monitor, "usdkrw")
    usdkrw_20d = _get_latest(dataset, "usdkrw_ret_20d")
    sox_20d = _get_latest(dataset, "sox_ret_20d")
    vix_val = _get_latest(dataset, "vix_level")
    us10y_val = _get_latest(dataset, "us10y_level")

    pillars: List[Dict[str, Any]] = []
    bullish_points: List[str] = []
    risk_points: List[str] = []

    # Pillar 1: Korea Exports
    if kr_exp_yoy is not None:
        if kr_exp_yoy >= 5.0:
            exp_tone, exp_badge = "positive", "우호적"
            exp_text = f"한국 총수출이 전년 대비 {kr_exp_yoy:+.1f}% 증가하며 수출 경기 호조세가 이어지고 있습니다."
            bullish_points.append(f"한국 총수출 YoY {kr_exp_yoy:+.1f}% 호조로 기업 실적 기대감 지지")
        elif kr_exp_yoy <= -3.0:
            exp_tone, exp_badge = "negative", "주의"
            exp_text = f"한국 총수출이 전년 대비 {kr_exp_yoy:+.1f}% 감소해 수출 모멘텀 둔화가 부담 요인입니다."
            risk_points.append(f"한국 총수출 YoY {kr_exp_yoy:+.1f}% 감소에 따른 경기 둔화 우려")
        else:
            exp_tone, exp_badge = "neutral", "중립"
            exp_text = f"한국 총수출이 전년 대비 {kr_exp_yoy:+.1f}%로 완만한 흐름을 보이고 있습니다."
        exp_metrics = [f"총수출 YoY {kr_exp_yoy:+.1f}%"]
        if kr_exp_3m is not None:
            exp_metrics.append(f"3개월 모멘텀 {kr_exp_3m:+.1f}%")
        if kr_tb is not None:
            exp_metrics.append(f"무역수지 비율 {kr_tb:+.1f}%")
        pillars.append(
            {
                "icon": "🚢",
                "title": "한국 수출 · 무역 동향",
                "tone": exp_tone,
                "badge": exp_badge,
                "summary": exp_text,
                "metrics": exp_metrics,
            }
        )

    # Pillar 2: Money Supply (M2 Liquidity)
    if us_m2_yoy is not None or kr_m2_yoy is not None:
        avg_m2 = np.nanmean([v for v in [us_m2_yoy, kr_m2_yoy] if v is not None])
        if avg_m2 >= 3.5:
            m2_tone, m2_badge = "positive", "유동성 확장"
            m2_text = "한·미 시중 통화량(M2)이 증가 추세로, 증시 전반의 유동성 환경이 우호적입니다."
            bullish_points.append(
                f"유동성(M2) 확장 흐름 (미국 {us_m2_yoy:+.1f}% / 한국 {kr_m2_yoy:+.1f}%)"
                if (us_m2_yoy is not None and kr_m2_yoy is not None)
                else f"통화량(M2) YoY {avg_m2:+.1f}% 확장세"
            )
        elif avg_m2 <= 0.0:
            m2_tone, m2_badge = "negative", "유동성 긴축"
            m2_text = "통화량(M2) 증가세가 위축되어 있어 밸류에이션 확장 여력이 제한적입니다."
            risk_points.append(f"통화량(M2) 증가율 둔화({avg_m2:+.1f}%)로 유동성 압박")
        else:
            m2_tone, m2_badge = "neutral", "안정"
            m2_text = "시중 통화량(M2)이 완만하게 유지되며 중립적인 유동성 환경을 보이고 있습니다."
        m2_metrics = []
        if kr_m2_yoy is not None:
            m2_metrics.append(f"한국 M2 YoY {kr_m2_yoy:+.1f}%")
        if us_m2_yoy is not None:
            m2_metrics.append(f"미국 M2 YoY {us_m2_yoy:+.1f}%")
        pillars.append(
            {
                "icon": "💵",
                "title": "통화량(M2) · 유동성",
                "tone": m2_tone,
                "badge": m2_badge,
                "summary": m2_text,
                "metrics": m2_metrics,
            }
        )

    # Pillar 3: FX, SOX & Global Macro
    macro_score = 0
    macro_metrics = []
    if usdkrw_val is not None:
        macro_metrics.append(f"원/달러 {usdkrw_val:,.0f}원")
        if usdkrw_20d is not None and usdkrw_20d >= 2.5:
            macro_score -= 1
            risk_points.append(f"원/달러 환율 단기 급등(20일 {usdkrw_20d:+.1f}%)으로 외국인 수급 부담")
        elif usdkrw_20d is not None and usdkrw_20d <= -1.5:
            macro_score += 1
            bullish_points.append(f"원화 강세 전환(환율 20일 {usdkrw_20d:+.1f}%)으로 외국인 자금 유입 기대")
    if sox_20d is not None:
        macro_metrics.append(f"반도체(SOX) 20일 {sox_20d:+.1f}%")
        if sox_20d >= 4.0:
            macro_score += 1
            bullish_points.append(f"필라델피아 반도체지수(SOX) 강세({sox_20d:+.1f}%)로 글로벌 IT 투심 개선")
        elif sox_20d <= -4.0:
            macro_score -= 1
            risk_points.append(f"필라델피아 반도체지수(SOX) 약세({sox_20d:+.1f}%)로 기술주 투자심리 위축")
    if vix_val is not None:
        macro_metrics.append(f"VIX {vix_val:.1f}")
        if vix_val >= 25.0:
            macro_score -= 1
            risk_points.append(f"VIX 공포지수 {vix_val:.1f} 상승으로 글로벌 변동성 확대")
        elif vix_val <= 16.0:
            macro_score += 1
    if us10y_val is not None:
        macro_metrics.append(f"미 10년물 {us10y_val:.2f}%")

    if macro_score >= 1:
        mac_tone, mac_badge = "positive", "우호적"
        mac_text = "글로벌 반도체·환율·변동성 지표가 전반적으로 위험자산 선호(Risk-On) 흐름입니다."
    elif macro_score <= -1:
        mac_tone, mac_badge = "negative", "경계"
        mac_text = "환율 상승 또는 글로벌 변동성(VIX)·반도체 약세가 단기 하방 압력으로 작용 중입니다."
    else:
        mac_tone, mac_badge = "neutral", "혼조"
        mac_text = "환율, 글로벌 금리, 반도체 지수가 뚜렷한 한쪽 방향 없이 혼조세를 보이고 있습니다."
    pillars.append(
        {
            "icon": "💱",
            "title": "환율 · 반도체 · 글로벌 거시",
            "tone": mac_tone,
            "badge": mac_badge,
            "summary": mac_text,
            "metrics": macro_metrics,
        }
    )

    # Pillar 4: Technical & Volume
    tech_metrics = [
        f"20일선 이격 {trend_summary['ma20_gap']:+.1f}%",
        f"60일선 이격 {trend_summary['ma60_gap']:+.1f}%",
    ]
    if rsi_val is not None:
        tech_metrics.append(f"RSI {rsi_val:.1f}")
    if vol_ratio is not None:
        tech_metrics.append(f"거래량 {vol_ratio:.2f}배")

    if ma_tone == "positive" and (rsi_val is None or rsi_val < 70):
        tech_tone, tech_badge = "positive", "상승 탄력"
        tech_text = f"주가가 주요 이동평균선 위에서 {ma_status}를 유지하고 있습니다. {rsi_desc}."
        bullish_points.append(f"이동평균선 {ma_status} 유지 (20일선 대비 {trend_summary['ma20_gap']:+.1f}%)")
    elif ma_tone == "negative":
        tech_tone, tech_badge = "negative", "약세 구간"
        tech_text = f"이동평균선 하단에 머무는 {ma_status}입니다. {rsi_desc}."
        risk_points.append(f"이동평균선 {ma_status}로 단기 저항선 부담")
    else:
        tech_tone, tech_badge = "neutral", "관망"
        tech_text = f"현재 {ma_status} 흐름이며, {rsi_desc} 상태입니다."

    if bb_pos is not None and bb_pos >= 0.92:
        risk_points.append("볼린저밴드 상단 근접으로 단기 숨 고르기 가능성")
    elif bb_pos is not None and bb_pos <= 0.12:
        bullish_points.append("볼린저밴드 하단 과매도 구간 진입으로 기술적 반등 기대")

    pillars.append(
        {
            "icon": "📊",
            "title": "차트 · 이동평균 · 수급",
            "tone": tech_tone,
            "badge": tech_badge,
            "summary": tech_text,
            "metrics": tech_metrics,
        }
    )

    # Ensure at least 1 item in each list for clean UI
    if not bullish_points:
        bullish_points.append("극단적 악재 없이 과거 평균 변동 범위 내에서 추세 탐색 중")
    if not risk_points:
        risk_points.append("거시경제 지표 발표 및 글로벌 증시 변동성에 따른 단기 등락 유의")

    h_label = HORIZON_LABELS.get(horizon, f"{horizon}영업일")
    prob = result.up_probability * 100.0
    top_feat = result.feature_importance.iloc[0]["label"] if not result.feature_importance.empty else "거시·기술 지표"
    headline = (
        f"향후 {h_label} 기준 상승 확률은 {prob:.1f}%({result.signal_label})이며, "
        f"예상 수익률 범위는 {result.expected_return_low:+.1f}% ~ {result.expected_return_high:+.1f}%입니다. "
        f"이번 전망에서는 '{top_feat}'의 영향력이 가장 크게 반영되었습니다."
    )

    return {
        "trend_summary": trend_summary,
        "analysis_report": {
            "headline": headline,
            "pillars": pillars,
            "bullish_points": bullish_points[:4],
            "risk_points": risk_points[:4],
        },
    }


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

    # Match historical chart window to forecast horizon
    hist_window = {5: 90, 20: 140, 60: 250, 120: 380, 250: 520}.get(horizon, 120)
    recent_raw = stock_df.tail(hist_window).copy()
    ma20_full = stock_df["Close"].rolling(20).mean()
    ma60_full = stock_df["Close"].rolling(60).mean()
    ma120_full = stock_df["Close"].rolling(120).mean()

    # Downsample chart points slightly for long windows so mobile charts stay ultra-fast
    step_sample = max(1, len(recent_raw) // 110)
    recent = recent_raw.iloc[::step_sample]
    if recent.index[-1] != recent_raw.index[-1]:
        recent = pd.concat([recent, recent_raw.iloc[[-1]]])

    # Forecast cone points (evenly sampled 10 steps for smooth long-horizon rendering)
    future_all = pd.bdate_range(start=result.as_of_date, periods=horizon + 1)[1:]
    n_cone_pts = min(len(future_all), 12)
    idxs = np.linspace(0, len(future_all) - 1, n_cone_pts, dtype=int)
    cone = []
    for idx in idxs:
        dt = future_all[idx]
        frac = (idx + 1) / len(future_all)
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
            "ma20": _clean_float(ma20_full.loc[dt]),
            "ma60": _clean_float(ma60_full.loc[dt]),
            "ma120": _clean_float(ma120_full.loc[dt]),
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

    extra = build_trend_and_rationale(stock_df, dataset, macro_monitor, result, horizon)

    return {
        "ticker": resolved_ticker,
        "display_name": display_name,
        "currency": "KRW" if is_krw else ("INDEX" if resolved_ticker.startswith("^") else "USD"),
        "horizon": horizon,
        "horizon_label": HORIZON_LABELS.get(horizon, f"{horizon}영업일"),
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
        "trend_summary": extra["trend_summary"],
        "analysis_report": extra["analysis_report"],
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
    years = 10
    start_date = (datetime.today() - timedelta(days=365 * years + 120)).strftime("%Y-%m-%d")

    only_ticker = sys.argv[1].strip() if len(sys.argv) > 1 else ""

    print("Fetching shared market macros & M2/Korea exports...")
    market_macros, market_sources = fetch_market_macros(start_date)
    monthly_macros, macro_sources = fetch_m2_and_korea_exports(start_date, ecos_api_key=ecos_key)
    all_sources = {**market_sources, **macro_sources}
    print("Loaded macro sources:", list(all_sources.keys()))

    available_presets = []
    for label, ticker in PRESET_STOCKS.items():
        if only_ticker and ticker != only_ticker:
            continue
        try:
            print(f"Processing {label} ({ticker})...")
            stock_df, resolved_ticker, display_name = fetch_stock_ohlcv(ticker, years=years)
            safe = _safe_name(resolved_ticker)
            supported_horizons = []
            for h in HORIZONS:
                days = h["days"]
                try:
                    payload = build_payload_with_shared_macros(
                        ticker=ticker,
                        stock_df=stock_df,
                        resolved_ticker=resolved_ticker,
                        display_name=display_name,
                        market_macros=market_macros,
                        monthly_macros=monthly_macros,
                        all_sources=all_sources,
                        horizon=days,
                    )
                    out_path = DATA_DIR / f"{safe}_{days}.json"
                    out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
                    supported_horizons.append(days)
                except Exception as h_exc:
                    print(f"  [WARN] {ticker} horizon={days} skipped: {h_exc}")
            if supported_horizons:
                available_presets.append(
                    {
                        "label": label,
                        "ticker": resolved_ticker,
                        "file_key": safe,
                        "horizons": supported_horizons,
                    }
                )
        except Exception as exc:
            print(f"  [WARN] Skipped {ticker}: {exc}")

    meta = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "horizons": HORIZONS,
        "presets": available_presets,
    }
    (DATA_DIR / "presets.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Done! Generated forecasts for {len(available_presets)} stocks in {DATA_DIR}")


if __name__ == "__main__":
    main()
