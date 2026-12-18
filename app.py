"""Streamlit Stock Price Forecasting App with M2 Money Supply & Korea Exports."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from dotenv import load_dotenv

from src.data_loader import (
    PRESET_STOCKS,
    fetch_m2_and_korea_exports,
    fetch_market_macros,
    fetch_stock_ohlcv,
)
from src.features import build_feature_dataset
from src.model import train_and_forecast

load_dotenv()

st.set_page_config(
    page_title="DH주가전망 (통화량 · 한국 수출 반영)",
    page_icon="📈",
    layout="wide",
)

st.markdown(
    """
    <style>
    .metric-box {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 14px 16px;
    }
    .small-note {
        color: #8b949e;
        font-size: 0.85rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _format_price(price: float, ticker: str) -> str:
    if ticker.endswith(".KS") or ticker.endswith(".KQ"):
        return f"{price:,.0f}원"
    if ticker.startswith("^"):
        return f"{price:,.2f}"
    return f"${price:,.2f}"


@st.cache_data(ttl=1800, show_spinner=False)
def load_all_data(raw_ticker: str, years: int, ecos_api_key: str):
    stock_df, resolved_ticker, display_name = fetch_stock_ohlcv(raw_ticker, years=years)
    start_date = stock_df.index.min().strftime("%Y-%m-%d")
    market_macros, market_sources = fetch_market_macros(start_date)
    monthly_macros, macro_sources = fetch_m2_and_korea_exports(
        start_date, ecos_api_key=ecos_api_key
    )
    all_sources = {**market_sources, **macro_sources}
    return stock_df, resolved_ticker, display_name, market_macros, monthly_macros, all_sources


def plot_forecast_chart(stock_df: pd.DataFrame, result, ticker: str) -> go.Figure:
    recent = stock_df.tail(140).copy()
    recent["MA20"] = stock_df["Close"].rolling(20).mean().reindex(recent.index)
    recent["MA60"] = stock_df["Close"].rolling(60).mean().reindex(recent.index)

    last_dt = result.as_of_date
    future_dates = pd.bdate_range(start=last_dt, periods=result.horizon + 1)
    # Linear interpolation cone from current price to target low/mid/high
    steps = len(future_dates) - 1
    cone_low = [
        result.current_price + (result.target_price_low - result.current_price) * (i / steps)
        for i in range(steps + 1)
    ]
    cone_mid = [
        result.current_price + (result.target_price_mid - result.current_price) * (i / steps)
        for i in range(steps + 1)
    ]
    cone_high = [
        result.current_price + (result.target_price_high - result.current_price) * (i / steps)
        for i in range(steps + 1)
    ]

    fig = go.Figure()

    if {"Open", "High", "Low", "Close"}.issubset(recent.columns):
        fig.add_trace(
            go.Candlestick(
                x=recent.index,
                open=recent["Open"],
                high=recent["High"],
                low=recent["Low"],
                close=recent["Close"],
                name="주가 (일봉)",
                increasing_line_color="#ef5350",
                decreasing_line_color="#2962ff",
            )
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=recent.index,
                y=recent["Close"],
                name="종가",
                line=dict(color="#58a6ff", width=2),
            )
        )

    fig.add_trace(
        go.Scatter(
            x=recent.index,
            y=recent["MA20"],
            name="20일 이평선",
            line=dict(color="#ffa726", width=1.4, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=recent.index,
            y=recent["MA60"],
            name="60일 이평선",
            line=dict(color="#ab47bc", width=1.4, dash="dash"),
        )
    )

    # Forecast uncertainty cone (10% ~ 90%)
    fig.add_trace(
        go.Scatter(
            x=list(future_dates) + list(future_dates[::-1]),
            y=cone_high + cone_low[::-1],
            fill="toself",
            fillcolor="rgba(46, 204, 113, 0.20)",
            line=dict(color="rgba(46, 204, 113, 0.0)"),
            name="예상 가격 범위 (10%~90%)",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=future_dates,
            y=cone_mid,
            name=f"{result.horizon}영업일 예상 중앙 경로",
            line=dict(color="#2ecc71", width=2.8),
            mode="lines+markers",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[future_dates[-1], future_dates[-1]],
            y=[result.target_price_low, result.target_price_high],
            mode="markers+text",
            text=[
                f"하단 {_format_price(result.target_price_low, ticker)}",
                f"상단 {_format_price(result.target_price_high, ticker)}",
            ],
            textposition=["bottom center", "top center"],
            marker=dict(color="#2ecc71", size=8),
            showlegend=False,
        )
    )

    fig.update_layout(
        height=490,
        margin=dict(l=10, r=10, t=35, b=10),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        template="plotly_dark",
        yaxis_title="가격",
    )
    return fig


def plot_macro_overlay(macro_monitor: pd.DataFrame, col: str, title: str, y_label: str) -> go.Figure:
    sub = macro_monitor[["Close", col]].dropna().tail(750)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=sub.index,
            y=sub["Close"],
            name="종가",
            line=dict(color="#58a6ff", width=2),
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=sub.index,
            y=sub[col],
            name=y_label,
            line=dict(color="#f39c12", width=2),
        ),
        secondary_y=True,
    )
    fig.update_layout(
        title=title,
        height=320,
        margin=dict(l=10, r=10, t=40, b=10),
        template="plotly_dark",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_yaxes(title_text="주가", secondary_y=False)
    fig.update_yaxes(title_text=y_label, secondary_y=True)
    return fig


def main():
    st.title("📈 DH주가전망 대시보드")
    st.caption(
        "LightGBM + GradientBoosting 앙상블 | 한·미 M2 통화량 · 한국 수출 · 환율 · 반도체지수(SOX) · 워크포워드 백테스팅"
    )

    with st.sidebar:
        st.header("⚙️ 분석 설정")
        input_mode = st.radio("종목 선택 방식", ["인기 종목 선택", "티커 직접 입력"], horizontal=True)
        if input_mode == "인기 종목 선택":
            preset_label = st.selectbox("종목 선택", list(PRESET_STOCKS.keys()), index=0)
            raw_ticker = PRESET_STOCKS[preset_label]
        else:
            raw_ticker = st.text_input(
                "티커 입력 (한국 6자리 코드 또는 미국 심볼)",
                value="005930",
                help="예: 005930(삼성전자), 000660(SK하이닉스), NVDA, AAPL, TSLA",
            )

        horizon_label = st.selectbox(
            "전망 기간",
            ["단기 (5영업일 / 약 1주)", "중기 (20영업일 / 약 1개월)"],
            index=0,
        )
        horizon = 5 if "5영업일" in horizon_label else 20

        years = st.select_slider("학습 데이터 기간 (년)", options=[5, 8, 10], value=8)

        with st.expander("🏦 한국은행 ECOS API 키 (선택)", expanded=False):
            ecos_api_key = st.text_input(
                "ECOS 인증키",
                type="password",
                help="미입력 시에도 FRED 공식 데이터로 미국·한국 M2 통화량 및 한국 수출액이 자동 연동됩니다. 한국은행 ECOS 키를 넣으면 최신 한국은행 공식 통계로 우선 연동됩니다.",
            )
            st.markdown(
                "[ECOS 무료 API 키 발급 바로가기](https://ecos.bok.or.kr/api/#/AuthKeyApply)"
            )

        run_btn = st.button("🚀 전망 분석 실행", type="primary", use_container_width=True)

    # Auto-run on initial load or when button clicked
    if run_btn or "initialized" not in st.session_state:
        st.session_state["initialized"] = True
        st.session_state["params"] = (raw_ticker, horizon, years, ecos_api_key)

    active_ticker, active_horizon, active_years, active_ecos_key = st.session_state["params"]

    try:
        with st.spinner("주가 · 통화량(M2) · 한국 수출 · 글로벌 거시 데이터를 수집하고 AI 모델을 학습하는 중..."):
            (
                stock_df,
                resolved_ticker,
                display_name,
                market_macros,
                monthly_macros,
                all_sources,
            ) = load_all_data(active_ticker, active_years, active_ecos_key)

            dataset, feature_cols, macro_monitor = build_feature_dataset(
                stock_df=stock_df,
                market_macros=market_macros,
                monthly_macros=monthly_macros,
                horizon=active_horizon,
            )
            result = train_and_forecast(
                dataset=dataset,
                feature_cols=feature_cols,
                horizon=active_horizon,
            )
    except Exception as exc:
        st.error(f"분석 중 오류가 발생했습니다: {exc}")
        st.stop()

    # Header summary
    st.subheader(f"{display_name}  ·  향후 {active_horizon}영업일 전망")
    source_badges = []
    if "us_m2" in all_sources:
        source_badges.append("미국 M2 ✅")
    if "kr_m2" in all_sources:
        source_badges.append("한국 M2 ✅")
    if "kr_exports" in all_sources:
        source_badges.append("한국 수출 ✅")
    if "usdkrw" in all_sources:
        source_badges.append("원/달러 환율 ✅")
    if "sox" in all_sources:
        source_badges.append("반도체지수(SOX) ✅")
    st.caption(
        f"기준일: {result.as_of_date.strftime('%Y-%m-%d')} | 사용 피처: {len(feature_cols)}개 | "
        + " · ".join(source_badges)
    )

    # Top KPI row
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric(
            label="현재 종가",
            value=_format_price(result.current_price, resolved_ticker),
            delta=f"{dataset['ret_1d'].iloc[-1]:+.2f}% (전일 대비)" if "ret_1d" in dataset.columns else None,
        )
    with c2:
        st.metric(
            label=f"{active_horizon}영업일 상승 확률",
            value=f"{result.up_probability * 100:.1f}%",
            delta=result.signal_label,
            delta_color="normal" if result.up_probability >= 0.5 else "inverse",
        )
    with c3:
        st.metric(
            label=f"예상 중앙가 ({result.expected_return_mid:+.2f}%)",
            value=_format_price(result.target_price_mid, resolved_ticker),
            delta=f"범위: {result.expected_return_low:+.1f}% ~ {result.expected_return_high:+.1f}%",
            delta_color="off",
        )
    with c4:
        bt = result.backtest_metrics
        st.metric(
            label="과거 백테스트 방향 적중률",
            value=f"{bt['hit_rate']:.1f}%",
            delta=f"고신뢰 구간: {bt['high_conf_hit_rate']:.1f}%",
            delta_color="off",
        )

    tab1, tab2, tab3 = st.tabs(
        ["📈 가격 전망 차트", "🌍 통화량(M2) · 한국 수출 · 요인 분석", "🧪 백테스팅 검증"]
    )

    # Tab 1: Forecast chart & interpretation
    with tab1:
        st.plotly_chart(
            plot_forecast_chart(stock_df, result, resolved_ticker),
            use_container_width=True,
        )
        col_a, col_b = st.columns([1.2, 1])
        with col_a:
            st.markdown("#### 📌 예상 가격 시나리오 (분위수 회귀 10% · 50% · 90%)")
            scenario_df = pd.DataFrame(
                [
                    {
                        "시나리오": "보수적 하단 (하위 10%)",
                        "예상 가격": _format_price(result.target_price_low, resolved_ticker),
                        "예상 수익률": f"{result.expected_return_low:+.2f}%",
                    },
                    {
                        "시나리오": "중앙 전망치 (50%)",
                        "예상 가격": _format_price(result.target_price_mid, resolved_ticker),
                        "예상 수익률": f"{result.expected_return_mid:+.2f}%",
                    },
                    {
                        "시나리오": "낙관적 상단 (상위 90%)",
                        "예상 가격": _format_price(result.target_price_high, resolved_ticker),
                        "예상 수익률": f"{result.expected_return_high:+.2f}%",
                    },
                ]
            )
            st.dataframe(scenario_df, hide_index=True, use_container_width=True)

        with col_b:
            st.markdown("#### 🔍 이번 전망의 핵심 근거 TOP 5")
            top5 = result.feature_importance.head(5).copy()
            top5["기여도(%)"] = top5["importance"].map(lambda x: f"{x:.1f}%")
            st.dataframe(
                top5[["label", "category", "기여도(%)"]].rename(
                    columns={"label": "핵심 지표", "category": "분류"}
                ),
                hide_index=True,
                use_container_width=True,
            )

    # Tab 2: Macro, M2 & Korea Exports
    with tab2:
        st.markdown("#### 🧭 요인별 모델 기여도 (한국 수출 · 통화량 · 거시 · 기술적 지표)")
        mcol1, mcol2 = st.columns([1, 1.4])
        with mcol1:
            fig_cat = go.Figure(
                go.Pie(
                    labels=result.category_importance["category"],
                    values=result.category_importance["importance"],
                    hole=0.45,
                )
            )
            fig_cat.update_layout(
                height=340,
                margin=dict(l=10, r=10, t=20, b=10),
                template="plotly_dark",
            )
            st.plotly_chart(fig_cat, use_container_width=True)

        with mcol2:
            top12 = result.feature_importance.head(12).iloc[::-1]
            fig_fi = go.Figure(
                go.Bar(
                    x=top12["importance"],
                    y=top12["label"],
                    orientation="h",
                    marker_color="#58a6ff",
                    text=top12["importance"].map(lambda v: f"{v:.1f}%"),
                    textposition="outside",
                )
            )
            fig_fi.update_layout(
                height=340,
                margin=dict(l=10, r=40, t=20, b=10),
                template="plotly_dark",
                xaxis_title="중요도 (%)",
            )
            st.plotly_chart(fig_fi, use_container_width=True)

        st.markdown("#### 🌐 주가 vs 통화량(M2) · 한국 수출 · 환율 추이")
        chart_cols = st.columns(2)
        chart_idx = 0
        overlay_specs = [
            ("kr_exports_yoy", "주가 vs 한국 총수출 YoY (%)", "한국 수출 YoY (%)"),
            ("kr_m2_yoy", "주가 vs 한국 M2 통화량 YoY (%)", "한국 M2 YoY (%)"),
            ("us_m2_yoy", "주가 vs 미국 M2 통화량 YoY (%)", "미국 M2 YoY (%)"),
            ("usdkrw", "주가 vs 원/달러 환율", "원/달러 환율"),
        ]
        for col_name, title, y_lbl in overlay_specs:
            if col_name in macro_monitor.columns and macro_monitor[col_name].notna().sum() > 20:
                with chart_cols[chart_idx % 2]:
                    st.plotly_chart(
                        plot_macro_overlay(macro_monitor, col_name, title, y_lbl),
                        use_container_width=True,
                    )
                chart_idx += 1

        with st.expander("📡 연동된 데이터 출처 상세 보기"):
            for k, v in all_sources.items():
                st.write(f"- `{k}`: {v}")

    # Tab 3: Walk-Forward Backtest
    with tab3:
        st.markdown(
            "#### 🧪 워크포워드(Walk-Forward) 백테스팅 검증 결과"
        )
        st.caption(
            "미래 데이터 누수를 차단하기 위해 시점을 이동하며 과거 데이터만으로 재학습·예측한 실전 검증 결과입니다."
        )
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("전체 방향 적중률", f"{bt['hit_rate']:.1f}%", f"표본 {int(bt['n_samples'])}건")
        b2.metric(
            "고신뢰 구간 적중률",
            f"{bt['high_conf_hit_rate']:.1f}%",
            f"확률 ≥60% 또는 ≤40% ({int(bt['high_conf_count'])}건)",
        )
        b3.metric("예상 범위 포함률", f"{bt['band_coverage']:.1f}%", "목표 약 80%")
        b4.metric(
            "AI 전략 누적 수익률",
            f"{bt['strategy_return']:+.1f}%",
            f"단순 보유: {bt['buy_hold_return']:+.1f}%",
        )

        bt_df = result.backtest_df
        if not bt_df.empty:
            fig_eq = go.Figure()
            fig_eq.add_trace(
                go.Scatter(
                    x=bt_df.index,
                    y=bt_df["strat_equity"],
                    name="AI 상승신호 전략 (초기 100)",
                    line=dict(color="#2ecc71", width=2.4),
                )
            )
            fig_eq.add_trace(
                go.Scatter(
                    x=bt_df.index,
                    y=bt_df["bh_equity"],
                    name="단순 보유 Buy & Hold (초기 100)",
                    line=dict(color="#95a5a6", width=1.8, dash="dot"),
                )
            )
            fig_eq.update_layout(
                title="검증 구간 누적 성과 비교 (상승확률 55% 이상일 때만 보유)",
                height=360,
                margin=dict(l=10, r=10, t=40, b=10),
                template="plotly_dark",
                yaxis_title="지수 (초기=100)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_eq, use_container_width=True)

            st.markdown("##### 최근 검증 예측 기록 (최근 20건)")
            recent_bt = bt_df.tail(20).iloc[::-1].copy()
            display_bt = pd.DataFrame(
                {
                    "예측일": recent_bt.index.strftime("%Y-%m-%d"),
                    "당시 종가": recent_bt["close"].map(lambda v: _format_price(v, resolved_ticker)),
                    "상승확률": recent_bt["pred_prob"].map(lambda v: f"{v * 100:.1f}%"),
                    "예상범위(%)": [
                        f"{lo:+.1f}% ~ {hi:+.1f}%"
                        for lo, hi in zip(recent_bt["pred_low"], recent_bt["pred_high"])
                    ],
                    "실제수익률": recent_bt["actual_return"].map(lambda v: f"{v:+.2f}%"),
                    "방향적중": recent_bt["correct"].map(lambda c: "✅ 적중" if c == 1 else "❌ 빗나감"),
                }
            )
            st.dataframe(display_bt, hide_index=True, use_container_width=True)

    st.divider()
    st.markdown(
        "<div class='small-note'>⚠️ <b>면책 안내</b>: 본 앱은 통계·머신러닝 기반의 시장 분석 및 참고용 도구이며, "
        "미래 수익을 보장하지 않습니다. 모든 투자 판단과 책임은 투자자 본인에게 있습니다.</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
