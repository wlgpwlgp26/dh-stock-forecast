"""Ensemble stock forecasting model (LightGBM + HistGradientBoosting) with Walk-Forward Backtesting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import HistGradientBoostingClassifier

from src.features import get_feature_label


@dataclass
class ForecastResult:
    horizon: int
    current_price: float
    as_of_date: pd.Timestamp
    up_probability: float  # 0.0 ~ 1.0
    expected_return_low: float  # %
    expected_return_mid: float  # %
    expected_return_high: float  # %
    target_price_low: float
    target_price_mid: float
    target_price_high: float
    signal_label: str
    backtest_metrics: Dict[str, float]
    backtest_df: pd.DataFrame
    feature_importance: pd.DataFrame
    category_importance: pd.DataFrame


def _make_lgbm_classifier() -> LGBMClassifier:
    return LGBMClassifier(
        n_estimators=220,
        learning_rate=0.03,
        num_leaves=15,
        max_depth=4,
        min_child_samples=25,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=2.0,
        random_state=42,
        verbose=-1,
        n_jobs=-1,
    )


def _make_hgb_classifier() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=180,
        learning_rate=0.035,
        max_leaf_nodes=15,
        max_depth=4,
        min_samples_leaf=25,
        l2_regularization=2.0,
        random_state=42,
    )


def _make_quantile_regressor(alpha: float) -> LGBMRegressor:
    return LGBMRegressor(
        objective="quantile",
        alpha=alpha,
        n_estimators=200,
        learning_rate=0.03,
        num_leaves=15,
        max_depth=4,
        min_child_samples=25,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=2.0,
        random_state=42,
        verbose=-1,
        n_jobs=-1,
    )


def _classify_signal(up_prob: float) -> str:
    if up_prob >= 0.65:
        return "강한 상승 우세"
    if up_prob >= 0.55:
        return "완만한 상승 우세"
    if up_prob <= 0.35:
        return "강한 하락 경계"
    if up_prob <= 0.45:
        return "완만한 하락 우세"
    return "중립 / 관망 구간"


def train_and_forecast(
    dataset: pd.DataFrame,
    feature_cols: List[str],
    horizon: int = 5,
    n_splits: int = 5,
) -> ForecastResult:
    """
    Run purged walk-forward expanding-window backtesting and fit the final
    ensemble model on all labeled history to forecast the next `horizon` trading days.
    """
    # Prepare labeled rows for training & latest row for live forecast
    latest_row = dataset.iloc[[-1]]
    current_price = float(latest_row["Close"].iloc[0])
    as_of_date = latest_row.index[0]

    labeled = dataset.dropna(subset=["target_return", "target_up"]).copy()
    # Drop early rows where rolling windows (e.g. MA120) are still NaN
    labeled = labeled.dropna(subset=feature_cols, thresh=int(len(feature_cols) * 0.7))

    if len(labeled) < 260:
        raise ValueError(
            f"학습에 필요한 과거 데이터가 부족합니다 (현재 {len(labeled)}거래일, 최소 260거래일 필요)."
        )

    X_all = labeled[feature_cols]
    y_up_all = labeled["target_up"].astype(int)
    y_ret_all = labeled["target_return"].astype(float)

    # 1) Purged Walk-Forward Backtesting (strictly out-of-sample)
    total_len = len(labeled)
    effective_splits = 3 if horizon >= 120 else n_splits
    max_test = max(360, horizon * 2)
    test_total = min(int(total_len * 0.32), max_test)
    fold_size = max(test_total // effective_splits, 25)
    start_test = max(200 + horizon, total_len - fold_size * effective_splits)

    bt_records = []
    for fold in range(effective_splits):
        test_start = start_test + fold * fold_size
        test_end = min(test_start + fold_size, total_len)
        train_end = test_start - horizon  # Purge gap to prevent label overlap leakage
        if train_end < 150 or test_start >= test_end:
            continue

        X_tr = X_all.iloc[:train_end]
        y_tr_up = y_up_all.iloc[:train_end]
        y_tr_ret = y_ret_all.iloc[:train_end]

        X_te = X_all.iloc[test_start:test_end]
        y_te_up = y_up_all.iloc[test_start:test_end]
        y_te_ret = y_ret_all.iloc[test_start:test_end]

        # Ensemble classification
        clf_lgb = _make_lgbm_classifier()
        clf_hgb = _make_hgb_classifier()
        clf_lgb.fit(X_tr, y_tr_up)
        clf_hgb.fit(X_tr, y_tr_up)

        prob_up = 0.6 * clf_lgb.predict_proba(X_te)[:, 1] + 0.4 * clf_hgb.predict_proba(X_te)[:, 1]

        # Quantile regression for expected return band
        q10 = _make_quantile_regressor(0.10).fit(X_tr, y_tr_ret).predict(X_te)
        q50 = _make_quantile_regressor(0.50).fit(X_tr, y_tr_ret).predict(X_te)
        q90 = _make_quantile_regressor(0.90).fit(X_tr, y_tr_ret).predict(X_te)

        # Enforce monotonic quantiles
        q_low = np.minimum(q10, q50)
        q_high = np.maximum(q90, q50)

        for idx_i, dt in enumerate(X_te.index):
            p = float(prob_up[idx_i])
            actual_r = float(y_te_ret.iloc[idx_i])
            actual_u = int(y_te_up.iloc[idx_i])
            pred_u = 1 if p >= 0.5 else 0
            bt_records.append(
                {
                    "date": dt,
                    "close": float(labeled.loc[dt, "Close"]),
                    "pred_prob": p,
                    "pred_up": pred_u,
                    "actual_up": actual_u,
                    "correct": int(pred_u == actual_u),
                    "pred_low": float(q_low[idx_i]),
                    "pred_mid": float(q50[idx_i]),
                    "pred_high": float(q_high[idx_i]),
                    "actual_return": actual_r,
                    "in_band": int(q_low[idx_i] <= actual_r <= q_high[idx_i]),
                }
            )

    backtest_df = pd.DataFrame(bt_records).set_index("date") if bt_records else pd.DataFrame()

    # Backtest metrics
    if not backtest_df.empty:
        hit_rate = float(backtest_df["correct"].mean() * 100.0)
        high_conf = backtest_df[
            (backtest_df["pred_prob"] >= 0.60) | (backtest_df["pred_prob"] <= 0.40)
        ]
        high_conf_hit_rate = (
            float(high_conf["correct"].mean() * 100.0) if len(high_conf) >= 5 else hit_rate
        )
        band_coverage = float(backtest_df["in_band"].mean() * 100.0)
        mae = float((backtest_df["actual_return"] - backtest_df["pred_mid"]).abs().mean())

        # Non-overlapping horizon-stepped strategy simulation (Long when prob >= 0.55, Cash otherwise)
        stepped = backtest_df.iloc[::horizon].copy()
        strat_rets = np.where(stepped["pred_prob"] >= 0.55, stepped["actual_return"] / 100.0, 0.0)
        bh_rets = stepped["actual_return"].values / 100.0
        strategy_cum = float((np.prod(1.0 + strat_rets) - 1.0) * 100.0)
        buy_hold_cum = float((np.prod(1.0 + bh_rets) - 1.0) * 100.0)

        backtest_df["strat_equity"] = 100.0
        backtest_df["bh_equity"] = 100.0
        stepped["strat_equity"] = np.cumprod(1.0 + strat_rets) * 100.0
        stepped["bh_equity"] = np.cumprod(1.0 + bh_rets) * 100.0
        backtest_df.loc[stepped.index, "strat_equity"] = stepped["strat_equity"]
        backtest_df.loc[stepped.index, "bh_equity"] = stepped["bh_equity"]
        backtest_df["strat_equity"] = backtest_df["strat_equity"].replace(100.0, np.nan).ffill().fillna(100.0)
        backtest_df["bh_equity"] = backtest_df["bh_equity"].replace(100.0, np.nan).ffill().fillna(100.0)

        backtest_metrics = {
            "hit_rate": hit_rate,
            "high_conf_hit_rate": high_conf_hit_rate,
            "high_conf_count": float(len(high_conf)),
            "band_coverage": band_coverage,
            "mae": mae,
            "strategy_return": strategy_cum,
            "buy_hold_return": buy_hold_cum,
            "n_samples": float(len(backtest_df)),
        }
    else:
        backtest_metrics = {
            "hit_rate": 50.0,
            "high_conf_hit_rate": 50.0,
            "high_conf_count": 0.0,
            "band_coverage": 80.0,
            "mae": 0.0,
            "strategy_return": 0.0,
            "buy_hold_return": 0.0,
            "n_samples": 0.0,
        }

    # 2) Fit final models on all labeled data for live prediction
    final_lgb = _make_lgbm_classifier().fit(X_all, y_up_all)
    final_hgb = _make_hgb_classifier().fit(X_all, y_up_all)

    X_live = latest_row[feature_cols]
    live_up_prob = float(
        0.6 * final_lgb.predict_proba(X_live)[0, 1]
        + 0.4 * final_hgb.predict_proba(X_live)[0, 1]
    )

    live_q10 = float(_make_quantile_regressor(0.10).fit(X_all, y_ret_all).predict(X_live)[0])
    live_q50 = float(_make_quantile_regressor(0.50).fit(X_all, y_ret_all).predict(X_live)[0])
    live_q90 = float(_make_quantile_regressor(0.90).fit(X_all, y_ret_all).predict(X_live)[0])

    ret_low = min(live_q10, live_q50)
    ret_mid = live_q50
    ret_high = max(live_q90, live_q50)

    price_low = current_price * (1.0 + ret_low / 100.0)
    price_mid = current_price * (1.0 + ret_mid / 100.0)
    price_high = current_price * (1.0 + ret_high / 100.0)

    # 3) Feature importance breakdown
    raw_imp = final_lgb.booster_.feature_importance(importance_type="gain")
    total_imp = float(np.sum(raw_imp)) or 1.0
    fi_rows = []
    for col, val in zip(feature_cols, raw_imp):
        label, category = get_feature_label(col)
        fi_rows.append(
            {
                "feature": col,
                "label": label,
                "category": category,
                "importance": float(val / total_imp * 100.0),
            }
        )
    fi_df = pd.DataFrame(fi_rows).sort_values("importance", ascending=False).reset_index(drop=True)
    cat_df = (
        fi_df.groupby("category", as_index=False)["importance"]
        .sum()
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    return ForecastResult(
        horizon=horizon,
        current_price=current_price,
        as_of_date=as_of_date,
        up_probability=live_up_prob,
        expected_return_low=ret_low,
        expected_return_mid=ret_mid,
        expected_return_high=ret_high,
        target_price_low=price_low,
        target_price_mid=price_mid,
        target_price_high=price_high,
        signal_label=_classify_signal(live_up_prob),
        backtest_metrics=backtest_metrics,
        backtest_df=backtest_df,
        feature_importance=fi_df,
        category_importance=cat_df,
    )
