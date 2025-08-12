# -*- coding: utf-8 -*-
"""
离线风控：规则→伪标签→训练→保存→验证→全量打分
用法示例见文末。

子命令：
- train    训练并保存模型与元数据
- validate 加载已有模型，对验证集 CSV 评估输出指标
- score    加载已有模型，对任意 CSV 批量打分输出

依赖：pandas, numpy, scikit-learn, lightgbm, joblib
pip install pandas numpy scikit-learn lightgbm joblib
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
from lightgbm import LGBMClassifier
import joblib

# ========= 用户可配置（按需替换列名/规则） =========
ID_COL = None  # e.g. "idcard_no"（若存在）
FEATURE_COLS = [
    "bind_count",
    "change_count",
    "seconds_per_change",
    "night_ratio",
    "first_bind_ts",
    "last_bind_ts",
    "age"
]

def rule_high_bind_count(df: pd.DataFrame) -> pd.Series:
    return df["bind_count"].fillna(0)

def rule_high_change_freq(df: pd.DataFrame) -> pd.Series:
    sec = df["seconds_per_change"].fillna(df["seconds_per_change"].median())
    return df["change_count"].fillna(0) / np.log1p(sec)

def rule_night_activity(df: pd.DataFrame) -> pd.Series:
    return df["night_ratio"].fillna(0)

def rule_younger_or_older(df: pd.DataFrame) -> pd.Series:
    age = df["age"].fillna(df["age"].median())
    return np.abs(age - age.median())

RULE_FUNCS = {
    "r_bind_count": rule_high_bind_count,
    "r_change_freq": rule_high_change_freq,
    "r_night_ratio": rule_night_activity,
    "r_age_deviation": rule_younger_or_older,
}

AGG_METHOD = "product"  # or "weighted_sum"
RULE_WEIGHTS = {"r_bind_count":1.0,"r_change_freq":1.5,"r_night_ratio":1.0,"r_age_deviation":0.5}
TOP_PCT, BOT_PCT = 0.10, 0.10

RANDOM_SEED = 42
TEST_SIZE = 0.2

LGBM_PARAMS = dict(
    n_estimators=2000,
    learning_rate=0.05,
    max_depth=-1,
    num_leaves=63,
    min_child_samples=200,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.0,
    reg_lambda=1.0,
    random_state=RANDOM_SEED,
    n_jobs=-1,
    class_weight="balanced"
)

# ================ 工具函数 ================

def robust_minmax(s: pd.Series, q_low=0.01, q_high=0.99) -> pd.Series:
    s_clip = s.clip(lower=s.quantile(q_low), upper=s.quantile(q_high))
    min_v, max_v = s_clip.min(), s_clip.max()
    if max_v == min_v:
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s_clip - min_v) / (max_v - min_v)

def build_rule_scores(df: pd.DataFrame, rule_funcs: dict) -> pd.DataFrame:
    scores = {}
    for name, fn in rule_funcs.items():
        raw = fn(df)
        scores[name] = robust_minmax(raw)
    return pd.DataFrame(scores, index=df.index)

def aggregate_scores(rule_df: pd.DataFrame, method="product", weights=None) -> pd.Series:
    if method == "product":
        return (rule_df.replace(0.0, 1e-6)).prod(axis=1)
    elif method == "weighted_sum":
        if weights is None:
            weights = {c: 1.0 for c in rule_df.columns}
        cols = rule_df.columns
        w = np.array([weights.get(c, 1.0) for c in cols], dtype=float)
        return (rule_df.values @ w) / (np.sum(w) + 1e-12)
    else:
        raise ValueError("Unknown method.")

def make_pseudo_labels(total_score: pd.Series, top_pct=0.10, bot_pct=0.10):
    hi = total_score.quantile(1 - (1 - top_pct))
    lo = total_score.quantile(bot_pct)
    y = pd.Series(np.nan, index=total_score.index)
    y[total_score >= hi] = 1
    y[total_score <= lo] = 0
    return y, lo, hi

def evaluate_prob(y_true, y_prob) -> dict:
    res = {}
    res["roc_auc"] = roc_auc_score(y_true, y_prob)
    res["pr_auc"] = average_precision_score(y_true, y_prob)
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    f1 = (2 * precision * recall / (precision + recall + 1e-12))
    best_idx = np.nanargmax(f1)
    res["best_f1"] = float(f1[best_idx])
    res["best_precision"] = float(precision[best_idx])
    res["best_recall"] = float(recall[best_idx])
    res["best_threshold"] = float(thresholds[best_idx]) if best_idx < len(thresholds) else 0.5
    # KS
    res["ks"] = float(compute_ks(y_true, y_prob))
    return res

def compute_ks(y_true, y_prob, bins=100):
    """二分类KS：max(TPR - FPR)"""
    df = pd.DataFrame({"y": y_true, "p": y_prob}).sort_values("p")
    df["bin"] = pd.qcut(df["p"], q=bins, duplicates="drop")
    grp = df.groupby("bin")["y"].agg(["count","sum"])
    grp["neg"] = grp["count"] - grp["sum"]
    grp["cum_pos_rate"] = grp["sum"].cumsum() / grp["sum"].sum()
    grp["cum_neg_rate"] = grp["neg"].cumsum() / grp["neg"].sum()
    ks = (grp["cum_pos_rate"] - grp["cum_neg_rate"]).abs().max()
    return ks

def fill_and_clip(X: pd.DataFrame) -> pd.DataFrame:
    X = X.replace([np.inf, -np.inf], np.nan)
    return X.fillna(X.median())

def now_ts():
    return datetime.now().strftime("%Y%m%d_%H%M%S")

# ================ 训练（含保存） ================

def cmd_train(args):
    df = pd.read_csv(args.data)
    os.makedirs(args.outdir, exist_ok=True)

    # 规则→总分→伪标签
    rule_df = build_rule_scores(df, RULE_FUNCS)
    total_score = aggregate_scores(rule_df, method=AGG_METHOD,
                                   weights=RULE_WEIGHTS if AGG_METHOD=="weighted_sum" else None)
    df["total_score"] = total_score
    pseudo_y, lo, hi = make_pseudo_labels(total_score, top_pct=TOP_PCT, bot_pct=BOT_PCT)
    df["pseudo_label"] = pseudo_y

    # 训练集（两端20%）
    labeled = df.dropna(subset=["pseudo_label"]).copy()
    labeled["pseudo_label"] = labeled["pseudo_label"].astype(int)
    X_cols = sorted(set(FEATURE_COLS + list(rule_df.columns) + ["total_score"]))
    X = fill_and_clip(labeled[X_cols].copy())
    y = labeled["pseudo_label"].values

    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )

    clf = LGBMClassifier(**LGBM_PARAMS)
    clf.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], eval_metric="auc", verbose=False)

    valid_prob = clf.predict_proba(X_valid)[:, 1]
    metrics = evaluate_prob(y_valid, valid_prob)

    # 保存模型与元数据
    model_tag = args.tag or f"v{now_ts()}"
    model_path = os.path.join(args.outdir, f"model_{model_tag}.pkl")
    meta_path  = os.path.join(args.outdir, f"model_{model_tag}.meta.json")

    joblib.dump(clf, model_path)

    metadata = dict(
        model_path=model_path,
        created_at=now_ts(),
        lgbm_params=LGBM_PARAMS,
        id_col=ID_COL,
        feature_cols=X_cols,
        pseudo_threshold_low=float(lo),
        pseudo_threshold_high=float(hi),
        agg_method=AGG_METHOD,
        rule_weights=RULE_WEIGHTS,
        rules=list(RULE_FUNCS.keys()),
        data_source=os.path.abspath(args.data),
        metrics=metrics
    )
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    # 导出伪标签摘要与全量打分（便于回溯）
    pseudo_summary = pd.DataFrame({
        "count": [df["pseudo_label"].eq(1).sum(),
                  df["pseudo_label"].eq(0).sum(),
                  df["pseudo_label"].isna().sum()],
    }, index=["pseudo_1","pseudo_0","unlabeled"])
    pseudo_summary.loc["threshold_low(0)"] = metadata["pseudo_threshold_low"]
    pseudo_summary.loc["threshold_high(1)"] = metadata["pseudo_threshold_high"]
    pseudo_summary.to_csv(os.path.join(args.outdir, f"pseudo_summary_{model_tag}.csv"))

    # 可选：保存训练/验证集指标
    with open(os.path.join(args.outdir, f"report_{model_tag}.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    # 全量打分导出
    X_full = fill_and_clip(df[X_cols].copy())
    all_prob = clf.predict_proba(X_full)[:, 1]
    out_cols = []
    if ID_COL and ID_COL in df.columns:
        out_cols.append(ID_COL)
    out_cols += ["total_score", "pseudo_label"]
    scored = df[out_cols].copy()
    scored["model_prob"] = all_prob
    scored.to_csv(os.path.join(args.outdir, f"scored_{model_tag}.csv"), index=False)

    print("=== 训练完成 ===")
    print("Model:", model_path)
    print("Meta :", meta_path)
    print("Metrics:", json.dumps(metrics, ensure_ascii=False))

# ================ 验证（加载已有模型评估） ================

def cmd_validate(args):
    # 读取模型与元数据
    clf = joblib.load(args.model)
    meta_path = args.meta if args.meta else args.model.replace(".pkl", ".meta.json")
    assert os.path.exists(meta_path), f"未找到元数据：{meta_path}"
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    X_cols = meta["feature_cols"]
    df = pd.read_csv(args.data)
    assert all(c in df.columns for c in X_cols), "验证数据缺少训练所用特征列"

    # 需提供真实标签列（例如人工审核的小样本集）
    assert args.label_col in df.columns, f"验证数据缺少标签列：{args.label_col}"
    y_true = df[args.label_col].values.astype(int)

    X = fill_and_clip(df[X_cols].copy())
    y_prob = clf.predict_proba(X)[:, 1]
    metrics = evaluate_prob(y_true, y_prob)

    os.makedirs(args.outdir, exist_ok=True)
    out_report = os.path.join(args.outdir, "validate_report.json")
    with open(out_report, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("=== 验证完成 ===")
    print("Report:", out_report)
    print("Metrics:", json.dumps(metrics, ensure_ascii=False))

# ================ 批量打分（生产/回放批） ================

def cmd_score(args):
    clf = joblib.load(args.model)
    meta_path = args.meta if args.meta else args.model.replace(".pkl", ".meta.json")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    X_cols = meta["feature_cols"]

    df = pd.read_csv(args.data)
    assert all(c in df.columns for c in X_cols), "打分数据缺少训练所用特征列"

    X = fill_and_clip(df[X_cols].copy())
    prob = clf.predict_proba(X)[:, 1]

    os.makedirs(args.outdir, exist_ok=True)
    out_path = os.path.join(args.outdir, f"score_{now_ts()}.csv")
    out_cols = []
    if meta["id_col"] and meta["id_col"] in df.columns:
        out_cols.append(meta["id_col"])
    result = df[out_cols].copy() if out_cols else pd.DataFrame(index=df.index)
    result["model_prob"] = prob
    result.to_csv(out_path, index=False)

    print("=== 打分完成 ===")
    print("Output:", out_path)

# ================ CLI ================

def main():
    parser = argparse.ArgumentParser(description="Offline Risk Pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train", help="训练并保存模型")
    p_train.add_argument("--data", required=True, help="训练数据 CSV（含特征列）")
    p_train.add_argument("--outdir", required=True, help="输出目录")
    p_train.add_argument("--tag", default=None, help="模型版本标记（可选）")
    p_train.set_defaults(func=cmd_train)

    p_val = sub.add_parser("validate", help="加载模型进行验证评估")
    p_val.add_argument("--model", required=True, help="模型文件 .pkl")
    p_val.add_argument("--data", required=True, help="验证数据 CSV")
    p_val.add_argument("--label-col", required=True, help="验证集的真实标签列名（0/1）")
    p_val.add_argument("--outdir", required=True, help="评估输出目录")
    p_val.add_argument("--meta", default=None, help="元数据文件（默认同名 .meta.json）")
    p_val.set_defaults(func=cmd_validate)

    p_score = sub.add_parser("score", help="加载模型对数据打分")
    p_score.add_argument("--model", required=True, help="模型文件 .pkl")
    p_score.add_argument("--data", required=True, help="待打分 CSV")
    p_score.add_argument("--outdir", required=True, help="打分结果输出目录")
    p_score.add_argument("--meta", default=None, help="元数据文件（默认同名 .meta.json）")
    p_score.set_defaults(func=cmd_score)

    args = parser.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
