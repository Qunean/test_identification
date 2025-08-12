# -*- coding: utf-8 -*-
"""
方案A：基于硬规则生成伪标签（Top10%为1，Bottom10%为0），
只用两端20%数据训练一个树模型（LightGBM/XGBoost），
在全量数据上打分并导出结果。

使用说明：
1) 准备数据：把你的11w行身份证维度数据存成 data.csv
2) 修改“用户可配置区”的列名与规则
3) 运行本脚本，将生成：
   - pseudo_labels_summary.csv：伪标签分布与阈值
   - model_report.txt：评估指标
   - all_scored.csv：全量打分结果（含伪标签与预测分）
"""

import os
import json
import numpy as np
import pandas as pd

# 可选：用 LightGBM；若你更喜欢 XGBoost，见文末替换示例
from lightgbm import LGBMClassifier

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
from sklearn.preprocessing import RobustScaler

# =========================
# 用户可配置区（根据你的数据改列名/规则）
# =========================

DATA_PATH = "data.csv"       # 你的数据文件
ID_COL = None                # 若有身份证ID列，填列名，如 "idcard_no"，否则为 None
FEATURE_COLS = [             # 用于训练的特征列（不要把规则列硬编码到这里，下面会自动合并）
    # 示例：你实际有 ~10 个特征，替换成你的列名
    "bind_count",            # 该身份证被绑定的账号总数（去重）
    "change_count",          # 换绑总次数
    "seconds_per_change",    # 平均每次换绑间隔秒数（无换绑可能为NaN）
    "night_ratio",           # 0-4点换绑比例（0~1）
    "first_bind_ts",         # 首次绑定时间戳或天数（可先做时间窗口特征）
    "last_bind_ts",          # 最近一次绑定时间戳或天数
    "age"                    # 年龄
]

# === 规则定义（示例）===
# 规则思想：返回“越大越风险高”的原始分（raw score），随后统一做稳健归一化
# 你可按业务修改/增删
def rule_high_bind_count(df: pd.DataFrame) -> pd.Series:
    # 绑定账号越多越可疑（例：线性）
    return df["bind_count"].fillna(0)

def rule_high_change_freq(df: pd.DataFrame) -> pd.Series:
    # 换绑次数多、且单位时间频繁更可疑
    # 示例：用 change_count / log(1+seconds_per_change) （越频繁越大）
    sec = df["seconds_per_change"].fillna(df["seconds_per_change"].median())
    return df["change_count"].fillna(0) / np.log1p(sec)

def rule_night_activity(df: pd.DataFrame) -> pd.Series:
    # 夜间换绑比例越高越可疑
    return df["night_ratio"].fillna(0)

def rule_younger_or_older(df: pd.DataFrame) -> pd.Series:
    # 极端年龄段可能更可疑（示例：距中位数差越大越可疑）
    age = df["age"].fillna(df["age"].median())
    return np.abs(age - age.median())

# 如需更多规则，在下方追加
RULE_FUNCS = {
    "r_bind_count": rule_high_bind_count,
    "r_change_freq": rule_high_change_freq,
    "r_night_ratio": rule_night_activity,
    "r_age_deviation": rule_younger_or_older,
}

# 规则聚合方式：乘法 or 加权求和（默认乘法）
AGG_METHOD = "product"  # "product" 或 "weighted_sum"
RULE_WEIGHTS = {        # 若用加权求和，请为每个规则指定权重
    "r_bind_count": 1.0,
    "r_change_freq": 1.5,
    "r_night_ratio": 1.0,
    "r_age_deviation": 0.5,
}

TOP_PCT = 0.10  # 最高10% → 异常=1
BOT_PCT = 0.10  # 最低10% → 正常=0

# 模型/训练配置
RANDOM_SEED = 42
TEST_SIZE = 0.2
N_SPLITS = 5  # 可改为 5 折CV

LGBM_PARAMS = dict(
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=-1,          # 不限制深度
    num_leaves=63,
    min_child_samples=200,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.0,
    reg_lambda=1.0,
    random_state=RANDOM_SEED,
    n_jobs=-1,
    class_weight="balanced"  # 两端样本常不均衡
)

# =========================
# 工具函数
# =========================

def robust_minmax(s: pd.Series, q_low=0.01, q_high=0.99) -> pd.Series:
    """基于分位数的稳健归一化，抑制极端值影响到 [0,1]。"""
    s_clip = s.clip(lower=s.quantile(q_low), upper=s.quantile(q_high))
    min_v, max_v = s_clip.min(), s_clip.max()
    if max_v == min_v:
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s_clip - min_v) / (max_v - min_v)

def build_rule_scores(df: pd.DataFrame, rule_funcs: dict) -> pd.DataFrame:
    scores = {}
    for name, fn in rule_funcs.items():
        raw = fn(df)
        scores[name] = robust_minmax(raw)  # 统一做稳健归一化
    return pd.DataFrame(scores, index=df.index)

def aggregate_scores(rule_df: pd.DataFrame, method="product", weights=None) -> pd.Series:
    if method == "product":
        # 避免严格0：加一点极小值以减弱“任一规则为0即总分为0”的极端影响
        return (rule_df.replace(0.0, 1e-6)).prod(axis=1)
    elif method == "weighted_sum":
        if weights is None:
            weights = {c: 1.0 for c in rule_df.columns}
        cols = rule_df.columns
        w = np.array([weights.get(c, 1.0) for c in cols], dtype=float)
        return (rule_df.values @ w) / (np.sum(w) + 1e-12)
    else:
        raise ValueError("Unknown method.")

def make_pseudo_labels(total_score: pd.Series, top_pct=0.10, bot_pct=0.10) -> pd.Series:
    hi = total_score.quantile(1 - (1 - top_pct))  # 即 0.9
    lo = total_score.quantile(bot_pct)            # 即 0.1
    y = pd.Series(np.nan, index=total_score.index)
    y[total_score >= hi] = 1
    y[total_score <= lo] = 0
    return y, lo, hi

def evaluate_prob(y_true, y_prob) -> dict:
    """常用评估：ROC-AUC, PR-AUC, 在最佳F1点的P/R/F1"""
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
    return res

# =========================
# 主流程
# =========================

def main():
    assert os.path.exists(DATA_PATH), f"找不到数据文件：{DATA_PATH}"
    df = pd.read_csv(DATA_PATH)

    # 1) 计算规则分
    rule_df = build_rule_scores(df, RULE_FUNCS)
    total_score = aggregate_scores(rule_df, method=AGG_METHOD, weights=RULE_WEIGHTS if AGG_METHOD=="weighted_sum" else None)
    df["total_score"] = total_score

    # 2) 生成伪标签（两端20%）
    pseudo_y, lo, hi = make_pseudo_labels(total_score, top_pct=TOP_PCT, bot_pct=BOT_PCT)
    df["pseudo_label"] = pseudo_y

    # 3) 准备训练集（只用伪标签的0/1样本）
    labeled = df.dropna(subset=["pseudo_label"]).copy()
    labeled["pseudo_label"] = labeled["pseudo_label"].astype(int)

    # 训练特征 = 原始特征 + 各规则分 + 总分（可选）
    X_cols = sorted(set(FEATURE_COLS + list(rule_df.columns) + ["total_score"]))
    X = labeled[X_cols].copy()

    # 缺失值处理：树模型对少量NaN不敏感，但建议填充
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median())

    y = labeled["pseudo_label"].values

    # 4) 训练/验证划分
    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )

    # 5) 训练模型（LightGBM）
    clf = LGBMClassifier(**LGBM_PARAMS)
    clf.fit(
        X_train, y_train,
        eval_set=[(X_valid, y_valid)],
        eval_metric="auc",
        verbose=False
    )

    # 6) 评估
    valid_prob = clf.predict_proba(X_valid)[:, 1]
    metrics = evaluate_prob(y_valid, valid_prob)

    # 7) 全量打分（用于后续风控阈值/名单导出）
    X_full = df[X_cols].copy()
    X_full = X_full.replace([np.inf, -np.inf], np.nan).fillna(X_full.median())
    all_prob = clf.predict_proba(X_full)[:, 1]

    df["model_prob"] = all_prob

    # 8) 导出结果
    os.makedirs("outputs", exist_ok=True)

    # 伪标签摘要
    pseudo_summary = pd.DataFrame({
        "count": [df["pseudo_label"].eq(1).sum(), df["pseudo_label"].eq(0).sum(), df["pseudo_label"].isna().sum()],
    }, index=["pseudo_1", "pseudo_0", "unlabeled"])
    pseudo_summary.loc["threshold_low(0)"] = lo
    pseudo_summary.loc["threshold_high(1)"] = hi
    pseudo_summary.to_csv("outputs/pseudo_labels_summary.csv")

    # 模型评估报告
    with open("outputs/model_report.txt", "w", encoding="utf-8") as f:
        f.write(json.dumps(metrics, ensure_ascii=False, indent=2))

    # 全量打分导出
    out_cols = []
    if ID_COL and ID_COL in df.columns:
        out_cols.append(ID_COL)
    out_cols += ["total_score", "pseudo_label", "model_prob"]
    df[out_cols].to_csv("outputs/all_scored.csv", index=False)

    print("=== 完成 ===")
    print("伪标签分布与阈值: outputs/pseudo_labels_summary.csv")
    print("模型评估报告: outputs/model_report.txt")
    print("全量打分结果: outputs/all_scored.csv")
    print("验证集指标：", metrics)

if __name__ == "__main__":
    main()
