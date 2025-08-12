from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint, uniform

param_dist = {
    "num_leaves": randint(31, 255),
    "max_depth": randint(4, 12),
    "min_child_samples": randint(50, 500),
    "subsample": uniform(0.6, 0.4),          # 0.6~1.0
    "colsample_bytree": uniform(0.6, 0.4),   # 0.6~1.0
    "reg_alpha": uniform(0.0, 5.0),
    "reg_lambda": uniform(0.1, 9.9),
    "learning_rate": uniform(0.03, 0.07),    # 0.03~0.10
}

base = LGBMClassifier(
    n_estimators=2000,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

rs = RandomizedSearchCV(
    estimator=base,
    param_distributions=param_dist,
    n_iter=40,               # 可根据算力调大
    scoring="average_precision",  # PR-AUC更关注正类
    cv=3,
    verbose=1,
    random_state=42,
    n_jobs=-1
)

# 注意：仅用“已标注”的两端数据做调参
rs.fit(X_train, y_train)

print("Best params:", rs.best_params_)
print("Best CV score (PR-AUC):", rs.best_score_)
best_model = rs.best_estimator_
