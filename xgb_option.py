from xgboost import XGBClassifier

XGB_PARAMS = dict(
    n_estimators=2000,
    learning_rate=0.05,
    max_depth=6,
    min_child_weight=1.0,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.0,
    reg_lambda=1.0,
    random_state=42,
    n_jobs=-1,
    tree_method="hist",           # 数据量较大时用直方图加速
    eval_metric="auc",
    scale_pos_weight=None         # 若不平衡严重，可设 neg/pos
)

clf = XGBClassifier(**XGB_PARAMS)
clf.fit(
    X_train, y_train,
    eval_set=[(X_valid, y_valid)],
    verbose=False
)
