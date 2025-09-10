# 基础库
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import root_mean_squared_error
import lightgbm as lgb

# =======================
# 1️⃣ 读取数据
# =======================
train = pd.read_csv("train.csv")
# train.to_parquet("train.parquet")
print(train.isnull().sum())
test = pd.read_csv("test.csv")
# test.to_parquet("test.parquet")
# print(test.isnull().sum())
# print(train.dtypes)
# 假设目标列是 BeatsPerMinute
target = "BeatsPerMinute"
ID_col = "id"

# =======================
# 2️⃣ 特征选择/处理
# =======================
# 去掉 ID 和目标列
features = [c for c in train.columns if c not in [ID_col, target]]

X = train[features]
y = train[target]
X_test = test[features]

# 简单处理缺失值
X = X.fillna(X.median())
X_test = X_test.fillna(X_test.median())

# =======================
# 3️⃣ 划分训练/验证集（可选 KFold）
# =======================
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# =======================
# 4️⃣ 训练 LightGBM 模型
# =======================
lgb_train = lgb.Dataset(X_train, y_train)
lgb_val = lgb.Dataset(X_val, y_val, reference=lgb_train)

params = {
    "objective": "regression",
    "metric": "rmse",
    "boosting_type": "gbdt",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "verbose": -1,
    "seed": 42
}

model = lgb.train(
    params,
    lgb_train,
    num_boost_round=1000,
    valid_sets=[lgb_val],
    callbacks=[lgb.early_stopping(stopping_rounds=50), 
               lgb.log_evaluation(period=100)]
)

# =======================
# 5️⃣ 验证模型
# =======================
y_pred_val = model.predict(X_val, num_iteration=model.best_iteration)
rmse = root_mean_squared_error(y_val, y_pred_val)
print(f"Validation RMSE: {rmse:.4f}")

# =======================
# 6️⃣ 预测测试集并生成提交文件
# =======================
y_pred_test = model.predict(X_test, num_iteration=model.best_iteration)
submission = pd.DataFrame({
    ID_col: test[ID_col],
    target: y_pred_test
})

submission.to_csv("submission.csv", index=False)
print("提交文件 submission.csv 已生成")
