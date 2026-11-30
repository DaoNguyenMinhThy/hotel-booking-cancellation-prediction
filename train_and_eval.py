import os
import time
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, roc_curve
)

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "hotel_bookings.csv")
FIG_DIR = os.path.join(BASE_DIR, "figures")
ART_DIR = os.path.join(BASE_DIR, "artifacts")
DEMO_PATH = os.path.join(BASE_DIR, "demo_new_bookings.csv")

os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(ART_DIR, exist_ok=True)
plt.rcParams["font.family"] = "DejaVu Sans"

print("[1/5] Dang doc va tien xu ly du lieu...")
df = pd.read_csv(DATA_PATH)
print(f" - So dong ban dau: {df.shape[0]:,}, So cot: {df.shape[1]}")

drop_cols = [
    "reservation_status", "reservation_status_date",
    "company", "agent", "country", "arrival_date_year"
]
df_clean = df.drop(columns=drop_cols)

df_clean["children"] = df_clean["children"].fillna(0)
total_guests = df_clean["adults"] + df_clean["children"] + df_clean["babies"]
df_clean = df_clean[(total_guests > 0) & (df_clean["adr"] >= 0) & (df_clean["adr"] < 1000)].copy()

X = df_clean.drop(columns=["is_canceled"])
y = df_clean["is_canceled"]
print(f" - So dong sau lam sach: {df_clean.shape[0]:,} | Ty le huy phong: {y.mean()*100:.2f}%")

fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=300)
cancel_rate_deposit = df_clean.groupby("deposit_type")["is_canceled"].mean() * 100
sns.barplot(x=cancel_rate_deposit.index, y=cancel_rate_deposit.values, palette="Set2", ax=axes[0])
axes[0].set_title("(a) Tỷ lệ hủy phòng theo chính sách cọc (%)", fontsize=10, fontweight="bold")
axes[0].set_xlabel("Loại đặt cọc (Deposit Type)", fontsize=9)
axes[0].set_ylabel("Tỷ lệ hủy (%)", fontsize=9)
for i, v in enumerate(cancel_rate_deposit.values):
    axes[0].text(i, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
axes[0].set_ylim(0, 110)

sns.boxplot(data=df_clean, x="is_canceled", y="lead_time", palette="coolwarm", ax=axes[1])
axes[1].set_title("(b) Phân phối số ngày đặt trước (Lead Time)", fontsize=10, fontweight="bold")
axes[1].set_xticks([0, 1])
axes[1].set_xticklabels(["Nhận phòng (0)", "Hủy phòng (1)"])
axes[1].set_xlabel("Trạng thái đơn", fontsize=9)
axes[1].set_ylabel("Số ngày đặt trước (ngày)", fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig1_eda_analysis.png"), dpi=300)
plt.close()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f" - Tap Train: {len(X_train):,} mau | Tap Test: {len(X_test):,} mau")

X_test.sample(100, random_state=42).to_csv(DEMO_PATH, index=False)

cat_cols = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
num_cols = X.select_dtypes(exclude=["object", "string", "category"]).columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), num_cols),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ]), cat_cols)
    ]
)

print("[2/5] Dang huan luyen va danh gia 4 mo hinh...")
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=18, min_samples_leaf=2, random_state=42, n_jobs=-1
    ),
    "XGBoost": XGBClassifier(
        n_estimators=250, max_depth=8, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, eval_metric="logloss"
    ),
    "LightGBM": LGBMClassifier(
        n_estimators=250, num_leaves=63, max_depth=12, min_child_samples=30,
        learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1
    )
}

results = []
roc_data = {}
trained_pipes = {}

for name, clf in models.items():
    pipe = Pipeline([("prep", preprocessor), ("clf", clf)])

    t0 = time.perf_counter()
    pipe.fit(X_train, y_train)
    train_time = time.perf_counter() - t0
    trained_pipes[name] = pipe

    t1 = time.perf_counter()
    y_proba = pipe.predict_proba(X_test)[:, 1]
    inf_time_ms = (time.perf_counter() - t1) * 1000
    y_pred = (y_proba >= 0.5).astype(int)

    auc_val = roc_auc_score(y_test, y_proba)
    results.append({
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred), 4),
        "Recall": round(recall_score(y_test, y_pred), 4),
        "F1-Score": round(f1_score(y_test, y_pred), 4),
        "ROC-AUC": round(auc_val, 4),
        "Train(s)": round(train_time, 2),
        "Inf(ms)": round(inf_time_ms, 1)
    })
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_data[name] = (fpr, tpr, auc_val)
    print(f" - Hoan tat {name}: ROC-AUC = {auc_val:.4f} | Train = {train_time:.2f}s | Inf = {inf_time_ms:.1f}ms")

results_df = pd.DataFrame(results)
print("\nBANG I. KET QUA SO SANH CAC MO HINH (TAP KIEM TRA)")
print(results_df.to_string(index=False))
results_df.to_csv(os.path.join(FIG_DIR, "table1_model_results.csv"), index=False)

print("\n[3/5] Dang xuat cac bieu do 300 DPI...")
fig, ax = plt.subplots(figsize=(8.2, 4.3), dpi=300)
melted = results_df.melt(id_vars="Model", value_vars=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"])
sns.barplot(data=melted, x="variable", y="value", hue="Model", palette="viridis", ax=ax)
ax.set_ylim(0.60, 0.96)
ax.set_xlabel("Thước đo đánh giá", fontsize=10)
ax.set_ylabel("Giá trị", fontsize=10)
ax.set_title("So sánh hiệu năng 4 mô hình Học máy trên tập kiểm tra", fontsize=11, fontweight="bold")
ax.legend(title="Mô hình", fontsize=8, title_fontsize=9)
ax.grid(axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig2_model_comparison.png"), dpi=300)
plt.close()

best_pipe = trained_pipes["LightGBM"]
y_proba_best = best_pipe.predict_proba(X_test)[:, 1]
y_pred_best = (y_proba_best >= 0.5).astype(int)
cm = confusion_matrix(y_test, y_pred_best)
print(f" - Ma tran nham lan LightGBM: TN={cm[0,0]}, FP={cm[0,1]}, FN={cm[1,0]}, TP={cm[1,1]}")

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=300)
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues", cbar=False,
    xticklabels=["Nhận phòng (0)", "Hủy phòng (1)"],
    yticklabels=["Nhận phòng (0)", "Hủy phòng (1)"], ax=axes[0]
)
axes[0].set_xlabel("Nhãn dự đoán", fontsize=10)
axes[0].set_ylabel("Nhãn thực tế", fontsize=10)
axes[0].set_title("(a) Ma trận nhầm lẫn - LightGBM", fontsize=10, fontweight="bold")

for name, (fpr, tpr, auc_val) in roc_data.items():
    axes[1].plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.4f})", linewidth=1.8)
axes[1].plot([0, 1], [0, 1], "k--", alpha=0.5)
axes[1].set_xlabel("Tỷ lệ dương tính giả (FPR)", fontsize=10)
axes[1].set_ylabel("Tỷ lệ dương tính thật (TPR)", fontsize=10)
axes[1].set_title("(b) Đường cong ROC", fontsize=10, fontweight="bold")
axes[1].legend(fontsize=8, loc="lower right")
axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig3_confusion_roc.png"), dpi=300)
plt.close()

ohe_names = best_pipe.named_steps["prep"].named_transformers_["cat"].named_steps["ohe"].get_feature_names_out(cat_cols)
all_features = np.concatenate([num_cols, ohe_names])
importances = best_pipe.named_steps["clf"].feature_importances_
feat_imp = pd.DataFrame({"Feature": all_features, "Importance": importances}).sort_values("Importance", ascending=False).head(10)
print("\nTop 10 dac trung quan trong nhat (Split Importance):")
print(feat_imp.to_string(index=False))

fig, ax = plt.subplots(figsize=(8.2, 4.3), dpi=300)
sns.barplot(data=feat_imp, x="Importance", y="Feature", palette="magma", ax=ax)
ax.set_xlabel("Mức độ đóng góp (Split Importance)", fontsize=10)
ax.set_ylabel("Đặc trưng", fontsize=10)
ax.set_title("Top 10 yếu tố ảnh hưởng mạnh nhất đến quyết định hủy phòng", fontsize=11, fontweight="bold")
ax.grid(axis="x", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig4_feature_importance.png"), dpi=300)
plt.close()

print("\n[4/5] Dang luu mo hinh LightGBM ra thu muc 'artifacts/'...")
default_row = X.mode().iloc[0].to_dict()
for col in num_cols:
    default_row[col] = float(X[col].median())

artifact_bundle = {
    "model": best_pipe,
    "metrics": results_df[results_df["Model"] == "LightGBM"].iloc[0].to_dict(),
    "all_results": results_df,
    "default_row": default_row,
    "feature_cols": X.columns.tolist(),
    "drop_cols": drop_cols
}
joblib.dump(artifact_bundle, os.path.join(ART_DIR, "hotel_lgbm_model.joblib"))
print("[5/5] HOAN TAT!")