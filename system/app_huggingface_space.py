# 糖尿病風險預測原型（教學研究用）— Hugging Face Spaces 獨立版
# 與報告表 4-5 之 RF(balanced) 相同：n_estimators=300, min_samples_leaf=3, class_weight='balanced', seed 42
import time, warnings
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gradio as gr
try:                                   # 免費帳號只能用 ZeroGPU 硬體，平台要求程式內至少有一個 @spaces.GPU 函式
    import spaces
    @spaces.GPU
    def _gpu_placeholder():            # 不會被呼叫；本系統全程在 CPU 執行
        return 0
except Exception:
    pass
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
warnings.filterwarnings("ignore")

DISCLAIMER = "⚠️ 僅供教學研究，不作為臨床診斷依據。本模型以 Pima 印第安女性資料訓練，不適用於其他族群。"
ZERO_COLS = ["plas", "pres", "skin", "insu", "mass"]

try:
    df = fetch_openml("diabetes", version=1, as_frame=True).frame
    df["class"] = (df["class"] == "tested_positive").astype(int)
except Exception:
    cols = ["preg", "plas", "pres", "skin", "insu", "mass", "pedi", "age", "class"]
    df = pd.read_csv("https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv",
                     header=None, names=cols)
X = df.drop(columns="class").copy()
y = df["class"].copy()
X[ZERO_COLS] = X[ZERO_COLS].replace(0, np.nan)
FEATS = list(X.columns)
LABEL = {"preg": "懷孕次數", "plas": "血糖（OGTT 2 小時，mg/dL）", "pres": "舒張壓（mm Hg）",
         "skin": "三頭肌皮脂厚度（mm）", "insu": "胰島素（2 小時，mu U/ml）", "mass": "BMI",
         "pedi": "糖尿病家族函數", "age": "年齡（歲）"}

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
MODEL = Pipeline([("imp", SimpleImputer(strategy="median")),
                  ("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced",
                                                 random_state=42, n_jobs=-1))]).fit(Xtr, ytr)
IMP, CLF = MODEL.named_steps["imp"], MODEL.named_steps["clf"]
try:
    import shap
    EXPL = shap.TreeExplainer(CLF)
except Exception:
    shap = None

def predict(*vals):
    t0 = time.time()
    row = pd.DataFrame([[np.nan if v is None else float(v) for v in vals]], columns=FEATS)
    for c in ZERO_COLS:      # 0 視為缺失，與訓練一致
        row.loc[row[c] == 0, c] = np.nan
    prob = float(MODEL.predict_proba(row)[:, 1][0])
    miss = [LABEL[c] for c in FEATS if pd.isna(row[c].iloc[0])]
    level = "較高風險（建議進一步檢查）" if prob >= 0.5 else "較低風險"
    msg = f"預測陽性機率：{prob:.1%}\n判定（閾值 0.5）：{level}\n"
    if miss:
        msg += "未填寫（以訓練集中位數補值）：" + "、".join(miss) + "\n"
    msg += f"\n{DISCLAIMER}"
    fig = None
    if shap is not None:
        xi = pd.DataFrame(IMP.transform(row), columns=FEATS)
        sv = EXPL.shap_values(xi)
        sv = sv[1][0] if isinstance(sv, list) else (sv[0, :, 1] if np.ndim(sv) == 3 else sv[0])
        order = np.argsort(np.abs(sv))
        fig, ax = plt.subplots(figsize=(5, 3.2))
        ax.barh([FEATS[i] for i in order], sv[order], color=["#E45756" if sv[i] > 0 else "#4C78A8" for i in order])
        ax.axvline(0, color="k", lw=.8)
        ax.set_xlabel("SHAP value (positive = toward diabetic)")
        ax.set_title("Feature contributions to this prediction")
        plt.tight_layout()
    return msg, fig, f"{(time.time()-t0)*1000:.0f} ms"

defaults = dict(preg=1, plas=120, pres=70, skin=25, insu=None, mass=30, pedi=0.5, age=30)
inputs = [gr.Number(label=LABEL[c], value=defaults[c]) for c in FEATS]
demo = gr.Interface(predict, inputs, [gr.Textbox(label="預測結果", lines=6), gr.Plot(label="模型判斷依據（SHAP）"),
                                      gr.Textbox(label="本次回應時間")],
                    title="糖尿病風險預測原型（教學研究用）", description=DISCLAIMER, flagging_mode="never")
if __name__ == "__main__":
    demo.launch()
