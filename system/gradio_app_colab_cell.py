# %% 系統原型（Gradio）：貼在合併版 Notebook 第 7 節之前，需先跑完前面格子（X, y, make_model, SEED 等）
import subprocess, sys, time, io
try:
    import gradio as gr
except Exception:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gradio"]); import gradio as gr
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

DISCLAIMER = "⚠️ 僅供教學研究，不作為臨床診斷依據。本模型以 Pima 印第安女性資料訓練，不適用於其他族群。"
FEATS = list(X.columns)
LABEL = {"preg": "懷孕次數", "plas": "血糖（OGTT 2 小時，mg/dL）", "pres": "舒張壓（mm Hg）",
         "skin": "三頭肌皮脂厚度（mm）", "insu": "胰島素（2 小時，mu U/ml）", "mass": "BMI",
         "pedi": "糖尿病家族函數", "age": "年齡（歲）"}
Xtr_s, Xte_s, ytr_s, yte_s = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
MODEL = make_model("RF", "balanced", seed=42).fit(Xtr_s, ytr_s)      # 與報告表 4-5 之 RF(balanced) 相同
IMP, CLF = MODEL.named_steps["imp"], MODEL.named_steps["clf"]
try:
    import shap
    EXPL = shap.TreeExplainer(CLF)
except Exception:
    shap = None

def predict(*vals):
    t0 = time.time()
    row = pd.DataFrame([[np.nan if v is None else float(v) for v in vals]], columns=FEATS)
    for c in ["plas", "pres", "skin", "insu", "mass"]:      # 0 視為缺失，與訓練一致
        row.loc[row[c] == 0, c] = np.nan
    prob = float(MODEL.predict_proba(row)[:, 1][0])
    miss = [LABEL[c] for c in FEATS if pd.isna(row[c].iloc[0])]
    level = "較高風險（建議進一步檢查）" if prob >= 0.5 else "較低風險"
    msg = f"預測陽性機率：{prob:.1%}\n判定（閾值 0.5）：{level}\n"
    if miss: msg += "未填寫（以訓練集中位數補值）：" + "、".join(miss) + "\n"
    msg += f"\n{DISCLAIMER}"
    fig = None
    if shap is not None:
        xi = pd.DataFrame(IMP.transform(row), columns=FEATS)
        sv = EXPL.shap_values(xi)
        sv = sv[1][0] if isinstance(sv, list) else (sv[0, :, 1] if np.ndim(sv) == 3 else sv[0])
        order = np.argsort(np.abs(sv))
        fig, ax = plt.subplots(figsize=(5, 3.2))
        ax.barh([FEATS[i] for i in order], sv[order], color=["#E45756" if sv[i] > 0 else "#4C78A8" for i in order])
        ax.axvline(0, color="k", lw=.8); ax.set_xlabel("SHAP value (positive = toward diabetic)"); ax.set_title("Feature contributions to this prediction")
        plt.tight_layout()
    return msg, fig, f"{(time.time()-t0)*1000:.0f} ms"

defaults = dict(preg=1, plas=120, pres=70, skin=25, insu=None, mass=30, pedi=0.5, age=30)
inputs = [gr.Number(label=LABEL[c], value=defaults[c]) for c in FEATS]
demo = gr.Interface(predict, inputs, [gr.Textbox(label="預測結果", lines=6), gr.Plot(label="模型判斷依據（SHAP）"),
                                       gr.Textbox(label="本次回應時間")],
                    title="糖尿病風險預測原型（教學研究用）", description=DISCLAIMER, flagging_mode="never")
demo.launch(share=True, debug=False)   # 產生公開連結（約 72 小時有效）；錄影片時使用
