# %% E3. 年齡層子群組分析（貼在合併版 Notebook 最後一格「產生 zip」之前執行）
# 需要前面已執行的變數：X, y, make_model, metrics, train_test_split, OUT, np, pd, plt
# 目的：檢視 Random Forest 於不同年齡層的敏感度、特異度、AUC 是否有落差（RQ3 / 表 4-6）
from sklearn.metrics import roc_auc_score, confusion_matrix
import numpy as np, pandas as pd, os
os.makedirs(OUT, exist_ok=True)

# 0) 先看全資料的年齡分布與各層陽性數，確認切點合理（每層測試集陽性建議 >= 10）
BINS = [20, 29, 44, 120]                      # 21–29、30–44、45 以上
LABELS = ["21–29 歲", "30–44 歲", "45 歲以上"]
age_all = pd.cut(X["age"], bins=BINS, labels=LABELS)
print(pd.crosstab(age_all, y, margins=True).rename(columns={0: "陰性", 1: "陽性"}))

def subgroup_table(seed, cw):
    a, b, c, d = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    prob = make_model("RF", cw, seed=seed).fit(a, c).predict_proba(b)[:, 1]
    pred = (prob >= 0.5).astype(int)
    grp = pd.cut(b["age"], bins=BINS, labels=LABELS)
    rows = []
    for name, mask in [("全部", np.ones(len(b), bool))] + [(l, (grp == l).values) for l in LABELS]:
        yt, pp, pr = d.values[mask], prob[mask], pred[mask]
        tn, fp, fn, tp = confusion_matrix(yt, pr, labels=[0, 1]).ravel()
        auc = roc_auc_score(yt, pp) if len(set(yt)) == 2 else np.nan
        rows.append(dict(Seed=seed, ClassWeight=("balanced" if cw else "none"), Group=name, N=len(yt),
                         Pos=int(yt.sum()), Recall=tp / (tp + fn) if tp + fn else np.nan,
                         Specificity=tn / (tn + fp) if tn + fp else np.nan, AUC=auc))
    return pd.DataFrame(rows)

# 1) 種子 42（與主表一致）
for cw in (None, "balanced"):
    t42 = subgroup_table(42, cw).round(3)
    print("\n== 種子 42，class_weight =", cw); print(t42.to_string(index=False))
    t42.to_csv(f"{OUT}/E3_age_subgroup_seed42_{'balanced' if cw else 'none'}.csv", index=False)

# 2) 10 個種子（0–9）重複，降低單次切分波動；子群組樣本小，以這張表為主要依據較穩
allr = pd.concat([subgroup_table(s, cw) for s in range(10) for cw in (None, "balanced")])
allr.to_csv(f"{OUT}/E3_age_subgroup_multiseed_raw.csv", index=False)
summ = (allr.groupby(["ClassWeight", "Group"])
        .agg(N_mean=("N", "mean"), Pos_mean=("Pos", "mean"),
             Recall_mean=("Recall", "mean"), Recall_std=("Recall", "std"),
             Spec_mean=("Specificity", "mean"), Spec_std=("Specificity", "std"),
             AUC_mean=("AUC", "mean"), AUC_std=("AUC", "std"))
        .round(3).reset_index())
order = {"全部": 0, **{l: i + 1 for i, l in enumerate(LABELS)}}
summ = summ.sort_values(["ClassWeight", "Group"], key=lambda s: s.map(order) if s.name == "Group" else s)
print("\n== 10 種子平均 ± 標準差 =="); print(summ.to_string(index=False))
summ.to_csv(f"{OUT}/E3_age_subgroup_multiseed_summary.csv", index=False)

# 3) 圖：各年齡層敏感度（10 種子平均，誤差線為標準差）
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(6, 4))
for i, cw in enumerate(["none", "balanced"]):
    s = summ[(summ.ClassWeight == cw) & (summ.Group != "全部")].set_index("Group").loc[LABELS]
    ax.bar(np.arange(3) + i * 0.38, s.Recall_mean, 0.36, yerr=s.Recall_std, capsize=3,
           label=f"class_weight={cw}")
ax.set_xticks(np.arange(3) + 0.19); ax.set_xticklabels(LABELS)
ax.set_ylabel("Recall (sensitivity)"); ax.set_ylim(0, 1); ax.legend(); ax.set_title("RF recall by age group (10 seeds)")
plt.tight_layout(); plt.savefig(f"{OUT}/fig_E3_age_recall.png", dpi=150); plt.show()
print("\n完成。請把本格所有輸出（尤其三個表）複製或截圖給 Claude；CSV 與圖在", OUT)
