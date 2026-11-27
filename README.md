# diabetes-risk-prediction

糖尿病風險預測與類別不平衡處理比較（數位醫學與影像導論 期末專題）

國立屏東科技大學 資訊管理系｜余旻恩（B11356025）、鄭安廷（B11356043）｜指導老師：林皇辰

> 本專案僅供教學研究，不作為臨床診斷依據。資料為 Pima 印第安女性之公開資料集，不適用於其他族群，儲存庫不含任何病人資料。

## 資料集來源
OpenML「diabetes」（version 1，Pima Indians Diabetes），共 768 筆、8 項臨床特徵。<https://www.openml.org/d/37>

## 檔案說明
| 路徑 | 說明 |
|---|---|
| `diabetes_risk_prediction_final.ipynb` | **期末最終版**：E1–E4（含 10 種子重複、5×5 重複交叉驗證、bootstrap 信賴區間、超參數搜尋、閾值調整、SHAP、年齡層子群組分析）與 Gradio 系統原型 |
| `diabetes_risk_prediction_v2.ipynb` | 期中補交版（依期中評語補做之強化實驗） |
| `outputs/` | 期中版輸出 |
| `results_v1/` | 期末版基礎實驗輸出（baseline、類別權重消融、錯誤分析、特徵重要性與圖） |
| `results_v2/` | 期末版強化實驗輸出（多種子、重複交叉驗證、bootstrap、調參、閾值、SHAP、年齡層 E3） |
| `experiments/E3_age_subgroup_cell.py` | E3 年齡層子群組分析程式（Colab 儲存格） |
| `system/` | 系統原型程式（Colab 儲存格版與 Hugging Face Spaces 部署版） |

## 線上展示
Hugging Face Spaces：<https://huggingface.co/spaces/minenyu/diabetes-risk-prediction>（閒置後首次開啟需等候喚醒）

## 執行方式
以 Colab 開啟 `diabetes_risk_prediction_final.ipynb`，選擇「執行階段 → 全部執行」即可（不需要 GPU）。系統原型為 Notebook 內獨立一格，需在完成前面格子後再執行。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/B11356025/diabetes-risk-prediction/blob/main/diabetes_risk_prediction_final.ipynb)

## 主要結果摘要
- **模型比較（10 個隨機種子平均）**：Random Forest 與 Logistic Regression 的 AUC-ROC 相當（0.829 對 0.830），Random Forest 並未穩定優於 Logistic Regression。
- **類別權重（class_weight）**：三個模型的 Recall 平均提升 0.087 至 0.167，Precision 下降 0.042 至 0.071，AUC-ROC 幾乎不變。
- **錯誤分析**：被 Random Forest 漏判的患者，平均血糖明顯較低（117.8，對比正確辨識者的 157.8）。
- **年齡層子群組**：21–29 歲組之 Recall（10 種子平均 0.389）明顯低於 30–44 歲（0.678）與 45 歲以上（0.685），AUC 相近。
- **系統原型**：Gradio 介面，含預測機率、SHAP 判斷依據與免責聲明；6 位使用者試用之 SUS 平均 75.8 分。
- 以上結果僅來自 Pima 單一資料集，尚未經外部資料驗證。

詳細數字與方法見期末書面報告。
