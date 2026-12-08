# Phase 5 核心驗收報告

## 驗收摘要

- 驗收日期：2026-12-06（Asia/Taipei）
- 執行環境：Windows、Python 3.12.14
- 自動化測試：47 項全部通過
- 套件相依性：`pip check` 通過，未發現破損相依性
- Streamlit 啟動檢查：`http://localhost:8501/` 回傳 HTTP 200
- 核心功能範圍：Phase 1 至 Phase 4

本次驗收確認目前專案能在既有虛擬環境中啟動，並通過資料處理、績效與風險指標、最佳化、樣本外回測、壓力測試、Monte Carlo 與 Streamlit 基本流程測試。

## 驗收指令

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## 驗收結果

| 檢查項目 | 結果 | 證據 |
|---|---|---|
| Python 執行環境 | 通過 | Python 3.12.14 |
| 套件相依性 | 通過 | `No broken requirements found.` |
| 自動化測試 | 通過 | `47 passed` |
| Streamlit HTTP 回應 | 通過 | HTTP 200 |
| 離線展示能力 | 通過 | 專案包含固定種子的 `data/sample_prices.csv` |
| Git 基準版本 | 本次建立 | 建立第一個本機 commit，不上傳遠端 |

## 已涵蓋的自動化測試

- 資產代號、價格資料、報酬率與權重驗證
- 年化報酬、波動率、Sharpe、Sortino、Beta 與最大回撤
- 相關係數、滾動指標、Historical VaR/CVaR 與風險貢獻
- Minimum Variance、Maximum Sharpe、Risk Parity 與限制條件
- 時間切分、權重漂移、再平衡與交易成本
- 歷史壓力測試與相關 Monte Carlo 路徑
- Streamlit 啟動、主要控制項與介面輔助函式

## 尚未完成的 Phase 5 交付項目

1. 製作期末簡報。
2. 撰寫 3 至 5 分鐘 Demo 腳本與備援展示流程。
3. 決定是否需要公開部署；若需要，另行進行部署與公開環境驗收。
4. 在實際展示裝置上做一次窄螢幕與瀏覽器人工檢查。

## 已知限制

- Yahoo Finance 是外部服務，可能因網路、服務狀態或代號問題無法下載；此情況不代表離線分析功能失效。
- 離線資料是合成資料，只能用於操作展示與測試，不能宣稱是真實市場結果。
- 目前模型限於美元計價、日頻、long-only，並採用簡化交易成本與歷史參數估計。
- 自動化測試不能完全取代不同螢幕尺寸與瀏覽器上的人工視覺驗收。

## 驗收結論

核心分析系統已符合 Phase 1 至 Phase 4 的可執行與可測試要求，可以進入簡報、Demo 與最終交付準備。公開部署仍屬待決事項，部署前必須再次驗證公開環境及資料來源行為。
