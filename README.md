# Multi-Asset Portfolio Risk Analytics

以 Python 與 Streamlit 建立的多資產投資組合風險分析與最佳化系統。目前完成 Phase 1 至 Phase 4：資料取得、績效分析、風險歸因、限制式最佳化、樣本外回測、壓力測試與 Monte Carlo 模擬。

## Phase 1 已完成功能

- 六個預設 ETF：SPY、QQQ、TLT、GLD、VNQ、VEA
- Yahoo Finance 調整後價格下載介面
- 固定種子的合成離線示範資料
- 日期、重複值、缺失值與非正價格檢查
- 資產代號與 long-only 權重驗證
- Streamlit 投資組合工作台
- 投資組合配置、價值預覽與資料品質頁面
- CSV 下載
- pytest 單元測試

## Phase 2 已完成功能

- 累積報酬率、幾何年化報酬率與年化波動率
- Sharpe Ratio、Sortino Ratio 與相對 SPY 的 Beta
- 最大回撤與歷史回撤圖
- 相關係數熱力圖與年化共變異數矩陣
- 自訂視窗的滾動相關性與滾動年化波動率
- Historical VaR 與 Historical CVaR
- Euler 波動率風險貢獻分解
- 資金權重與風險貢獻比例比較
- 可調整無風險利率、信心水準與滾動視窗
- 人工可驗算資料與 Streamlit 完整流程測試

## Phase 3 已完成功能

- Equal Weight 基準策略
- Long-only Minimum Variance
- 多初始點 Maximum Sharpe
- 波動率貢獻 Risk Parity
- 單一資產權重上限與可行性檢查
- SLSQP 收斂、權重總和、上下界與目標報酬檢查
- 固定 random seed 的隨機可行組合
- 針對不同目標報酬逐點求解的真正效率前緣
- 策略預期報酬、波動率、Sharpe 與權重比較

## Phase 4 已完成功能

- 按時間先後切分訓練期與測試期的樣本外回測
- Equal Weight、Minimum Variance、Maximum Sharpe、Risk Parity 四種策略比較
- 月、季、日或不再平衡的權重漂移模擬
- 依單向換手率計算的交易成本
- 測試期績效、累積價值、訓練期目標權重與最差 21 日區間
- 2020 疫情、2022 股債壓力與自訂期間的歷史壓力測試
- 保留資產相關結構的 Monte Carlo 路徑模擬
- 第 5、50、95 百分位期末價值與虧損機率
- 固定 random seed 的可重現模擬與無前視偏誤測試

## 介面與效能設計

- 側邊欄使用一次提交的分析表單，避免每調整一個欄位就重新下載或運算
- 價格資料、限制式最佳化、樣本外回測與 Monte Carlo 依完整輸入快取
- 首頁快速顯示主要風險來源、平均資產相關性與分析範圍
- 主導覽分為投資組合總覽、風險與績效、策略實驗室、資料與方法
- 樣本內策略排名與樣本外績效排名分開顯示，避免混淆估計結果與測試結果
- Monte Carlo 顯示本金損失機率、自訂目標達成機率與中位數相對本金變化
- 圖表使用一致的色彩、字體、網格與 hover 樣式
- 頁籤可水平捲動，欄位會在窄螢幕自動換行

> 離線資料是合成資料，只用於介面展示與程式測試，不能解讀為真實市場結果。

## 安裝

建議使用 Python 3.11 或 3.12 建立虛擬環境：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## 啟動介面

```powershell
python -m streamlit run app.py
```

瀏覽器開啟 `http://localhost:8501`。第一次使用建議保留「離線示範」模式，按下「套用設定並載入」。離線示範使用固定種子的合成價格，不需要網路，適合介面展示、測試與課堂 Demo；它不代表真實市場行情。

### Yahoo Finance 與離線模式

- 「Yahoo Finance」會嘗試下載真實市場資料，需要可用的網路連線，而且可能受到 Yahoo 服務狀態或代號有效性影響。
- 「離線示範」直接讀取專案內的 `data/sample_prices.csv`，即使沒有網路也能完整操作主要分析功能。
- 如果 Yahoo Finance 無法使用，先切換到「離線示範」確認程式本身正常，再檢查網路、日期範圍與資產代號。

### 常見啟動問題

- PowerShell 找不到 `python`：先啟用虛擬環境，或直接使用 `.\.venv\Scripts\python.exe -m streamlit run app.py`。
- 頁面無法開啟：確認終端機仍在執行 Streamlit，然後重新開啟 `http://localhost:8501`。
- Yahoo Finance 沒有資料：擴大日期範圍、確認代號存在，或改用離線示範。
- 套件錯誤：在虛擬環境中重新執行 `python -m pip install -r requirements.txt`。

## 執行測試

```powershell
python -m pytest
```

## 重新產生離線資料

```powershell
python scripts/generate_sample_data.py
```

產生器使用固定 random seed，因此結果可以重現。

## Phase 5 狀態

- 已完成：本機環境、套件相依性、完整自動化測試與 Streamlit HTTP 啟動驗收。
- 待完成：期末簡報、Demo 腳本與是否建立公開部署版本的決定。
- 驗收紀錄：`docs/PHASE_5_ACCEPTANCE_REPORT.md`。

## 資料與模型限制

- 第一版只處理美元計價、日頻、long-only 投資組合。
- Yahoo Finance 是外部服務，下載可能因網路或服務狀態失敗。
- 年化計算假設一年 252 個交易日；所有矩陣使用共同有效日報酬樣本。
- Phase 2 投資組合報酬採每日固定權重（等同每日再平衡），尚未計入交易成本。
- Historical VaR/CVaR 是歷史樣本估計，結果會隨分析期間與信心水準改變。
- 風險貢獻以投資組合波動率做 Euler 分解，避險資產可能出現負貢獻。
- Phase 3 使用完整分析期間的算術平均報酬與樣本共變異數進行樣本內最佳化，估計誤差可能很大。
- 隨機投資組合散點只表示可行集合；效率前緣是對不同目標報酬逐點求解的最小變異數結果。
- Phase 4 樣本外回測只避免測試期資料直接參與權重估計，仍可能受到訓練期間、參數不穩定與資產倖存者偏誤影響。
- 回測交易成本以單向換手率乘以固定 bps 簡化估計，未模擬價差、滑價、稅負或市場衝擊。
- 歷史壓力情境只有在測試期涵蓋相同日期時才能計算。
- Monte Carlo 假設歷史對數報酬的平均、共變異數與相關結構可代表未來，未完整捕捉肥尾、狀態轉換與流動性風險。
- 本專案是教育與研究用途，不構成投資建議。

