# LSTM TUI Platform

一個 Windows-first、免寫程式碼的本機 TUI 時序預測平台。使用者可以在終端機介面中完成資料載入、欄位選擇、前處理、切分、LSTM 訓練、驗證、測試、推論、模型保存/讀取、Optuna 調參與實驗結果檢視。

本專案不是單純把 Python 腳本包成選單，而是以「可重現、可驗收、可保存 artifact」為核心設計的平台工具。

## 新環境快速開始

### 系統需求

- Windows 10/11
- PowerShell
- Git
- Python 3.12
- 可連線到 PyPI 下載 Python 套件

Python 3.12 是第一版支援目標。Python 3.13 暫不作為目標版本，避免 PyTorch / ML 套件在 Windows 上的相容性風險。

### 第一次 clone 後使用

```powershell
git clone <PRIVATE_REPO_URL>
cd LSTM_Training-inference_Tool
.\bootstrap.ps1
.\run.ps1
```

如果想用滑鼠左鍵雙擊啟動，請雙擊：

```text
Start-LSTM-TUI.bat
```

Windows 預設可能會把 `.ps1` 左鍵開成記事本；這是系統檔案關聯行為，所以專案提供 `.bat` launcher 供雙擊使用。這個 launcher 會優先用 Windows Terminal 開啟乾淨的新視窗；若系統沒有 `wt.exe`，則退回一般 PowerShell。

如果 PowerShell 執行政策阻擋腳本：

```powershell
powershell -ExecutionPolicy Bypass -File .\bootstrap.ps1
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

`bootstrap.ps1` 會自動：

- 檢查 Python 3.12。
- 建立 `.venv`。
- 升級 pip。
- 安裝專案與開發依賴。
- 驗證核心套件可 import：`torch`、`textual`、`optuna`、`pandas`、`sklearn`。

`run.ps1` 會自動：

- 檢查 `.venv` 與 `lstm-tui.exe` 是否存在。
- 如果缺少環境，先執行 runtime-only bootstrap。
- 啟動 TUI 平台。

### 只安裝執行用依賴

```powershell
.\bootstrap.ps1 -NoDev
```

### 驗證專案

```powershell
.\scripts\verify.ps1
```

這會依序執行：

```powershell
ruff check .
mypy src
pytest -q
```

## TUI 使用流程

啟動：

```powershell
.\run.ps1
```

推薦流程：

1. **Data Lab**  
   載入 CSV、XLSX 或 Parquet，查看資料列數、欄位型別、缺失值、unique 數量與 preview。

2. **Schema Designer**  
   設定 time column、可選 group/entity column、feature columns、target columns、input window、forecast horizon。

3. **Preprocess Studio**  
   選擇缺失值策略與 scaler。Scaler 僅 fit training split，避免資料洩漏。

4. **Split & Backtest**  
   設定 holdout 或 rolling split。預設禁止 shuffle，符合時序資料驗證邏輯。

5. **Model Forge**  
   選擇 Vanilla LSTM、Stacked LSTM、Bidirectional LSTM 或 Seq2Seq LSTM，設定 epochs、batch size、learning rate 等訓練參數。

6. **Training Monitor**  
   啟動訓練並即時查看 log、progress、loss、metrics、checkpoint 狀態。

7. **Evaluation Room**  
   查看 test metrics、baseline comparison、prediction output。

8. **Inference Console**  
   載入 manifest，對新資料進行 schema compatibility check 後輸出推論結果。

9. **Tuning Lab**  
   使用 Optuna 執行自訂調參 loop，可設定 trial 數、hidden sizes、batch sizes、learning rate 範圍；非 Vanilla 模型可再搜尋 layers 與 dropout。

10. **Experiment Library**  
    掃描 `runs/` 中的 manifest，查看過去實驗與 metrics。

## 範例資料

專案提供安全的小型範例資料：

```text
examples/synthetic_series.csv
```

TUI 中可使用：

- Time column: `timestamp`
- Feature columns: `signal,trend,seasonal`
- Target columns: `target`
- Input window: `8`
- Forecast horizon: `1`

建議第一次驗收時把 epochs 設成 `2`，可快速確認訓練、checkpoint、metrics、manifest 與 predictions 都能產生。

## 第一次完整操作教學

這一段是給第一次打開 TUI 的使用者理解整個流程用的操作手冊。內建範例資料只是「確認平台可以正常跑」的測試資料，不是唯一用法；真正使用時，你可以在 Data Lab 把資料路徑改成自己的 CSV、XLSX 或 Parquet，接著在 Schema Designer 把欄位名稱改成你自己的資料欄位。

### 0. 啟動平台

建議直接雙擊：

```text
Start-LSTM-TUI.bat
```

或在 PowerShell 執行：

```powershell
.\run.ps1
```

進入首頁後，你可以用滑鼠點按鈕，也可以用底部快捷鍵切換畫面：

```text
d Dashboard
1 Data
2 Schema
3 Prep
4 Split
5 Model
6 Train
7 Eval
8 Infer
9 Tune
e Runs
s Settings
```

### 1. Data Lab：載入資料

按 `1` 進入 **Data Lab**。

畫面上會有一個預設路徑：

```text
examples\synthetic_series.csv
```

如果你只是想先驗收平台是否能正常讀檔，可以先不要改它，直接按：

```text
Load Data File
```

畫面項目說明：

- `Data file path`：要載入的資料檔案路徑。支援 CSV、XLSX、Parquet。第一次驗收請用預設範例；換成自己的資料時，可以填絕對路徑，例如 `C:\Users\you\data\sales.csv`。
- `Load Data File`：只做資料讀取與欄位檢查，不會開始訓練，也不會修改原始資料。
- `Column profile`：載入後的欄位摘要。`dtype` 是欄位型別，`missing` 是缺失值數量，`unique` 是不同值數量，`numeric` 代表是否可直接當數值模型欄位。
- `Data preview`：顯示載入檔案前幾列原始資料，方便你確認欄位內容、日期格式、數值欄位和 target 長什麼樣子。這裡顯示的是前處理前的資料；目前 TUI 會載入前 500 筆供瀏覽，資料較多時可在表格內上下左右捲動。

預期結果：

- 下方表格出現欄位 profile。
- 右側表格出現資料 preview。
- 狀態區顯示類似 `Loaded 80 rows x 5 columns.`
- 你會看到欄位：`timestamp`、`signal`、`trend`、`seasonal`、`target`。

如果這一步失敗，通常是沒有從專案根目錄啟動，請改用 `Start-LSTM-TUI.bat`。

如果要換成自己的資料，就在 `Data file path` 直接填你的檔案路徑，例如：

```text
C:\Users\you\Documents\my_series.csv
```

或使用相對於專案根目錄的路徑，例如：

```text
data\my_series.csv
```

改完後按 `Load Data File`，下方 `Column profile` 和 `Data preview` 會立刻顯示你自己的欄位與前幾列資料。下一步的 Schema Designer 會自動同步這個資料路徑，並依照欄位名稱做基本推斷；你仍然可以手動調整 time、feature、target。

### 2. Schema Designer：設定欄位

按 `2` 進入 **Schema Designer**。

使用範例資料時，保持以下值：

```text
Data file path: examples\synthetic_series.csv 的絕對路徑
Time column: timestamp
Optional group/entity column: 留空
Feature columns: signal,trend,seasonal
Target columns: target
Input window: 8
Forecast horizon: 1
```

設定項目說明：

- `Data file path`：這次 schema 對應的資料來源。通常會自動沿用 Data Lab 載入的檔案；如果手動改路徑，欄位名稱也要跟新檔案一致。
- `Time column`：時間欄位。平台會用這個欄位排序資料，確保模型看見的是時間順序，不是檔案中亂掉的列順序。常見名稱是 `date`、`time`、`timestamp`。
- `Optional group/entity column`：多條時間序列的分組欄位。例如同一份資料裡有多個商品、股票代號、設備 ID，就可以填 `symbol` 或 `machine_id`。只有一條序列時請留空。
- `Feature columns`：模型拿來當輸入的欄位，也就是「用什麼資訊去預測」。多個欄位請用英文逗號分隔，例如 `open,high,low,volume`。
- `Target columns`：模型要預測的欄位，也就是答案欄。單一目標可填 `target` 或 `close`；多目標也用英文逗號分隔。
- `Input window`：每個訓練樣本要回看幾筆歷史資料。`8` 代表用前 8 個時間點預測未來；日資料可嘗試 7、14、30，分鐘資料可能需要更長。
- `Forecast horizon`：要預測未來第幾步或幾步。`1` 是預測下一筆；如果要做更遠期預測，可以改成 3、7、12 等，但資料量和模型難度都會提高。

按：

```text
Save Schema
```

預期結果：

```text
Schema saved.
```

### 3. Preprocess Studio：前處理

按 `3` 進入 **Preprocess Studio**。

第一次使用請保持預設：

```text
Missing-value strategy: Forward/back fill
Scaler: Standard
```

設定項目說明：

- `Missing-value strategy`：缺失值處理方式。`Forward/back fill` 會先用前一筆補值，再必要時用後一筆補值，適合大多數連續時序。`Drop rows` 會刪掉有缺失值的列，資料少時要小心。`Train mean` / `Train median` 會用訓練集統計值補值。
- `Scaler`：數值縮放方式。LSTM 對數值尺度敏感，建議先用 `Standard`。`MinMax` 適合想壓到固定範圍的資料，`Robust` 對極端值比較不敏感，`None` 則完全不縮放。
- 安全限制：scaler 只會 fit training split，再套用到 validation/test/inference，避免把未來資訊偷帶進訓練流程。

按：

```text
Save Preprocessing
```

預期結果：

```text
Preprocessing saved.
```

重要設計：scaler 只會 fit training split，不會偷看 validation/test，避免資料洩漏。

### 4. Split & Backtest：切分資料

按 `4` 進入 **Split & Backtest**。

第一次使用請保持預設：

```text
Mode: Holdout
Train ratio: 0.70
Validation ratio: 0.15
Test ratio: 0.15
Rolling windows: 3
```

設定項目說明：

- `Mode`：切分模式。`Holdout` 是最直覺的一次切分，前段訓練、中段驗證、最後測試。`Rolling` 是 walk-forward validation，會做多個時間窗驗證，比較接近真實上線時一路往前預測的情境。
- `Train ratio`：用來訓練模型的前段資料比例。`0.70` 代表前 70%。
- `Validation ratio`：用來調整模型和選 checkpoint 的中段資料比例。這不是最終測試成績。
- `Test ratio`：最後保留的資料比例，用來報告最終泛化結果。平台預設不 shuffle，因為時序資料不能隨機打散。
- `Rolling windows`：只有 `Mode = Rolling` 時才重要，代表要建立幾個 walk-forward 驗證窗。

按：

```text
Save Split
```

預期結果：

```text
Split saved.
```

### 5. Model Forge：設定模型與訓練參數

按 `5` 進入 **Model Forge**。

第一次驗收建議使用：

```text
Model kind: Vanilla LSTM
Hidden size: 64
Layers: 1
Dropout: 0.0
Epochs: 2
Batch size: 32
Learning rate: 0.001
Run name: lstm_run
```

請特別把 `Epochs` 改成 `2`，這樣很快就能確認整個流程有沒有跑通。

設定項目說明：

- `Model kind`：模型架構。`Vanilla LSTM` 是單層單向模型，適合第一次跑通；`Stacked LSTM` 使用多層 LSTM；`Bidirectional LSTM` 會雙向讀序列，較適合離線建模；`Seq2Seq LSTM` 使用 encoder/decoder 結構，偏向多步預測。
- `Hidden size`：LSTM 隱藏狀態維度。越大容量越高、也越慢，資料少時太大可能過擬合。
- `Layers`：LSTM 層數。`Vanilla LSTM` 固定為單層；若要調整層數，請選 `Stacked LSTM`、`Bidirectional LSTM` 或 `Seq2Seq LSTM`。
- `Dropout`：正則化比例。單層模型會自動視為 `0.0`；多層模型可嘗試 `0.1` 到 `0.3`。
- `Epochs`：訓練輪數。驗收功能用 `2`；正式實驗可提高到 20、50 或更多，並觀察 validation loss。
- `Batch size`：每次更新模型使用多少個 window。較小省記憶體但較慢；較大較穩但可能吃更多 RAM/VRAM。
- `Learning rate`：學習率。`0.001` 是 Adam 常見起點；loss 震盪可降低，學太慢可稍微提高。
- `Run name`：實驗名稱，會出現在 `runs/<timestamp>_<run_name>/`，建議用能看懂目的的名字。

按：

```text
Save Model & Training
```

預期結果：

```text
Model and training config saved.
```

### 6. Training Monitor：開始訓練

按 `6` 進入 **Training Monitor**。

按：

```text
Start Training
```

預期結果：

- log 會開始更新。
- progress bar 會前進。
- metrics 區會看到 `train_loss`、`val_loss`。
- 訓練完成後會顯示 test RMSE。

按鈕與狀態說明：

- `Start Training`：用目前已儲存的 schema、preprocess、split、model config 開始訓練。
- `Pause Between Epochs`：要求訓練在目前 epoch 結束後暫停，適合想先看 log 或避免中途硬停。
- `Resume`：從暫停狀態繼續。
- `Stop`：要求訓練在目前 batch 後停止。已完成的 artifact 會盡量保留。
- `train_loss`：模型在訓練資料上的 loss。
- `val_loss`：模型在驗證資料上的 loss。通常比 train loss 更能反映泛化能力。

完成後，專案會產生：

```text
runs\<timestamp>_lstm_run\
```

裡面會有：

```text
manifest.json
metrics.csv
train.log
checkpoints\best.pt
checkpoints\last.pt
outputs\test_predictions.csv
reports\model_report.json
```

### 7. Evaluation Room：查看結果

按 `7` 進入 **Evaluation Room**。

按：

```text
Refresh Last Report
```

預期結果：

- 顯示 test metrics。
- 顯示 naive baseline 與 moving-average baseline。

結果項目說明：

- `MAE`：平均絕對誤差，越低越好。
- `RMSE`：平方誤差開根號，對大錯誤更敏感，越低越好。
- `MAPE`：百分比誤差，目標值接近 0 時可能不穩。
- `R2`：解釋變異比例，越高越好，但時序預測仍要搭配 baseline 看。
- `Direction accuracy`：方向預測正確率，適合關心漲跌、升降、趨勢方向的情境。
- `Naive baseline`：用最後一個值當預測。LSTM 至少應該努力打敗它。
- `Moving-average baseline`：用移動平均當預測，用來判斷模型是否真的學到超過平滑平均的訊號。

如果 LSTM 比 baseline 差，這不是 UI 錯誤，而是代表目前參數或資料不一定適合 LSTM。

### 8. Inference Console：推論

按 `8` 進入 **Inference Console**。

第一次使用時：

- `Manifest path` 留空，平台會使用剛剛訓練完成的 last run。
- `Data path` 使用預設範例資料。
- `Output CSV path` 可留空。

設定項目說明：

- `Manifest path`：已訓練 run 的 `manifest.json`。它記錄模型設定、欄位 schema、scaler、checkpoint 位置。留空時會用本次 TUI session 剛訓練完成的 run。
- `Data path`：要拿來推論的新資料。欄位必須和訓練時的 feature schema 相容，否則平台會阻止推論。
- `Output CSV path`：推論結果輸出位置。留空時會寫到該 run 的 `outputs/inference_predictions.csv`。

按：

```text
Run Inference
```

預期結果：

```text
Wrote <N> prediction rows to ...\outputs\inference_predictions.csv
```

### 9. Experiment Library：查看歷史實驗

按 `e` 進入 **Experiment Library**。

按：

```text
Refresh Experiments
```

預期結果：

- 看到剛剛產生的 run。
- 可看到 model kind、target、best epoch、val loss、test RMSE、run_dir。

表格欄位說明：

- `run_id`：實驗識別名稱。
- `model`：該 run 使用的模型架構。
- `targets`：該 run 預測的 target 欄位。
- `best_epoch`：validation 表現最佳的 epoch。
- `val_loss`：最佳 validation loss。
- `test_rmse`：測試集 RMSE。
- `run_dir`：artifact 實際保存資料夾。

### 10. Tuning Lab：調參

按 `9` 進入 **Tuning Lab**。

建議先完成前面基本訓練流程，再使用調參。

第一次可使用：

```text
Number of trials: 3
Hidden sizes: 32,64,96,128
Batch sizes: 16,32,64
Minimum layers: 1
Maximum layers: 3
Maximum dropout: 0.35
Minimum learning rate: 0.0001
Maximum learning rate: 0.005
Trial epoch cap: 12
```

設定項目說明：

- `Number of trials`：Optuna 要嘗試多少組參數。越多越可能找到好參數，但時間也越久。
- `Hidden sizes`：允許搜尋的 hidden size 候選值，例如 `32,64,96,128`。
- `Batch sizes`：允許搜尋的 batch size 候選值。
- `Minimum layers` / `Maximum layers`：LSTM 層數搜尋範圍。`Vanilla LSTM` 固定單層，因此不會使用這兩個搜尋參數。
- `Maximum dropout`：dropout 搜尋上限。單層模型會自動使用 `0.0`；非單層 trial 會在允許範圍中取值。
- `Minimum learning rate` / `Maximum learning rate`：learning rate 搜尋範圍。
- `Trial epoch cap`：每個 trial 最多跑幾個 epoch。先用較小值快速找方向，再用最佳參數做完整訓練。

按：

```text
Run Optuna Tuning
```

調參會比較花時間。每個 trial 都會產生自己的 run artifact。

## 所有可調設定完整說明

這一節不是叫你照範例填，而是說明每個可改欄位的用途、什麼時候要改、改了會影響什麼。TUI 裡已經預填範例值，是為了讓你第一次可以直接跑通；正式使用時，這些欄位本來就是讓你換成自己的資料與實驗設定。

### Data Lab 設定

| 欄位或區塊 | 是什麼 | 什麼時候要改 | 改了會怎樣 |
| --- | --- | --- | --- |
| `Data file path` | 要載入的平台資料檔路徑。 | 換成自己的 CSV、XLSX、Parquet 時要改。 | 平台會讀取新檔案，Column profile 和 Data preview 會改成新資料內容。 |
| `Load Data File` | 讀取資料並建立欄位摘要的按鈕。 | 每次改資料路徑後都要按。 | 只檢查資料，不會訓練模型，也不會覆寫原始檔。 |
| `Column profile` | 每個欄位的型別、缺失值、unique 數量、是否數值欄。 | 讀完資料後用來判斷 feature/target 怎麼選。 | 如果某欄 `numeric = no`，通常不能直接當 LSTM 數值輸入。 |
| `Data preview` | 原始資料前 500 筆預覽，可在表格內捲動。 | 想確認欄位內容、格式、target 是否合理時看這裡。 | 幫助你判斷 Schema Designer 裡要選哪些欄位；這不是完整資料清單，完整資料仍由平台讀入供後續訓練使用。 |

自己的資料路徑可以是絕對路徑，也可以是專案根目錄下的相對路徑。建議正式資料不要放進 Git；可以放在被 `.gitignore` 排除的 `data/` 目錄。

### Schema Designer 設定

| 欄位 | 是什麼 | 什麼時候要改 | 改了會怎樣 |
| --- | --- | --- | --- |
| `Data file path` | 這份 schema 對應的資料來源。 | 如果你沒有先從 Data Lab 載入，或想直接指定另一個檔案。 | 後面欄位名稱必須存在於這個檔案。 |
| `Time column` | 時間欄位，平台用它排序資料。 | 你的資料時間欄不叫 `timestamp` 時一定要改。 | 排序基準會改變；填錯會讓時序順序錯亂或直接驗證失敗。 |
| `Group/entity column` | 多條序列的分組欄，例如商品、股票代號、設備 ID。 | 同一份資料有多個 entity 時才填。 | 平台會把不同 entity 當成不同序列處理；單一序列請留空。 |
| `Feature columns` | 模型可看的輸入欄位。 | 你想改用哪些資訊預測 target 時要改。 | 增加 feature 可能提升效果，也可能增加噪音與過擬合。 |
| `Target columns` | 模型要預測的欄位。 | 你的預測目標不叫 `target` 時一定要改。 | 評估與推論輸出會針對這些 target 產生結果。 |
| `Input window` | 每個樣本回看多少筆歷史資料。 | 想讓模型看更長或更短的歷史時調整。 | 越大可捕捉長期模式，但需要更多資料、訓練更慢。 |
| `Forecast horizon` | 預測未來幾步。 | 想預測更遠的未來時調整。 | 越大任務越難，通常誤差會上升，需要更多資料與調參。 |

選 feature 時要避免把 target 的未來資訊放進去。例如要預測明天收盤價，不應該把明天才知道的欄位當作今天的 feature。平台會防止一些明顯欄位衝突，但資料語意仍需要使用者判斷。

### Preprocess Studio 設定

| 欄位 | 是什麼 | 什麼時候要改 | 改了會怎樣 |
| --- | --- | --- | --- |
| `Missing-value strategy` | 缺失值處理方式。 | 資料有空值、缺測、交易日不連續、感測器漏值時要注意。 | 不同策略會改變模型看到的資料，可能影響趨勢與波動。 |
| `Scaler` | 數值縮放方式。 | feature 或 target 尺度差很多時通常要開。 | LSTM 通常更容易訓練；scaler 只 fit train，避免資料洩漏。 |

缺失值策略建議：

- `Forward/back fill`：時序資料常用，適合短暫缺值。
- `Drop rows`：乾淨直接，但資料少時可能刪太多。
- `Train mean`：用訓練集平均補值，適合一般數值欄。
- `Train median`：對極端值較不敏感。

Scaler 建議：

- `Standard`：通用首選，讓數值接近平均 0、標準差 1。
- `MinMax`：適合需要固定範圍的資料，但容易受極端值影響。
- `Robust`：資料有極端值時可試。
- `None`：資料本來已經標準化時才考慮。

### Split & Backtest 設定

| 欄位 | 是什麼 | 什麼時候要改 | 改了會怎樣 |
| --- | --- | --- | --- |
| `Mode` | 驗證切分方式。 | 第一次用 `Holdout`；需要檢查 walk-forward 視窗時用 `Rolling`。 | 目前訓練採最後一個 rolling window，`splits.json` 會保留全部視窗描述。 |
| `Train ratio` | 訓練集比例。 | 資料很多可增加 test；資料少可能需要提高 train。 | train 太少學不好，train 太多會讓 val/test 不穩。 |
| `Validation ratio` | 驗證集比例。 | 調參、early stopping、選 checkpoint 都靠它。 | 太小會讓模型選擇不穩。 |
| `Test ratio` | 最終測試集比例。 | 想更嚴格驗收泛化能力時可提高。 | test 越大，train 可用資料越少。 |
| `Rolling windows` | Rolling 模式的 walk-forward 視窗數。 | 使用 Rolling 時調整。 | 視窗越多越完整，但訓練/驗證時間越長。 |

時序資料預設不 shuffle，這是刻意設計。隨機打散會讓模型在訓練時看到未來資料，測試成績會虛高。

### Model Forge 設定

| 欄位 | 是什麼 | 什麼時候要改 | 改了會怎樣 |
| --- | --- | --- | --- |
| `Model kind` | LSTM 架構。 | 想比較不同模型能力時改。 | 架構越複雜不一定越好，資料少時可能更差。 |
| `Hidden size` | LSTM 隱藏維度。 | 模型學不動可提高；過擬合或太慢可降低。 | 越大容量越高、越慢、越容易過擬合。 |
| `Layers` | LSTM 層數。 | 非 Vanilla 模型且資料量足夠時可提高。 | `Vanilla LSTM` 固定單層；多層通常更慢，也更需要 dropout。 |
| `Dropout` | 正則化比例。 | validation loss 比 train loss 差很多時可提高。 | 單層模型會自動使用 `0.0`；太高會欠擬合。 |
| `Epochs` | 訓練輪數。 | 驗收用 2；正式訓練看 val loss 再增加。 | 太少學不夠，太多可能過擬合。 |
| `Batch size` | 每次更新的樣本數。 | 記憶體不足時降低；訓練很慢時可嘗試提高。 | 大 batch 較穩但吃記憶體，小 batch 較吵但省資源。 |
| `Learning rate` | optimizer 更新步伐。 | loss 震盪時降低；學很慢時可稍微提高。 | 太大不收斂，太小訓練很慢。 |
| `Run name` | 實驗名稱。 | 每次做不同實驗時建議改。 | artifact folder 會用這個名字，方便之後比較。 |

模型選擇建議：

- `Vanilla LSTM`：第一個正式 baseline，後端固定建成單層單向 LSTM。
- `Stacked LSTM`：資料量足夠、單層表現不足時再試。
- `Bidirectional LSTM`：離線分析可試；若是嚴格即時預測，要小心資料語意。
- `Seq2Seq LSTM`：需要多步預測時再試，後端會建成 encoder/decoder LSTM。

### Training Monitor 設定與輸出

| 項目 | 是什麼 | 怎麼用 |
| --- | --- | --- |
| `Start Training` | 開始訓練目前設定。 | 前面 Data、Schema、Preprocess、Split、Model 都儲存後再按。 |
| `Pause Between Epochs` | 在 epoch 邊界暫停。 | 想先看 log 或暫停 CPU/GPU 負載時使用。 |
| `Resume` | 繼續暫停中的訓練。 | 暫停後按它恢復。 |
| `Stop` | 要求訓練停止。 | 會盡量在安全點停止並保留已產生 artifact。 |
| `train_loss` | 訓練資料 loss。 | 太低但 val 很高代表可能過擬合。 |
| `val_loss` | 驗證資料 loss。 | 用來判斷模型是否真的泛化。 |

訓練完成後的 run artifact 是平台最重要的產物。之後評估、推論、實驗庫都會讀取 `runs/<timestamp>_<run_name>/manifest.json` 與 checkpoint。

### Evaluation Room 指標

| 指標 | 是什麼 | 怎麼解讀 |
| --- | --- | --- |
| `MAE` | 平均絕對誤差。 | 越低越好，單位和 target 相同。 |
| `RMSE` | 平方誤差開根號。 | 越低越好，對大錯誤更敏感。 |
| `MAPE` | 百分比誤差。 | 越低越好，但 target 接近 0 時不穩。 |
| `R2` | 解釋變異比例。 | 越高越好，但要搭配 baseline 判斷。 |
| `Direction accuracy` | 方向預測正確率。 | 關心上升/下降方向時有用。 |
| `Naive baseline` | 用最後值當預測。 | LSTM 若輸它，代表模型暫時沒有帶來價值。 |
| `Moving-average baseline` | 用移動平均當預測。 | 可判斷模型是否優於簡單平滑策略。 |

### Inference Console 設定

| 欄位 | 是什麼 | 什麼時候要改 | 改了會怎樣 |
| --- | --- | --- | --- |
| `Manifest path` | 要載入的已訓練 run manifest。 | 想載入歷史模型或別次訓練結果時改。 | 平台會用該 manifest 的 schema、scaler、checkpoint 推論。 |
| `Data path` | 要拿來預測的新資料。 | 換成正式推論資料時要改。 | 新資料必須包含訓練時使用的 feature 欄位。 |
| `Output CSV path` | 預測輸出位置。 | 想把結果寫到指定檔案時改。 | 留空則寫到 run 的 `outputs/`。 |

推論前會做 schema compatibility check。如果新資料缺欄位、欄位順序或 horizon 不相容，平台會阻止推論並顯示錯誤，避免產生看似成功但其實錯誤的預測。

### Tuning Lab 設定

| 欄位 | 是什麼 | 什麼時候要改 | 改了會怎樣 |
| --- | --- | --- | --- |
| `Number of trials` | Optuna 嘗試幾組參數。 | 快速測試用 3；正式搜尋可提高。 | 越多越久，但更可能找到好組合。 |
| `Hidden sizes` | hidden size 候選值。 | 想控制模型容量搜尋範圍時改。 | 候選越多搜尋空間越大。 |
| `Batch sizes` | batch size 候選值。 | 想比較速度、穩定性、記憶體用量時改。 | 太大的值可能記憶體不足。 |
| `Minimum/Maximum layers` | LSTM 層數範圍。 | 非 Vanilla 模型想讓 Optuna 搜尋深度時改。 | Vanilla 會忽略這項；其他模型範圍越大，trial 差異越大。 |
| `Maximum dropout` | dropout 上限。 | 非單層模型過擬合時可提高搜尋上限。 | 單層 trial 會使用 0.0；太高可能讓所有 trial 欠擬合。 |
| `Minimum/Maximum learning rate` | learning rate 搜尋範圍。 | loss 不穩或太慢時調整。 | 範圍太寬會浪費 trial。 |
| `Trial epoch cap` | 每個 trial 最多訓練幾輪。 | 想快速找方向時降低；正式調參時提高。 | 太低可能低估慢熱模型。 |

## 換成自己的資料時要注意

自己的資料至少需要：

- 一個可解析成時間的欄位。
- 一個或多個數值 feature 欄位。
- 一個或多個數值 target 欄位。
- 資料列數要大於 `input_window + forecast_horizon`，而且 train/val/test 切分後每段都要有足夠資料。

欄位填寫範例：

```text
Time column: date
Feature columns: open,high,low,volume
Target columns: close
Input window: 30
Forecast horizon: 1
```

如果有多個 feature 或 target，請用英文逗號分隔，不要用中文逗號。

## 常見操作卡住點

### Save Schema 失敗

檢查：

- 欄位名稱是否完全一致。
- feature 和 target 是否重複。
- time column 是否被同時放到 feature 或 target。

### Start Training 沒反應

請確認前面每一步都已儲存：

1. Data 已 Load。
2. Schema 已 Save。
3. Preprocessing 已 Save。
4. Split 已 Save。
5. Model & Training 已 Save。

### Evaluation 沒資料

要先完成一次 training。Evaluation 讀的是 last completed run。

### Inference 失敗

通常是新資料缺少訓練時用過的 feature 欄位，或 manifest path 不正確。

## 專案功能

### 資料與 schema

- 支援 CSV、XLSX、Parquet。
- 自動欄位 profile。
- 明確分離 feature columns 與 target columns。
- 支援 optional group/entity column。
- 支援 input window 與 forecast horizon。
- 不執行資料檔中的任何程式碼。

### 前處理

- 缺失值策略：drop、forward/back fill、train mean、train median。
- Scaler：none、standard、minmax、robust。
- Scaler 以 JSON 形式保存，不用 pickle。
- Scaler 僅 fit train split，避免 validation/test leakage。

### Split / validation

- Holdout split。
- Rolling / walk-forward split definition。
- 時序排序。
- 不 shuffle。
- Validation/test windows 不跨 split 邊界。

### 模型

- Naive last-value baseline。
- Moving-average baseline。
- Vanilla LSTM。
- Stacked LSTM。
- Bidirectional LSTM。
- Seq2Seq-style multi-step LSTM。

### 訓練

- PyTorch `batch_first=True` LSTM。
- CPU / CUDA auto-detect。
- 即時 training event stream。
- Stop after current batch。
- Pause between epochs。
- Resume from checkpoint 基礎支援。
- Best / last checkpoint。
- `metrics.csv` 與 `train.log`。

### 評估

- MAE。
- RMSE。
- MAPE。
- R2。
- Direction accuracy。
- Baseline comparison。
- Test predictions CSV。

### 推論

- Manifest-based model loading。
- Schema compatibility check。
- JSON scaler restore。
- Batch prediction CSV export。

### 調參

- Optuna SQLite storage。
- 可恢復 study。
- Median / Hyperband / no pruner。
- 可調 hidden size、layers、dropout、learning rate、batch size、trial epoch cap。
- 每個 trial 都保存獨立 manifest 與 artifacts。

## Artifact 結構

每次訓練會產生：

```text
runs/<timestamp>_<run_name>/
  manifest.json
  config.yaml
  schema.json
  preprocessing.json
  splits.json
  split_config.json
  scaler.json
  metrics.csv
  train.log
  checkpoints/
    best.pt
    last.pt
  outputs/
    test_predictions.csv
    inference_predictions.csv
  reports/
    model_report.json
```

`manifest.json` 是模型載入與推論的主要依據，包含：

- 原始資料 hash。
- 欄位 schema。
- preprocessing config。
- split config。
- model config。
- training config。
- package versions。
- checkpoint path。
- validation/test metrics。
- baseline metrics。

## 專案架構

```text
src/lstm_tui/
  app.py                  # Textual app entry
  types.py                # Pydantic config / manifest / event types
  tui/                    # Screens, state, ASCII logo widgets
  data/                   # Loaders, preprocessing, splits, windowing
  models/                 # LSTM and baselines
  training/               # Trainer, metrics, checkpoints
  inference/              # Manifest-based prediction
  tuning/                 # Optuna tuning workflow
  storage/                # Artifacts and experiment index
  utils/                  # Device and seed helpers
```

## 開發與測試

建立開發環境：

```powershell
.\bootstrap.ps1
```

執行完整檢查：

```powershell
.\scripts\verify.ps1
```

單獨執行：

```powershell
.\.venv\Scripts\python -m ruff check .
.\.venv\Scripts\python -m mypy src
.\.venv\Scripts\python -m pytest -q
```

## Git / 隱私 / 安全策略

以下內容預設不納入 Git：

- `.venv/`
- `data/`
- `runs/`
- `models/`
- `logs/`
- `.env`
- cache / pycache / test cache
- SQLite experiment index

原因：

- `runs/` 可能包含本機路徑、模型權重、metrics、prediction output。
- `data/` 可能包含使用者資料。
- `.env` 可能包含 token 或密鑰。

模型 checkpoint 使用 PyTorch `state_dict` 保存；scaler 使用 JSON 保存，避免不必要的 pickle 載入風險。

## 目前驗收狀態

本機已驗收：

- Bootstrap runtime-only 路徑成功。
- `ruff check .` 通過。
- `mypy src` 通過。
- `pytest -q` 通過。
- Textual TUI pilot smoke 通過。
- CPU holdout 訓練 smoke 通過。
- CPU rolling split 訓練 smoke 通過。
- Inference 與 Optuna tuning 測試通過。

## 常見問題

### clone 後會不會自動安裝？

不會，也不應該。Git clone 後自動執行安裝腳本有資安風險。正確做法是由使用者明確執行：

```powershell
.\bootstrap.ps1
```

### 沒有 Python 3.12 怎麼辦？

先安裝 Python 3.12，再執行 bootstrap。腳本會檢查版本，不會默默使用 Python 3.13。

### 可以只啟動不手動 bootstrap 嗎？

可以。執行：

```powershell
.\run.ps1
```

如果 `.venv` 或 launcher 不存在，`run.ps1` 會自動先跑 runtime-only bootstrap。
