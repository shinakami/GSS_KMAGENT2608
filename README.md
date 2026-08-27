# BDBU 知識庫內容助理

以 Python 與 Streamlit 製作的知識庫內容產製介面，透過 OpenAI 相容 API 連線。

## 功能

- BDBU Agent 工作台：建立 2～8 步任務計畫，逐步執行並保存狀態與成果
- Agent 工作區：上傳、瀏覽、編輯與下載檔案，所有操作限制在 `agent_workspace`
- Python 執行區：以 `agent_workspace` 為工作目錄，由使用者檢查並手動執行，提供 60 秒逾時保護（非作業系統沙箱）
- 可選擇「工作區限制」或「完整存取」；完整存取需再次確認，對話中的外部讀寫、Python、PowerShell 與 Computer Use 還會逐次要求允許
- 一般聊天不啟用 Agent 工具調度或 Computer Use；完整存取與程式執行集中於自訂 Agent 任務
- 高保真文件工具鏈：DOCX／PPTX／XLSX 使用 OOXML 原位替換，PDF 支援表單欄位填寫，並在工具可用時渲染逐頁 QA 預覽
- 一般聊天與知識庫產製在附件包含 DOCX 範本且要求 Word 時，會自動改用範本原位套版，不再從空白文件重建
- 可在「一般聊天」與「知識庫內容產製」兩種模式間切換，兩者分別保存對話紀錄
- 兩種模式皆可自動收集搜尋引擎可取得的公開網路來源；來源目錄不設人工總筆數上限，每輪只把最相關全文送入模型
- 一般聊天可直接附加文字、圖片及文件；使用者若要求檔案，系統會依敘述自動判斷格式並提供下載
- 模型會直接撰寫成品內容，由應用程式負責轉檔；不再錯誤宣稱無法提供 DOCX 等檔案
- 支援一次產生多份獨立檔案，並分別顯示檔名與下載按鈕
- 上傳並永久保存在本機的知識庫檔案
- 每次任務可另外上傳附件並描述輸出格式、語氣與限制
- 知識庫使用 SQLite FTS5＋向量混合索引，只重新解析新增或已變更文件；沒有 Embedding 時仍會對每一章執行多查詢、精確詞加權、來源去重、低信心補查及動態片段額度
- 每個片段都有內部永久 `K` 引用編號；編號供逐段知識稽核使用，寫入 Word／PDF 前會移除，產製畫面另提供章節—來源對照表
- Word 範本會建立永久章節、表格與欄位 ID，並區分一般資料表與鍵值表單，正文不會再誤寫入表格儲存格
- 使用者送出後會先建立可取消的背景任務；附件解析、OCR、知識索引、Embedding、範本編譯與渲染 QA 都不再阻塞 Streamlit 介面
- Word 範本在背景呼叫模型前執行相容性預檢並顯示永久章節定位預覽；長文件會依章節複雜度自適應合併批次，表格密集章節維持單獨生成
- 文件模型輸出採 JSON Schema `DocumentIR`；模型只負責內容，程式負責永久 section／table／block ID，Word 寫入不再重新解析模型的 SECTION 標記
- 每章各自保存 checkpoint；批次中只有缺漏章節會被局部重試，其他成功章節不會重做
- 進度顯示實際完成章節數、模型批次數、必要修復次數及以近期中位數估算的剩餘時間
- 文件 QA 同時分為知識檢索、內容生成、文件寫入及渲染排版四階段，以及「阻斷／可修復／警告」三級；未完成章節、必填空表、錯章、缺漏、永久定位失效及新增跑版一律阻斷正式 DOCX／PDF 下載，任務檢查點仍會保留供局部續跑
- Word 完整性採 `DocumentIR → OOXML → section/block manifest` round-trip QA，不再只用模型文字與整份文件做模糊字串比對
- 知識 QA 先以本機詞彙重疊建立內部推定支持；未引用或弱支持預設只警告，只有無效引用或核心內容完全無依據才呼叫模型修復，且每份文件最多修復 2～8 章
- 範本套版、二進位產物或渲染工具發生可恢復錯誤時會保留完整 UTF-8 文字候選；若原要求必須沿用範本，系統不會把版面不同的標準 Word／PDF 偽裝成正式成果
- Word 表格會驗證必填列、非空白儲存格及寫入前後差異；新增／變更表格超出版心時會依頁面可用寬度縮放，既有範本差異只在產製後惡化時才列為阻斷
- 新增正文只繼承安全的本地正文樣式，不複製大型置中標題、分頁控制或展示用粗體；Word 原生渲染 QA 另檢查異常字級、長文置中、頁數暴增與內部 `K` 引用碼
- 文件產製可選「完整內容優先／版面優先／摘要優先」；Windows 優先使用 Microsoft Word 原生渲染，其他平台使用 LibreOffice 後備
- Word 圖片附件支援章節定位、圖說與交互參照；既有目錄、圖片及版面設定會保留，開啟或轉檔時更新 Word 欄位
- 支援 PDF、DOCX、XLSX、CSV、TXT、Markdown 與 JSON
- 應用程式不設定輸出 Tokens 上限，由模型服務依其上下文與伺服器限制決定
- Context Budgeter 會依各模型的 context window、文件輸出預留、結構協定與安全餘量動態計算輸入預算；只壓縮輸入，不設定使用者輸出的 `max_tokens`
- 可分別調整回覆速度（快速／平衡／完整）與推理程度（低／中／高）；不支援原生推理參數的模型會自動相容降級
- 全程只使用一條背景保活執行緒，每 10 分鐘只暖機目前選用的模型
- 同一模型服務端點使用 SQLite 跨程序優先佇列；應用重啟後會自動重提任務並從最後的文件檢查點續跑
- 暫時性連線與伺服器錯誤會自動重試；模型不可用時可依 `LOCAL_LLM_MODELS` 切換備援模型
- 未設定 `LOCAL_EMBEDDING_MODEL` 時使用 FTS5＋offline-hash；設定後使用共用 EmbeddingService、SQLite 永久快取、批次查詢向量化與增量索引，並顯示向量覆蓋率及錯誤備援
- 目前資料量低於 `LOCAL_VECTOR_ANN_THRESHOLD` 時使用精確 cosine；達門檻後介面會提示升級 sqlite-vec／FAISS 等 ANN 後端，避免小型知識庫過早增加部署複雜度
- 模型選單提供「自動（任務路由）」；完成三模型基準後，會依延遲、JSON 遵循率與品質為聊天或文件任務選擇模型，手動指定模型時絕不覆寫
- 「模型重新排序知識候選」預設關閉；需要時可用現有聊天模型重排 FTS5 候選，不必等待 Embedding Model，但會增加模型呼叫時間
- 下載產物獨立儲存於 `.bdbu_data/artifacts`，聊天 JSON 只保留檔案路徑、大小與 SHA-256
- 可依任務自動交付 DOCX、PDF、XLSX、PPTX、HTML、Markdown、TXT、CSV、JSON、PNG 或 ZIP

> Gemma 為文字模型，PNG 功能會把產出排版為文字圖卡；照片與插畫生成需另接影像模型。

## 快速開始

### 1. 準備環境

- 安裝 Python 3.10 以上版本，安裝時勾選「Add Python to PATH」。
- 確認目前電腦能連線到公司提供的 OpenAI 相容模型端點。
- Windows 的高保真 Word／PDF 轉換建議安裝 Microsoft Word；macOS 則建議安裝 LibreOffice 與 Poppler。

### 2. 建立連線設定

在專案資料夾開啟 PowerShell，從範例建立 `.env`：

```powershell
Copy-Item .env.example .env
notepad .env
```

至少填入以下項目：

```dotenv
LOCAL_LLM_BASE_URL=https://模型伺服器位址/v1
LOCAL_LLM_MODEL=gemma-4-31b
LOCAL_LLM_MODELS=gemma-4-31b,gemma-4-26b-a4b,gpt-oss-20b
LOCAL_LLM_API_KEY=請填入自己的金鑰
```

`LOCAL_EMBEDDING_MODEL`、`LOCAL_EMBEDDING_BASE_URL` 與 `LOCAL_EMBEDDING_API_KEY` 為選填。未設定時，一般聊天不受影響，知識庫仍可使用 FTS5 與離線向量搜尋；設定後可使用真正的語意 Embedding 檢索。請勿把 `.env` 或 API Key 傳給他人或提交到版本控制。

### 3. 啟動 Windows 版本

直接雙擊 `啟動聊天介面.bat`。第一次啟動會自動建立 `.venv` 並安裝套件，因此會比後續啟動久。瀏覽器未自動開啟時，請前往：

```text
http://localhost:8501
```

也可以在 PowerShell 執行：

```powershell
.\啟動聊天介面.bat
```

### 4. 選擇功能

- **一般聊天**：直接問答、上傳附件或要求產出檔案；不使用 Agent 工具、Computer Use 或 Embedding Model。
- **知識庫內容產製**：先上傳知識庫文件並完成索引，再描述要產生的內容、格式與範本；此區可使用 Embedding Model。
- **自訂 Agent**：建立可保存的多步驟任務，依授權範圍使用工作區檔案、程式執行、網路與 Computer Use。

第一次做知識庫產製時，建議依序：上傳知識文件、等待索引完成、確認向量狀態、上傳輸出範本、送出產製要求，最後查看 QA 結果再下載文件。新增或變更知識文件後，需重新整理／重建索引，新的內容才會進入檢索範圍。

### 5. 停止與再次啟動

關閉啟動視窗，或在該視窗按 `Ctrl+C` 即可停止服務。之後再次執行啟動檔，既有聊天、知識庫、任務與可續跑的文件檢查點仍會保留在本機 `.bdbu_data`。

## 其他啟動方式

應用固定使用 `8501` 埠；若已在執行，第二次啟動不會另開 `8502/8503` 實例。

### macOS

首次使用請在「終端機」執行：

```bash
chmod +x 啟動聊天介面.command 啟動聊天介面.sh
./啟動聊天介面.command
```

設定執行權限後，也可以在 Finder 直接雙擊 `啟動聊天介面.command`。

若要在 macOS 使用 Office 文件預覽功能，另請安裝 LibreOffice 與 Poppler：

```bash
brew install --cask libreoffice
brew install poppler
```

也可在 PowerShell 手動執行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## 設定

連線設定存放於 `.env`。此檔已列入 `.gitignore`，請勿分享或提交至版本控制。

`LOCAL_LLM_TIMEOUT` 是單次模型請求的總等待上限，預設 `1800`（30 分鐘），不會限制 Tokens。應用另有最長 180 秒的首字與串流停滾偵測，避免無輸出連線長時間假死。

介面會從 `/v1/models` 自動取得模型清單，並可在左側自由切換。`LOCAL_LLM_MODEL` 是預設模型；`LOCAL_LLM_MODELS` 是模型清單查詢失敗時的備援清單。

### 三模型基準測試

在專案目錄執行下列命令，結果會保存到 `.bdbu_data/model_benchmarks.json`，供「自動（任務路由）」使用：

```powershell
.\.venv\Scripts\python.exe tests\benchmark_models.py
```

基準會測量三個模型的中位延遲、繁體中文指令遵循、JSON Schema 輸出成功率與基本品質；不會把 API Key 寫入結果。
