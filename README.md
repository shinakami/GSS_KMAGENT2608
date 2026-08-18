# BDBU 知識庫內容助理

以 Python 與 Streamlit 製作的知識庫內容產製介面，透過 OpenAI 相容 API 連線。

## 功能

- BDBU Agent 工作台：建立 2～8 步任務計畫，逐步執行並保存狀態與成果
- Agent 工作區：上傳、瀏覽、編輯與下載檔案，所有操作限制在 `agent_workspace`
- Python 執行區：以 `agent_workspace` 為工作目錄，由使用者檢查並手動執行，提供 60 秒逾時保護（非作業系統沙箱）
- 可選擇「工作區限制」或「完整存取」；完整存取需再次確認，對話中的外部讀寫、Python、PowerShell 與 Computer Use 還會逐次要求允許
- 一般聊天與知識庫內容產製同樣支援完整存取：可讀取本機完整路徑附件，並把確認執行的 PowerShell 結果加入對話
- 高保真文件工具鏈：DOCX／PPTX／XLSX 使用 OOXML 原位替換，PDF 支援表單欄位填寫，並在工具可用時渲染逐頁 QA 預覽
- 一般聊天與知識庫產製在附件包含 DOCX 範本且要求 Word 時，會自動改用範本原位套版，不再從空白文件重建
- 可在「一般聊天」與「知識庫內容產製」兩種模式間切換，兩者分別保存對話紀錄
- 兩種模式皆可自動收集搜尋引擎可取得的公開網路來源；來源目錄不設人工總筆數上限，每輪只把最相關全文送入模型
- 一般聊天可直接附加文字、圖片及文件；使用者若要求檔案，系統會依敘述自動判斷格式並提供下載
- 模型會直接撰寫成品內容，由應用程式負責轉檔；不再錯誤宣稱無法提供 DOCX 等檔案
- 支援一次產生多份獨立檔案，並分別顯示檔名與下載按鈕
- 上傳並永久保存在本機的知識庫檔案
- 每次任務可另外上傳附件並描述輸出格式、語氣與限制
- 知識庫使用 SQLite FTS5＋向量混合索引，只重新解析新增或已變更文件；每個片段都有永久 `K` 引用編號，產製後提供逐段引用與章節覆蓋報告
- Word 範本會建立永久章節、表格與欄位 ID，並區分一般資料表與鍵值表單，正文不會再誤寫入表格儲存格
- 文件產製可選「完整內容優先／版面優先／摘要優先」；Windows 優先使用 Microsoft Word 原生渲染，其他平台使用 LibreOffice 後備
- Word 圖片附件支援章節定位、圖說與交互參照；既有目錄、圖片及版面設定會保留，開啟或轉檔時更新 Word 欄位
- 支援 PDF、DOCX、XLSX、CSV、TXT、Markdown 與 JSON
- 應用程式不設定輸出 Tokens 上限，由模型服務依其上下文與伺服器限制決定
- 可分別調整回覆速度（快速／平衡／完整）與推理程度（低／中／高）；不支援原生推理參數的模型會自動相容降級
- 全程只使用一條背景保活執行緒，每 10 分鐘只暖機目前選用的模型
- 同一模型的生成任務依序排隊，任務進度寫入 SQLite；應用重啟後會明確標記中斷
- 下載產物獨立儲存於 `.bdbu_data/artifacts`，聊天 JSON 只保留檔案路徑、大小與 SHA-256
- 可依任務自動交付 DOCX、PDF、XLSX、PPTX、HTML、Markdown、TXT、CSV、JSON、PNG 或 ZIP

> Gemma 為文字模型，PNG 功能會把產出排版為文字圖卡；照片與插畫生成需另接影像模型。

## 啟動方式

直接雙擊 `啟動聊天介面.bat`。第一次執行會建立 `.venv` 並安裝必要套件，完成後瀏覽器會自動開啟。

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
