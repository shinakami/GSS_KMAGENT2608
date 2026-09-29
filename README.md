# BDBU 知識庫內容助理

以 Python 與 Streamlit 製作的知識庫內容產製介面，透過 OpenAI 相容 API 連線。

## 功能

- BDBU 自訂 Agent：依需求載入內建 Skill，保存執行計畫、工具結果與安全檢查點；複雜任務可建立 1～12 步的依賴計畫。舊 `agent_workbench.py` 的手動計畫頁不是目前主入口。
- Skill／Planner／Tool／MCP 的操作方式、權限與限制：[Agent 執行架構](docs/AGENT_RUNTIME.md)。MCP 預設停用，僅支援明確設定且逐次核准的 stdio 伺服器。
- Skill 已改為 `skills/manifest.json`＋各技能 `SKILL.md`／繁中說明／evals 的檔案式結構，詳見 [Skill 規劃與維護](skills/README.zh-TW.md)。目前為待評估草稿，不代表已完成模型 A/B 或人工驗收。
- Agent 工作區：上傳、瀏覽、編輯與下載檔案，所有操作限制在 `agent_workspace`
- Python 執行區：以 `agent_workspace` 為工作目錄，由使用者檢查並手動執行，提供 60 秒逾時保護（非作業系統沙箱）
- 可選擇「工作區限制」或「完整存取」；完整存取需再次確認，對話中的外部讀寫、Python、PowerShell 與 Computer Use 還會逐次顯示實際命令／程式碼並要求允許；子程序只取得允許清單環境變數，不會繼承模型 API 金鑰
- 一般聊天不啟用 Agent 工具調度或 Computer Use；完整存取與程式執行集中於自訂 Agent 任務
- 文件工具鏈：DOCX／由 DOCX 轉出的 PDF 支援範本定位、原位寫入與逐頁 QA；一般 PPTX／XLSX 可產生結構化成品，但尚不承諾任意既有範本的像素級還原
- 一般聊天與知識庫產製只會將使用者明確指定的 DOCX 當作輸出範本；其他 DOCX 只是參考資料，不會被誤套版
- 可在「一般聊天」與「知識庫內容產製」兩種模式間切換，兩者分別保存對話紀錄
- 一般聊天、知識內容產製與自訂 Agent 都會延續同一對話的歷史；不再依回答速度只截取最近幾則訊息。超長文件回答會保留原文於聊天紀錄，送模時則依目前追問建立相關段落摘錄，再由 Context Budgeter 做最後的模型上下文保護。不同聊天仍彼此隔離，不會未經使用者選擇互相帶入內容
- 兩種模式皆可自動收集搜尋引擎可取得的公開網路候選；永久來源目錄可持續累積，但單次查詢、全文抓取與送入模型的證據仍受執行時間及 context window 預算限制。原文保存後再分段，以永久 SQLite FTS5 BM25 與 Embedding 排序、RRF 融合；只有通過安全、日期、絕對相關性及來源品質門檻的證據才取得永久引用編號
- 一般聊天開啟網路時也會自動展開官方、最新、研究及反向查證查詢；台股即時題會優先讀取證交所與櫃買中心官方資料介面，並記錄時效與跨來源矛盾
- 來源品質分為權威性、時效性、原始性、內容品質與交叉印證；回答完成後以語意相似、具體數據與否定矛盾進行主張—證據驗證，未通過時先補查、再修復，最後移除仍無支持的已引用主張
- 引用 QA 會繼承標題與父層條列的明確來源範圍；若後處理將使已驗證正文保留率低於 80%，明確矛盾的主張仍會移除，其餘證據不足的初稿則放入「待驗證」區，不再靜默縮減回答
- 公開網頁支援 HTML 表格保留、PDF 表格擷取及掃描頁 OCR；靜態 HTML 不足時可透過本機 Chrome／Edge 進行 JavaScript 渲染，所有子請求仍套用公開網址安全檢查
- 一般聊天可直接附加文字、圖片及文件；使用者若要求檔案，系統會依敘述自動判斷格式並提供下載
- 模型會直接撰寫成品內容，由應用程式負責轉檔；不再錯誤宣稱無法提供 DOCX 等檔案
- 支援一次產生多份獨立檔案，並分別顯示檔名與下載按鈕
- 上傳並永久保存在本機的知識庫檔案
- 每次任務可另外上傳附件並描述輸出格式、語氣與限制
- 知識庫使用 SQLite FTS5＋向量混合索引，只重新解析新增或已變更文件；沒有 Embedding 時仍會對每一章執行多查詢、精確詞加權、來源去重、低信心補查及動態片段額度
- LlamaIndex 導入於檢索層：以繁體中文雙字詞節點建立 BM25，再與現有 FTS5＋向量結果做 RRF fusion；SQLite、Embedding 快取與永久 `K` ID 仍是唯一事實來源
- 預設 `off` 只執行原生 FTS5＋向量檢索，避免每次查詢雙跑；需比對基準時才選 `shadow`，確認品質後可改為 `hybrid`
- 知識庫側邊欄可直接切換原生／比較觀察／LlamaIndex 混合模式，並顯示原生與 BM25 耗時、前 K 重疊率、結果變更率、來源覆蓋及索引快取狀態
- 每個片段都有內部永久 `K` 引用編號；編號以來源 UUID、內容版本與結構位置產生，檔案改名不會變號，內容改版會建立新號。編號僅供稽核，寫入 Word／PDF 前會移除
- 每個聊天的網頁來源都有永久 `S` 編號與不可變的內容版本；畫面會顯示 `vN`、全文快照是否完整，並可根據當時快照追溯引用
- Word 範本會建立永久章節、表格與欄位 ID，並區分一般資料表與鍵值表單，正文不會再誤寫入表格儲存格
- 使用者送出後會先建立可取消的背景任務；附件解析、OCR、知識索引、Embedding、範本編譯與渲染 QA 都不再阻塞 Streamlit 介面
- Word 範本在背景呼叫模型前執行相容性預檢並顯示永久章節定位預覽；長文件會依章節複雜度自適應合併批次，表格密集章節維持單獨生成
- 正式文件可採兩階段模型分工：內容草稿與 `SectionIR` 結構化會依階段能力、基準測試與管理者 override 分別路由；Python 再正規化、補上永久 ID，並以完整 Draft 2020-12 `DocumentIR` Schema 驗證後才寫檔
- `SectionIR` 傳輸 Schema 刻意避免地端 gateway 常不相容的 `oneOf`、`prefixItems` 與 `uniqueItems`；常見的 `content/text`、`fields/headers` 偏差只會在本地依唯一範本契約修復，不會猜造缺少的正文或表格資料
- 每章各自保存 checkpoint；checkpoint 與不可變 JobSpec 的模型、範本、知識版本及協定綁定，舊版或驗證失敗的結果只能修復、不會當成成功章節複用
- 多範本與多檔案各自是獨立子任務；單一範本章節或單一產物 QA 失敗時，其他已驗證交付物仍會保留，失敗對象會列入可修復警告與斷點續跑
- 進度顯示實際完成章節數、模型批次數、必要修復次數及以近期中位數估算的剩餘時間
- 文件 QA 同時分為知識檢索、內容生成、文件寫入及渲染排版四階段，以及「阻斷／可修復／警告」三級；DocumentIR 結構有效性與知識引用警告分開判斷，未完成章節、必填空表、錯章、缺漏、永久定位失效及新增跑版才會阻斷正式 DOCX／PDF 下載，任務檢查點仍會保留供局部續跑
- 多章模型回覆會逐章驗證；有效章節立即保留，只有不合約的章節進入定點修復。系統也會先重新解析舊的原始回覆，若新版契約修復器已可安全復原，就不再呼叫模型
- 表格中的 `TBD`、`TODO`、`未定義`、`待填入` 等內容不視為完成資料；選填欄位會清空，必填但來源未提供時會明確標示資料缺口，不會捏造內容，也不會讓佔位字樣進入正式文件
- 相同資料重複寫入表格屬於可驗證的冪等成功，不再被誤判成未寫入；空白非必填表格只列診斷，真正的必填缺漏或 round-trip 不一致才阻斷正式 PDF
- 高 context 模型會自動合併更多相鄰章節以減少呼叫次數；每章同時帶有軟性版面預算，本機編譯只合併段落間距而不刪除文字，跨頁資料表會重複顯示表頭
- 有無 Word 範本都使用同一套知識涵蓋閘門：缺章、無證據、無效知識 ID 或事實矛盾會阻斷正式 DOCX／PDF；只有可由知識候選推定支持但未直接標註的內容會列為可修復抽查
- Word 完整性採 `DocumentIR → OOXML → section/block manifest` round-trip QA，不再只用模型文字與整份文件做模糊字串比對
- 知識 QA 以每章 evidence pack 進行對齊；模型產生但未實際送入該章的 `K` 引用會移除。只有單一證據具有高文字重疊、明顯領先其他候選且完整支持數字、日期及系統代碼時，才會在內部補上可稽核來源；模糊或弱支持仍進入待審或局部修復
- 範本套版、二進位產物或渲染工具發生可恢復錯誤時會保留完整 UTF-8 文字候選；若原要求必須沿用範本，系統不會把版面不同的標準 Word／PDF 偽裝成正式成果
- Word 表格會驗證必填列、非空白儲存格及寫入前後差異；新增／變更表格超出版心時會依頁面可用寬度縮放，既有範本差異只在產製後惡化時才列為阻斷
- 新增正文只繼承安全的本地正文樣式，不複製大型置中標題、分頁控制或展示用粗體；Word 原生渲染 QA 另檢查異常字級、長文置中、頁數暴增與內部 `K` 引用碼。已知的華康隸書／楷書缺字型會在範本編譯副本中明確替換為本機可用字型，原始上傳檔不會被修改
- DOCX 轉 PDF 若文字抽取器因窄欄或文字方塊順序而漏讀，只有在來源 DOCX 結構、內容、表格儲存格、Office 轉檔紀錄、PDF 渲染及全部頁面像素血緣都通過時，才以 `pass_by_rendered_lineage` 正式交付；任一真實轉檔或像素差異仍會阻斷
- 文件產製可選「完整內容優先／版面優先／摘要優先」；Windows 優先使用 Microsoft Word 原生渲染，其他平台使用 LibreOffice 後備
- Word 圖片附件支援章節定位、圖說與交互參照；既有目錄、圖片及版面設定會保留，開啟或轉檔時更新 Word 欄位
- 支援 PDF、DOCX、XLSX、CSV、TXT、Markdown 與 JSON
- 應用程式不設定輸出 Tokens 上限，由模型服務依其上下文與伺服器限制決定
- 串流會記錄服務端 `finish_reason`；遇到 `length`，或服務端誤報 `stop` 但回答仍停在空標題、空表格、懸空清單或未關閉區塊時，會從中斷處自動接續（預設最多 3 次）。畫面將「模型傳輸」與「交付後處理」分開顯示，`stop` 不再被誤解為內容未經 QA 修改
- 網路回答的數字與日期會先正規化，並允許可從來源數值直接驗算的差額；引用 QA 會保留同一行內已受支持的句子，不再因單句問題刪掉整段
- 網路回答會提供可公開稽核的「證據與推論摘要」，說明關鍵事實、必要比較／計算與結論關係；不顯示模型私密思考鏈
- 回答長度（快速／平衡／完整）與研究模式（自動／快速查詢／深度研究）已分離；只有深度研究需通過結論、關鍵證據、分析與推論、限制與後續觀察的涵蓋 QA
- Context Budgeter 會依各模型的 context window、文件輸出預留、結構協定與安全餘量動態計算輸入預算；只壓縮輸入，不設定使用者輸出的 `max_tokens`
- 可分別調整回覆速度（快速／平衡／完整）與推理程度（低／中／高）；不支援原生推理參數的模型會自動相容降級
- 全程只使用一條背景保活執行緒，每 10 分鐘只暖機目前選用的模型
- 同一模型端點共用單一 SQLite 跨程序優先佇列與 1–8 個全域服務槽；LLM 與 Embedding 保留不同優先級，但不會分裂成可超載同一 GPU 的假佇列，並支援等待 aging、遺失 ticket 重建與立即取消
- 佇列等待與模型首字逾時分開計算；畫面顯示的是「等待本機模型執行槽」，不是遠端 GPU 使用率。短暫占槽不顯示忙碌，完成後記錄實際排隊秒數；等待中的文件任務會逐步提高排程優先權
- 所有 SQLite 短連線都在交易後明確關閉，避免 Windows 檔案 handle 殘留造成索引、暫存檔或檢查點無法替換
- 暫時性連線與伺服器錯誤會自動重試；模型不可用時可依 `LOCAL_LLM_MODELS` 切換備援模型
- 未設定 `LOCAL_EMBEDDING_MODEL` 時使用 FTS5＋offline-hash；設定後使用共用 EmbeddingService、SQLite 永久快取、批次查詢向量化與增量索引，並顯示向量覆蓋率及錯誤備援
- 目前資料量低於 `LOCAL_VECTOR_ANN_THRESHOLD` 時使用精確 cosine；達門檻後介面會提示升級 sqlite-vec／FAISS 等 ANN 後端，避免小型知識庫過早增加部署複雜度
- 預設模型選單為「自動（任務路由）」；文件 `DocumentIR` 結構固定交由 `gpt-oss-20b`，其他聊天與研究任務再依延遲、品質與遵循率路由；手動指定仍是最高優先
- 「模型重新排序知識候選」預設關閉；需要時可用現有聊天模型重排 FTS5 候選，不必等待 Embedding Model，但會增加模型呼叫時間
- 下載產物獨立儲存於 `.bdbu_data/artifacts`，聊天 JSON 只保留檔案路徑、大小與 SHA-256
- 產物只在點擊「準備下載」後才讀入，瀏覽器同時最多暫存一份並會自動過期；附件亦有整批大小與擷取文字預算，超限時會在生成前明確停止而不會靜默遺漏。限制可由 `.env.example` 中的 `BDBU_ARTIFACT_DOWNLOAD_CACHE_SECONDS`、`BDBU_MAX_TOTAL_ATTACHMENT_BYTES` 與 `BDBU_MAX_EXTRACTED_TEXT_CHARS` 調整
- 無範本 Word／PDF 會套用 BDBU 正式文件預設值，包括繁體中文字型、A4 邊界、標題層級、表格表頭、頁碼與文件中繼資料；要求與既有附件同版時仍必須把該 DOCX 明確指定為「輸出範本」
- Python／PowerShell 子程序只繼承允許的系統環境變數；API Key、Token、Password 與 Secret 不會傳入 Agent 程式執行環境。完整存取中的寫檔、程式、PowerShell 與 Computer Use 都會顯示實際操作內容並逐次核准
- 可依任務自動交付 DOCX、PDF、XLSX、PPTX、HTML、Markdown、TXT、CSV、JSON、PNG 或 ZIP

> Gemma 為文字模型，PNG 功能會把產出排版為文字圖卡；照片與插畫生成需另接影像模型。

## 功能支援矩陣

| 能力 | 支援程度 | 說明 |
|---|---|---|
| 一般聊天與附件問答 | 正式 | 不啟用 Agent／Computer Use；開啟網路研究時可使用網頁 Embedding 排序 |
| 知識庫 FTS5／Embedding | 正式 | 未設定 Embedding 時安全降級為 FTS5＋offline-hash |
| DOCX 範本與 DOCX→PDF | 正式但需 QA | Windows 以 Word 為主、macOS 以 LibreOffice 為主；跨平台不保證像素完全一致 |
| 一般 PPTX／XLSX 產生 | 基礎 | 支援內容輸出與結構 QA，任意既有範本原位還原仍屬實驗能力 |
| 掃描 PDF OCR | 選配 | 需 Tesseract、繁中／英文語言包與 Poppler |
| 自訂 Agent 完整存取 | 高風險選配 | 每次核准；程序隔離不等於作業系統沙箱 |
| Computer Use | 實驗 | 截圖會送往設定的模型服務端，不處理密碼、付款與權限確認 |

## 快速開始

### 1. 準備環境

- 安裝 Python 3.11～3.13，安裝時勾選「Add Python to PATH」。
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
BDBU_DOCUMENT_STRUCTURE_REPAIR_ATTEMPTS=2
BDBU_DOCUMENT_MAX_BATCH_SECTIONS=6
BDBU_DOCUMENT_BATCH_COMPLEXITY=18
```

`LOCAL_EMBEDDING_MODEL`、`LOCAL_EMBEDDING_BASE_URL` 與 `LOCAL_EMBEDDING_API_KEY` 為選填。未設定時，一般聊天不受影響，知識庫仍可使用 FTS5 與離線向量搜尋；設定後可使用真正的語意 Embedding 檢索。請勿把 `.env` 或 API Key 傳給他人或提交到版本控制。

`BDBU_DOCUMENT_STRUCTURE_REPAIR_ATTEMPTS` 是結構契約的局部修復次數，預設為 `2`。它只重試失敗章節，不會重新生成已通過的整份文件；設為 `0` 可停用額外修復。

`BDBU_DOCUMENT_MAX_BATCH_SECTIONS` 與 `BDBU_DOCUMENT_BATCH_COMPLEXITY` 控制長文件的安全批次上限。65,536-token 模型預設採 `6`／`18`；系統仍會依表格與欄位複雜度拆批，失敗章節也會單獨重試。

網頁全文證據檢索會自動套用，不受 `LOCAL_LLAMA_INDEX_MODE` 影響。未設定 Embedding Model 時會安全降級為 BM25；設定後則使用 BM25＋Embedding RRF。可選調整：

```dotenv
BDBU_WEB_MIN_QUALITY_SCORE=60
BDBU_WEB_BM25_WEIGHT=0.45
BDBU_WEB_EMBEDDING_WEIGHT=0.55
BDBU_WEB_RRF_K=60
BDBU_WEB_EMBEDDING_CANDIDATES=128
BDBU_WEB_MIN_LEXICAL_SCORE=0.08
BDBU_WEB_MIN_SEMANTIC_SCORE=0.45
BDBU_WEB_MIN_FUSION_SCORE=0.10
BDBU_WEB_INDEX_DATABASE=.bdbu_data/web_evidence.sqlite3
```

JavaScript 渲染會優先使用已安裝的 Microsoft Edge 或 Google Chrome。

掃描 PDF OCR 需要 Tesseract、`chi_tra`＋`eng` 語言包與 Poppler。系統會在知識庫側邊欄分別顯示執行檔、語言包與渲染工具狀態。混合型 PDF 只會 OCR 缺少文字層的頁面；純掃描 PDF 若無法辨識出合格文字，會停止索引並回報精確原因，不會把 OCR 錯誤訊息當成知識。

Windows 建議將 Tesseract 安裝於 `C:\Program Files\Tesseract-OCR` 並確認 `tessdata` 含 `chi_tra.traineddata` 與 `eng.traineddata`。標準路徑會自動偵測；便攜版或自訂路徑可在 `.env` 設定：

```dotenv
BDBU_TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe
BDBU_PDFTOPPM_CMD=
TESSDATA_PREFIX=C:\Program Files\Tesseract-OCR\tessdata
BDBU_PDF_OCR_LANGUAGES=chi_tra+eng
BDBU_PDF_OCR_DPI=300
BDBU_PDF_OCR_MAX_PAGES=100
BDBU_PDF_OCR_PSM=6
BDBU_PDF_OCR_PREPROCESS=true
BDBU_PDF_OCR_AUTO_ROTATE=true
```

預設會以 300 DPI 渲染、自動對比增強、去噪、銳化及小角度傾斜校正後再辨識。若安裝了 `osd` 語言資料，也會嘗試校正 90/180/270 度頁面方向。

可重複的 BDBU 網路研究評測：

```powershell
.\.venv\Scripts\python.exe tests\benchmark_web_research.py
# 需要實際連線模型並測量首字延遲時：
.\.venv\Scripts\python.exe tests\benchmark_web_research.py --measure-ttft
```

LlamaIndex 檢索設定：

```dotenv
# off=只用現有檢索；shadow=雙跑但不改答案；hybrid=正式使用 fusion
LOCAL_LLAMA_INDEX_MODE=off
LOCAL_LLAMA_INDEX_NATIVE_WEIGHT=0.50
LOCAL_LLAMA_INDEX_BM25_WEIGHT=0.50
LOCAL_LLAMA_INDEX_RRF_K=60
```

BM25 索引會在知識庫背景前處理時預熱，僅在來源檔案的 SHA-256 改變後重建。`shadow` 紀錄寫入 `.bdbu_data/retrieval_shadow.jsonl`，不保存查詢文字、文件名或片段內容。

### 3. 啟動 Windows 版本

直接雙擊 `啟動聊天介面.bat`。第一次啟動會自動建立 `.venv` 並依 `constraints.txt` 安裝已測試版本；之後只有相依檔案或 Python 平台改變時才會重新同步。瀏覽器未自動開啟時，請前往：

```text
http://localhost:8501
```

也可以在 PowerShell 執行：

```powershell
.\啟動聊天介面.bat
```

### 4. 選擇功能

- **一般聊天**：直接問答、上傳附件或要求產出檔案；不使用 Agent 工具或 Computer Use。一般對話本身不建立向量索引，但開啟網路研究時可使用 Embedding 排序網頁片段。
- **知識庫內容產製**：先上傳知識庫文件並完成索引，再描述要產生的內容、格式與範本；此區可使用 Embedding Model。
- **自訂 Agent**：建立可保存的多步驟任務，依授權範圍使用工作區檔案、程式執行、網路與 Computer Use。

第一次做知識庫產製時，建議依序：上傳知識文件、上傳並明確指定輸出範本、送出產製要求、等待背景索引與產製完成，最後查看向量狀態與 QA 結果再下載文件。新增或變更知識文件後，下一個任務會自動做增量整理；「重建語意向量索引」只用於補建或維護，不是每次新增檔案都必須按。

### 5. 停止與再次啟動

關閉啟動視窗，或在該視窗按 `Ctrl+C` 即可停止服務。之後再次執行啟動檔，既有聊天、知識庫、任務與可續跑的文件檢查點仍會保留在本機 `.bdbu_data`。

若要先檢查模型、Embedding、Office、OCR 與資料庫狀態，Windows 可執行 `檢查執行環境.bat`，macOS 可執行 `檢查執行環境.command`。命令列唯讀檢查方式：

```powershell
.\.venv\Scripts\python.exe -m src.bdbu_agent.doctor --online
```

## 其他啟動方式

應用固定使用 `8501` 埠；若已在執行，第二次啟動不會另開 `8502/8503` 實例。

### macOS

首次使用請在「終端機」執行：

```bash
chmod +x 啟動聊天介面.command 啟動聊天介面.sh 檢查執行環境.command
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

模型服務並行槽預設為 1，不能只依 GPU 張數直接調高。當沒有其他任務執行時，可用下列小型實測比較同一端點的單槽與雙槽吞吐量（僅輸出時間統計，不儲存提示或回答）：

```powershell
.\.venv\Scripts\python.exe tests\benchmark_model_slots.py --model gemma-4-31b --second-model gpt-oss-20b
```

只有在多次實測顯示雙槽確實提高吞吐量、首字延遲未明顯惡化，且模型伺服器的 GPU 顯存有餘裕時，才在 `.env` 設定 `BDBU_MODEL_SERVICE_MAX_CONCURRENCY=2` 並重啟應用。這個設定是同一服務端點的總上限，不是每個模型各有 2 槽。不要在任務執行中進行基準測試。

介面會從 `/v1/models` 自動取得模型清單，並可在左側自由切換。`LOCAL_LLM_MODEL` 是預設模型；`LOCAL_LLM_MODELS` 是模型清單查詢失敗時的備援清單。

### 三模型基準測試

在專案目錄執行下列命令，結果會保存到 `.bdbu_data/model_benchmarks.json`，供「自動（任務路由）」使用：

```powershell
.\.venv\Scripts\python.exe tests\benchmark_models.py
```

### 知識檢索基準測試

下列測試使用獨立的繁體中文合成資料，不會讀取部門知識庫：

```powershell
.\.venv\Scripts\python.exe tests\benchmark_retrieval.py
```

模型基準預設對每個案例重複 3 次，分別建立聊天與文件工作負載 profile，測量中位與 P95 延遲、繁體中文指令遵循、JSON Schema 輸出成功率與品質；不會把 API Key 寫入結果。可以 `BDBU_MODEL_BENCHMARK_REPETITIONS`、`BDBU_MODEL_BENCHMARK_TIMEOUT` 與 `BDBU_MODEL_BENCHMARK_MAX_OUTPUT_TOKENS` 調整合成基準；這些上限不會套用到使用者回答。

### Skill 指令套件 A/B 測試

先執行離線驗證，再用小樣本測試同一模型「不載入 Skill」與「載入 Skill＋共用契約」的差異：

```powershell
.\.venv\Scripts\python.exe -m src.bdbu_agent.skill_validation
.\.venv\Scripts\python.exe -m src.bdbu_agent.skill_benchmark --skills evidence-research --case-numbers 04 --timeout 60 --wall-seconds 400 --output .bdbu_data/skill_benchmarks/my-pilot
```

預設列出三個模型；可用 `--models gpt-oss-20b` 指定。每次須使用新的輸出資料夾，避免覆寫證據。實驗會逐筆保存凍結輸入、雜湊、公開回答、服務端 Token 統計（若有）、首字與請求時間，不保存金鑰。沿用模型服務佇列且不自動換模型或重試；等待上限與輸出預算僅套用於測試，不修改應用設定。

此為合成情境測試，不執行工具，不代表已產出 PDF／Word 或驗證真實權限拒絕。摘要只統計傳輸與耗時，不自動評定內容正確性；只有兩組皆完整的配對納入耗時比較。逾時與截斷仍保留。完整評估方法見 `skills/references/evaluation-protocol.zh-TW.md`，本次抽測見 `docs/SKILL_AB_REPORT_20260929.md`。
