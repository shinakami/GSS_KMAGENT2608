# BDBU Skill／Planner／Tool／MCP

## 使用方式

1. 進入「自訂 Agent」，選擇任務，送出目標與交付條件。
2. 系統自動選取一般任務、研究、文件產製、範本轉檔或程式處理技能。
3. 「任務計畫」顯示準備、執行、驗收三階段，以及模型建立的細部步驟。簡單任務不強制增加規劃呼叫。
4. 複雜任務可透過 `update_plan` 建立最多 12 步依賴計畫，含 ID、前置步驟、驗收條件與完成證據。
5. 失敗或取消後，若已取得完整工具結果，可點選「從安全檢查點續跑」。先前完成的工具不自動重播。

### 續跑限制

- 同一任務工作區同時只能有一個 Agent 執行，跨程序以 OS 檔案鎖保護。
- 續跑會核對模型、權限、工具白名單、指令、範本與 MCP 設定；變更時必須新開執行。
- 若停止時工具仍在執行，其結果可能已在外部生效。系統拒絕自動重播；先人工查核，再用新訊息決定下一步。
- 續跑沿用原工具輪次預算；不以續跑無限增加模型呼叫。
- `reported_complete` 是模型回報，不是系統驗證通過。系統另外檢查檔案存在與 QA 阻斷狀態；無法完全自動證明所有語意需求。
- `needs_review` 代表交付仍需核對，例如文件任務沒有實際產物、計畫未完成或仍有工具錯誤。
- 每次工具執行仍需通過原有權限與必要核准，不保存／重用先前核准。

## 各功能的邊界

| 功能 | Skill／Planner 行為 |
| --- | --- |
| 一般聊天 | 不因此開啟 Agent 工具、程式執行或 Computer Use |
| 知識文件產製 | 加入文件 Skill 作業規範；仍由既有 DocumentIR、範本與分章檢查點管線執行 |
| 自訂 Agent | 按需技能、持久化計畫、工具調度、安全續跑與選用 MCP |

Skill 套件由 `skills/manifest.json` 登錄，`skill_loader.py` 僅載入已登錄名稱，每次最多 3 個不重複 Skill，並追加一次共用契約；`skill_registry.py` 保留 BDBU 自動選取一個 Skill 的路由。不載入 README、rubric、案例答案或任意 Markdown 連結。不是任意下載 SKILL.md 就能執行的插件系統。

模型指令採英文並要求預設繁中回答；人類說明採繁中。五個套件目前均為 `draft_for_evaluation`，部分線上 A/B 已完成，仍待人工複核；評測證據登錄在 manifest，能載入不代表已發布。離線驗證的 `model_ab: not_run` 僅指當次命令未呼叫模型，歷史評測另列於 `recorded_evaluation_status`。詳見 [Skill 規劃與維護](../skills/README.zh-TW.md)。新版指令與共用契約雜湊會記入任務計畫，舊檢查點若不相容須另開執行，不能靜默使用新版指令續跑。

技能是流程規範，不授予權限或執行 Skill 腳本；既有程式工具仍由後端及使用者授權控制。Tool 的參數契約同時用於原生呼叫、文字備援與本地驗證；原生模式不再重複塞入文字呼叫協定。工具結果使用 `version/tool/ok/data/error` 封裝，失敗只回饋當前步驟修正，不自動重跑整份工作。

## 啟用 MCP（選用）

此版採 MCP Python SDK 的受維護 v1 API，依賴限制 `<2`，避免 SDK 重大升級改變介面。
參考：[官方 Python SDK](https://github.com/modelcontextprotocol/python-sdk/tree/v1.x)。

1. Windows 安裝：`.\.venv\Scripts\python.exe -m pip install -r requirements-mcp.txt`。
   macOS 安裝：`.venv/bin/python -m pip install -r requirements-mcp.txt`。
2. 以 `config/mcp.example.json` 為格式，在本機建立 `config/mcp.local.json`。僅加入信任且已安裝的伺服器；`command` 必須為完整執行檔路徑，`args` 為固定參數。
3. 設定非空 `allowed_tools` 清單及 `enabled: true`。不要放密碼、Token 或模型 API Key；本版不接受自訂 `env`。
4. 在 `.env` 設定 `BDBU_MCP_CONFIG` 為該設定檔的絕對路徑，重新啟動應用程式。
5. 在 Agent 設定選取「MCP 外部工具」，並啟用完整存取。工具發現和工具執行都會顯示實際連線命令及參數，必須逐次允許。

### MCP 安全與功能範圍

- 本版支援 stdio 工具發現／呼叫與分頁；未實作 HTTP、OAuth、resources、prompts 或連線池。
- `mcp_call` 是受控橋接工具：先 `action=list` 取得白名單工具 Schema，再 `action=call` 指定工具及 JSON 參數。
- 呼叫前驗證遠端 inputSchema，拒絕外部 Schema 引用；伺服器內容一律視為不可信資料。
- 每次使用獨立連線，預設 60 秒，最多 300 秒；取消／逾時會關閉該連線。不自動重試外部操作。
- 伺服器啟動環境不繼承模型 API Key；但 stdio 伺服器本身是本地程式，**不是作業系統沙箱**，信任的程式仍可依目前帳號權限讀取電腦檔案。
- SDK 不會被自動下載執行；沒有設定時完全不啟動伺服器。
- 外部 MCP 產物尚不自動註冊為可下載文件；正式文件仍使用 `create_file` 與既有 QA 管線。

## 保存與驗證

每個任務工作區的 `.agent_runtime.sqlite3` 保存計畫與恢復所需的對話／工具結果；不保存客戶端物件或應用程式金鑰設定。工具呼叫中的程式碼、命令與文件本文參數以雜湊摘要保存，檔案本體不重複寫入資料庫。對話或工具回傳的內容仍可能包含機密資料，請套用與聊天紀錄相同的存取和保留政策。刪除任務會沿用原本的工作區刪除流程。

測試入口：

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_agent_runtime.py tests/test_agent_loop.py tests/test_tool_orchestrator.py -q
```

`test_agent_runtime.py` 包含可選的本地 MCP 真實 stdio 握手／發現／呼叫測試；不連接公司外部系統或模型。`test_runtime_acceptance.py` 補上參數拒絕、工具失敗、逾時、取消及實際檔案內容驗收。需安裝 MCP 依賴才會執行真實 stdio 測試。

### 使用者交付契約

自訂 Agent 設定的「交付驗收條件」可填 JSON，例如：

```json
[{"name":"report.txt","format":"txt","required_text":["每日缺貨告警"]}]
```

系統會核對實際檔名、格式與可抽取文字，缺漏或無法驗證時標記待核對，不以模型宣稱完成作為證據。文字條件是正規化後的包含比對，並非語意正確性或排版保證；契約不得超過 30 個檔案，每檔最多 30 條必要文字。此欄位為目前任務的介面設定，重新整理後應再次確認。

線上驗收預設不執行；明確設定後才使用 `.env` 的服務與 `gpt-oss-20b`，測試資料為合成文字：

```powershell
$env:BDBU_RUN_LIVE_AGENT='1'
.\.venv\Scripts\python.exe -m pytest tests/test_runtime_acceptance.py -m live_model -q
Remove-Item Env:BDBU_RUN_LIVE_AGENT
```

此案例驗證讀檔、建檔及交付契約，不代表三模型所有文件格式或排版均已驗收。
