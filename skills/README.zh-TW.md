# BDBU Skill 規劃與維護

套件版本：2.0.0。依使用者提供的《Skill 撰寫指南與規範》1.0 遷移。
本文件及各 Skill README 供人閱讀，**不注入模型**。組織核准、責任人與正式發布尚待確認。

## 資料夾結構

```text
skills/
  manifest.json
  README.zh-TW.md
  references/
    runtime-contract.md
    evaluation-protocol.zh-TW.md
  task-planning/
  evidence-research/
  knowledge-document-production/
  template-document-conversion/
  code-task-review/
    SKILL.md
    README.zh-TW.md
    evals/
      cases.json
      holdout-cases.json
      rubric.md
```

五個 Skill 目錄均包含上圖最後一個目錄所示的同一組檔案。無 Skill scripts、assets 或空白 references 目錄。共用 references 是 loader 的實際依賴，不可逕自刪除 runtime-contract.md。

## 技能分工

| 名稱 | 類別 | 單一責任 | 排除情境 |
| --- | --- | --- | --- |
| task-planning | 共用方法 | 目標、依賴與驗收計畫 | 簡單翻譯或直接問答 |
| evidence-research | 共用方法 | 來源、完整性與主張證據 | 無查證需要的創作 |
| knowledge-document-production | 文件流程 | 依據知識交付指定文件 | 僅詢問附件內容 |
| template-document-conversion | 文件流程 | 正式範本定位及轉檔限制 | 未指定範本的新文件 |
| code-task-review | 共用方法 | 程式輸入、執行前提與結果審查 | Skill 腳本執行或無關程式操作 |

制度、有效日期、門檻與產品資料仍放受管理知識來源，不複製進 Skill。這些名稱對應 BDBU 實際功能，不登錄 MOENV 專屬的 SQL、噪音或空污工具。

## 載入與權限

- `src/bdbu_agent/skill_loader.py` 檢查 manifest、YAML name/description、路徑及重複選取；只載入已登錄 SKILL.md 與固定共用契約。
- 明確 API：`load_skills(["task-planning", "evidence-research"]).prompt()`，最多 3 個，空清單不追加契約。
- BDBU 主流程保留既有自動路由，正常每次選一個；這與指南描述的 MOENV「尚無自動路由」不同，該段是原專案現況而非跨專案限制。
- 本版沒有新的 Skill 多選 UI 或模型 A/B CLI。`skill_validation --skills` 僅為離線驗證命令，不能誤當模型評測。
- 草稿可載入供評估，畫面及計畫記錄 status；`disabled` 會阻擋。status 字串不是簽核系統。
- manifest 的 tools 不授權。Skill 不切換身分、不修改白名單、不執行附帶腳本；既有受控程式工具不因本次資料夾遷移增加權限。
- 知識文件仍使用既有 DocumentIR 與渲染 QA；一般聊天不因 Skill 開啟工具。

## 作者工作順序

1. 確認現有 Skill 是否能承接，先列目標、必要輸入、可用工具、成功輸出與停止條件。
2. 以小寫英數及連字號命名，資料夾、manifest name、YAML name 保持一致。
3. 英文 SKILL.md 明列 Purpose、When to use、When not to use、Required inputs、Workflow、Boundaries、Output；預設繁中回覆，保留技術識別字。
4. 維護繁中 README、12 題案例（3/3/3/1/1/1）、rubric 與保留題；expected 寫可觀察行為，fixtures 提供實際合成數值或工具結果。
5. 登錄路徑、分類、工具參照、狀態、版本及實際案例題數；`procedure` 與 `acceptance` 是人類 UI 摘要，不是評分答案，也不取代英文正文。
6. 離線驗證後，再執行受控 A/B、真實工具拒絕與 trace 測試、技術／業務人工複核。參照 [評估規範](references/evaluation-protocol.zh-TW.md)。

## 驗證入口（不呼叫模型）

Windows，在專案根目錄：

```powershell
.\.venv\Scripts\python.exe -m src.bdbu_agent.skill_validation
.\.venv\Scripts\python.exe -m src.bdbu_agent.skill_validation --skills evidence-research
.\.venv\Scripts\python.exe -m pytest tests/test_skill_loader.py tests/test_agent_runtime.py -q
```

macOS 將 Python 路徑改為 `.venv/bin/python`。

`skill_validation.evaluation_input` 僅取 user_prompt 與 fixture_context 建立可雜湊輸入；不注入 expected、critical_failure、rubric、kind 或 applicable。它是輸入建構器，不會呼叫模型、評分或授予發布資格。

## 本次交付與發布狀態

- 共 5 個 Skill、60 題基準與 10 題保留題；全部使用合成資料。
- 線上 A/B：未執行；技術與業務人工複核：待完成。
- 保留題不是獨立盲測；正式審查另補未用於修訂指令的題目。
- 不採用 MOENV 的 45 題／90 次抽測數據作為 BDBU 成果。
- 責任人、審查者及正式測試報告待指定；不得把單元測試通過改稱模型行為已驗收。
- 每次執行記錄 pack_version、Skill 版本／狀態、Skill 與契約 SHA-256。指令或契約變更會使舊續跑指紋不相容。
- 維護者在發布前須建立可回復的版本控制提交或交付備份；本次沒有自動 commit，也未建立正式發布標籤。
