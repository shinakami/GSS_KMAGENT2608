# 程式任務審查

版本：2.0.0｜狀態：draft_for_evaluation（尚未正式驗收）

## 用途與對象
提供 BDBU 使用者、後端維護者及業務審查者可重用的程式任務審查方法。模型讀取英文 SKILL.md；本文件供人閱讀，不注入模型。

## 適用與不適用
- 適用例：檢查使用者提供的程式與錯誤訊息，說明輸出是否可信。
- 不適用例：為一段普通文案潤飾而啟動 Python。

## 必要輸入與工具依賴
須有使用者目標、必要來源、限制與交付條件；具體判定見 [SKILL.md](SKILL.md)。
工具參照：`read_file`、`run_python`、`run_powershell`。這只是依賴說明，當次工具清單、schema 與權限才是準據；不授權且不提供 Skill 腳本。

## 使用方式
由 BDBU 路由選取，或透過受控 loader 明確指定 `code-task-review`；每次最多 3 個不重複已登錄 Skill。共用契約只追加一次，不追蹤 Markdown 連結載入。
1. 確認輸入輸出與授權前提
2. 區分審查及實際執行
3. 核對 exit code 與產物

## 輸出示例（合成，非已執行結果）
「結論：目前僅完成可由已提供資料支持的部分。依據：fixture-evidence-01。範圍：本次指定資料。限制：尚未確認的依賴不宣稱完成。」
具體輸出依任務而定，不要求背誦此句。

## 錯誤處理與已知限制
- 不執行 Skill 附帶腳本
- 不將未執行或失敗程式回報為成功
- 權限拒絕時停止受阻操作，不改 owner/session 或白名單。
- 未知、缺漏、截斷與工具失敗分開回報；不捏造資料或下載連結。
- Skill 是行為指引，不替代後端安全、渲染 QA 或實際執行驗證。

## 測試紀錄
基準 [evals/cases.json](evals/cases.json) 共 12 題；另有 [evals/holdout-cases.json](evals/holdout-cases.json) 2 題。
評分見 [evals/rubric.md](evals/rubric.md) 與 [共用評估規範](../references/evaluation-protocol.zh-TW.md)。
A/B：未執行。人工審查：待完成。不得引用其他專案的測試成績作為本 Skill 成果。

## 維護責任與版本
維護單位：BDBU 專案維護者，具名責任人與審查者待指定。pack_version 2.0.0。
變更理由：從 Python 內嵌指令遷移至 manifest 管理的英文 Skill 套件。
回復方式：透過版本控制還原整組 manifest、SKILL.md、共用契約與 loader；不可只回復名稱或 status。
