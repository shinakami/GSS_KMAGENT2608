# BDBU 全功能分層測試報告

日期：2026-09-29。測試目前工作目錄版本，保留既有 conversation_store.py 與 shared_memory.py 未提交改動；沒有修改正式功能、金鑰、路由、聊天紀錄或知識庫。新增兩個隔離測試檔。

## 結論

本輪各測試集合最終共 **593 個不同測試案例通過**：573 個回歸、8 個 Office 實測、1 個主介面切換測試、11 個格式生成／重開測試。首次回歸曾有 1 個子程序啟動時限失敗，單獨重測與整套串行重測均通過，首次失敗證據仍保留。

不能宣稱全部功能已完整驗收：掃描 PDF OCR 確認不可用；Computer Use 真實桌面操作、JavaScript 網頁渲染、完整多輪線上文件產製及跨平台部署仍有缺口。

## 功能與驗證層次

| 功能 | 本輪驗證 | 結果／限制 |
|---|---|---|
| 一般聊天／知識內容產製／自訂 Agent 主介面 | 真實 app.py 的 Streamlit AppTest，資料根目錄隔離、模型清單及暖機替代 | 初始載入及三模式切換通過；非實際瀏覽器全操作驗收 |
| 聊天保存、刪除、編輯、設定隔離、上下文 | conversation_store、chat_settings、chat_response 等回歸 | 通過；未對正式聊天刪改 |
| 背景任務、取消、恢復、逐次核准 | chat_jobs、checkpoints、agent_runtime、session_identity | 通過；故障與權限情境以隔離 fixture／mock 為主 |
| 自訂 Agent、Planner、Skill | 工具契約、技能載入、計畫狀態、斷點恢復、拒絕重播 | 通過；不能取代任意任務的模型品質驗收 |
| MCP | 隔離 stdio fixture server 真實啟動、列工具、呼叫、環境機密隔離 | 通過；未啟用或呼叫外部正式 MCP 系統 |
| 工作區、Python／PowerShell | 隔離檔案讀寫、路徑限制、版本化、實際子程序、取消與環境隔離 | 通過；未執行使用者正式腳本或任意桌面操作 |
| 文件附件解析、範本預檢 | 輸入正規化、DOCX 結構、附件額度、角色判定 | 回歸通過；非所有格式／損毀檔案組合皆覆蓋 |
| DocumentIR、章節／表格、QA、局部修復 | 結構契約、完整性、round-trip、欄位錯置、候選／正式交付閘門 | 回歸通過 |
| Word 範本／PDF 轉檔 | 8 個真實 Office 渲染／轉換測試，包括 CP4111F03 範本完整契約及 PDF lineage | 8/8 通過，195.38 秒；模型輸出為受控 fixture，不是自由生成長文件；非逐頁人工目視驗收 |
| 全部 11 種輸出 | MD、TXT、DOCX、PDF、XLSX、PPTX、HTML、CSV、JSON、PNG、ZIP 基本生成與重開 | 11/11 通過；XLSX／PPTX／PNG 不代表複雜排版或字型已目視驗收 |
| 下載、延遲載入、來源登錄 | artifact_delivery、download_cache、security、source_registry | 回歸通過；非真實瀏覽器點擊下載驗收 |
| 知識索引、FTS5、向量、LlamaIndex 三模式 | 索引更新、混合檢索、fallback、shadow／hybrid 等回歸 | 通過 |
| 檢索小型基準 | 4 份合成文件、5 題 | off 與 hybrid 的 Hit@1 都為 1.0；平均 6.73／12.49ms，不代表真實知識庫召回率 |
| Embedding 真實服務與快取 | nomic-embed-text-v2-moe，2 段合成文字，獨立暫存資料庫 | 768 維；首輪 1 批 2 輸入，次輪 cache_hits=2、api_inputs=0；約 1.94 秒 |
| 網路搜尋 | 呼叫專案 search_web，公開 Python 文件查詢 | 取得 3 個來源，約 2.36 秒；不是全面搜尋品質評估 |
| 網頁全文讀取 | 專案 fetch_source 讀取公開 Python 教學 | fetch_status=ok、6941 字元，約 0.73 秒；未額外驗證完整性旗標，不能宣稱此回應驗證了任何長度全文都完整 |
| 引用／相關性／品質／矛盾驗證 | web_research、web_research_advanced 等合成 fixture | 回歸通過；真實多來源語意正確率未量測 |
| OCR | 實際執行環境偵測 | **不可用**：無 Tesseract、chi_tra／eng 未就緒；Poppler pdftoppm 可用。OCR 邏輯回歸通過不代表掃描文件可辨識 |
| Computer Use | 動作解析、工具權限與拒絕測試 | 局部通過；未操作真實桌面、輸入密碼或對外寫入 |
| 模型佇列、上下文預算、路由 | llm_client、model_service_queue、token_budget、model_router 等回歸 | 通過；無多使用者長時間壓力測試 |
| 三模型真實推論 | 沿用緊接本輪前完成的 12 次 A/B 重測，詳見 SKILL_AB_RETEST_20260929_164519.md | 當時 12/12 完整；本輪未重複推論測試，不當成完整工具工作流實測 |
| Python 依賴 | pip check | No broken requirements found |

## 曾出現的失敗

首次普通回歸與 Office 測試並行，得到 572 passed、1 failed。失敗位置：

`tests/test_embedding_service.py::test_embedding_rechecks_cross_process_cache_after_waiting_in_service_queue` 的 `ready.wait(5)`。

這是在子程序就緒階段失敗，尚未進入快取驗證。Office 結束後單獨重跑：1 passed（2.43 秒）；普通回歸串行重跑：573 passed（93.26 秒，含覆蓋率）。結果與負載／啟動時序敏感一致，但沒有足夠證據確定唯一原因。不要把它視為已證明的 Embedding 服務故障，也不要抹除首次失敗。

建議後續改善測試啟動時限及失敗清理：此測試的 ready.wait 斷言位於後面的 finally 清理區之外，啟動失敗時不保證走到顯式子程序清理。本輪僅測試，未修改既有測試行為以換取通過。

## 覆蓋率與未驗證項目

coverage 僅量測第二轮 **573 個普通回歸**，範圍為 src/bdbu_agent；不含 app.py、Office／新增 UI／新增 11 格式測試、獨立 live smoke，也沒有合併子程序覆盖率。

- 行覆蓋：78.74%；分支覆蓋：68.62%；行／分支綜合：75.98%。這不是功能成功率。
- Computer Use：14.59%；web_browser：11.63%；model_keepalive：0%；custom_agent_workspace：38.98%；shared_memory：53.33%（均為該普通回歸綜合比例）。這些是優先補測方向，不直接等於功能壞掉。
- macOS 啟動及 LibreOffice 跨平台呈現未測，本次主機為 Windows。
- 真實使用者多輪附件→知識檢索→模型分章→多檔案→下載全鏈路、崩潰重啟、長時間負載，尚未完成實際介面驗收。
- Tesseract 安裝／語言包建置未執行；需另行安裝後測繁中掃描 PDF 的辨識品質。

## 測試檔與證據

新增：

- tests/test_app_modes_smoke.py：將實際 app 原始碼的資料路徑轉向暫存目錄，使用合成連線與替代模型清單／暖機；不送出真實使用者資料。
- tests/test_all_artifact_formats_smoke.py：對 FORMAT_INFO 所宣告 11 種格式逐一生成、重開並檢查基本結構。

`.bdbu_data/test_reports/` 保存：

- all_features_regression.xml：第一次，保留 1 個失敗。
- embedding_isolated_retry.xml：失敗案例獨立重跑。
- all_features_regression_serial.xml：串行 573 項通過。
- all_features_office.xml、all_features_ui.xml、all_formats.xml。
- coverage.json、.coverage：普通回歸覆蓋率資料。
- live_services_smoke.py、live_services.json：實際服務 smoke 與結果，不保存金鑰。

測試集合分批執行，593 是最終不同測試案例的合計，不含重複重跑。未將任一傳輸成功或單元測試當成正式業務驗收。
