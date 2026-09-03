import mimetypes
import os
import uuid
from datetime import datetime
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

from src.bdbu_agent.custom_agent_workspace import render_custom_agent_workspace
from src.bdbu_agent.artifact_builder import FORMAT_INFO, wants_artifact
from src.bdbu_agent.document_loader import SUPPORTED_TYPES, save_uploaded_file
from src.bdbu_agent.ocr_service import (
    clear_pdf_ocr_status_cache,
    pdf_ocr_status,
)
from src.bdbu_agent.attachment_staging import AttachmentStagingError, stage_uploaded_files
from src.bdbu_agent.artifact_download_cache import (
    cache_artifact_bytes,
    clear_cached_artifact_bytes,
    get_cached_artifact_bytes,
)
from src.bdbu_agent.llm_client import (
    MODEL_PRIORITY_INTERACTIVE,
    MODEL_PRIORITY_STANDARD,
    behavior_instruction,
)
from src.bdbu_agent.model_keepalive import start_keepalive
from src.bdbu_agent.conversation_store import (
    append_conversation_message,
    append_job_result,
    as_model_messages,
    delete_conversation,
    load_artifact_bytes,
    load_conversation,
    load_state,
    mutate_state,
    normalize_general_chat_index,
    remove_conversation_job,
    save_conversation,
    save_state,
    truncate_conversation_at_job,
)
from src.bdbu_agent.chat_jobs import (
    cancel_chat_job,
    configure_job_store,
    forget_chat_job,
    get_chat_job,
    resolve_job_approval,
    start_chat_job,
    wait_for_job_approval,
)
from src.bdbu_agent.chat_response import generate_response
from src.bdbu_agent.task_router import route_task
from src.bdbu_agent.chat_settings import MODE_DEFAULTS, normalize_mode_settings
from src.bdbu_agent.knowledge_index import (
    embedding_rebuild_succeeded,
    is_legacy_embedding_up_to_date_error,
    shared_knowledge_index,
)
from src.bdbu_agent.input_normalizer import normalize_input_items, resolve_attachment_role as resolve_role_choice
from src.bdbu_agent.model_adapter import capabilities_for_model
from src.bdbu_agent.source_registry import (
    citation_ids_in_messages,
    prune_conversation_sources,
    register_sources,
)
from src.bdbu_agent.request_preparation import prepare_request_in_background
from src.bdbu_agent.model_router import AUTO_MODEL, select_model_for_task
from src.bdbu_agent.response_integrity import audit_response_depth


load_dotenv()
BASE_URL = os.getenv("LOCAL_LLM_BASE_URL", "").rstrip("/")
MODEL = os.getenv("LOCAL_LLM_MODEL", "")
FALLBACK_MODELS = [
    item.strip()
    for item in os.getenv("LOCAL_LLM_MODELS", "gemma-4-31b,gemma-4-26b-a4b,gpt-oss-20b").split(",")
    if item.strip()
]
API_KEY = os.getenv("LOCAL_LLM_API_KEY", "")
REQUEST_TIMEOUT = float(os.getenv("LOCAL_LLM_TIMEOUT", "1800"))
KB_DIR = Path(__file__).parent / "knowledge_base"
KB_DIR.mkdir(exist_ok=True)
AGENT_WORKSPACE = Path(__file__).parent / "agent_workspace"
AGENT_WORKSPACE.mkdir(exist_ok=True)
CONVERSATION_DIR = Path(__file__).parent / ".bdbu_data" / "conversations"
SOURCE_DATABASE = Path(__file__).parent / ".bdbu_data" / "sources.sqlite3"
TASK_INPUT_DIR = Path(__file__).parent / ".bdbu_data" / "task_inputs"
TASK_INPUT_DIR.mkdir(parents=True, exist_ok=True)
configure_job_store(Path(__file__).parent / ".bdbu_data" / "jobs.sqlite3")
KNOWLEDGE_INDEX = shared_knowledge_index(
    Path(__file__).parent / ".bdbu_data" / "knowledge.sqlite3"
)

st.set_page_config(page_title="BDBU AI 助理", page_icon="💬", layout="wide")
st.markdown("<style>.block-container{max-width:1100px;padding-top:1.5rem}[data-testid=stChatMessage]{border:1px solid rgba(128,128,128,.18);border-radius:14px;padding:.4rem}</style>", unsafe_allow_html=True)
st.session_state.setdefault("approval_session_nonce", uuid.uuid4().hex)


@st.fragment(run_every=1.0)
def render_embedding_rebuild_control() -> None:
    """Run embedding maintenance outside Streamlit's main execution thread."""
    state_key = "embedding_rebuild_job_id"
    job_id = st.session_state.get(state_key)
    snapshot = get_chat_job(job_id)
    if snapshot and snapshot.get("status") in {
        "queued", "running", "awaiting_approval", "cancelling", "committing"
    }:
        progress = int(snapshot.get("progress") or 0)
        st.progress(progress, text=f"{progress}%｜{snapshot.get('stage') or '重建語意索引'}")
        st.caption(snapshot.get("detail") or "正在背景重建，可安全切換工作區。")
        if snapshot.get("status") != "committing":
            if st.button("停止重建", key=f"stop_embedding_{job_id}", use_container_width=True):
                cancel_chat_job(job_id)
                st.rerun(scope="fragment")
        return
    if snapshot and snapshot.get("status") in {"complete", "cancelled", "failed"}:
        legacy_up_to_date = (
            snapshot["status"] == "failed"
            and is_legacy_embedding_up_to_date_error(snapshot.get("error"))
        )
        if snapshot["status"] == "complete" or legacy_up_to_date:
            rebuild = (snapshot.get("result") or {}).get("rebuild") or {}
            if legacy_up_to_date or rebuild.get("status") == "up_to_date":
                st.success("語意向量索引已是最新狀態，無須重建。")
            elif rebuild.get("status") == "skipped":
                st.info(str(rebuild.get("message") or "本次未執行語意向量重建。"))
            else:
                st.success(
                    f"語意向量索引已重建："
                    f"{rebuild.get('updated_revisions', 0)} 個版本"
                )
        elif snapshot["status"] == "cancelled":
            st.warning("語意向量索引重建已停止，舊索引保留。")
        else:
            st.error(f"重建未完成，舊索引已保留：{snapshot.get('error')}")
        if st.button("關閉重建狀態", key=f"dismiss_embedding_{job_id}", use_container_width=True):
            forget_chat_job(job_id)
            st.session_state.pop(state_key, None)
            st.rerun(scope="fragment")
        return

    if st.button("重建語意向量索引", use_container_width=True):
        new_job_id = f"embedding-{uuid.uuid4()}"

        def rebuild_in_background(report, cancelled, _register_cancel_handler):
            report("", stage="重建語意向量索引", progress=5, detail="正在讀取已編號的知識片段")
            rebuild = KNOWLEDGE_INDEX.rebuild_embeddings(cancelled=cancelled)
            # `up_to_date` is a successful no-op: every current knowledge
            # revision already has a vector for the configured embedding
            # identity.  Treating it as an error made a healthy index appear
            # to have failed on the second rebuild.
            if not embedding_rebuild_succeeded(rebuild):
                raise RuntimeError(str(rebuild.get("message") or "embedding rebuild failed"))
            report("", stage="完成語意向量索引", progress=99, detail=str(rebuild.get("message") or "已完成"))
            return {"role": "assistant", "content": "語意向量索引已安全重建", "rebuild": rebuild}

        start_chat_job(
            new_job_id,
            rebuild_in_background,
            lambda _result: None,
            queue_key="embedding-maintenance",
            conversation_id="maintenance:embedding",
            model=str(KNOWLEDGE_INDEX.embedding_status().get("model") or "embedding"),
            provider="local",
        )
        st.session_state[state_key] = new_job_id
        st.rerun(scope="fragment")


def render_artifact_download(artifact: dict, key: str) -> None:
    """Avoid reading persisted artifact bytes until the user asks for them."""
    audit = artifact.get("template_audit") or artifact
    warnings = audit.get("warnings") or []
    completeness = audit.get("pdf_delivery_completeness") or audit.get("delivery_completeness")
    qa_categories = audit.get("qa_categories") or artifact.get("qa_categories")
    qa_levels = audit.get("qa_levels") or artifact.get("qa_levels")
    formal_binary = Path(artifact.get("name", "")).suffix.lower() in {".docx", ".pdf"}
    blocked = formal_binary and bool(
        (qa_levels or {}).get("status") == "blocked"
        or (qa_levels or {}).get("candidate_downloadable") is False
        or (audit.get("quality_gate") or {}).get("status") == "failed"
    )
    if completeness and completeness.get("status") != "pass":
        st.error(
            f"內容 QA 未通過：{completeness.get('missing_units', 0)} 個內容單位未完成或位置錯誤；"
            "已保留任務檢查點，請修復或續跑後再產製。"
        )
    if warnings:
        with st.expander(f"⚠️ 文件產製警告（{len(warnings)}）"):
            st.json(warnings)
    if qa_levels:
        counts = qa_levels.get("counts", {})
        label = (
            f"阻斷 {counts.get('blocking', 0)}｜可修復 {counts.get('recoverable', 0)}｜"
            f"警告 {counts.get('warnings', 0)}"
        )
        if qa_levels.get("status") == "blocked":
            st.error("文件 QA：" + label)
        elif qa_levels.get("status") in {"repairable", "warning"}:
            st.warning("文件 QA：" + label)
        else:
            st.success("文件 QA：通過")
    if blocked:
        st.error("正式 DOCX/PDF 已阻斷下載；系統不會交付缺章、空表、錯位或跑版的候選檔。")
    else:
        data = artifact.get("data")
        if not isinstance(data, bytes):
            data = get_cached_artifact_bytes(
                st.session_state,
                key,
                expected_sha256=str(artifact.get("sha256") or ""),
            )
        if not isinstance(data, bytes):
            st.caption("檔案已生成並安全保存；首次點擊會載入並驗證檔案，接著即可下載。")
            if st.button(f"準備下載 {artifact['name']}", key=f"prepare_{key}"):
                try:
                    data = load_artifact_bytes(CONVERSATION_DIR, artifact)
                    cache_artifact_bytes(
                        st.session_state,
                        key,
                        data,
                        sha256=str(artifact.get("sha256") or ""),
                    )
                except (OSError, ValueError) as exc:
                    st.error(f"無法讀取產物：{exc}")
        if isinstance(data, bytes):
            st.download_button(
                f"⬇️ 下載 {artifact['name']}", data=data, file_name=artifact["name"],
                mime=artifact.get("mime", "application/octet-stream"), key=f"download_{key}",
                on_click=lambda cache_key=key: clear_cached_artifact_bytes(
                    st.session_state, cache_key
                ),
            )
    if qa_categories:
        labels = {
            "retrieval": "知識檢索 QA",
            "generation": "內容生成 QA",
            "writing": "文件寫入 QA",
            "rendering": "渲染排版 QA",
        }
        summary = "｜".join(
            f"{labels.get(key, key)}：{value.get('status', 'unknown')}"
            for key, value in qa_categories.items()
        )
        with st.expander("🔎 四階段文件 QA｜" + summary):
            for key, value in qa_categories.items():
                st.markdown(f"**{labels.get(key, key)}**")
                st.json(value)


@st.cache_data(ttl=300, show_spinner=False)
def discover_models(base_url: str, api_key: str) -> list[str]:
    try:
        client = OpenAI(base_url=base_url, api_key=api_key, timeout=20, max_retries=1)
        return sorted({item.id for item in client.models.list().data if item.id})
    except Exception:
        return []

if not st.session_state.get("conversations_loaded"):
    chat_index = normalize_general_chat_index(
        load_state(CONVERSATION_DIR, "general_chat_index", [])
    )
    if not chat_index:
        legacy_messages = load_conversation(CONVERSATION_DIR, "chat_messages")
        first_user = next((item.get("prompt", item.get("content", "")) for item in legacy_messages if item.get("role") == "user"), "")
        legacy_id = uuid.uuid4().hex
        chat_index = [{
            "id": legacy_id,
            "title": first_user.strip().replace("\n", " ")[:28] or "新對話",
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }]
        save_conversation(CONVERSATION_DIR, f"general_chat_{legacy_id}", legacy_messages)
        chat_index = mutate_state(
            CONVERSATION_DIR,
            "general_chat_index",
            lambda current: [
                chat_index[0],
                *(
                    item for item in normalize_general_chat_index(current)
                    if item.get("id") != legacy_id
                ),
            ],
            default=[],
        )
    valid_ids = [item["id"] for item in chat_index]
    active_chat_id = load_state(CONVERSATION_DIR, "active_general_chat")
    if active_chat_id not in valid_ids:
        active_chat_id = valid_ids[0]
    st.session_state.general_chat_index = chat_index
    st.session_state.active_general_chat_id = active_chat_id
    st.session_state.knowledge_messages = load_conversation(CONVERSATION_DIR, "knowledge_messages")
    st.session_state.conversations_loaded = True
if "uploader_version" not in st.session_state:
    st.session_state.uploader_version = 0

with st.sidebar:
    st.header("BDBU AI 助理")
    mode = st.radio(
        "使用模式",
        ["💬 一般聊天", "📚 知識庫內容產製", "🧰 自訂 Agent 任務"],
        label_visibility="collapsed",
    )
    full_access = False
    if mode == "🧰 自訂 Agent 任務":
        st.divider()
        st.subheader("Agent 存取權限")
        access_mode = st.radio("權限模式", ["工作區限制（建議）", "完整存取"], key="global_access_mode")
        full_access_requested = access_mode == "完整存取"
        full_access_confirmed = False
        if full_access_requested:
            st.error("完整存取可讀取指定路徑、執行程式及控制桌面，可能造成資料遺失或系統變更。")
            full_access_confirmed = st.checkbox("我了解風險並啟用完整存取", key="global_confirm_full_access")
        full_access = full_access_requested and full_access_confirmed
        if full_access_requested and not full_access_confirmed:
            st.warning("尚未確認，目前維持工作區限制。")
    st.divider()

if not all((BASE_URL, API_KEY)):
    st.error("缺少連線設定，請確認專案資料夾內的 .env 檔案。")
    st.stop()

available_models = discover_models(BASE_URL, API_KEY) or FALLBACK_MODELS
if MODEL and MODEL not in available_models:
    available_models.insert(0, MODEL)
default_model_index = available_models.index(MODEL) if MODEL in available_models else 0
chat_settings_scope = (
    "general_chat" if mode == "💬 一般聊天"
    else "knowledge_content" if mode == "📚 知識庫內容產製"
    else None
)
model_options = ([AUTO_MODEL, *available_models] if chat_settings_scope else available_models)
saved_mode_settings = None
if chat_settings_scope:
    saved_mode_settings = normalize_mode_settings(
        chat_settings_scope,
        load_state(CONVERSATION_DIR, f"{chat_settings_scope}_settings", {}),
        model_options,
        available_models[default_model_index],
    )
    preferred_model = saved_mode_settings["model"]
    model_widget_key = f"active_model_{chat_settings_scope}"
else:
    preferred_model = available_models[default_model_index]
    model_widget_key = "active_model_custom_agent"
if st.session_state.get(model_widget_key) not in model_options:
    st.session_state[model_widget_key] = preferred_model
with st.sidebar:
    active_model = st.selectbox(
        "使用模型",
        model_options,
        key=model_widget_key,
        help="清單每 5 分鐘向模型服務重新查詢一次。",
    )

keepalive_model = available_models[default_model_index] if active_model == AUTO_MODEL else active_model
model_state = start_keepalive(BASE_URL, API_KEY, keepalive_model)
with st.sidebar:
    if model_state["status"] == "ready":
        st.success(f"模型已暖機（{model_state['last_latency']:.1f} 秒）")
    elif model_state["status"] == "warming":
        st.info("模型正在背景暖機；首次回覆可能較慢。")
    else:
        st.warning("模型暖機失敗，送出訊息時會再次嘗試連線。")

if mode == "🧰 自訂 Agent 任務":
    render_custom_agent_workspace(
        base_url=BASE_URL,
        api_key=API_KEY,
        active_model=active_model,
        available_models=available_models,
        kb_dir=KB_DIR,
        workspace_root=AGENT_WORKSPACE,
        state_dir=CONVERSATION_DIR,
        database=Path(__file__).parent / ".bdbu_data" / "agent_tasks.sqlite3",
        full_access=full_access,
        request_timeout=REQUEST_TIMEOUT,
    )
    st.stop()

is_chat = mode == "💬 一般聊天"
settings_scope = "general_chat" if is_chat else "knowledge_content"
saved_mode_settings = saved_mode_settings or normalize_mode_settings(
    settings_scope, {}, model_options, active_model
)
for setting_name, setting_value in saved_mode_settings.items():
    if setting_name != "model":
        setting_key = f"{setting_name}_{settings_scope}"
        if setting_name == "system_prompt" and not str(st.session_state.get(setting_key, "")).strip():
            st.session_state[setting_key] = setting_value
        else:
            st.session_state.setdefault(setting_key, setting_value)


def create_general_chat() -> None:
    conversation_id = uuid.uuid4().hex
    new_entry = {
        "id": conversation_id,
        "title": "新對話",
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    index = mutate_state(
        CONVERSATION_DIR,
        "general_chat_index",
        lambda current: [
            new_entry,
            *normalize_general_chat_index(current),
        ],
        default=[],
    )
    st.session_state.general_chat_index = index
    st.session_state.active_general_chat_id = conversation_id
    st.session_state[f"general_chat_{conversation_id}"] = []
    save_conversation(CONVERSATION_DIR, f"general_chat_{conversation_id}", [])
    save_state(CONVERSATION_DIR, "active_general_chat", conversation_id)


def delete_current_general_chat() -> None:
    conversation_id = st.session_state.active_general_chat_id
    conversation_key = f"general_chat_{conversation_id}"
    job_key = f"active_job_{conversation_key}"
    job_id = st.session_state.pop(job_key, None)
    cancel_chat_job(job_id)
    forget_chat_job(job_id)
    delete_conversation(CONVERSATION_DIR, conversation_key)
    prune_conversation_sources(SOURCE_DATABASE, conversation_key)
    st.session_state.pop(conversation_key, None)
    remaining = mutate_state(
        CONVERSATION_DIR,
        "general_chat_index",
        lambda current: [
            item for item in normalize_general_chat_index(current)
            if item.get("id") != conversation_id
        ],
        default=[],
    )
    st.session_state.general_chat_index = remaining
    if not remaining:
        create_general_chat()
        return
    st.session_state.active_general_chat_id = remaining[0]["id"]
    save_state(CONVERSATION_DIR, "active_general_chat", remaining[0]["id"])


if is_chat:
    with st.sidebar:
        st.subheader("聊天紀錄")
        st.button("＋ 新增聊天", on_click=create_general_chat, use_container_width=True, type="primary")
        chat_ids = [item["id"] for item in st.session_state.general_chat_index]
        titles = {item["id"]: item.get("title", "未命名對話") for item in st.session_state.general_chat_index}
        if st.session_state.active_general_chat_id not in chat_ids:
            st.session_state.active_general_chat_id = chat_ids[0]
        selector_signature = uuid.uuid5(
            uuid.NAMESPACE_URL,
            repr([(item, titles.get(item, "")) for item in chat_ids]),
        ).hex[:12]
        selected_chat_id = st.selectbox(
            "選擇聊天",
            chat_ids,
            index=chat_ids.index(st.session_state.active_general_chat_id),
            format_func=lambda item: titles.get(item, "未命名對話"),
            key=f"general_chat_selector_{selector_signature}",
        )
        if selected_chat_id != st.session_state.active_general_chat_id:
            st.session_state.active_general_chat_id = selected_chat_id
            save_state(CONVERSATION_DIR, "active_general_chat", selected_chat_id)
            st.rerun()
        current_chat_id = st.session_state.active_general_chat_id
        with st.expander("✏️ 編輯聊天標題"):
            with st.form(f"rename_chat_{current_chat_id}"):
                renamed_title = st.text_input(
                    "聊天標題",
                    value=titles.get(current_chat_id, "新對話"),
                    max_chars=80,
                    key=f"rename_title_{current_chat_id}",
                )
                rename_submitted = st.form_submit_button("儲存標題", use_container_width=True)
                if rename_submitted:
                    clean_title = renamed_title.strip()
                    if not clean_title:
                        st.warning("聊天標題不能是空白。")
                    else:
                        def rename_latest(current):
                            index = normalize_general_chat_index(current)
                            for item in index:
                                if item.get("id") == current_chat_id:
                                    item["title"] = clean_title
                                    item["updated_at"] = datetime.now().isoformat(timespec="seconds")
                                    break
                            return index

                        st.session_state.general_chat_index = mutate_state(
                            CONVERSATION_DIR,
                            "general_chat_index",
                            rename_latest,
                            default=[],
                        )
                        st.rerun()
        st.button(
            "🗑️ 刪除目前聊天",
            on_click=delete_current_general_chat,
            use_container_width=True,
            help="永久刪除目前聊天及其中保存的產出檔案。",
        )
        st.divider()
    message_key = f"general_chat_{st.session_state.active_general_chat_id}"
    if message_key not in st.session_state:
        st.session_state[message_key] = load_conversation(CONVERSATION_DIR, message_key)
else:
    message_key = "knowledge_messages"
job_state_key = f"active_job_{message_key}"
active_job_id = st.session_state.get(job_state_key)
stored_messages = st.session_state[message_key]
if not active_job_id and stored_messages:
    last_user = next((item for item in reversed(stored_messages) if item.get("role") == "user"), None)
    if last_user and last_user.get("job_id"):
        candidate_id = last_user["job_id"]
        answered = any(
            item.get("role") == "assistant" and item.get("job_id") == candidate_id
            for item in stored_messages
        )
        candidate = None if answered else get_chat_job(
            candidate_id,
            approval_owner=str(st.session_state["approval_session_nonce"]),
        )
        if candidate and candidate.get("status") in {
            "queued", "running", "awaiting_approval", "cancelling", "committing",
            "complete", "cancelled", "failed",
        }:
            st.session_state[job_state_key] = candidate_id
            active_job_id = candidate_id
active_job = get_chat_job(
    active_job_id,
    approval_owner=str(st.session_state["approval_session_nonce"]),
)
if (
    active_job
    and active_job.get("status") == "failed"
    and (
        active_job.get("stage") == "可從檢查點續跑"
        or active_job.get("error") in {
            "應用程式重新啟動造成任務中斷",
            "執行程序中斷或租約過期",
        }
    )
    and not st.session_state.get(f"auto_resumed_{active_job_id}")
):
    interrupted_user = next(
        (
            item for item in reversed(stored_messages)
            if item.get("role") == "user" and item.get("job_id") == active_job_id
        ),
        None,
    )
    if interrupted_user:
        st.session_state[f"auto_resumed_{active_job_id}"] = True
        stored_messages = remove_conversation_job(
            CONVERSATION_DIR, message_key, active_job_id
        )
        st.session_state[message_key] = stored_messages
        st.session_state[f"pending_edit_{message_key}"] = interrupted_user.get(
            "prompt", interrupted_user.get("content", "")
        )
        st.session_state[f"retry_paths_{message_key}"] = interrupted_user.get("task_input_paths", [])
        st.session_state[f"retry_roles_{message_key}"] = interrupted_user.get("task_input_roles", {})
        st.session_state[f"retry_role_modes_{message_key}"] = interrupted_user.get(
            "task_input_role_modes", {}
        )
        forget_chat_job(active_job_id)
        st.session_state.pop(job_state_key, None)
        st.rerun()
if active_job and active_job["status"] in {"complete", "cancelled"}:
    st.session_state[message_key] = load_conversation(CONVERSATION_DIR, message_key)
    forget_chat_job(active_job_id)
    st.session_state.pop(job_state_key, None)
    active_job_id = None
    active_job = None
messages = st.session_state[message_key]

if is_chat:
    st.title("💬 BDBU 一般聊天")
    st.caption(f"模型：{active_model}　｜　自由對話模式，不讀取知識庫")
else:
    st.title("📚 BDBU 知識庫內容助理")
    st.caption(f"模型：{active_model}　｜　依據知識庫與任務附件產生內容及檔案")

kb_files = sorted(path for path in KB_DIR.iterdir() if path.is_file())
task_files = []
format_choice = "自動判斷"
top_k = int(saved_mode_settings["top_k"])
knowledge_retrieval_mode = str(saved_mode_settings.get("knowledge_retrieval_mode", "off"))
knowledge_rerank_enabled = bool(saved_mode_settings.get("knowledge_rerank_enabled", False))
document_strategy = saved_mode_settings["document_strategy"]
computer_use_enabled = False
computer_use_max_steps = int(saved_mode_settings["computer_use_max_steps"])
computer_use_requested = False
agent_tools_enabled = False if is_chat else bool(saved_mode_settings["agent_tools_enabled"])
agent_max_rounds = int(saved_mode_settings["agent_max_rounds"])

with st.sidebar:
    if not is_chat:
        st.header("知識庫")
        kb_uploads = st.file_uploader(
            "上傳知識庫檔案（會保存在本機）",
            type=SUPPORTED_TYPES,
            accept_multiple_files=True,
            key=f"kb_{st.session_state.uploader_version}",
        )
        if st.button("加入知識庫", use_container_width=True, disabled=not kb_uploads):
            for uploaded in kb_uploads:
                save_uploaded_file(uploaded, KB_DIR)
            st.session_state.uploader_version += 1
            st.rerun()
        st.caption(f"目前共 {len(kb_files)} 個知識庫檔案")
        ocr_status = pdf_ocr_status()
        if ocr_status["available"]:
            st.caption("掃描 PDF OCR：" + ocr_status["message"])
        else:
            st.info(
                "掃描 PDF OCR 未就緒（只影響純圖片掃描 PDF）。"
                "一般含文字層的 PDF 仍可正常使用。"
            )
        with st.expander("PDF OCR 環境診斷", expanded=False):
            tesseract_status = ocr_status["tesseract"]
            pdftoppm_status = ocr_status["pdftoppm"]
            st.write(
                f"Tesseract：{'可用' if tesseract_status['available'] else '缺少'}"
                + (f"（{tesseract_status.get('version') or tesseract_status.get('path')}）"
                   if tesseract_status["available"] else "")
            )
            st.write(
                f"Poppler pdftoppm：{'可用' if pdftoppm_status['available'] else '缺少'}"
            )
            st.write(
                "OCR 語言包："
                + ("、".join(ocr_status["installed_languages"]) or "無法讀取")
            )
            st.write(
                f"設定：{ocr_status['languages']}，{ocr_status['dpi']} DPI，"
                f"單次上限 {ocr_status['max_pages']} 頁"
            )
            for issue in ocr_status["issues"]:
                st.error(issue["message"])
            if st.button("PDF OCR 重新檢查", use_container_width=True):
                clear_pdf_ocr_status_cache()
                st.rerun()

        st.subheader("🔎 知識檢索引擎")
        retrieval_mode_labels = {
            "off": "原生檢索（FTS5＋向量）",
            "shadow": "比較觀察（答案不變）",
            "hybrid": "LlamaIndex 混合檢索",
        }
        knowledge_retrieval_mode = st.selectbox(
            "檢索模式",
            ["off", "shadow", "hybrid"],
            format_func=lambda value: retrieval_mode_labels[value],
            key=f"knowledge_retrieval_mode_{settings_scope}",
            help=(
                "原生只使用現有檢索；比較觀察會雙跑但不改答案；"
                "LlamaIndex 混合會正式以 BM25＋原生向量 fusion 排序。"
            ),
        )
        KNOWLEDGE_INDEX.set_llamaindex_mode(knowledge_retrieval_mode)
        if knowledge_retrieval_mode == "shadow":
            st.info("目前是比較觀察模式：LlamaIndex 會執行，但不會改變本次答案。")
        elif knowledge_retrieval_mode == "hybrid":
            st.success("LlamaIndex 混合檢索已正式套用於知識庫結果。")
        else:
            st.caption("LlamaIndex 已停用，只使用原生 FTS5＋向量檢索。")

        embedding_status = KNOWLEDGE_INDEX.embedding_status()
        if embedding_status["configured"]:
            st.caption(
                f"語意索引：{embedding_status['backend']}｜"
                f"{embedding_status['semantic_chunks']}/{embedding_status['total_chunks']} 片段｜"
                f"{embedding_status['dimensions']} 維"
            )
            vector_index = embedding_status.get("vector_index", {})
            st.caption(
                f"向量查詢：{vector_index.get('backend', 'exact-cosine')}｜"
                f"ANN 門檻 {vector_index.get('ann_threshold', 5000):,} 片段｜"
                f"{vector_index.get('message', '')}"
            )
            if embedding_status.get("error"):
                st.warning(f"Embedding 已退回備援搜尋：{embedding_status['error']}")
            render_embedding_rebuild_control()
        else:
            st.caption("語意索引：FTS5＋offline-hash（未設定 LOCAL_EMBEDDING_MODEL）")
        llamaindex = embedding_status.get("llamaindex", {})
        if llamaindex.get("error"):
            st.warning(f"LlamaIndex 已退回原生檢索：{llamaindex['error']}")
        with st.expander("檢索執行指標", expanded=bool(llamaindex.get("last_audit"))):
            retrieval_audit = llamaindex.get("last_audit", {})
            if not retrieval_audit:
                st.caption("尚無檢索記錄；執行一次知識庫對話後會顯示比較。")
            else:
                st.metric("原生檢索時間", f"{float(retrieval_audit.get('native_ms', 0)):.1f} ms")
                if knowledge_retrieval_mode != "off":
                    st.metric("LlamaIndex BM25 時間", f"{float(retrieval_audit.get('bm25_ms', 0)):.1f} ms")
                    st.metric("前 K 結果重疊率", f"{float(retrieval_audit.get('overlap_at_k', 0)) * 100:.0f}%")
                    st.metric("混合結果變更率", f"{float(retrieval_audit.get('hybrid_change_ratio', 0)) * 100:.0f}%")
                    st.caption(
                        f"來源覆蓋：原生 {int(retrieval_audit.get('native_sources', 0))} 個 → "
                        f"混合 {int(retrieval_audit.get('hybrid_sources', 0))} 個"
                    )
                st.caption(
                    "BM25 索引："
                    + ("已快取" if llamaindex.get("index_cached") else "尚未建立")
                )
        for path in kb_files:
            st.text(f"• {path.name}")
        if st.button("清空知識庫", use_container_width=True, disabled=not kb_files):
            for path in kb_files:
                path.unlink()
            st.rerun()
        st.divider()

    st.header("一般聊天設定" if is_chat else "知識內容產製設定")
    st.caption("此設定檔與另一個模式完全獨立，並會保存在本機。")
    system_prompt = st.text_area("系統提示詞", height=140, key=f"system_prompt_{settings_scope}")
    st.button(
        "還原此模式的預設提示詞",
        key=f"reset_system_prompt_{settings_scope}",
        on_click=lambda scope=settings_scope: st.session_state.update({
            f"system_prompt_{scope}": MODE_DEFAULTS[scope]["system_prompt"]
        }),
        use_container_width=True,
    )
    temperature = st.slider("Temperature", 0.0, 2.0, step=0.1, key=f"temperature_{settings_scope}")
    response_speed = st.select_slider(
        "回覆速度",
        options=["快速", "平衡", "完整"],
        key=f"response_speed_{settings_scope}",
        help=(
            "只控制回答篇幅與說明完整度，不再自動改變網路研究深度。"
        ),
    )
    web_enabled = st.toggle(
        "🌐 自動搜尋網路",
        key=f"web_enabled_{settings_scope}",
        help="搜尋公開網頁並在回答下方提供可點擊來源。",
    )
    research_mode = st.selectbox(
        "網路研究模式",
        ["自動判斷", "快速查詢", "深度研究"],
        key=f"research_mode_{settings_scope}",
        help=(
            "自動判斷只在題目明確要求深入研究、交叉驗證或趨勢分析時使用深度研究；"
            "快速查詢限制研究流程；深度研究會執行多查詢、全文證據與引用驗證。"
        ),
        disabled=not web_enabled,
    )
    reasoning_level = st.select_slider("推理程度", options=["低", "中", "高"], key=f"reasoning_level_{settings_scope}")
    web_result_count = None
    if web_enabled:
        st.caption("自動收集搜尋引擎可取得的來源，不設定人工筆數上限。")
    if not is_chat:
        agent_tools_enabled = st.toggle(
            "🧰 允許自動路由使用多步驟 Agent",
            key=f"agent_tools_enabled_{settings_scope}",
            help=(
                "深度研究或程式類任務等路由需要時才啟用 Agent；"
                "單次知識問答與正式文件仍使用可驗證的直接管線。"
                "不提供 Computer Use 或完整本機存取。"
            ),
        )
        if agent_tools_enabled:
            agent_max_rounds = st.slider(
                "最大工具輪次", 1, 12, key=f"agent_max_rounds_{settings_scope}",
            )
            st.caption("需要程式、PowerShell 或桌面操作時，請改用「自訂 Agent 任務」。")
    if not is_chat:
        top_k = st.slider("擷取知識片段數", 3, 30, key=f"top_k_{settings_scope}")
        knowledge_rerank_enabled = st.toggle(
            "模型重新排序知識候選（較慢）",
            key=f"knowledge_rerank_enabled_{settings_scope}",
            help="FTS5 結果不明確時，使用目前聊天模型重新排序候選片段；不需要 Embedding Model。",
        )
        document_strategy = st.selectbox(
            "文件產製策略",
            ["完整內容優先", "嚴格版面", "版面優先", "摘要優先"],
            key=f"document_strategy_{settings_scope}",
            help="完整內容優先會增頁保留全部內容；嚴格版面不新增或壓縮定位槽且禁止靜默降級；版面優先會盡量維持頁數；摘要優先只保留每章重點。",
        )
    if st.button("清除本模式對話", use_container_width=True, key=f"clear_{message_key}"):
        old_job_id = st.session_state.pop(job_state_key, None)
        cancel_chat_job(old_job_id)
        forget_chat_job(old_job_id)
        st.session_state[message_key] = []
        save_conversation(CONVERSATION_DIR, message_key, [])
        st.rerun()

    local_paths = []
    local_path_text = ""
    external_tool_context = ""

    save_state(
        CONVERSATION_DIR,
        f"{settings_scope}_settings",
        {
            "model": active_model,
            "system_prompt": system_prompt,
            "temperature": temperature,
            "response_speed": response_speed,
            "research_mode": research_mode,
            "reasoning_level": reasoning_level,
            "web_enabled": web_enabled,
            "agent_tools_enabled": agent_tools_enabled,
            "agent_max_rounds": agent_max_rounds,
            "computer_use_requested": computer_use_requested,
            "computer_use_max_steps": computer_use_max_steps,
            "top_k": top_k,
            "knowledge_retrieval_mode": knowledge_retrieval_mode,
            "knowledge_rerank_enabled": knowledge_rerank_enabled,
            "document_strategy": document_strategy,
            "local_paths": local_path_text,
        },
    )

for message_index, message in enumerate(messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("task_route"):
            route = message["task_route"]
            web_label = "使用網路" if route.get("use_web") else "略過網路"
            agent_label = "多步驟 Agent" if route.get("use_agent_loop") else "直接處理"
            with st.expander(f"🧭 任務路由：{route.get('label', '自動判斷')}｜{web_label}｜{agent_label}"):
                for reason in route.get("reasons", []):
                    st.write(f"• {reason}")
                st.caption(f"建議最大工具輪次：{route.get('recommended_rounds', 1)}")
        if message.get("workflow"):
            workflow = message["workflow"]
            with st.expander(f"⚙️ 工作流執行紀錄（{len(workflow.get('events', []))} 個階段）"):
                st.progress(int(workflow.get("progress", 100)), text=workflow.get("stage", "已完成"))
                for event in workflow.get("events", []):
                    timestamp = str(event.get("time", ""))[-8:]
                    st.markdown(
                        f"`{timestamp}` **{event.get('progress', 0)}%｜{event.get('stage', '')}**  \n"
                        f"{event.get('detail', '')}"
                    )
        if message.get("warnings"):
            with st.expander(f"⚠️ 任務降級與恢復資訊（{len(message['warnings'])}）"):
                st.json(message["warnings"])
        if message.get("knowledge_audit"):
            audit = message["knowledge_audit"]
            coverage = audit.get("coverage_ratio")
            status_label = "通過" if audit.get("status") == "pass" else "需要檢查"
            coverage_label = "不適用" if coverage is None else f"{float(coverage):.0%}"
            with st.expander(f"📚 知識覆蓋報告：{status_label}｜{coverage_label}"):
                st.write(f"已引用知識片段：{audit.get('cited_chunks', 0)} / {audit.get('available_chunks', 0)}")
                st.write(f"有知識依據的段落：{audit.get('supported_claims', 0)}")
                st.write(f"未附知識引用的事實段落：{audit.get('uncited_claims', 0)}")
                if audit.get("missing_sections"):
                    st.warning("缺少章節：" + "、".join(audit["missing_sections"]))
                if audit.get("invalid_citations"):
                    invalid_ids = sorted({
                        item
                        for detail in audit.get("details", [])
                        for item in detail.get("missing_ids", [])
                    })
                    st.error(
                        f"無效知識引用共 {audit['invalid_citations']} 段"
                        + (("：" + "、".join(invalid_ids)) if invalid_ids else "")
                    )
                if audit.get("details"):
                    st.dataframe(audit["details"], use_container_width=True, hide_index=True)
        if message.get("knowledge_map"):
            knowledge_map = message["knowledge_map"]
            insufficient = sum(1 for item in knowledge_map if item.get("status") != "ready")
            with st.expander(
                f"🗂️ 章節—來源對照（{len(knowledge_map)} 章；{insufficient} 章需補充資料）"
            ):
                st.dataframe(knowledge_map, use_container_width=True, hide_index=True)
        if message.get("model_routing"):
            routing = message["model_routing"]
            st.caption(f"模型路由：{routing.get('selected', '')}｜{routing.get('reason', '')}")
        if message.get("generation_audit"):
            generation = message["generation_audit"]
            continuations = int(generation.get("continuations", 0) or 0)
            raw_finish_reasons = generation.get("finish_reasons", []) or ["未回報"]
            finish_labels = {
                "stop": "stop（正常結束）",
                "length": "length（達到長度上限）",
                "max_tokens": "max_tokens（達到長度上限）",
                "max_completion_tokens": "max_completion_tokens（達到長度上限）",
                "not_reported": "未回報",
            }
            finish_reasons = " → ".join(
                finish_labels.get(str(reason).casefold(), str(reason))
                for reason in raw_finish_reasons
            )
            status = "正常結束" if generation.get("complete", True) else "可能中斷"
            st.caption(
                f"模型傳輸：{status}｜服務端訊號：{finish_reasons}"
                + (f"｜已自動接續 {continuations} 次" if continuations else "")
            )
        if message.get("content_postprocess_audit"):
            postprocess = message["content_postprocess_audit"]
            retention = float(postprocess.get("verified_retention_ratio", 1.0) or 0.0)
            preserved = int(postprocess.get("unverified_claims_preserved", 0) or 0)
            removed = int(postprocess.get("contradicted_claims", 0) or 0)
            st.caption(
                f"交付後處理：{postprocess.get('status', '未記錄')}"
                f"｜引用 QA 後已驗證內容保留 {retention:.0%}"
                + (f"｜另保留 {preserved} 項待驗證初稿" if preserved else "")
                + (f"｜移除 {removed} 項矛盾主張" if removed else "")
            )
            if preserved:
                st.warning(
                    "回答曾被引用 QA 大幅縮減；系統已將證據不足但未矛盾的"
                    "初稿移至「待驗證的初稿內容」，不會當成已證實結論。"
                )
        if message.get("response_depth_audit", {}).get("required"):
            stored_depth = message["response_depth_audit"]
            # Re-evaluate saved answers with the current detector so a refined
            # rule also fixes historical false warnings after page refresh.
            depth = audit_response_depth(message.get("content", ""), required=True)
            depth["attempts"] = stored_depth.get("attempts", [])
            depth_status = "完整" if depth.get("complete") else "仍需補強"
            expansions = sum(
                1 for item in depth.get("attempts", []) if item.get("phase") == "expanded"
            )
            missing = "、".join(
                item.get("message", "") for item in depth.get("issues", [])
                if item.get("message")
            )
            st.caption(
                f"回答深度：{depth_status}｜公開分析 {depth.get('public_reasoning_units', 0)} 個單位"
                f"｜引用證據 {depth.get('evidence_claims', 0)} 個單位"
                + (f"｜已自動補強 {expansions} 次" if expansions else "")
            )
            if missing:
                st.warning("完整回答仍缺少：" + missing)
        if message.get("template_previews"):
            with st.expander(f"🧩 範本編譯預覽（{len(message['template_previews'])}）"):
                for preview in message["template_previews"]:
                    st.markdown(
                        f"**{preview.get('name', '')}**｜{preview.get('template_id', '')}｜"
                        f"{len(preview.get('sections', []))} 章｜"
                        f"{preview.get('writable_tables', preview.get('tables', 0))} 個可寫表格｜"
                        f"{preview.get('required_tables', 0)} 個必填表格｜"
                        f"{preview.get('fields', 0)} 個欄位"
                    )
                    if preview.get("missing_fonts"):
                        st.warning(
                            "產製前字型預檢：本機缺少 "
                            + "、".join(preview.get("missing_fonts", []))
                        )
                    st.dataframe(preview.get("sections", []), use_container_width=True, hide_index=True)
        if message.get("artifact"):
            artifact = message["artifact"]
            render_artifact_download(
                artifact, f"{message_key}_{message.get('id', id(message))}_single"
            )
        for artifact_index, artifact in enumerate(message.get("artifacts", [])):
            render_artifact_download(
                artifact,
                f"{message_key}_{message.get('id', id(message))}_{artifact_index}",
            )
            if artifact.get("qa"):
                st.caption(f"文件 QA：{artifact['qa'].get('status')}｜{artifact['qa'].get('message', '')}")
        if message.get("sources"):
            with st.expander(f"🌐 網路來源（{len(message['sources'])}）"):
                for index, source in enumerate(message["sources"], 1):
                    citation_id = source.get("citation_id", index)
                    quality = f"品質：{source.get('quality_label', '未評分')} {source.get('quality_score', '')}"
                    fetch = "已讀取全文" if source.get("fetch_status") == "ok" else "僅搜尋摘要"
                    version = source.get("source_version")
                    version_label = f" v{version}" if version else ""
                    snapshot_label = ""
                    if "source_snapshot_complete" in source:
                        snapshot_label = (
                            "完整快照" if source.get("source_snapshot_complete")
                            else f"截斷快照（{int(source.get('source_snapshot_chars') or 0):,} 字）"
                        )
                    integrity = f"｜{snapshot_label}" if snapshot_label else ""
                    adoption = source.get("adoption_status", "legacy")
                    conflict = source.get("conflict_status", "clear")
                    st.markdown(
                        f"**[S{citation_id}{version_label}] [{source['title']}]({source['url']})**  \n"
                        f"{quality}｜{fetch}{integrity}｜採用：{adoption}｜矛盾：{conflict}  \n"
                        f"{source.get('snippet', '')}"
                    )
        if message.get("preparation_timing") or message.get("workflow_timing"):
            preparation = message.get("preparation_timing") or {}
            workflow_timing = message.get("workflow_timing") or {}
            total = float(preparation.get("total_seconds", 0) or 0) + float(
                workflow_timing.get("total_seconds", 0) or 0
            )
            with st.expander(f"⏱️ 階段延遲監控｜總計 {total:.1f} 秒"):
                rows = []
                for item in preparation.get("stages", []):
                    rows.append({"階段": f"前處理／{item.get('stage', '')}", "秒數": item.get("seconds", 0)})
                for item in workflow_timing.get("stages", []):
                    rows.append({"階段": item.get("stage", ""), "秒數": item.get("seconds", 0)})
                for index, item in enumerate(workflow_timing.get("model_calls", []), 1):
                    rows.append({"階段": f"模型呼叫 {index}／佇列等待", "秒數": item.get("queue_wait_seconds", 0)})
                    rows.append({"階段": f"模型呼叫 {index}／首字", "秒數": item.get("first_text_seconds", 0)})
                    rows.append({"階段": f"模型呼叫 {index}／完成", "秒數": item.get("total_seconds", 0)})
                if rows:
                    st.dataframe(rows, use_container_width=True, hide_index=True)
                    if source.get("quality_dimensions"):
                        st.caption("五維品質：" + "｜".join(
                            f"{key} {value}" for key, value in source["quality_dimensions"].items()
                        ))
        if message.get("research_plans"):
            with st.expander(f"🧭 多查詢研究計畫（{len(message['research_plans'])}）"):
                for plan_index, plan in enumerate(message["research_plans"], 1):
                    st.markdown(f"**研究批次 {plan_index}**")
                    st.json(plan)
        if message.get("citation_audit"):
            audit = message["citation_audit"]
            total_issues = audit.get("uncited_sentences", 0) + audit.get("invalid_sentences", 0)
            audit_label = "通過" if total_issues == 0 else f"仍有 {total_issues} 個待確認項目"
            with st.expander(f"🔎 逐句引用驗證：{audit_label}"):
                st.json({key: value for key, value in audit.items() if key != "details"})
                for item in audit.get("details", []):
                    if item.get("status") != "ok":
                        st.write(item)
        if message.get("computer_use"):
            computer_result = message["computer_use"]
            with st.expander(f"🖥️ Computer Use 操作紀錄（{len(computer_result.get('actions', []))} 步）"):
                st.write(computer_result.get("summary", ""))
                for action_line in computer_result.get("actions", []):
                    st.text(action_line)
        if message.get("tool_trace"):
            with st.expander(f"🧰 Agent 工具執行紀錄（{len(message['tool_trace'])}）"):
                for trace_index, item in enumerate(message["tool_trace"], 1):
                    st.markdown(f"**{trace_index}. {item.get('tool', 'unknown')}**")
                    if item.get("arguments"):
                        st.json(item["arguments"])
                    st.code(item.get("error") or item.get("result", ""), language="text")
        if message["role"] == "user":
            with st.expander("✏️ 編輯已送出的訊息"):
                edited_prompt = st.text_area(
                    "訊息內容",
                    value=message.get("prompt", message["content"]),
                    key=f"edit_text_{message_key}_{message_index}",
                )
                if st.button("儲存並重新回答", key=f"edit_submit_{message_key}_{message_index}", type="primary"):
                    if edited_prompt.strip():
                        old_job_id = st.session_state.pop(job_state_key, None)
                        cancel_chat_job(old_job_id)
                        forget_chat_job(old_job_id)
                        st.session_state[message_key] = truncate_conversation_at_job(
                            CONVERSATION_DIR,
                            message_key,
                            str(message.get("job_id") or ""),
                            message_id=message.get("id"),
                        )
                        prune_conversation_sources(
                            SOURCE_DATABASE,
                            message_key,
                            citation_ids_in_messages(st.session_state[message_key]),
                        )
                        st.session_state[f"pending_edit_{message_key}"] = edited_prompt.strip()
                        st.session_state[f"retry_paths_{message_key}"] = message.get("task_input_paths", [])
                        st.session_state[f"retry_roles_{message_key}"] = message.get("task_input_roles", {})
                        st.session_state[f"retry_role_modes_{message_key}"] = message.get("task_input_role_modes", {})
                        st.rerun()
                    else:
                        st.warning("訊息內容不能是空白。")


@st.fragment(run_every=1.0)
def render_active_response() -> None:
    job_id = st.session_state.get(job_state_key)
    approval_session_nonce = str(st.session_state["approval_session_nonce"])
    snapshot = get_chat_job(job_id, approval_owner=approval_session_nonce)
    if not snapshot:
        return
    if snapshot["status"] in {"queued", "running", "awaiting_approval", "cancelling", "committing"}:
        with st.chat_message("assistant"):
            stage = snapshot.get("stage") or "背景處理"
            progress = int(snapshot.get("progress") or 0)
            st.progress(progress, text=f"{progress}%｜{stage}")
            st.caption(snapshot.get("detail") or "模型正在背景處理；切換工作區不會中斷。")
            if snapshot.get("live_output"):
                with st.expander("📝 執行內容／模型輸出預覽", expanded=True):
                    st.markdown(snapshot["live_output"] + " ▌")
            with st.expander(f"⚙️ 各階段進度（{len(snapshot.get('events', []))}）"):
                st.caption("顯示可稽核的工作階段與工具操作，不顯示模型私密推理內容。")
                for event in snapshot.get("events", []):
                    timestamp = str(event.get("time", ""))[-8:]
                    st.markdown(
                        f"`{timestamp}` **{event.get('progress', 0)}%｜{event.get('stage', '')}**  \n"
                        f"{event.get('detail', '')}"
                    )
            if snapshot["status"] == "awaiting_approval":
                approval = snapshot.get("approval_request") or {}
                st.warning(approval.get("summary", "Agent 正在等待本機操作核准"))
                preview = approval.get("preview") or {}
                with st.expander("檢視這次將實際執行的內容", expanded=True):
                    if preview.get("cwd"):
                        st.caption(f"工作目錄：{preview['cwd']}")
                    if preview.get("timeout"):
                        st.caption(f"逾時：{preview['timeout']} 秒")
                    if preview.get("path"):
                        st.caption(f"目標路徑：{preview['path']}")
                    st.code(
                        str(preview.get("content") or "（沒有文字內容）"),
                        language=str(preview.get("language") or "text"),
                    )
                with st.expander("稽核參數（敏感內容雜湊）"):
                    st.json(approval.get("arguments", {}), expanded=True)
                if snapshot.get("approval_local"):
                    approve_col, reject_col = st.columns(2)
                    if approve_col.button("允許這次操作", key=f"approve_{job_id}", type="primary"):
                        resolve_job_approval(
                            job_id, True, approval_owner=approval_session_nonce
                        )
                        st.rerun()
                    if reject_col.button("拒絕這次操作", key=f"reject_{job_id}"):
                        resolve_job_approval(
                            job_id, False, approval_owner=approval_session_nonce
                        )
                        st.rerun()
                else:
                    st.error("完整操作預覽只保留在原執行程序；本頁面不能在看不到實際內容時代為核准。")
                # Cancelling does not authorize the proposed side effect and
                # therefore must remain available after a browser/session
                # refresh even when approval ownership cannot be recovered.
                if st.button("⏹ 中斷整個任務", key=f"stop_approval_{message_key}_{job_id}"):
                    if not cancel_chat_job(job_id):
                        st.warning("任務已由其他程序接管或已結束；請重新整理以取得最新狀態。")
                    st.rerun()
            elif snapshot["status"] in {"queued", "running"}:
                if st.button("⏹️ 停止生成", key=f"stop_{message_key}_{job_id}", type="secondary"):
                    cancel_chat_job(job_id)
                    st.rerun()
            else:
                if snapshot["status"] == "committing":
                    st.info("回答已進入原子提交階段，正在安全寫入對話。")
                else:
                    st.warning("正在中斷模型連線…")
        return
    if snapshot["status"] in {"complete", "cancelled"}:
        st.session_state[message_key] = load_conversation(CONVERSATION_DIR, message_key)
        forget_chat_job(job_id)
        st.session_state.pop(job_state_key, None)
        st.rerun()
    if snapshot["status"] == "failed":
        with st.chat_message("assistant"):
            st.error(f"任務執行失敗：{snapshot['error']}")
            if snapshot.get("events"):
                with st.expander("⚙️ 失敗前的工作流紀錄", expanded=True):
                    for event in snapshot["events"]:
                        timestamp = str(event.get("time", ""))[-8:]
                        st.markdown(
                            f"`{timestamp}` **{event.get('progress', 0)}%｜{event.get('stage', '')}**  \n"
                            f"{event.get('detail', '')}"
                        )
            if st.button("重新產生回答", key=f"retry_{message_key}_{job_id}"):
                current_messages = st.session_state[message_key]
                failed_user = current_messages[-1] if current_messages and current_messages[-1].get("job_id") == job_id else None
                if failed_user:
                    st.session_state[message_key] = remove_conversation_job(
                        CONVERSATION_DIR, message_key, job_id
                    )
                    prune_conversation_sources(
                        SOURCE_DATABASE,
                        message_key,
                        citation_ids_in_messages(st.session_state[message_key]),
                    )
                    st.session_state[f"pending_edit_{message_key}"] = failed_user.get("prompt", failed_user["content"])
                    st.session_state[f"retry_paths_{message_key}"] = failed_user.get("task_input_paths", [])
                    st.session_state[f"retry_roles_{message_key}"] = failed_user.get("task_input_roles", {})
                    st.session_state[f"retry_role_modes_{message_key}"] = failed_user.get("task_input_role_modes", {})
                forget_chat_job(job_id)
                st.session_state.pop(job_state_key, None)
                st.rerun()


render_active_response()

if is_chat:
    task_files = st.file_uploader(
        "附加檔案（選用；可上傳文字、圖片與文件）",
        type=SUPPORTED_TYPES + ["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
        key=f"chat_files_{st.session_state.uploader_version}",
    )
else:
    st.subheader("提出任務")
    task_files = st.file_uploader(
        "本次任務附件（不會加入永久知識庫）", type=SUPPORTED_TYPES + ["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True, key=f"task_{st.session_state.uploader_version}",
    )
    format_choice = st.selectbox("交付格式", ["自動判斷"] + list(FORMAT_INFO), help="自動判斷會依照任務敘述中的檔案格式關鍵字選擇。")

attachment_role_labels = ["自動判斷", "輸出範本", "參考資料", "待轉換來源"]
attachment_role_choices = {}
role_candidates = [
    (f"upload:{uploaded.name}", uploaded.name)
    for uploaded in task_files or [] if Path(uploaded.name).suffix.lower() == ".docx"
] + [
    (f"path:{path.resolve()}", path.name)
    for path in local_paths if path.is_file() and path.suffix.lower() == ".docx"
]
if role_candidates:
    with st.expander("📎 Word 附件用途", expanded=True):
        st.caption("只有「輸出範本」會保留原始排版；參考資料只提供內容，不會被誤當成套版文件。")
        for role_key, role_name in role_candidates:
            attachment_role_choices[role_key] = st.selectbox(
                role_name,
                attachment_role_labels,
                key=f"attachment_role_{message_key}_{uuid.uuid5(uuid.NAMESPACE_URL, role_key).hex[:12]}",
            )

placeholder = "輸入訊息，按 Enter 傳送…" if is_chat else "描述要產出的內容、格式、語氣與限制，按 Enter 傳送…"
pending_edit_prompt = st.session_state.pop(f"pending_edit_{message_key}", None)
submitted_prompt = st.chat_input(
    placeholder,
    disabled=bool(get_chat_job(
        st.session_state.get(job_state_key),
        approval_owner=str(st.session_state["approval_session_nonce"]),
    )),
)
prompt = pending_edit_prompt if pending_edit_prompt is not None else submitted_prompt
if prompt:
    retry_role_map = st.session_state.pop(f"retry_roles_{message_key}", {})
    retry_role_mode_map = st.session_state.pop(f"retry_role_modes_{message_key}", {})
    display_prompt = prompt
    if task_files:
        display_prompt += "\n\n附件：" + "、".join(file.name for file in task_files)
    valid_local_paths = [path for path in local_paths if path.is_file()]
    retry_root = TASK_INPUT_DIR.resolve()
    for retry_value in st.session_state.pop(f"retry_paths_{message_key}", []):
        retry_path = Path(str(retry_value)).resolve()
        if retry_path.is_relative_to(retry_root) and retry_path.is_file() and retry_path not in valid_local_paths:
            valid_local_paths.append(retry_path)
    if valid_local_paths:
        display_prompt += "\n\n本機附件：" + "、".join(path.name for path in valid_local_paths)
    attachment_names = [file.name for file in task_files or []] + [path.name for path in valid_local_paths]
    task_route = route_task(
        prompt,
        is_chat=is_chat,
        web_requested=web_enabled,
        attachment_names=attachment_names,
        knowledge_available=bool(kb_files),
        response_speed=response_speed,
        research_mode=research_mode,
        reasoning_level=reasoning_level,
    )
    if is_chat:
        task_route = {**task_route, "use_agent_loop": False, "recommended_rounds": 1}
    effective_web_enabled = task_route["use_web"]
    effective_agent_tools_enabled = (not is_chat) and agent_tools_enabled and (
        task_route["use_agent_loop"] or computer_use_enabled
    )
    effective_agent_rounds = min(agent_max_rounds, task_route["recommended_rounds"])
    def resolve_attachment_role(name: str, *, key: str = "", persisted_path: str = "") -> str:
        selected = attachment_role_choices.get(key) or retry_role_mode_map.get(persisted_path)
        if not selected:
            # Old conversations persisted only the resolved role.  Re-evaluate
            # legacy "reference" entries so newly improved intent detection is
            # also effective when the user presses Retry.
            legacy_role = retry_role_map.get(persisted_path)
            selected = legacy_role if legacy_role in {"template", "source"} else "自動判斷"
        return resolve_role_choice(
            name, selected=selected, task_type=task_route["task_type"], prompt=prompt
        )

    persisted_task_inputs = []
    task_input_roles = {}
    task_input_role_modes = {}
    try:
        staged_uploads = stage_uploaded_files(task_files or [], TASK_INPUT_DIR)
    except AttachmentStagingError as exc:
        st.session_state[f"pending_edit_{message_key}"] = prompt
        st.error(str(exc))
        st.info("本次訊息尚未送出；請移除無法讀取的附件後再試。")
        st.stop()
    for uploaded, staged in zip(task_files or [], staged_uploads):
        saved_path = staged["path"]
        persisted_task_inputs.append(saved_path)
        task_input_roles[saved_path] = resolve_attachment_role(
            staged["name"], key=f"upload:{uploaded.name}", persisted_path=saved_path
        )
        task_input_role_modes[saved_path] = (
            attachment_role_choices.get(f"upload:{uploaded.name}")
            or retry_role_mode_map.get(saved_path)
            or "自動判斷"
        )
    persisted_task_inputs.extend(
        str(path) for path in valid_local_paths if path.resolve().is_relative_to(retry_root)
    )
    for path in valid_local_paths:
        if path.resolve().is_relative_to(retry_root):
            path_key = str(path)
            task_input_roles[path_key] = resolve_attachment_role(
                path.name, key=f"path:{path.resolve()}", persisted_path=path_key
            )
            task_input_role_modes[path_key] = (
                attachment_role_choices.get(f"path:{path.resolve()}")
                or retry_role_mode_map.get(path_key)
                or "自動判斷"
            )
    job_id = str(uuid.uuid4())
    user_message = {
        "role": "user", "content": display_prompt, "prompt": prompt, "id": len(messages),
        "job_id": job_id,
        "task_input_paths": list(dict.fromkeys(persisted_task_inputs)),
        "task_input_roles": task_input_roles,
        "task_input_role_modes": task_input_role_modes,
    }
    messages = append_conversation_message(
        CONVERSATION_DIR, message_key, user_message
    )
    st.session_state[message_key] = messages
    if is_chat:
        conversation_id = st.session_state.active_general_chat_id
        def touch_latest(current):
            index = normalize_general_chat_index(current)
            current_item = next(
                (item for item in index if item.get("id") == conversation_id), None
            )
            if current_item is None:
                current_item = {"id": conversation_id, "title": "新對話"}
            if current_item.get("title") in {None, "", "新對話"}:
                current_item["title"] = (
                    prompt.strip().replace("\n", " ")[:28] or "新對話"
                )
            current_item["updated_at"] = datetime.now().isoformat(timespec="seconds")
            return [
                current_item,
                *(item for item in index if item.get("id") != conversation_id),
            ]

        st.session_state.general_chat_index = mutate_state(
            CONVERSATION_DIR,
            "general_chat_index",
            touch_latest,
            default=[],
        )
    with st.chat_message("user"):
        st.markdown(display_prompt)

    capability_prompt = """

你目前運行在 BDBU AI 助理應用程式中。應用程式具備在回答完成後自動建立並提供 DOCX、PDF、XLSX、PPTX、HTML、CSV、JSON、PNG、Markdown、TXT 與 ZIP 檔案下載的能力。
如果使用者要求產出檔案，你的工作是直接撰寫完整的成品內容；應用程式會負責轉檔和顯示下載按鈕。禁止宣稱你無法建立檔案、無法提供下載，禁止要求使用者自行複製貼上。
若使用者提供範本或參考附件，請分析其章節順序、標題層級、欄位、表格結構與寫作風格，並讓產出內容盡量遵循該格式。不要在成品中解釋你的能力限制或轉檔流程。
若使用者要求兩份或多份檔案，必須為每一份檔案輸出獨立區塊，嚴格使用以下格式：
<<<FILE:檔案名稱.副檔名>>>
該檔案的完整內容
<<<END_FILE>>>
每個檔案都要有自己的 FILE 與 END_FILE 標記，不可把多份檔案合併成單一區塊。
"""
    # Attachment extraction, knowledge refresh, template compilation and image
    # preparation intentionally happen only after the durable background job is
    # created.  Keep this UI path limited to small immutable descriptors.
    behavior_prompt = behavior_instruction(response_speed, reasoning_level)
    web_sources = []
    direct_research_plans = []

    history_size = (
        {"快速": 6, "平衡": 12, "完整": 20}[response_speed]
        if is_chat else {"快速": 4, "平衡": 8, "完整": 12}[response_speed]
    )
    history_messages = as_model_messages(messages[-history_size:-1])

    should_build_file = wants_artifact(prompt) or task_route["task_type"] in {
        "template_document", "knowledge_document"
    }
    attachment_specs = []
    seen_attachment_paths = set()
    # Keep upload/local-path provenance distinct even when both are persisted
    # into the same immutable job input list for retry/recovery.
    uploaded_paths = {
        str(Path(staged["path"]).resolve()) for staged in staged_uploads
    }
    for raw_path in [*persisted_task_inputs, *(str(path) for path in valid_local_paths)]:
        path = Path(raw_path).resolve()
        path_key = str(path)
        if path_key in seen_attachment_paths or not path.is_file():
            continue
        seen_attachment_paths.add(path_key)
        attachment_specs.append({
            "name": path.name,
            "path": path_key,
            "source": "upload" if path_key in uploaded_paths else "local_path",
            "role": task_input_roles.get(path_key) or resolve_attachment_role(
                path.name, key=f"path:{path}", persisted_path=path_key
            ),
            "role_explicit": task_input_role_modes.get(path_key) not in {
                None, "", "自動判斷"
            },
        })

    structured_model_output = should_build_file and any(
        item.get("role") == "template" for item in attachment_specs
    )
    route_task_type = str(task_route.get("task_type") or "")
    model_workload = (
        "document"
        if should_build_file
        else "aggregate"
        if route_task_type in {"deep_research", "code_task", "agent_task"}
        else "chat"
    )
    resolved_model, model_routing = select_model_for_task(
        active_model,
        available_models,
        task_route,
        benchmarks_path=Path(__file__).parent / ".bdbu_data" / "model_benchmarks.json",
        workload_profile=model_workload,
        structured_output=structured_model_output,
        base_url=BASE_URL,
    )

    # Freeze retrieval behavior into this job. Streamlit reruns and another
    # knowledge session may change the UI mode while this request is queued.
    job_knowledge_index = KNOWLEDGE_INDEX
    job_retrieval_mode = knowledge_retrieval_mode

    def generate_in_background(
        report,
        cancelled,
        register_cancel_handler,
        approval_owner_nonce=str(st.session_state["approval_session_nonce"]),
    ):
        def job_knowledge_search_many(*args, **kwargs):
            kwargs.setdefault("retrieval_mode", job_retrieval_mode)
            kwargs.setdefault("cancelled", cancelled)
            return job_knowledge_index.search_many(*args, **kwargs)

        def job_knowledge_search_many_batch(requests, **kwargs):
            kwargs.setdefault("retrieval_mode", job_retrieval_mode)
            kwargs.setdefault("cancelled", cancelled)
            return job_knowledge_index.search_many_batch(requests, **kwargs)

        prepared = prepare_request_in_background(
            prompt=prompt,
            is_chat=is_chat,
            system_prompt=system_prompt,
            behavior_prompt=behavior_prompt,
            capability_prompt=capability_prompt,
            history_messages=history_messages,
            attachments=attachment_specs,
            external_tool_context=external_tool_context,
            task_route=task_route,
            format_choice=format_choice,
            knowledge_index=job_knowledge_index,
            kb_dir=KB_DIR,
            top_k=top_k,
            knowledge_retrieval_mode=job_retrieval_mode,
            report=report,
            cancelled=cancelled,
        )
        result = generate_response(
            base_url=BASE_URL,
            api_key=API_KEY,
            request_timeout=REQUEST_TIMEOUT,
            model=resolved_model,
            fallback_models=model_routing.get("fallback_models", []),
            reasoning_level=reasoning_level,
            request_messages=prepared["request_messages"],
            temperature=temperature,
            prompt=prompt,
            should_build_file=should_build_file,
            format_choice=format_choice,
            sources=web_sources,
            research_plans=direct_research_plans,
            docx_templates=prepared["docx_templates"],
            report=report,
            cancelled=cancelled,
            register_cancel_handler=register_cancel_handler,
            computer_use_enabled=False,
            computer_use_max_steps=computer_use_max_steps,
            agent_tools_enabled=effective_agent_tools_enabled,
            agent_max_rounds=effective_agent_rounds,
            workspace=AGENT_WORKSPACE,
            kb_dir=KB_DIR,
            knowledge_enabled=not is_chat,
            web_tool_enabled=effective_web_enabled,
            full_access=False,
            task_route=task_route,
            request_approval=lambda request: wait_for_job_approval(
                job_id, request, approval_owner=approval_owner_nonce
            ),
            source_registrar=lambda items: register_sources(
                SOURCE_DATABASE, message_key, items
            ),
            checkpoint_database=Path(__file__).parent / ".bdbu_data" / "document_checkpoints.sqlite3",
            knowledge_chunks=prepared["knowledge_chunks"],
            knowledge_search_many=job_knowledge_search_many if not is_chat else None,
            knowledge_search_many_batch=(
                job_knowledge_search_many_batch if not is_chat else None
            ),
            knowledge_top_k=top_k,
            knowledge_retrieval_mode=job_retrieval_mode,
            knowledge_rerank_enabled=knowledge_rerank_enabled,
            document_strategy=document_strategy,
            document_assets=prepared["document_assets"],
            model_priority=(
                MODEL_PRIORITY_INTERACTIVE if is_chat else MODEL_PRIORITY_STANDARD
            ),
            response_speed=response_speed,
        )
        result["model_routing"] = {
            **model_routing,
            "actual_model": result.get("actual_model") or resolved_model,
        }
        result["preparation_timing"] = prepared.get("preparation_timing", {})
        capabilities = capabilities_for_model(resolved_model, BASE_URL)
        result["model_capabilities"] = {
            "provider": capabilities.provider,
            "native_tool_calling": capabilities.native_tool_calling,
            "structured_outputs": capabilities.structured_outputs,
            "image_input": capabilities.image_input,
            "reasoning_effort": capabilities.reasoning_effort,
            "responses_api": capabilities.responses_api,
        }
        if prepared["template_previews"]:
            result["template_previews"] = prepared["template_previews"]
        if prepared["load_errors"]:
            result.setdefault("warnings", []).extend({
                "code": "background_preparation_warning",
                "severity": "recoverable",
                "message": item,
            } for item in prepared["load_errors"])
        return result

    def persist_background_result(assistant_message):
        append_job_result(CONVERSATION_DIR, message_key, job_id, assistant_message)

    typed_attachments = [
        {
            **item,
            "mime": mimetypes.guess_type(item["name"])[0] or "application/octet-stream",
            "size": Path(item["path"]).stat().st_size,
        }
        for item in attachment_specs
    ]
    typed_input_items = normalize_input_items(
        prompt,
        typed_attachments,
        task_type=task_route["task_type"],
        constraints={
            "format_choice": format_choice,
            "document_strategy": document_strategy,
            "response_speed": response_speed,
            "reasoning_level": reasoning_level,
            "knowledge_rerank_enabled": knowledge_rerank_enabled,
            "full_access": False,
        },
    )
    model_capabilities = capabilities_for_model(resolved_model, BASE_URL)

    start_chat_job(
        job_id,
        generate_in_background,
        persist_background_result,
        queue_key=BASE_URL,
        conversation_id=message_key,
        conversation_store_dir=CONVERSATION_DIR,
        model=resolved_model,
        provider=model_capabilities.provider,
        input_items=typed_input_items,
    )
    st.session_state[job_state_key] = job_id
    if task_files:
        st.session_state.uploader_version += 1
    st.rerun()
