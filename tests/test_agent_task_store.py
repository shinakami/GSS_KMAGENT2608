from src.bdbu_agent.agent_task_store import AgentTaskStore


def test_agent_profiles_own_independent_durable_tasks(tmp_path):
    store = AgentTaskStore(tmp_path / "agents.sqlite3")
    profile = store.create_profile(
        "文件 Agent", "產製並驗證文件", model="model-a", tools=["read_file", "create_file"]
    )
    first = store.create_task(profile["agent_id"], "任務一")
    second = store.create_task(profile["agent_id"], "任務二")

    assert [item["title"] for item in store.list_tasks(profile["agent_id"])] == ["任務二", "任務一"]
    assert first["task_id"] != second["task_id"]
    assert store.get_profile(profile["agent_id"])["tools"] == ["create_file", "read_file"]

    store.update_task(first["task_id"], title="已重新命名", status="running", last_job_id="job-1")
    updated = store.get_task(first["task_id"])
    assert updated["title"] == "已重新命名"
    assert updated["last_job_id"] == "job-1"


def test_deleting_agent_cascades_its_task_registry(tmp_path):
    store = AgentTaskStore(tmp_path / "agents.sqlite3")
    profile = store.create_profile("可刪除", "test")
    task = store.create_task(profile["agent_id"])

    assert store.delete_profile(profile["agent_id"]) == [task["task_id"]]
    assert store.get_task(task["task_id"]) is None


def test_deleting_last_agent_can_immediately_bootstrap_a_blank_workspace(tmp_path):
    store = AgentTaskStore(tmp_path / "agents.sqlite3")
    original_profile, original_task = store.ensure_default("model-a")

    store.delete_profile(original_profile["agent_id"])
    replacement_profile, replacement_task = store.ensure_default("model-a")

    assert replacement_profile["agent_id"] != original_profile["agent_id"]
    assert replacement_task["task_id"] != original_task["task_id"]
    assert store.list_profiles() == [replacement_profile]
