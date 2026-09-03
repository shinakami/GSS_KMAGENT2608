import json
import sqlite3

from src.bdbu_agent.telemetry import emit_telemetry, prune_telemetry


def test_telemetry_redacts_credentials_and_bounds_binary_values(tmp_path, monkeypatch):
    database = tmp_path / "telemetry.sqlite3"
    monkeypatch.setenv("BDBU_TELEMETRY_DATABASE", str(database))

    assert emit_telemetry(
        "workflow.test",
        trace_id="trace",
        payload={"api_key": "secret", "nested": {"Authorization": "Bearer secret"}, "data": b"abc"},
    )

    with sqlite3.connect(database) as connection:
        payload = json.loads(connection.execute(
            "SELECT payload_json FROM telemetry_events"
        ).fetchone()[0])
    assert payload["api_key"] == "<redacted>"
    assert payload["nested"]["Authorization"] == "<redacted>"
    assert payload["data"] == {"bytes": 3}


def test_telemetry_prunes_to_requested_row_limit(tmp_path, monkeypatch):
    database = tmp_path / "telemetry.sqlite3"
    monkeypatch.setenv("BDBU_TELEMETRY_DATABASE", str(database))
    emit_telemetry("test", payload={"index": 0})
    with sqlite3.connect(database) as connection:
        created_at = connection.execute(
            "SELECT created_at FROM telemetry_events LIMIT 1"
        ).fetchone()[0]
        connection.executemany(
            """INSERT INTO telemetry_events(
                created_at,trace_id,job_id,event,stage,duration_seconds,payload_json
            ) VALUES(?,?,?,?,?,?,?)""",
            [
                (created_at, "", "", "test", "", None, json.dumps({"index": index}))
                for index in range(1, 1_010)
            ],
        )

    deleted = prune_telemetry(max_age_days=90, max_rows=1_000)
    with sqlite3.connect(database) as connection:
        remaining = connection.execute("SELECT COUNT(*) FROM telemetry_events").fetchone()[0]
    assert deleted == 10
    assert remaining == 1_000
