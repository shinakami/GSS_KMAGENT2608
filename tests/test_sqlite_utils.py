import sqlite3

from src.bdbu_agent.sqlite_utils import sqlite_connection


def test_sqlite_connection_commits_and_releases_windows_file_handle(tmp_path):
    database = tmp_path / "store.sqlite3"
    with sqlite_connection(database) as connection:
        connection.execute("CREATE TABLE records(value TEXT NOT NULL)")
        connection.execute("INSERT INTO records(value) VALUES('ok')")

    connection = sqlite3.connect(database)
    try:
        assert connection.execute("SELECT value FROM records").fetchone()[0] == "ok"
    finally:
        connection.close()

    database.unlink()
    assert not database.exists()


def test_sqlite_connection_rolls_back_and_closes_on_error(tmp_path):
    database = tmp_path / "store.sqlite3"
    with sqlite_connection(database) as connection:
        connection.execute("CREATE TABLE records(value TEXT NOT NULL)")

    try:
        with sqlite_connection(database) as connection:
            connection.execute("INSERT INTO records(value) VALUES('no')")
            raise RuntimeError("stop")
    except RuntimeError:
        pass

    connection = sqlite3.connect(database)
    try:
        assert connection.execute("SELECT COUNT(*) FROM records").fetchone()[0] == 0
    finally:
        connection.close()

    database.unlink()
    assert not database.exists()
