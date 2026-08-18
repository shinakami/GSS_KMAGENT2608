import pytest

from src.bdbu_agent.computer_use import parse_computer_action


def test_parse_computer_action_accepts_supported_json():
    assert parse_computer_action('```json\n{"action":"click","x":120,"y":80}\n```') == {
        "action": "click",
        "x": 120,
        "y": 80,
    }


def test_parse_computer_action_rejects_unknown_action():
    with pytest.raises(ValueError, match="不支援"):
        parse_computer_action('{"action":"run_shell","command":"erase"}')
