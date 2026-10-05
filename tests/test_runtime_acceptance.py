"""Acceptance boundaries: real files and stdio, plus explicitly opted-in live LLM."""
import json
import os
import sys
import time
from pathlib import Path
import pytest
from src.bdbu_agent.artifact_delivery import parse_delivery_requirements, delivery_manifest
from src.bdbu_agent import mcp_adapter, agent_loop
from src.bdbu_agent.tool_orchestrator import ToolContext


def test_contract_checks_actual_bytes_not_claims(tmp_path):
    required = parse_delivery_requirements('[{"name":"report.txt","format":"txt","required_text":["每日缺貨告警"]}]')
    artifact = {'name': 'report.txt', 'data': b'completed', 'qa': {'status': 'pass'}}
    result = delivery_manifest(required, [artifact], workspace=tmp_path)
    assert result['status'] == 'partial'
    assert result['items'][0]['content_verification']['status'] == 'failed'
    artifact['data'] = '每日 缺貨告警'.encode()
    assert delivery_manifest(required, [artifact])['status'] == 'pass'


def test_contract_does_not_read_outside_workspace(tmp_path):
    workspace = tmp_path / 'work'
    workspace.mkdir()
    outside = tmp_path / 'private.txt'
    outside.write_text('secret', encoding='utf-8')
    result = delivery_manifest([{'name': 'private.txt', 'required_text': ['secret']}],
                               [{'name': 'private.txt', 'saved_to': str(outside)}], workspace=workspace)
    assert result['items'][0]['content_verification']['status'] == 'unverified'


@pytest.mark.parametrize('value', ['{}', '[{"name":"../x.txt","format":"txt"}]', '[{"name":"x.pdf","format":"txt"}]'])
def test_invalid_user_contract_rejected(value):
    with pytest.raises(ValueError):
        parse_delivery_requirements(value)


def server():
    return {'enabled': True, 'transport': 'stdio', 'command': sys.executable,
            'args': [str(Path(__file__).parent / 'fixtures/mcp_smoke_server.py')],
            'allowed_tools': ['lookup', 'wait_tool', 'fail_tool'], 'timeout': 10}


def test_real_mcp_errors_and_schema_rejection():
    pytest.importorskip('mcp')
    def leaves(exc):
        if isinstance(exc, BaseExceptionGroup):
            return [leaf for child in exc.exceptions for leaf in leaves(child)]
        return [exc]
    for tool, args, kind, message in [('fail_tool', '{}', RuntimeError, '工具回報失敗'), ('lookup', '{"value":42}', ValueError, 'inputSchema')]:
        with pytest.raises(Exception) as captured:
            mcp_adapter.call_mcp(server(), {'action': 'call', 'tool': tool, 'arguments_json': args}, cancelled=lambda: False)
        assert any(isinstance(exc, kind) and message in str(exc) for exc in leaves(captured.value))
    # A failed call does not poison a later independent session.
    result = mcp_adapter.call_mcp(server(), {'action': 'call', 'tool': 'lookup', 'arguments_json': '{"value":"BDBU"}'}, cancelled=lambda: False)
    assert 'BDBU' in result


def test_real_mcp_timeout_and_cancellation():
    pytest.importorskip('mcp')
    from src.bdbu_agent.chat_jobs import ChatJobCancelled
    config = server()
    config['timeout'] = 1
    with pytest.raises(TimeoutError):
        mcp_adapter.call_mcp(config, {'action': 'call', 'tool': 'wait_tool', 'arguments_json': '{}'}, cancelled=lambda: False)
    started = time.monotonic()
    with pytest.raises(ChatJobCancelled):
        mcp_adapter.call_mcp(server(), {'action': 'call', 'tool': 'wait_tool', 'arguments_json': '{}'}, cancelled=lambda: time.monotonic() - started > 1)


@pytest.mark.live_model
@pytest.mark.skipif(os.getenv('BDBU_RUN_LIVE_AGENT') != '1', reason='explicit live inference opt-in required')
def test_live_model_reads_fixture_and_delivers_verified_file(tmp_path):
    from dotenv import dotenv_values
    from openai import OpenAI
    config = dotenv_values(Path(__file__).resolve().parents[1] / '.env')
    client = OpenAI(base_url=config['LOCAL_LLM_BASE_URL'], api_key=config['LOCAL_LLM_API_KEY'], timeout=60, max_retries=0)
    (tmp_path / 'input.txt').write_text('BDBU 測試需求：每日缺貨告警。', encoding='utf-8')
    prompt = '請先使用 read_file 讀取 input.txt，再用 create_file 產生 report.txt，原樣保留需求。不可僅宣稱完成。'
    contract = parse_delivery_requirements('[{"name":"report.txt","format":"txt","required_text":["每日缺貨告警"]}]')
    context = ToolContext(client=client, model='gpt-oss-20b', reasoning_level='低', task=prompt,
        workspace=tmp_path, kb_dir=tmp_path, knowledge_enabled=False, web_enabled=False,
        full_access=False, computer_use_enabled=False, computer_use_max_steps=1,
        report=lambda *a, **k: None, cancelled=lambda: False, register_cancel_handler=lambda h: None,
        allowed_tools={'read_file', 'create_file'}, expected_deliverables=contract)
    try:
        result = agent_loop.run_agent_loop(client=client, model=context.model, reasoning_level='低',
            messages=[{'role':'user', 'content':prompt}], temperature=0, context=context, max_rounds=4,
            report=context.report, cancelled=context.cancelled, register_cancel_handler=context.register_cancel_handler)
        assert result['delivery_contract']['status'] == 'pass'
        assert result['task_plan']['status'] == 'complete'
        assert context.local_data_read
        assert (tmp_path / 'outputs/report.txt').is_file()
    finally:
        client.close()
