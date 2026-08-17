"""Generate a model response and its requested downloadable artifacts without UI calls."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from openai import OpenAI

from .artifact_builder import FORMAT_INFO, build_artifact, infer_format, parse_file_blocks, without_file_markers
from .llm_client import create_completion
from .office_toolchain import apply_template, extract_template_text, parse_replacement_json
from .chat_jobs import ChatJobCancelled


def generate_response(
    *,
    base_url: str,
    api_key: str,
    request_timeout: float,
    model: str,
    reasoning_level: str,
    request_messages: list[dict],
    temperature: float,
    prompt: str,
    should_build_file: bool,
    format_choice: str,
    sources: list[dict],
    docx_templates: list[dict],
    report: Callable[[str], None],
    cancelled: Callable[[], bool],
    register_cancel_handler: Callable[[Callable[[], None]], None],
) -> dict:
    client = OpenAI(base_url=base_url, api_key=api_key, timeout=request_timeout, max_retries=2)

    def streamed_text(messages: list[dict], response_temperature: float, show_progress: bool) -> str:
        if cancelled():
            raise ChatJobCancelled()
        stream = create_completion(
            client,
            reasoning_level,
            model=model,
            messages=messages,
            temperature=response_temperature,
            stream=True,
        )
        close_stream = getattr(stream, "close", lambda: None)
        register_cancel_handler(close_stream)
        chunks = []
        try:
            for event in stream:
                if cancelled():
                    raise ChatJobCancelled()
                text = event.choices[0].delta.content
                if text:
                    chunks.append(text)
                    if show_progress:
                        report(text)
        except Exception:
            if cancelled():
                raise ChatJobCancelled()
            raise
        finally:
            close_stream()
        if cancelled():
            raise ChatJobCancelled()
        return "".join(chunks)

    raw_answer = streamed_text(request_messages, temperature, not should_build_file)

    answer = without_file_markers(raw_answer) if should_build_file else raw_answer
    assistant_message = {"role": "assistant", "content": answer}
    if sources:
        assistant_message["sources"] = sources

    if not should_build_file:
        return assistant_message

    def create_artifact(content: str, output_format: str, requested_name: str, artifact_index: int = 0):
        if cancelled():
            raise ChatJobCancelled()
        if output_format == "Word 文件 (.docx)" and docx_templates:
            template = docx_templates[min(artifact_index, len(docx_templates) - 1)]
            source_text = extract_template_text(template["data"], template["name"])
            mapping_request = f"""你是 Word 範本原位套版工具。請依據來源文件與新內容，找出範本中需要替換的完整原文字。
只輸出有效 JSON：{{"replacements":{{"範本中的完整原文字":"替換後文字"}}}}。未指定的範本文字不要修改。

範本文字：
{source_text}

新內容：
{content}"""
            mapping_text = streamed_text(
                [
                    {"role": "system", "content": "只輸出有效 JSON，不要加 Markdown。"},
                    {"role": "user", "content": mapping_request},
                ],
                0.0,
                False,
            )
            replacements = parse_replacement_json(mapping_text or "{}")
            template_output, audit = apply_template(template["data"], template["name"], replacements)
            if audit.get("changed_nodes", 0) == 0:
                raise ValueError(f"範本 {template['name']} 沒有成功套用任何文字替換")
            final_name = f"{Path(template['name']).stem}_產出.docx"
            return template_output, final_name, "application/vnd.openxmlformats-officedocument.wordprocessingml.document", audit
        data, generated_name, mime = build_artifact(content, output_format, Path(requested_name).stem)
        return data, requested_name or generated_name, mime, None

    file_blocks = parse_file_blocks(raw_answer)
    if file_blocks:
        artifacts = []
        for block_index, block in enumerate(file_blocks):
            data, final_name, mime, audit = create_artifact(
                block["content"], block["format"], block["name"], block_index
            )
            artifact = {"data": data, "name": final_name, "mime": mime}
            if audit:
                artifact["template_audit"] = audit
            artifacts.append(artifact)
        assistant_message["artifacts"] = artifacts
    else:
        final_format = infer_format(prompt) if format_choice == "自動判斷" else format_choice
        data, name, mime, audit = create_artifact(
            answer, final_format, "knowledge_output." + FORMAT_INFO[final_format][0]
        )
        assistant_message["artifact"] = {"data": data, "name": name, "mime": mime}
        if audit:
            assistant_message["artifact"]["template_audit"] = audit
    return assistant_message
