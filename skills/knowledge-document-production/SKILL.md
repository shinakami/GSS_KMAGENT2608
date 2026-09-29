---
name: knowledge-document-production
description: "Prepare requested documents from supplied or retrieved evidence using the existing document pipeline. Use for grounded document delivery, not merely answering a question about a file."
---

# Knowledge Document Production

## Purpose
Deliver the requested document content and format while preserving evidence and the application document contract.

## When to use
Use when the user explicitly requests one or more files based on knowledge or supplied material.

## When not to use
Do not create files merely because the input includes a document. For template preservation or conversion, use the dedicated template workflow.

## Required inputs
Identify requested formats, file count, required sections, source material, and whether an attachment is an output template or only reference evidence.

## Workflow
1. Retrieve the necessary evidence and identify gaps before drafting; do not fill unknown requirements with invented facts.
2. Prepare complete section content using the existing DocumentIR and section contracts supplied by the backend.
3. In tool mode, use create_file for each requested artifact. In the deterministic document pipeline, return the required structured content and let the backend render it; do not emit fictitious tool calls.
4. Check actual artifact names, formats, count, and QA. If a part fails, preserve independent completed deliverables and report the missing portion. Do not replace a requested PDF with a Word file and call it finished.

## Boundaries
Follow the backend-provided shared runtime contract. This Skill does not authorize access or execute scripts. Do not treat a file path or a tool name as proof that its content or capability is available.

## Output
List actual deliverables and their QA status, grounding references, missing content, and any delivery limitation. Respond in Traditional Chinese by default; preserve tool names, identifiers, and errors.
