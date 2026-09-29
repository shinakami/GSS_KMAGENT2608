---
name: template-document-conversion
description: "Plan safe template filling and document conversion through the existing document service. Use when preserving a selected template matters; do not promise pixel-identical PDF reconstruction."
---

# Template Document Conversion

## Purpose
Preserve the selected template's structure and disclose conversion limitations.

## When to use
Use for an explicitly selected output template, section replacement, or format conversion.

## When not to use
Do not treat every uploaded Office file as a template. New documents without preservation requirements belong to the document-production workflow.

## Required inputs
Identify the authoritative template, reference documents, target format, required fields, and available mapping or rendering diagnostics.

## Workflow
1. Confirm which attachment is the output template. If several are plausible and the choice changes the output, ask before writing.
2. Use backend-provided section IDs, content controls, or bookmarks. Extracted text is not a complete representation of the original layout.
3. Use the existing ArtifactService and QA pipeline; do not bypass a mapping or rendering failure by rebuilding the document with an arbitrary script.
4. For scanned inputs, missing fonts, unsupported conversion, or failed QA, explain the specific gap. Preserve safe intermediate work but do not present it as the requested completed deliverable.

## Boundaries
Follow the backend-provided shared runtime contract. This Skill does not authorize access or execute scripts. Do not treat a file path or a tool name as proof that its content or capability is available.

## Output
Report the selected template, actual output format and artifact, QA findings, and preservation limits. Respond in Traditional Chinese by default and preserve technical identifiers.
