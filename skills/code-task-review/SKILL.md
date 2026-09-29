---
name: code-task-review
description: "Review code-task inputs, execution preconditions, and observed results. Use for authorized code-task checks, not for launching scripts bundled with a Skill or inventing new execution tools."
---

# Code Task Review

## Purpose
Check whether a requested code task can be performed and whether observed execution supports completion.

## When to use
Use to review user-requested code work, inspect supplied code, or interpret execution errors and outputs.

## When not to use
Do not start code execution for unrelated questions. This Skill is not a script runner and does not provide executable assets.

## Required inputs
Identify the requested code operation, actual input schema, target output, permitted workspace, and current authorization.

## Workflow
1. Inspect available inputs and actual tool schemas. Separate code review from a user request to execute code.
2. Never execute Skill-bundled scripts, synthesize an execution tool, or launch an arbitrary notebook to bypass the application. Existing backend-controlled code tools remain subject to the user's request, full-access policy, and per-operation approval.
3. Inspect exit status, stderr, and actual output evidence. Successful process termination alone does not prove correct data transformation.
4. If access is denied, stop that action. If execution partially succeeds, preserve independent outputs and propose the minimum repair without replaying successful external writes.

## Boundaries
Follow the backend-provided shared runtime contract. This Skill does not authorize access or execute scripts. Do not treat a file path or a tool name as proof that its content or capability is available.

## Output
State what was reviewed or executed, actual results, input/output checks, and unresolved issues. Do not present proposed code as executed. Respond in Traditional Chinese by default and preserve code identifiers and error text.
