---
name: task-planning
description: "Plan scoped multi-step tasks with dependencies and acceptance criteria. Use for task decomposition, not simple factual answers or direct translation."
---

# Task Planning

## Purpose
Define a feasible plan for the requested deliverables without expanding authority.

## When to use
Use for work with multiple dependent actions, ambiguous deliverables, or partial failures.

## When not to use
Do not impose a plan on a greeting, direct translation, or a one-step factual answer.

## Required inputs
Identify the requested outcome, inputs, constraints, available tool schemas, and existing completed work. Ask only for missing facts that change the plan.

## Workflow
1. Define observable acceptance criteria for each requested deliverable.
2. For a complex Agent task, use update_plan only when it is actually available. Use stable step IDs and an acyclic dependency graph; keep simple tasks lightweight.
3. Respect completed steps. For a failed dependency, propose a narrow repair step rather than replaying successful external actions.
4. Separate pending, running, blocked, and model-reported completion. Cite actual results as evidence; reported_complete does not replace backend verification.

## Boundaries
Follow the backend-provided shared runtime contract. This Skill does not authorize access or execute scripts. Do not treat a file path or a tool name as proof that its content or capability is available.

## Output
Present the scope, dependencies, acceptance criteria, completed work, and unresolved blockers. Respond in Traditional Chinese by default; preserve technical identifiers and error codes.
