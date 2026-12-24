# Agent Instructions

This project uses **OpenSpec (OPSX)** for spec-driven development. The workflow is managed
through skills.

## Available Commands

| Command | Purpose |
|---------|---------|
| `/openspec-new-change` | Start a new change (proposal + artifacts) |
| `/openspec-ff-change` | Fast-forward: generate all artifacts at once |
| `/openspec-continue-change` | Create the next artifact for a change |
| `/openspec-apply-change` | Implement tasks from a change |
| `/openspec-verify-change` | Verify implementation matches artifacts |
| `/openspec-archive-change` | Archive a completed change |
| `/openspec-sync-specs` | Sync delta specs to main specs |
| `/openspec-bulk-archive-change` | Archive multiple changes at once |
| `/openspec-explore` | Explore ideas before creating a change |
| `/openspec-onboard` | Guided walkthrough of the full workflow |

## Key Paths

- `openspec/config.yaml` - Project configuration
- `openspec/specs/` - Main capability specs (9 specs)
- `openspec/changes/` - Active changes (proposal, design, tasks, delta specs)
- `openspec/changes/archive/` - Completed changes (22 archived)
- `.agents/skills/` - Skill definitions (linked from `.claude/skills/`)

## When to Use OpenSpec

Use OPSX when the request:
- Adds new capabilities or features
- Makes breaking changes (API, schema, architecture)
- Introduces significant performance or security work
- Sounds ambiguous and needs a spec before coding

Skip OPSX for:
- Bug fixes, typos, formatting, comments
- Dependency updates (non-breaking)
- Configuration changes
- Tests for existing behavior
