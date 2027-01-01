# Working in Chipiron

Follow applicable local execution and permission policy. Identify the checkout,
revision and relevant edits; distinguish source changes from the package used by a run.

- Start with the actual caller and nearest regression. Use [CONTRIBUTING.md](CONTRIBUTING.md)
  and [docs/testing.md](docs/testing.md) for checks. Implement one observable behavior
  through the existing interface before expanding the change.
- For shared Python/native search changes, follow the scoped
  [parity guidance](specs/AGENTS.md) and maintained capability inventory. Preserve
  the first divergence; never change scientific meaning merely to make a comparator pass.
- Identify the [owner](docs/ecosystem.md) and the guarantee the current design protects.
  Use parameters when only values vary. Compose independent behaviors at setup;
  a function often suffices for one operation. Add a layer only when it hides a
  decision or protects a guarantee callers would otherwise manage.
- For a difficult regression, consult [diagnosis](.agents/skills/chipiron-diagnose/SKILL.md).
  For a consequential shared-interface, ownership, scientific-identity or recovery choice, consult
  [design](.agents/skills/chipiron-design/SKILL.md). Skip these workflows when their
  additional guidance is unnecessary; they do not add permission requirements.
- Use [GLOSSARY.md](GLOSSARY.md) for scientific terms and the
  [runtime map](docs/architecture/morpion_bootstrap_runtime_map.md) to find owners,
  readers and recovery tests. Verify dated claims against the implementation.
- Preserve historical runs, dependencies and evidence. Use the
  [lifecycle](docs/morpion_run_lifecycle.md) for resume and the
  [fork contract](docs/research/morpion_quiescent_fork.md) for descendants.
  Keep scientific execution and migration separate from code validation.
- Preserve learning objectives, evaluator/EMA meaning, candidate optimizer states,
  RNG continuation and resource ownership unless the task explicitly changes them.
  Test ordinary operation and the affected interruption/refusal boundary.
- Follow the [architectural direction](docs/morpion_run_lifecycle.md#five-year-architectural-direction):
  preserve knowledge and reproducibility while retiring obsolete designs through
  recoverable history. Require a named consumer for compatibility bridges.
- Update the nearest guide when an operator command, default or ownership contract
  changes. Link authoritative definitions; keep transient status out of repository docs.
- Before replacing a consequential reader, cache, worker or persistence path, trace
  its installed caller and search current code, targeted history and sibling owners
  for existing solutions. Explain what is reused, bypassed, incompatible or retired.
  Follow [the design guidance](.agents/skills/chipiron-design/SKILL.md); routine fixes
  need no separate design record.
- Preserve computational benefits as well as outputs. Use deterministic work counts
  and a real consumer regression, with a test-only bypass or prior behavior proving
  it detects lost reuse. Keep timing studies separate. Update the nearest architecture
  decision and tests together when intentionally changing a protected work bound.
- At authorized integration, verify the resulting default identity and the disposition
  of this task's PR/branch/worktree. Retire only authorized targets after preservation
  and usage checks. Do not invent a whole-workspace cleanup gate for routine changes.

Use the local check that distinguishes the change, then authorized hosted CI for
qualification under [the evidence contract](docs/ci_validation.md).

One agent owns each operation and completion wait; avoid unnecessary delegation
and duplicate watchers or reviews. Never repeatedly model-poll CI, benchmarks,
experiments, compilation or long commands. Prefer native blocking waits, redirected
logs and compact completion summaries. While waiting, do only required task work.
Reuse unchanged files and successful evidence; search narrowly and bound output.
Repeat checks only for changed inputs, failures, evidence gaps or the evidence
contract. Reuse requires matching source, dependencies, selection and execution mode.

Hand off an authorized autonomous experiment only when durable supervision survives
the session, enforces approved limits/stop criteria and supports recovery. Never
abandon a process requiring active supervision. Keep responses and handoffs short:
decisions, changed identities, checks, remaining work and evidence/recovery pointers.
Give detail when useful or requested. Preserve authorization within the agreed task;
scientific execution, migration and publication retain their explicit scope requirements.
