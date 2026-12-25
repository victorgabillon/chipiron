---
name: chipiron-design
description: "Review a consequential Morpion change to ownership, activation, rollout policy, scientific evidence or recovery. Skip routine implementation details."
---

# Review one design decision

Default to a read-only recommendation. Respect the user's existing decisions,
source boundaries, evidence protections and validation policy.

1. Name the requested behavior and its observable success condition. Distinguish
   fresh configuration, ordinary resume and explicit descendant transitions.
   Identify the base revision, relevant open changes and actual installed runtime
   when available. Label missing evidence.
2. Use `docs/architecture/morpion_bootstrap_runtime_map.md` as an index. Check
   each relevant claim against the current entrypoint, owner, reader and tests.
   State what exists, what is missing and which old assumption the source disproves.
   Separate implementation, local qualification, merge, package publication and
   scientific activation; a commit or release does not prove a running experiment.
3. Trace one normal operation and one interruption or stale-input case across
   the durable commit. Identify who can propose, accept and restore. Name the
   persisted identity or receipt that makes replay safe. Show the acceptance
   and rejection cases as two concrete tests.
4. Compare the smallest change with reuse of the current mechanism. Introduce a
   new abstraction only if it removes a specific responsibility from callers.
   Ask only about unresolved choices that change externally visible behavior,
   scientific meaning or recovery. Give a recommendation and its downside.
5. Return the decision, supporting code and test references, and any open choice.
   If documentation edits are in scope, update the nearest living contract with
   the rationale and the condition for revisiting it. Preserve dated evidence.
   Keep transient run status in the handoff.

Example for an actor refresh. Trace one parent measured under two continuation
policies. Check `action_comparison_publication.iter_action_history` for repeated
measurements versus duplicate observation IDs. Trace allocation policy, continuation
policy, model-artifact and inference-policy identities separately; record missing
bindings rather than assuming them. Separate identity preservation from the
scientific choice of how much weight older observations should receive.
