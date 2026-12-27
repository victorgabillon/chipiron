---
name: chipiron-design
description: "Resolve a consequential Morpion ownership, scientific-identity or recovery design choice. Skip ordinary implementation choices."
---

# Resolve one consequential choice

Use the runtime map and glossary as indexes; verify the relevant caller, owner,
reader and tests in current code. Trace one normal operation and one interruption
or stale-input path. Distinguish fresh configuration, ordinary resume and explicit
descendant transitions. Identify the durable fact that makes recovery safe.

Compare reuse of the current mechanism with the smallest useful design change.
Show which complexity disappears for actual callers. Do not introduce a compatibility
layer without a named consumer or a new owner for an already owned responsibility.

Give one recommendation, its material tradeoff and two observable acceptance/refusal
cases. Ask only about unresolved scientific meaning, public behavior or hard-to-reverse
contracts. An implementation request remains an implementation request when those
choices are settled; this skill adds no approval gate. If a durable decision merits
documentation, update its nearest existing contract rather than creating a parallel spec.
