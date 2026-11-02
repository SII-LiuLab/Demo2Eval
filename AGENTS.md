# ARISE runtime rules

Read `skills/arise-rsi/SKILL.md` and the selected experiment configuration.
The host brief, admitted tools and frozen evaluation protocol define this run.

- The scene agent owns diagnosis, hypotheses and candidate construction. Keep candidate
  scenes/assets and CPU programs in the assigned proposal workspace. Shared tool changes
  belong to the method-development workflow.
- The host owns execution, budgets, source splits, scoring and publication. Return the
  requested typed action; do not bypass the host with direct GPU/model jobs.
- Preserve original demonstrations, units, coordinate frames, camera identities, clocks,
  action provenance and task predicates. Read only the permitted fitting evidence.
  Held-out data and the central evaluation ledger remain host-owned.
- All cameras observe one metric world. After legal reset, objects move through physics.
  No pose injection, hidden corrections, grasp welds or per-view geometry. Rendering must
  not advance physics. Generated pixels and inferred geometry retain their provenance.
- Reuse the complete admitted robot/control/asset profile. Diagnose the earliest failed
  gate; reuse unchanged evidence instead of repeating expensive validation.
- Respect the original experiment deadline, scoped feedback quotas and best measured
  parent across resume and session rollover. Heartbeats and tool success are not progress.
- Compare immutable parent/candidate methods on regression and independent sources before
  publication. A subsequent scene must use the exact accepted archive in its construction.
  Frozen-batch runs permit no method updates and exclude exposed warm-up sources.
- Report dependency readiness, diagnostic milestones, full replay, task success, appearance
  and policy/real-world agreement separately. Missing evidence remains unknown.
- Keep local paths in ignored `configs/local.yaml`; keep cases, recordings, weights,
  assets, environments and run output under ignored `workbench/`. Do not upload raw inputs
  to additional remote services without explicit authorization.
- Stop and clean up only processes owned by the run. Preserve failures, raw evidence,
  released archives and accepted parents. A host failure is not a scientific verdict.
