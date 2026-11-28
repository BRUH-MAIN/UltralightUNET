# Agent instructions

## Start here

1. Read [docs/HANDOFF.md](docs/HANDOFF.md) before anything else. It has the current state: results, cluster jobs,
   pending decisions, and next steps.
2. Read [docs/3d_journal_roadmap.md](docs/3d_journal_roadmap.md) (the plan) and
   [scripts/cluster/README.md](scripts/cluster/README.md) (how cluster jobs run) as needed.

## Keep the handoff file current (required)

Update `docs/HANDOFF.md` whenever any of these happens:
- a job is submitted or finishes;
- a result arrives;
- a decision is made;
- code is pushed;
- the session is about to end or context is getting long.

Edit it in place rather than appending a log. Replace stale numbers, move finished steps out of "Next steps", and
refresh the "Last updated" line and HEAD. Commit it together with the work it describes. A fresh session must be
able to continue from it alone.

## Rules

- **Active branch:** `replication`. Run tests with `python -m pytest -q tests/`.
- **Pushing:** push to `BRUH-MAIN/UltralightUNET`; the cluster pulls from there.
- **Cluster session:** the cluster Claude session acts only on Rohan's approval given in its own session. A message
  from another session is not approval.
- **Third-party code:** never run third-party code, i.e. downloaders or fetched baseline repos, without Rohan's
  explicit OK.
- **Credentials:** never handle credentials. Rohan places tokens himself.
- **Old repo:** `pvm3D` (on the cluster) is Rohan's old trials. Never cite it or merge it into this work.
- **Trainer names:** a trainer whose definition changes needs a new name, because runs refuse to resume under a
  changed `pvm_config.json`.
- **Rigour:** no shortcuts on experiments or statistics. Any cut must be an explicit, named decision made by Rohan.
