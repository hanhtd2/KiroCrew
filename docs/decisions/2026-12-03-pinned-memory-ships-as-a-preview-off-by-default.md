# Pinned memory ships as a preview, off by default, and a person turns it on in Settings -> Memory

Decided by: Ray Xu (maintainer, @buluoray)
Date: 2026-12-03

## Decision

Pinned memory (固定记忆 in Chinese), a session's small set of things it must not
forget that the agent adds and removes from what the person stresses and from
its own judgement and that is sent again after every compaction, ships as a
preview, off by default, and a person turns it on in Settings -> Memory.

## Why

- The maintainer decided the feature, its name and who manages the set, first
  with the default on.
- Three minutes later he replaced the default: it ships as a preview, off by
  default, and is turned on by default later if it works well. The rest of the
  first comment stands.

## Evidence

- https://github.com/kirodotdev/KiroCrew/issues/46328#issuecomment-7366246074 --
  the maintainer's decision on the feature and its name (it said on by default).
- https://github.com/kirodotdev/KiroCrew/issues/46328#issuecomment-7366307084 --
  the maintainer's update that governs the default: a preview, off by default.
- https://github.com/kirodotdev/KiroCrew/issues/46328 -- the issue.
- https://github.com/kirodotdev/KiroCrew/pull/46364 -- the pull request that
  ships it.
