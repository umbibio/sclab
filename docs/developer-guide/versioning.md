# Versioning and Support Policy

This page says what a sclab version number promises, which versions get fixes,
and how changes reach you. It is the policy as decided on 2026-12-17.

## Version line

sclab stays on 0.x. 0.5 is the first stable minor. The sclab-web 1.0 release
supports `sclab>=0.5,<0.6`.

## Minors and patches

- A **minor** (0.MINOR, for example 0.5 to 0.6) brings a feature set or a
  breaking change. Read the release notes before you move to a new minor.
- A **patch** (0.5.x) is always safe to take. It holds fixes only, and it
  changes no results, except to fix results that were wrong.

Pin to a minor (`sclab>=0.5,<0.6`) to get every fix and nothing breaking.

## Defaults

A default that changes results comes only in a minor, and the release notes
say so. Two things keep your earlier work reproducible:

- The analysis History records the old value, so an earlier analysis replays
  the same way.
- Generated scripts state the values they used, so they do not depend on the
  default of the sclab version that runs them.

## Support

Old minors get critical fixes for 1 year after the next minor is released.
Critical means data loss, security problems and wrong results. Other fixes go
to the current minor only.

## Deprecations

A deprecated name or behavior warns for 2 minors before it is removed. The
warning says what to use instead.

## Release notes

Every change is listed in `CHANGELOG.md`. Each tag also carries notes.

## Public API

The policy above applies to the public API. What counts as public, what is
still private, and what is being added are tracked in
[Public API Status](api-status.md). Names that start with an underscore, and
modules whose names start with an underscore, are private and may change in
any release.
