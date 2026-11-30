# Changelog entries stay short

**Kind:** rule

In October and November 2026 each pull request wrote its own changelog bullets: how
it worked, what it measured, which files it touched, and why the last attempt
failed. Each month grew to about 1000 lines, against 36 for July and 55 for June,
and had to be rewritten before the next release. The months from May to July are
the shape to copy.

## What an entry is

The reader is deciding whether to update. An entry says what they now see or must
change, and on which machines. Nothing else.

- One bullet per change, one or two lines. A **bold lead** only for a headline
  item such as a new machine or front end.
- Keep: new machines, devices and features; every config key, CLI option, monitor
  command, Cargo feature or environment variable added, removed or renamed, with
  its replacement; compatibility breaks (snapshot schema, refused configs, moved
  defaults); guest milestones ("IRIX 6.5.30 runs X on the Fuel"); a link to the guide.
- Leave out: mechanism, measurements and benchmarks, file paths, test lists,
  refactors, CI, docs-only changes, and the story of a fix. The commit message
  holds those.
- Fixes: only ones a user would notice, a few words each, grouped per area
  ("three CD changer bugs fixed").

## Before adding a bullet

- Edit the existing bullet when your change extends it. A machine has one entry
  that describes it as it is now. A follow-up that adds CPUs, memory or a board
  changes that entry, not a new bullet under a new heading.
- Machine entries share one shape, in this order: `**SGI <product> (<board>)**`,
  the profile and guide link, then CPUs, memory and I/O; graphics, or "none"
  with the console it falls back to; what boots; the machine's own keys.
- Put it under an existing area heading of the month. A new heading is for a new
  area, not for each pull request.
- If removed switches replace one another across a series, list only the final
  replacement.

## Example

Too long (one of the October Octane bullets):

> **User programs run from the caches, two to four times faster.** The Octane's
> IRIX maps user pages with cache attribute 4 (cacheable coherent exclusive),
> which the TLB read as uncached, so every user fetch, load and store went over
> the bus ...

Right size:

> - Octane: user programs run cached, two to four times faster.
