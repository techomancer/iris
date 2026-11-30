# A JSON null in gui.json cannot reach a legacy `toml::Table`

Status: rule (2026-11-30).

**Symptom.** Any front end starts with

```
ERROR iris_gui_core::model::settings] ~/.config/iris/gui.json:
invalid type: null, expected any valid TOML value at line 28 column 25
```

A TOML error on a JSON file. The library is empty, no machine loads, and New
Machine refuses with "Fix the problem loading your preferences before changing
machines." Reported against `nightly.2026.11.29`; the same file and the same
code path in the sandboxed Mac build, at
`~/Library/Containers/io.techomancer.iris/Data/Library/Application Support/iris`.

**Cause.** `GuiSettings` reads the pre-TOML inline `machines` map out of
`gui.json` with serde_json, and `MachineConfig` keeps the retired `[scsi.N]`
tables as `legacy_scsi: Option<toml::Table>`. TOML's value model has no null,
so `toml::Value`'s `Deserialize` rejects one outright. Every disk written
before the TOML layout carries `"size_mb": null` — JSON's way of saying
`None`, and `size_mb` had no `skip_serializing_if` — so *every* `gui.json`
with at least one disk failed. As in
[[removed-config-keys-must-be-folded-not-deleted]], the parse failure sets
`migration_pending`, which falls back to defaults and blocks every save.

**The general shape.** `MachineConfig` is both the live, strict, fast-moving
schema *and* the migration target for every file any version ever wrote. Every
schema change silently redefines which old files load, and
`deny_unknown_fields` makes each one a lockout. That is the same bug as the
`[impact]` one, a layer deeper: once at the key layer, once at the value layer.

**Fixes, in layers.** `GuiSettings::parse_prefs` is now deliberately lenient,
because nothing hand-wrote that file:

- a JSON `null` means absent (every field has a serde default);
- each machine is read on its own, so one bad machine is quarantined into
  `needs_edit` with its payload left in `gui.json.pre-toml.bak` instead of
  locking the application. `migration_pending` now means only that the
  preferences file itself cannot be read or written;
- a key no fold claims is dropped and named in the log, read out of serde's
  own `unknown field \`x\`` message so there is no key list to maintain.

Folding stays the way a retired key keeps its meaning; the drop is the net
under it. A `schema` key is now read (never written yet) so a file from a
later version says so instead of failing on its first unknown key.

**Rules.**

- A retired key typed `toml::Table` or `toml::Value` is only half safe: it
  reads back from TOML, but the GUI's legacy path feeds it JSON, where `None`
  was a `null`. Keep the null-stripping parse in front of it.
- Write legacy fixtures as literal text, never by serializing today's structs.
  A `skip_serializing` field cannot appear in a generated fixture, so the very
  keys a fold exists for go untested. The corpus is
  `iris-gui/core/tests/legacy/`.
- Run `tools/config-compat.py <rev>` after retiring or renaming a key. It
  names what an older file would lose: `BROKEN` (no message, must be folded or
  given a `refuse()` entry), refused on purpose, or silently ignored.

**What the audit found** (August 2026 through today, with `alias`, the
`legacy_*` renames and per-struct `deny_unknown_fields` all accounted for):
the null was the only hard lockout. `[audio] cpal_buffer_frames` was being
silently dropped because `AudioConfig` is not `deny_unknown_fields` — now
folded into `latency_ms` at 48 kHz. `[o2] control_port` was refused with no
replacement named — now has one. The ten other November key moves are
deliberate `refuse()` entries that name their replacement.
