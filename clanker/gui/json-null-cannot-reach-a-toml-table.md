# A JSON null in gui.json cannot reach a legacy `toml::Table` field

Status: rule (2026-11-30).

**Symptom.** `iris-gtk` (or any front end) starts with

```
ERROR iris_gui_core::model::settings] /home/<user>/.config/iris/gui.json:
invalid type: null, expected any valid TOML value at line 28 column 25
```

A TOML error on a JSON file. The library is empty, no machine loads, and
New Machine refuses with "Fix the problem loading your preferences before
changing machines." Reported against `nightly.2026.11.29`.

**Cause.** `GuiSettings` deserializes the pre-TOML `machines` map out of
`gui.json` with serde_json, and `MachineConfig` holds the retired `[scsi.N]`
tables as `legacy_scsi: Option<toml::Table>`. TOML's value model has no null,
so `toml::Value`'s `Deserialize` rejects one outright. Every disk an older GUI
wrote carries `"size_mb": null` — JSON's way of saying the field is `None` —
so *every* gui.json with at least one disk failed to parse. As in
[[removed-config-keys-must-be-folded-not-deleted]], the parse failure sets
`migration_pending`, which falls back to defaults and blocks every save.

The suite missed it because the migration tests build their legacy JSON from
the current `Serialize` impl (`serde_json::json!({"machines": {"indy": cfg}})`),
and `legacy_scsi` is `skip_serializing` — so the fixtures never contained the
`scsi` map, let alone a null in it.

**Fix / rule.** `GuiSettings::parse_prefs` parses to a `serde_json::Value`,
drops null members recursively, then `from_value`s it. Every field in
`GuiSettings` and `MachineConfig` has a serde default, so an absent member and
a null member mean the same thing.

Two rules follow:

- A retired key typed as `toml::Table` or `toml::Value` is only half safe. It
  reads back from a TOML file, but the GUI's legacy path feeds it JSON, where
  `None` was written as `null`. Keep the null-stripping parse in front of it.
- Write legacy-JSON fixtures as literal text, the way the old GUI wrote them,
  not by serializing today's structs. A `skip_serializing` field cannot appear
  in a fixture built from `Serialize`, so the very keys the fold exists for go
  untested.
