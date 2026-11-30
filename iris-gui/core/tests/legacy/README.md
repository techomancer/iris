# Legacy preferences corpus

`gui.json` files as earlier versions of IRIS actually wrote them, used by the
migration tests in `src/model/settings.rs`.

**Write a fixture as literal text. Never build one by serializing today's
structs.** That is how the `size_mb: null` lockout reached a release: the
migration tests built their JSON with `serde_json::json!({"machines": {"indy":
cfg}})`, and the retired `[scsi.N]` tables are a `skip_serializing` field, so
no generated fixture could ever contain the very key the fold exists for. A
fixture is a record of what some version wrote, so it must not change when the
current structs do.

| File | What it is |
|---|---|
| `june-2026-indy.json` | a real file from a June 2026 build, verbatim: one Indy, one disk, `size_mb: null` |
| `august-2026-appstore.json` | the shape an August 2026 build wrote — the version that was live on the Mac App Store while the TOML layout landed. Indigo2 with an IMPACT board, two SCSI targets, and the keys that have since been retired or renamed: `scsi.N.controller`, `[vino]`, `[audio] cpal_buffer_frames`, `[impact]`, `[network] mac`, `[debug] debug_log` |
| `unknown-key.json` | a key no fold claims, to pin the last-resort drop |
| `one-bad-machine.json` | one readable machine beside one that is not, to pin that the library stays usable |
| `newer-schema.json` | a `schema` from the future, to pin the refusal |

The August file is targeted rather than byte-exact: it carries every key whose
spelling or type has changed since, which is what can break, and leaves out
sections that have not moved. `tools/config-compat.py` is the companion check —
it reads the structs at a past revision and names every key that version could
write and the working tree would refuse.

Add a fixture whenever a release changes how a machine is stored.
