# Read-only raw nodes have nothing to flush

Status: rule (2026-11-29).

`RawNode::open_readonly` opens a handle without write access and has no
background flusher. Calling `sync_all` or `sync_data` on that handle fails
with access denied on Windows: `FlushFileBuffers` requires write access.

Both node flush methods must return success when `bg` is `None`, since this
node cannot have accepted writes. Writable nodes retain their normal sync
and error handling. Regression: `a_readonly_node_has_nothing_to_flush`.
