# Do not run iris's and iris-gui-core's tests at the same time

Status: rule, 2026-12-31.

- Symptom: `the_console_is_ci_or_tcp_and_both_log_the_same_bytes`
  (`src/dev/serial_host.rs`) fails with "nothing; log ...", and passes alone.
- Cause: it needs 127.0.0.1:8880. `iris-gui-core`'s tests start a machine with
  the default serial ports, 8880 and 8881, and so does any IRIS on the host.
- Rule: build both at once, run one after the other. `cargo test --workspace`
  does that by itself. New tests take a free port (`ci = true`, or
  `free_ports` in `serial_host.rs`).
