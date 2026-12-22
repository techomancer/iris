# A second-head slot is not the main graphics slot

Status: rule, fixed 2026-12-22 (branch `apple-wgpu-display`); broken since
`d9a7c672` (2026-11-29).

**Symptom.** An Indy or Indigo2 whose config lists only the second Newport
(`type = "newport"`, `at = "gio0"`, which is all `MachineConfig::set_dual_head`
and so the GUI's dual-head switch write) started with no main board: head 0
never drew, head 1 was black at the PROM, the status bar read 0 MIPS.
`Machine::get_rex3()` was `None`.

**Cause.** `DevicePlacement::lenient` places a slot's default board unless an
entry "names the main slot". `names_main_slot` counted every slot that lists
boards, and `gio0` lists the boards a second head may be, so a Newport there
suppressed the default at `gfx`. `MachineConfig::graphics_entry` (what the
editor shows) fell back to the profile's default, so the config looked right.
The same test made `set_graphics` drop the second head when the main board
was changed.

**Rule.** A board in an expansion slot that takes a second head
(`kind.takes(DeviceFamily::Gio, true)`) sits beside the machine's own board.
A `none` at `gio0` keeps its meaning (no board there, the slot left for a
card), which `a_none_at_gio0_leaves_the_slot_free` holds to.

Test: `a_second_head_is_a_second_newport_or_a_board_beside_the_main_one`
(config.rs) now checks the placement, not only `has_second_head`.
