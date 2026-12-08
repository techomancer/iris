# Always-taken branches have no not-taken edge

Status: rule, since 2026-12-07.

**Symptom.** Assemblers write `b` as `beq zero, zero` (and `bal` as
`bgezal zero`). The walker treated it as an ordinary conditional branch and
followed a not-taken edge to the word after the delay slot. That edge never
runs, but it:

- pulled that word, and whatever followed it, into the region: on a 204-page
  corpus sample the walk covered 78,748 words with the edge and 71,621
  without it (9% of compile work for nothing);
- emitted a compare, a `brif` and an extra block per `b`;
- kept GPR-cache stub loads alive. On pfn 0x127, entries 0x3b8 and 0x3cc
  loaded `a3` only because the word after a `b` at 0x3d4 reads it.

`beq zero, zero` is about 2.6% of the words on IRIX code pages.

**Rule.** `analyzer::branch_always_taken(raw)` is the one definition: BEQ and
BEQL with `rs == rt`, BLEZ and BLEZL with `rs == 0`, BGEZ, BGEZL, BGEZAL and
BGEZALL with `rs == 0`. The walker follows no not-taken edge for these
(neither `continues_to_fallthrough` nor `fallthrough_exit` is set), and
`emit_branch_or_jump` emits them as slot then taken edge, with no condition.

Both sides must call the same function. If the walker skips the edge and
codegen still emits the not-taken arm, `emit_target_edge` looks up a
`word + 2` block that does not exist.

A Likely form is never annulled here: the slot is annulled only on the
not-taken path, which does not exist.

At 0xFFC (`ForeignPageSlot`) nothing changes: the walker already gives both
edges a `ForeignPageSlot` exit there, and codegen keeps the ordinary
conditional arms.

Never-taken forms (`bne zero, zero`, `bgtz zero`, `bltz zero`) still get both
edges. They are rare, and the taken edge would need the opposite treatment.

Tests: `walk_always_taken_branch_has_no_not_taken_edge`,
`branch_always_taken_only_for_conditions_that_always_hold` (analyzer);
`always_taken_branches_match_interpreter`,
`always_taken_branch_continues_to_in_region_target` (equiv_test).
