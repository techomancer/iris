# An entry word is emitted twice: once for in-region edges, once for the dispatch

Status: rule, since 2026-12-07.

**Symptom.** Each entry word of a page function had two blocks, but they joined
at the word's own semantics. The ordinary block (in-region edges) ran the
preamble and jumped to the body block (the dispatch Switch's target), which held
the one shared copy of the word. That copy had to serve an external arrival, so
it read live `pc`/`in_delay_slot` on an exception and checked for a foreign
delay slot afterwards. To make that correct for in-region edges as well, the
ordinary block first stored `pc = vbase | word*4` and `in_delay_slot = 0`. Every
back-edge onto an entry word paid two stores, a load and a branch it never takes.

It is common: on a 273-page IRIX corpus sample, 86% of loops (1,563 of 1,815)
contain an entry word, and 13% of loop words are entry words, since an
interrupt can land on any loop word and the resume becomes a new entry.

**Rule.** `EntryCopy`. An entry word with a body block is emitted twice, and the
copies join at its successors:

- `Internal`, in the ordinary block: preamble, then the word with compile-time
  `pc` and BD = 0, like any other word. No materialize, no foreign-slot check.
- `External`, in the body block: no preamble (the dispatch head's bail
  checked), live `pc`/BD on an exception, the foreign-slot check, lockstep's
  `ls_live` path. This is what the shared copy used to be.

Any other word, and an entry word without a body block, is one `Only` copy, as
before. A branch-fallback successor (after a BC1 run as an interpreter fallback)
keeps live `pc`/BD and the check in every copy, because the interpreter arms the
slot on in-region arrivals too.

Why an in-region arrival is never a delay-slot landing: a branch's slot is always
inlined into the branch (`emit_slot_semantics`, BD = 1 at compile time), and a
word reached both as a slot and as a jump target is promoted to a head whose
block only jumps reach. Every way a slot is *not* inlined leaves the function or
keeps the runtime check: 0xFFC (`ForeignPageSlot`), an excluded slot (branch
declined), the BC1 fallback (`is_branch_fallback_successor`), and the
interpreter dispatching a slot (the Switch, so the External copy).

Both copies start from the same `cycles_pending` and must finish with the same
count (debug assertion). An entry word that no in-region edge reaches
(`continues_to_fallthrough`/`continues_to_taken` of no head) gets no Internal
copy, only a jump to its body block.

Never route the dispatch Switch into the ordinary block: the Internal copy
assumes compile-time `pc`/BD and would discard an armed foreign slot (see
[entry-word-bail-must-not-touch-pc-or-bd.md](entry-word-bail-must-not-touch-pc-or-bd.md)).

Tests: `loop_head_in_a_delay_slot_*` (equiv_test) cover a loop head that is
also the delay slot of a branch in front of the loop and an entry point. They
enter before the branch, at the head and as a foreign slot, and fault on the
slot pass, on the back-edge pass and in the foreign slot.
