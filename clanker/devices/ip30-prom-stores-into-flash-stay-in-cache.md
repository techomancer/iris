# The Octane PROM's stores into its own flash stay in the cache

Status: rule (the model is an approximation: dirty lines are never written
back, and are dropped only by a CACHE instruction or reset).

**Symptom.** The PROM bus-errored early on a plain store into the boot flash
window.

**What to know.** The IP30 PROM runs cached from the boot flash and keeps its
initialised data there. For example, a one-shot init flag at flash offset
0xc1148 is incremented with an ordinary cached `sw`. On an R10000 that store
write-allocates and the line stays dirty-exclusive, so it never reaches the
Bridge. Later cached loads hit the line. iris's shadow cache passes every
store straight to the bus, and the Bridge's flash port takes only 16-bit
writes with write-enable set, so the 32-bit store faulted.

**The model.** `CachedFlashLines` (`src/ip30.rs`) sits between the CPU and
the bus. The first cached store to a flash line copies the 128-byte line in;
from then on cached loads and stores of it use the copy. Uncached accesses
still reach the flash, bus masters never see the copies, reset empties them,
and everything outside the flash window goes straight to the bus.

**The PROM counts on losing them.** After a failed autoboot ("Unable to boot;
press any key") the PROM starts over without a reset, and flushes the whole
secondary cache: Index Writeback Invalidate (SD), 8192 of them, every index in
both ways (the way is address bit 0). The one-shot init flags then read 0 from
the flash again. While the model kept the lines, the VPro counted as already
initialised, the console open failed twice ("Cannot open video() for output",
on serial only) and the menu moved to the serial console: a screen frozen on
"Unable to boot" (2026-12-23). So the cache passes secondary invalidations
down (`BusDevice::secondary_invalidated`), and a line goes on a hit operation,
or once both ways of its set have been invalidated by index, since the model
does not know its way. `BusDevice` is also implemented for `Arc<T>` method by
method: a new trait method with a default body must be forwarded there too, or
it silently does nothing.

To see it: an Octane with a VPro and a blank disk, headless (`--ci`), Enter at
"Unable to boot". Without a disk the PROM goes to its menu directly.

**Why it is only an approximation.** The copies are never written back. What the hardware does if such a line were written back is not modelled.

**How to apply.** If the PROM faults on a store to a flash address, check
that the access is cached before touching the Bridge's flash port: the port
is right to refuse it. Do not make the flash accept wider writes to get past
this. If a guest ever needs a write-back of one of these lines, that is the
behaviour to establish first, then model it here.
