# windows 0.34's import library binds WaitOnAddress to vertdll.dll

Status: fixed 2026-11-30 by vendoring shared_memory_extended (third_party/) onto windows-sys 0.61.

**Symptom.** On Windows (MSVC), every test in every iris test binary aborts about 30 ms
in with 0xc0000005, right after libtest prints "running 1 test". Listing tests works.
`iris.exe` would crash the same way at the first lock. The Application event log
(event 1000) names `vertdll.dll` as the faulting module. It appeared when a commit added
ratatui, which runs nothing at startup.

**Cause.** `windows_x86_64_msvc 0.34.0/lib/windows.lib`, the merged import library of
the old `windows 0.34` crate, maps `WaitOnAddress`, `WakeByAddressAll` and
`WakeByAddressSingle` to `vertdll.dll` (the VBS enclave runtime) instead of
`api-ms-win-core-synch-l1-2-0.dll`. std uses them for every Mutex, Condvar, Once and
thread park. link.exe takes a symbol from the first library on the line that defines
it, so the build is broken or fine depending only on where that `windows.lib` lands
relative to `synchronization.lib`. Any dependency change can move it. We reached
windows 0.34 through `shared_memory_extended 0.13` -> `win-sys 0.3` (Ultra64 bridge).

**Check.** `dumpbin /imports <exe>` must not list `vertdll.dll`. To scan an import
library: short-import members start `00 00 FF FF`; the symbol and DLL names are NUL
strings at offset 20. `windows_x86_64_msvc 0.52.6` is correct.

**Not a fix.** `#[link(name = "synchronization")]` in iris: rustc puts it after the bad
library and `WaitOnAddress` still binds to vertdll.

**Rule.** Keep `windows 0.34` / `windows_x86_64_msvc 0.34` out of the Windows tree
(`cargo tree --target x86_64-pc-windows-msvc -i windows@0.34.0` must find nothing).
The fix is also offered upstream on the fork's `windows-sys` branch; when a release has
it, drop the vendored copy.
