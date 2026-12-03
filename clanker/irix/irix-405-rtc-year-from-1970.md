# IRIX 4.0.5 counts the Indigo2 clock's year from 1970: give it rtc_offset years = -30

Status: rule (2026-12-02).

Symptom (IRIX 4.0.5H, Indigo2): `date` says 1920. An NFS mount of the
built-in server shows `/shared` as a 0-byte file with mode 0 ("Not a
directory"), until something sends a SETATTR (`file /shared` updates the
access time) whose reply carries real attributes.

Cause: the DS1286's year register holds year - 1940 (what IRIX 5 and 6
read and write). 4.0.5's IP22 rtodc / wtodc use year - 1970. 2026 is stored
as 86 and read as 2056, past 2038: the kernel's 32-bit `time` is negative
and prints as 1920 (2056 minus 2^32 seconds). 4.0.5's nfs_getattr treats
the attribute cache as valid while `time < deadline`; a new root node's
deadline is 0, so with a negative `time` the zero attributes of a new mount
are never fetched (nfsstat -c shows no getattr calls at all).

Rule: 4.0.5 configs set
```toml
[rtc_offset]
years = -30
```
so the register holds 56 and 4.0.5 sees 2026. Give such a config its own
`nvram` file if the same file also boots 5.3 or 6.5, which would see 1996.

Also: the guest writes the clock a register at a time and the month
register carries the oscillator / square-wave bits, so the DS1286 model now
masks and clamps each field (a month of 13 used to panic iris).
