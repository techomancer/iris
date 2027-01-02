# IRIX reads an Origin 2000 module's serial on the Hub's own one-wire line, and wants K and digits

Status: rule, 2027-01-02 (Onyx2, one node, IRIX 6.5.30, PROM 6.156).

**Symptom.** Every boot:

```
Warning: Inventory table ID value is 0. Check Midplane NIC            (PROM, serial console)
WARNING: (MAINT-NEEDED):Invalid serial number for module 1, possible missing or invalid NIC.
WARNING: No serial number found.
```

`sysinfo -s` said "Could not retrieve system serial number", and `hinv -mv` listed no MODULEID.

**Cause.** The module's MODULEID part (a DS2502, family 9, the serial on its first page) was on
the module controller's net only, reached by the controller's `nic` passthrough. The PROM and
IRIX look for it on the node's own line, the Hub's one-wire master, which on the hardware
reaches the midplane's net as well as the node board's record. The model's line had the node
record alone.

**Fix.** Each node's line gets a copy of the identity part (`HubMd::add_onewire_part`, from
`ip27_machine::controller`). The controller's net keeps its own.

**What the serial must be.** Tried in a guest:

| serial | PROM | IRIX at boot | `sysinfo -s` |
|---|---|---|---|
| (part not on the line) | Check Midplane NIC | both warnings | could not retrieve |
| `EMU0000001` | Check Midplane NIC | none | could not retrieve |
| `K000000001` | Check Midplane NIC | none | 1 |
| `K001193046` | none | none | 18427974 (0x01193046) |
| `K069ABCDEF` | none | none | 1762800726 (0x69123456) |

So it begins with `K`, and the number is the low four bits of each of the last eight characters:
decimal digits come back as written, and `A` to `F` read as 1 to 6. The PROM's warning is about
that number being small or zero, not about the part. The model's serial is now `K` and the
station address's low three bytes in decimal (`module_serial`).

**Not modelled:** the midplane's own board record (`MPLN` on a real `hinv -mv`); nothing
complains.
