# A Fuel's L1 is asked for the V12's board record in component 3, a Tezro's in component 2

Status: rule, 2027-01-02 (Fuel, V12, IRIX 6.5.30, PROM 6.210).

**Symptom.** Every boot of a Fuel with a V12 logged

```
ALERT: odsy_set_gfx_mfg_nic_name fail: NULL nic_info
ALERT: odsy_attach: odsy_set_gfx_mfg_nic_name failed
```

and went on; graphics worked. `hinv -mv` listed no graphics board.

**Cause.** On the IP35 machines the driver does not read the board's own one-wire chip (a trace
of the model's NIC register showed no access in a whole boot, PROM and IRIX; on the Octane it is
read). It takes the board's name from the L1: an EEPROM read (request 6) of a component's board
area (area 2). The Tezro's L1 had the record in component 2 (`L1Config::graphics_board`); the
Fuel's had none. With the Tezro's record in component 2 on the Fuel, `hinv -mv` listed the board
(one read of component 2 a boot) and the alerts stayed.

**What IRIX asks a Fuel's L1 at boot** (component, area): (0, 1) and (0, 2) ten times each,
(2, 2) once, **(3, 2) four times**, and (4..7, 4) once each. Component 3 was the one refused
four times. With the record there (`L1Config::graphics_component = 3`) the alerts are gone, and
`hinv -mv` lists `ODY128VERSIONB Board: barcode EMUN00 part 030-1611-001 rev C`.

**Not established:** what a real Fuel's L1 holds in component 3 (the record is an Octane2 V12's,
as on the Tezro; a Tezro's own name makes the kernel set up a digital output the model lacks),
what component 2 is on a Fuel (its one read is refused as before), and the four memory
components' area 4 (refused, with no message).
