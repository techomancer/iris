# IOC4 UART clock must match the bus speed the PIC reports

Status: fixed 2026-12-14 (Tezro `Ioc4Config::tezro()` now 33.33 MHz).

**Symptom.** A Spaceball 5000 FLX on `hostserial` at the Tezro's serial1
(IRIX ttyd3) never answered. The monitor's `devices` tree showed the port at
`19201 8N2`: IRIX's Magellan module asks for 9600.

**Cause.** IRIX does not read the IOC4's register 0x24 (the "66 MHz" bit
the QEMU-derived model returns) or calibrate INT_OUT the way Linux does.
`ioc4_serial_attach` calls `pciio_businfo_bus_speed_get()` on the IOC4's bus
and stores the UART clock in the port (offset 160): 33,333,333 when the speed
is 1 (33 MHz), else 66,666,667. `set_baud_ti` then writes
`divisor = (clk + baud*8) / (baud*16)`, nothing else (no TI prescaler). The
bus speed comes from the PIC's widget status; our PIC has no such register
(reads 0, conventional 33 MHz bus), so IRIX programmed 217 for 9600, which
the model, clocked at 66.67 MHz, turned into 19201. Every IRIX-set rate on
ttyd3/ttyd4 was double since the PIC landed (2026-11-08). MIDI tests did not
notice: midi_synth and rawmidi ignore the rate.

**Rule.** The IOC4's UART clock is the PCI clock of its bus. Whatever bus
speed the PIC reports, the IOC4 model's clock must agree. If the PIC ever
grows a widget status register with PCI-X/66 MHz bits, switch the IOC4 to
66.67 MHz with it. Whether a real Tezro IO9 runs at 33 or 66 MHz is unknown
(James's QEMU profile notes the clocks are not established; his Origin 350
profile uses 33.33 MHz).

**How it was found.** `devices` in the monitor shows each hostserial port's
rate; the kernel symbols (`nm -Bh /unix` in the guest) name `set_baud_ti`,
`hardware_init`, `ioc4_serial_attach`; the monitor's `dis` on those addresses
shows the constants 0x1fca055 / 0x3f940ab and the `pciio_businfo_bus_speed_get`
call.
