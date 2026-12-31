# Machine configuration tabs (config_ui.rs). See ../README.md for conventions.

## Tabs

config-tab-general = General
config-tab-disks = Disks
config-tab-network = Network
config-tab-memory = Memory
config-tab-display = Display
config-tab-video-in = Video in
config-tab-performance = Performance
config-tab-debug = Debug
config-tab-ci = Automation
config-tab-bench = Benchmark

## Shared

# Shown when a setting differs between the running machine and the saved config.
# $running and $pending are a CPU model or a RAM summary such as "128 MB".
config-pending = Running: { $running }. After restart: { $pending }.
# $size is a number of megabytes.
config-megabytes = { $size } MB
# Button that fills in a suggested value; $value is an address or folder.
config-use = Use { $value }
config-remove = Remove
config-reveal-tip = Show in file manager
# Title of the file picker opened by a field's browse button.
config-browse-title = Choose a file
config-filter-prom = PROM images
config-filter-nvram = NVRAM files
config-filter-disk = Disk images
config-filter-iso = ISO images
config-filter-perfetto = Perfetto traces
config-filter-all = All files
config-filter-wav = WAV audio

## General

# $platform is the machine model, such as "Indy (IP24)".
config-platform = Platform: { $platform }
config-platform-subtitle =
config-viewport-subtitle =
config-indigo2-subtitle =
config-ip28-subtitle =
config-ip28-graphics-warning = IRIX has no Newport driver for this machine. Choose an IMPACT graphics board.

config-processor = Processor
config-cpu = CPU
config-cpu-locked = Stop the machine to change the CPU.
config-cpu-applies-subtitle =
config-cpu-subtitle =
config-r10000-subtitle =
config-cache-model = Cache model
config-cache-model-tip = Shadow is the faster model with the JIT. Full models the caches in detail, for software that tests them.
config-cache-shadow-only = Shadow (fixed for this processor)
config-cache-auto-shadow = Auto (shadow)
config-cache-auto-full = Auto (full)
config-cache-full = Full
config-cache-shadow = Shadow
config-clock = CPU clock
# $mhz is the default clock speed in MHz.
config-clock-auto-tip = Use the default, { $mhz } MHz.

config-jit-threads = JIT compile threads
config-jit-threads-tip = Threads that compile guest code in the background.
config-jit-threads-auto = Automatic
config-jit-threads-auto-tip = One compile thread per guest CPU, at most four, capped by the host's usable CPUs. Untick to set a number.
config-jit-intrun = JIT interrupt checks
config-jit-intrun-tip = How many guest instructions share one interrupt check in compiled code. 1, the default, checks at every instruction. A higher number, such as 8, can run faster on a host with few cores, and takes interrupts up to that many instructions late.
config-jit-cache = Keep compiled code between runs
config-jit-cache-tip =
config-jit-cache-dir = JIT cache folder
config-jit-cache-dir-hint = Default location

config-newport-heads = Second Newport head
config-newport-dual-subtitle =

config-prom = PROM image
config-prom-builtin = Use built-in PROM
config-prom-builtin-tip =
config-prom-builtin-active = Using the built-in PROM
config-nvram = NVRAM file
config-nveeprom = EEPROM file
config-nveeprom-tip = Indigo2 keeps its Ethernet address and PROM settings here. Indy doesn't use it.
config-serial-log = Console log file
config-serial-log-overwrite = Start the console logs over each run
config-serial-log-overwrite-tip = Off: each run adds to the existing logs. On: the console log and the per-port logs are emptied when the machine starts.

config-ultra64 = N64 development board (Ultra64)
config-ultra64-tip = Needs the gopher64 ultra64 fork running alongside IRIS.
config-autosave-subtitle =

## Host ports

config-host-ports = Host ports
config-port-monitor = Monitor console
config-port-monitor-tip = Connect with telnet to 127.0.0.1 on this port.
# $line is the port's name, such as serial1.
config-port-serial = Serial { $line }
config-port-serial-tip = Connect with telnet to 127.0.0.1 on this port.
# $port is the default port number.
config-port-default-tip = Use { $port }.
config-ports-conflict = Two of these use the same port. Only the first to start gets it.
config-host-ports-subtitle =

## Real-time clock

config-rtc = Real-time clock
config-rtc-subtitle =
# The six signed offsets and the preview below them are the egui app's form,
# which edits [rtc_offset] unit by unit. The other shells set the moment the
# clock starts at instead (config-rtc-at).
config-rtc-years = Years
config-rtc-months = Months
config-rtc-days = Days
config-rtc-hours = Hours
config-rtc-minutes = Minutes
config-rtc-seconds = Seconds
# $time is a date and time such as "2001-05-17 09:30:00".
config-rtc-preview = Guest clock starts at { $time } UTC
config-rtc-at = Guest clock starts at
config-rtc-at-help = In UTC, as the machine's clock chip keeps it. It is held as a shift from the host clock rather than a fixed moment, so a date eighteen years back stays eighteen years back tomorrow. IRIX setting the time itself still works, and a machine that has set its own clock keeps that instead.
config-rtc-utc = UTC
config-rtc-reset = Use the host clock
config-rtc-already-host = The guest clock already starts at the host's time.
config-rtc-clamped = The clock chip only holds 1970 to 2039, so the time will be clamped.
config-rtc-running-subtitle =
config-rtc-applies-subtitle =

## Graphics

config-graphics-board = Graphics board
config-graphics-locked = Stop the machine to change the graphics board.
config-graphics-gr2-subtitle =
config-graphics-impact-ip28-subtitle =
config-graphics-impact-subtitle =
config-resolution = Display resolution
config-resolution-newport-only-tip = Only Newport graphics can change resolution.
config-resolution-newport-only-subtitle =
config-resolution-subtitle =
config-resolution-locked = Stop the machine to change the resolution.

## Memory

config-ram-locked = Stop the machine to change RAM.
# $ram is a RAM summary such as "128 MB".
config-ram-running = Running: { $ram }
config-ram-applies-subtitle =
config-ram-subtitle =
config-ram-presets = Presets
config-ram-banks = Bank sizes
config-ram-banks-subtitle =
config-ram-banks-ip28-subtitle =
# $bank is the bank number, 0 to 7 depending on the profile.
config-ram-bank = Bank { $bank }
config-ram-bank-ip28-only = This bank size is not supported by the selected platform.
config-ram-total = Total: { $ram }

## Display

config-scale = Window scale
# $scale is a whole number, such as 2 for double size.
config-scale-factor = { $scale }×
config-headless = Headless mode
config-no-audio = No audio
config-keyboard = Keyboard
config-keyboard-tip = The physical shape of your keyboard. Set the language layout in the PROM.
config-audio = Audio
config-audio-subtitle =
config-audio-host = Host audio
config-audio-host-default = Default
config-audio-host-pulse = PulseAudio / PipeWire
config-audio-host-wasapi = WASAPI
config-audio-host-coreaudio = CoreAudio
config-audio-host-null = None (discard)
config-audio-prebuffer = Pre-buffer (ms)
config-audio-host-buffer = Device buffer (ms, 0 = default)
config-audio-channels = Speakers
config-audio-channels-tip = How many speakers the Tezro's audio card plays to. The card folds its channels down to this many.
config-audio-file = Record to WAV file
config-audio-file-tip = Play into this WAV file (48 kHz, 16-bit) instead of a sound card. Leave empty to use the sound card.
config-audio-rate-subtitle =

## Disks

config-scsi = SCSI devices
config-scsi-subtitle =
# $id is the SCSI ID: 1 to 7, or 1 to 15 on a wide bus.
config-scsi-id = SCSI ID { $id }
# $controller is the SCSI controller's number, from 0.
config-scsi-controller = Controller { $controller }
config-scsi-controller-id = SCSI { $controller }:{ $id }
# $key is the number of the [scsi.N] table.
config-scsi-attach = Add device
config-scsi-type = Type
config-scsi-type-disk = Hard disk
config-scsi-type-cdrom = CD-ROM
config-scsi-type-daynaport = DaynaPort (Ethernet)
config-scsi-mac = MAC address
config-scsi-mac-tip = Leave blank to derive one from the SCSI ID.
config-scsi-subnet = NAT subnet
config-scsi-subnet-tip = This adapter has its own private network. Leave blank for 192.168.10.0/24.
config-daynaport-subtitle =
config-scsi-image = Image
config-scsi-overlay = Overlay file
# $path is a file path; $size is its size in megabytes with one decimal.
config-scsi-overlay-file = { $path } ({ $size } MB)
config-scsi-overlay-tip = Changes collect here until a clean exit merges them into the disk.
config-scsi-cdrom-empty = No disc. Insert one from the SCSI menu.
config-scsi-write-cache = Write cache
config-scsi-write-cache-tip = On: a write completes once the host has it, and is stored within about 5 seconds; a host crash can lose that much. Off: every write reaches the host's disk before it completes, like SGI's own drives, and is slower.
config-scsi-cow = Copy-on-write
config-scsi-cow-tip = Keep this session's changes in a separate file so you can roll them back.
config-scsi-cow-check-tip =
config-scsi-scratch = Scratch disk
config-scsi-scratch-size = Scratch size (MB)
config-scsi-changer = Extra discs in the changer
config-scsi-disc-remove-tip = Remove this disc
# $n is the slot in the changer, from 1.
config-scsi-changer-slot = Disc { $n }
config-scsi-add-disc = Add disc

## Network

config-net-mode = Mode
config-net-mode-nat = NAT (private network)
config-net-mode-pcap = Bridged (PCAP)
config-net-pcap-note = The guest joins your real network directly, so the NAT settings and port forwards don't apply. Packet capture needs administrator rights.
config-net-pcap-enable = Allow packet capture…
config-net-pcap-enable-tip =
config-net-nat-subtitle =
config-net-network = Network
config-net-custom = Custom
config-net-mask = Subnet mask
# $prefix is the prefix length, such as 24.
config-net-mask-custom = Custom (/{ $prefix })
# $reason explains what is wrong with the subnet.
config-net-invalid = Invalid: { $reason }
# $hosts is a count already formatted with separators, such as "254".
config-net-derived = Gateway { $gateway }, guest { $guest }, { $hosts } usable addresses, broadcast { $broadcast }
# $typed is the address the user entered; $network/$prefix is the one used instead.
config-net-snapped = { $typed } isn't a network address. Using { $network }/{ $prefix }.
config-net-warning = Warning: { $reason }
config-net-ok = OK: a private range that doesn't clash with your networks

config-forwards = Port forwards
config-forward-tcp = TCP
config-forward-udp = UDP
config-forward-host = Host port
config-forward-guest = to guest port
config-forward-bind-local = This computer only
config-forward-bind-any = All interfaces
config-forward-add = Add Forward
config-forward-telnet = Telnet (host 2323 to guest 23)
config-forward-telnet-tip = Log in with telnet localhost 2323. The guest needs telnetd running.
config-forward-ftp = FTP (host 2121 to guest 21)
config-forward-ftp-tip = Forwards only the FTP control port. File transfers also need the data channel.
config-forward-ssh = SSH (host 2222 to guest 22)
config-forward-ssh-tip = Log in with ssh -p 2222 user@localhost. IRIX has no SSH server until you install one.
config-forward-vnc = VNC (host 5901 to guest 5900)
config-forward-vnc-tip = The host side is 5901 because macOS Screen Sharing uses 5900.
config-forward-xdmcp = XDMCP (host 11177 to guest 177, UDP)
config-forward-xdmcp-tip = Remote X login. Open to your whole network, and X servers must be pointed at port 11177.
config-forward-custom = Custom
config-forward-taken = This guest port is forwarded already.
config-forward-port-zero = A port is a number from 1 to 65535.
config-forward-host-taken = Host port { $port } is already forwarded.
config-forwards-subtitle =

config-tftp = TFTP server
config-tftp-subtitle =
config-tftp-enable = Serve a folder over TFTP
config-tftp-dir = Folder
config-tftp-dir-empty = Choose a folder to turn TFTP on.
config-tftp-dir-missing = That folder doesn't exist.
config-tftp-boot = To boot a kernel from it, press Esc at “Starting up the system” and enter:
# $gateway is the server's IP address.
config-tftp-irix = From IRIX, the server is { $gateway }:

config-rsh = rsh server
config-rsh-subtitle =
config-rsh-enable = Serve a folder over rsh (install source)
config-rsh-dir = Folder
config-rsh-dir-empty = Choose a folder to turn the rsh server on.
config-rsh-dir-missing = That folder doesn't exist.
config-rsh-inst = To install from it, give inst this location (the folder is the root):
config-rsh-readonly = Read-only: the guest can list and read files, nothing else.

config-nfs = NFS share
config-nfs-subtitle =
config-nfs-enable = Share a folder over NFS
config-nfs-dir = Shared folder
config-nfs-version = NFS version
config-nfs-v2 = v2 (IRIX 5.3)
config-nfs-v3 = v3 (IRIX 6.x)
# Stands in for the server address in the mount command until one is set.
config-nfs-ip-placeholder = <NFS IP>
config-nfs-mount = On the guest, mount it with:
config-nfs-mount-subtitle =
config-nfs-pcap-ip = NFS server address
config-nfs-pcap-ip-hint = e.g. 192.168.1.213
config-nfs-pcap-suggest-tip = A free address on your network.
config-nfs-pcap-subtitle =

## Ethernet address

config-eaddr = Ethernet address
config-eaddr-nvram-tip = Stored in the NVRAM file ({ $path }).
config-eaddr-eeprom-tip = Stored in the EEPROM file ({ $path }).
config-eaddr-generate = Generate
config-eaddr-generate-tip = Make a new address in SGI's 08:00:69 range.
config-eaddr-no-file = Couldn't write { $path }. The file isn't usable yet.
config-eaddr-write-failed = Couldn't write { $path }: { $error }
config-eaddr-locked = Stop the machine to change the Ethernet address.
config-eaddr-unset = Not set. One is generated when the machine starts.

## Packet capture interface

config-pcap-iface = Interface
config-pcap-auto = Automatic (first active interface)
config-pcap-none = No interfaces found
config-pcap-list-error = Can't list interfaces: { $error }
config-pcap-not-listed = Click Refresh to list interfaces
config-pcap-refresh-tip =
config-pcap-manual = Or enter a name or number
config-pcap-manual-hint = e.g. 1 or eth0; blank for automatic
# Status words shown after an interface name in the list.
config-pcap-tag-up = up
config-pcap-tag-running = running
config-pcap-tag-loopback = loopback
config-pcap-not-built = This build has no packet capture. Rebuild iris-gui with --features pcap.

## Video in

config-vino = Video in (IndyCam)
config-vino-source = Source
config-vino-source-camera = Camera
config-vino-source-test = Test pattern
config-vino-source-black = Black
config-vino-source-syphon = Syphon
config-vino-syphon = Syphon server
config-vino-syphon-help = The application, or the application and its server: App/Server.
config-vino-source-off = Off
config-vino-standard = Standard
config-vino-ntsc = NTSC
config-vino-pal = PAL
config-vino-camera = Camera number
config-vino-camera-name = Camera name
config-vino-test = Test camera…
config-vino-test-subtitle =
config-vino-permission-subtitle =

## Option cards

config-tab-cards = Cards
config-cards-none = None
config-card-no-slot = No free slot takes this card.
config-card-av = Analog A/V
config-card-av-help = The O2's video board: composite and S-Video in and out.
config-card-pv = Octane Personal Video
config-card-pv-help = Video in and out for the Octane. IRIX needs the Personal Video software.
config-card-divo = DIVO digital video
config-card-divo-help = Digital video in and out. IRIX needs the DIVO software.
config-card-rad = RAD digital audio
config-card-rad-help = Stereo AES and 8-channel ADAT. Choose the sound devices in the toolbar's Audio menu.
config-card-ice1724 = ICE1724 audio
config-card-ice1724-help = A PCI sound card, for machines with no sound of their own.
config-card-ultra64 = Ultra64 development board
config-card-ultra64-help = Nintendo 64 development hardware for the Indy.

## Build features

config-build = Build features
config-build-cpu = CPU
config-build-not-built = Not built
config-build-jit-off = Built, turned off
config-build-jit-on = On
config-build-rex-jit = Newport graphics JIT
config-build-gr2-jit = GR2 graphics JIT
config-build-impact-jit = IMPACT graphics JIT
config-build-cpu-jit = CPU JIT
config-build-perfetto = Perfetto tracing
config-build-perfetto-no = No (build with --features perfetto)
config-build-lightning = Lightning
config-build-lightning-yes = Yes (no GDB stub)
config-build-idle-pause = Idle pause
config-build-pcap = Packet capture
config-build-hostgl = Host OpenGL
config-build-hostgl-on = Yes: IRIX OpenGL programs draw on the host GPU
config-build-hostgl-hostcall-only = Host services only (build with --features hostgl)
config-build-hostgl-unsupported-os = Host services only (no host OpenGL on this system)
config-build-hostgl-off = No (build with --features hostgl)
config-build-hostcall-subtitle =
config-build-mips-subtitle =

## Debug

config-debug-lightning = This is a Lightning build, so breakpoints, the GDB stub and tracebacks are off.
config-debug-gdb-port = GDB stub port
config-debug-audio-subtitle =
config-debug-no-idle = Keep the CPU running when idle
config-debug-log = Trace points
config-debug-log-hint = all, or e.g. mc,l1d.*,-l1d.hit
config-debug-profiles = Build profiles
config-debug-rebuild-cli = Rebuild Premiere CLI…
config-debug-rebuild-cli-tip =
config-debug-rebuild-gui = Rebuild Premiere GUI…
config-debug-rebuild-gui-tip =

## Performance

config-perf-subtitle = Host resource usage, emulated processor count and remote display settings.
config-perf-threads = Threads
config-perf-affinity = Pin threads to cores
config-perf-affinity-tip = Keep each emulator thread on one host core, so they don't fight over the same one. Needs a machine with at least three cores to help.
config-perf-cpu-core = CPU thread core
config-perf-rex3-core = Graphics thread core
config-perf-refresh-core = Display refresh core
config-perf-full-speed-hidden = Full speed while hidden
config-perf-full-speed-hidden-tip = Keeps the machine's speed and sound steady while its window is covered. The Mac may run warmer and use more battery. Restart the machine for a change to take effect.
config-perf-affinity-subtitle = Pinning helps on a host with cores to spare; on a two-core machine it costs more than it saves, and the emulator runs better unpinned.
config-perf-cpu-count = Processors
config-perf-cpus-subtitle = Each emulated processor runs on its own host thread. The supported count depends on the selected machine and processor module.
config-perf-jit = JIT compilation
config-perf-jit-subtitle = More compile threads build pages faster while the guest runs; one is enough on a small host, where extra threads only compete with the emulated CPU.
config-perf-vnc = VNC server
config-vnc-listen = Serve on
config-vnc-listen-hint = Off, or host:port
config-vnc-listen-tip = A port number serves 127.0.0.1; host:port serves that address. Anyone who can reach it controls the guest unless a password file is set, so keep it on the loopback.
config-vnc-max-fps = Frame rate
config-vnc-max-fps-tip = How often the server sends a frame while a viewer is connected. Lower costs less host CPU.
config-vnc-password-file = Password file
config-vnc-password-file-tip = A file holding the password viewers must give (only the first 8 bytes count). Empty: the IRIS_VNC_PASSWORD_FILE or IRIS_VNC_PASSWORD environment variable, else no password. Without a password, keep the server on 127.0.0.1.
config-perf-vnc-subtitle = The guest's screen over the network, with keyboard and mouse. Starts with the machine and stops with it.

## Perfetto

config-perfetto = Perfetto trace
config-perfetto-file = Trace file
config-perfetto-categories = Categories
config-perfetto-categories-hint = all, or e.g. irq,gfx or all,-jit
# $names is a comma-separated list of category names.
config-perfetto-categories-tip = all, or a comma-separated list of: { $names }
config-perfetto-clock = Clock
config-perfetto-clock-host = Host time
config-perfetto-clock-guest = Guest instructions
config-perfetto-clock-tip = Guest time counts each instruction as 1 ns, so slices follow guest work, not host speed.
config-perfetto-start = Start trace
config-perfetto-stop = Stop trace
config-perfetto-subtitle =

## Automation

config-ci-subtitle =
config-ci-enable = CI mode
config-ci-socket = CI socket
config-ci-socket-tip = A Unix socket path or host:port.
config-ci-display = Keep window visible
config-ci-scsi-deferred = Defer SCSI interrupts
config-ci-scsi-deferred-tip = Needed for OpenBSD and NetBSD. Turn it off if SCSI commands time out.
config-ci-aspect = Lock aspect ratio
config-ci-scroll = Scroll pixels per line
config-ci-ping = Test connection
config-ci-test = Test headless boot
config-ci-test-subtitle =

## Octane

config-octane-subtitle = R10000, R12000 or R14000 modules, with IMPACT or VPro graphics. Runs the built-in IP30 PROM unless you pick an image.
config-octane-flash = Flash file
config-octane-flash-tip = Keeps the PROM's saved records between runs. Created from the PROM image when missing.
config-ram-banks-octane-subtitle = Each bank is a pair of DIMMs of 64, 128, 256, 512, 1024 or 2048 MB. Fill the banks from bank 0 with no gaps.

## O2

config-o2-subtitle = R5000 at 180 MHz, R10000 at 250 MHz or R12000 at 400 MHz, with integrated GBE graphics. Runs the built-in IP32 PROM unless you pick an image.
config-o2-section = O2 options
config-o2-section-subtitle =
config-o2-mouse = PS/2 mouse
config-o2-mouse-tip = A mouse on the O2's second PS/2 port, alongside the graphics console.
config-o2-arcs-fpu = FPU in ARCS
config-o2-arcs-fpu-tip = Report the FPU to the PROM firmware. Off for a machine IRIX 6.5 must run without one.

config-tab-advanced = Advanced
config-perf-cpus-single = This profile has one configurable processor.

extra-heading = Advanced settings
extra-restart = Changes apply on the next start. Stop the machine to edit these settings.
extra-rendering = Graphics renderer and raster unit
extra-gpu-backend = GPU backend (auto, vulkan, metal, dx12, gl)
extra-raster-threads = Raster threads
extra-tile = Raster tile size
extra-graphics-flash = Graphics flash file
extra-connections = Serial, network and input settings
# $line is the port's name, such as serial1.
extra-serial-socket = Serial { $line } Unix socket
extra-serial-log = Serial { $line } log file
extra-stream = Ethernet stream peer
extra-rx-hold = Hold received Ethernet frames when the receive ring is full
extra-aspect = Lock display aspect ratio
extra-scroll = Scroll pixels per line
extra-platform = Platform firmware and consoles
extra-nodes = Node boards
extra-io-prom = BaseIO PROM image
extra-flash = Persistent boot flash file
extra-controller-store = Module controller store file
extra-l1-port = L1 TCP port (0 = default)
extra-l1-log = Separate L1 log file
extra-l1-revision = L1 firmware revision
extra-brick-serial = Brick serial
extra-ps2 = Fit PS/2 keyboard and mouse
extra-c-bricks = C-bricks
extra-emu-id = Emulator instance ID
extra-expansion = Expansion boards and storage
extra-virtio = Enable virtio serial
extra-name = Guest port name
extra-console = Guest console
extra-tcp-port = TCP port (0 = unset)
extra-socket = Unix socket path
extra-add-port = Add virtio port
extra-slot = Slot
extra-add-xio = Add XIO PCI board
extra-nvme-add = Add NVMe disk
extra-nvme = NVMe disk image
extra-overlay = Copy-on-write overlay
extra-fc = Fit Fibre Channel adapter
extra-write-cache = Write cache
extra-add-disk = Add Fibre Channel disk
extra-complete = Complete configuration (TOML)
extra-complete-help = Edit any supported configuration key, including optional tables and diagnostic settings. Apply validates the draft before saving it. See FEATURES.md for keys and supported hardware.
extra-stale = Settings changed since this draft was opened. Reload the current settings before applying.
extra-reload = Reload current settings
extra-apply = Validate and apply
extra-remove = Remove
extra-mac = Ethernet MAC address
extra-unreadable-disk = Cannot read disk image: { $path }
extra-diagnostics = JIT compilation and guest diagnostics
extra-test-device = Fit bare-metal test device
extra-cheritest = Enable cheritest dump hook
extra-test-config = Test device run settings (e.g. time_pct=10,repeats=3)
extra-gbe = O2 GBE (integrated graphics)
extra-renderer = Window renderer
extra-raster = Raster unit
extra-log-timestamps = Log timestamps
extra-network-mode = Network backend
extra-jit-compile = JIT compile mode
extra-console-select = Console
extra-xio-kind = Board
extra-usb-input = Use a USB keyboard and mouse instead of PS/2
extra-tezro-audio = Fit the audio card (ICE1724)
extra-9p = Share a host folder (virtio-9p)
extra-9p-path = Host folder
extra-9p-tag = Mount tag
extra-9p-readonly = Read-only
extra-9p-owners = File owners
extra-9p-uid = Owner uid
extra-9p-gid = gid
extra-9p-uid-map = uid map (guest:host[:count],…)
extra-9p-gid-map = gid map (guest:host[:count],…)
