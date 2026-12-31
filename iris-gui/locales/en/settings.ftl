## The machine settings sheet (sections built by the settings controller).

settings-section-machine = Machine
settings-section-display = Display
settings-section-disks = Disks
settings-section-network = Network
settings-section-advanced = Advanced
settings-machine-type = Machine
settings-cpu-count = Processors
settings-cpu-count-help = Each one runs on its own core of this computer. Programs that use only one don't get faster.
settings-cpus-per-board = Processors per board
settings-node-boards = Node boards
settings-c-bricks = C-bricks
# $total is the processors in the whole machine.
settings-node-boards-help = Processors in all: { $total }
settings-one-cpu = This machine takes one kind of processor.
settings-one-board = This machine takes one graphics board.
settings-next-power-on = Takes effect at the next power on.
settings-memory-banks = Memory banks
settings-o2-display = The O2's display (GBE) is built in.
settings-heads = Heads
settings-gpu-raster = Draw on the GPU
settings-gpu-raster-help = The graphics board draws on this computer's graphics processor, not its CPU. Faster for 3D on a strong GPU; scrolling text and other 2D work can be slower. A new IMPACT or VPro machine has it on, and draws on the CPU where the GPU cannot run it. Once you turn it on yourself, a GPU that cannot run it stops the machine from starting, and says so.
settings-disk-missing = The image is missing or can't be read.
settings-disks-summary = { $count ->
    [one] One disk
   *[other] { $count } disks
}
settings-pcap-interface = Host interface
settings-pcap-interface-help = The wired host interface to bridge onto. Leave empty to pick one.
settings-pcap-not-built = This build has no bridged networking; the machine uses NAT.
settings-net-off = Off
settings-advanced-summary = Every setting, as TOML
settings-toml = Complete configuration
settings-toml-help = The machine's TOML file. Applied only when it is valid.
settings-no-free-id = There's no free SCSI ID on the first controller.
settings-filter-disk-images = Disk images
settings-kind-disk = Hard disk
settings-kind-cdrom = CD-ROM
settings-kind-daynaport = DaynaPORT network
settings-add-disk = Add Disk
settings-add-cdrom = Add CD-ROM
settings-overlay = Copy-on-write
settings-overlay-tip = Writes go to a separate file and the disk image stays unchanged.
settings-scratch = Scratch disk
settings-choose = Choose…
settings-bank-empty = Empty
settings-disk-kind = Kind
settings-disk-image = Image
settings-forward-protocol = Protocol
# $host and $guest are port numbers.
settings-forward-row = Host { $host } to guest { $guest }
settings-window-title = { $name } Settings
settings-no-machine = Select a machine to change its settings.

## Application preferences (app-wide, not per machine).

prefs-window-title = Preferences
prefs-display-size = Display size
prefs-display-actual = Actual Size
prefs-display-fit = Scaled (keep aspect ratio)
prefs-display-stretch = Scaled (stretch)
prefs-integer-when-fit = Used when the display is scaled keeping its aspect ratio.
prefs-integer-only = Whole multiples only
prefs-integer-only-help = Scale the guest display by 1×, 2×, 3× and so on, so every pixel is the same size.
prefs-filter = Smoothing
prefs-filter-auto = Sharp at whole multiples
prefs-filter-nearest = Always sharp
prefs-filter-linear = Always smooth
settings-pin-first = Turn on Pin threads to cores first.
settings-performance-summary = Host threads, the JIT and the VNC server
prefs-pointer = Mouse
prefs-pointer-capture = Capture it (click the display)
prefs-pointer-follow = Follow the host pointer
prefs-pointer-help = Capture gives the guest the whole mouse: click the display to take it, and the display says which keys give it back. Follow suits remote desktops such as RustDesk or Screen Sharing, which move the pointer without reporting motion; the guest's pointer is steered after yours, so it trails fast moves a little. The keyboard reaches the guest while the display is focused, and the host keeps its own menu shortcuts.
prefs-pointer-no-capture = The mouse follows the host pointer; there is nothing to capture (Preferences > Mouse).
prefs-pointer-no-lock = This desktop will not let IRIS hold the mouse, so the guest's pointer follows yours instead (Preferences > Mouse).
settings-group-workstations = Workstations
settings-group-servers = Servers
settings-memory = Memory
settings-memory-help = The machine's memory. Only amounts it can hold are offered; the banks are filled for you (Advanced shows them).
# $machine is a machine type, such as "SGI Tezro (IP53)".
prefs-tab-general = General
prefs-tab-display = Display

## The settings no other screen has (`controller/every.rs`).

every-section-details = Machine details
every-section-details-summary = Processor details, saved flash, sound, keyboard and mouse
every-section-testing = Logs and testing
every-section-testing-summary = Logs, debugging and automation
every-section-devices = Devices
# $count is how many devices are listed.
every-section-devices-summary = { $count ->
    [one] One device
   *[other] { $count } devices
}
# $key is the setting's name in the machine's file, such as "network.rx_hold".
every-key = In the file: { $key }
# $text is what was typed.
every-not-a-number = "{ $text }" is not a number.
every-wrong-kind = That value does not go here.
every-standalone = For IRIS started from a command line.
every-console = Console port
every-console-help = The port IRIX's console is on: serial1, serial2, or l1 on a machine that has an L1 controller. Empty is the machine's own.
every-cache = Cache model
every-cache-help = Full copies how the real caches behave; shadow is faster.
every-clock-multiplier = Clock multiplier
every-clock-multiplier-help = The processor's clock over the system's, as IRIX reads it. It does not change the speed.
every-fixed-mhz = Timer rate (MHz)
every-fixed-mhz-help = How fast the processor's timer counts. Empty is half the processor's clock.
every-prid = Processor revision
every-prid-help = What the processor says it is, such as 0x0440. Empty is the real part's.
every-fpu-prid = Floating-point unit revision
every-gio-timeout = Errors from empty GIO slots
every-gio-timeout-help = Turn off for IRIX 4, which reads an empty graphics slot.
every-emu-id = Machine number
every-emu-id-help = Gives the machine its own system ID and network address. 0 is the shared one.
every-flash = Flash file
every-flash-help = Keeps what the machine writes there between runs. Empty forgets it.
every-controller-store = Module controller file
every-io-prom = I/O PROM image
every-io-prom-help = Empty uses the one built in.
every-l1-port = L1 console TCP port
every-l1-log = L1 console log
every-l1-revision = L1 firmware version
every-brick-serial = Serial number
every-ps2-input = PS/2 keyboard and mouse
every-usb-input = USB keyboard and mouse
every-usb-input-help = Your keyboard and mouse then go to these.
every-o2-mouse = Mouse
every-arcs-fpu = Floating point in the PROM
every-arcs-fpu-help = For programs started from the PROM that use it.
every-no-audio = Mute this machine
every-no-audio-help = An Indy or Indigo2 then has no sound hardware at all.
every-keyboard = Your keyboard's shape
every-keyboard-help = ANSI is the US one, ISO the European and JIS the Japanese.
every-scroll = Scrolling
every-scroll-help = How far to scroll for one step in IRIX. More is slower.
every-scsi-deferred = Delay SCSI interrupts
every-scsi-deferred-help = NetBSD and OpenBSD need it.
every-gfx-threads = Drawing threads
every-gfx-threads-help = Empty lets IRIS choose.
every-gfx-tile = Drawing tile size
every-gfx-tile-help = In pixels: a power of two from 8 to 256, or 32 to 128 on an O2.
every-syphon = Share the screen through Syphon
every-syphon-help = Other Mac apps can then show it. A Newport board then draws on the CPU, not the graphics processor.
every-gpu-backend = GPU interface
every-gpu-present = Getting frames from the GPU
every-gpu-present-help = Direct is the fast way.
every-renderer = Window drawn with
every-vsync = Wait for the monitor
every-aspect = Keep the window's shape
every-scale = Window scale
every-headless = No screen or keyboard
every-headless-help = The machine then starts on its serial console.
every-rx-hold = Hold packets for a busy machine
every-rx-hold-help = Off drops them, as a real network would.
every-jit-compile = JIT compiles
every-jit-compile-help = Async does it on other threads. Sync is for testing, and takes one processor.
every-no-idle = Never rest
every-no-idle-help = Keeps a core busy even when IRIX has nothing to do.
every-serial-log = Console log
every-serial-log-help = A file for what IRIX writes on its console.
every-serial-log-overwrite = Start the log over each run
every-serial-log-timestamps = Times in the log
every-monitor-port = Monitor TCP port
every-monitor-port-help = Give each machine that runs at the same time its own.
every-gdb-port = GDB TCP port
every-debug-log = Trace
every-debug-log-help = Parts of the machine to log, with commas between them.
every-debug-startup = Monitor commands at start
every-debug-startup-help = With commas between them.
every-load-elf = Program to start
every-load-elf-help = A MIPS program put in memory in place of the PROM.
every-ci = Automation socket
every-ci-help = For iris-ci. It hides the screen.
every-ci-socket = Automation socket address
every-ci-display = Show the screen with automation
every-cheritest = CHERI test register dump
every-cheritest-help = Only for that test suite. IRIX does not start with it.
# $device is what it is, $slot where it is.
every-dev-title = { $device } at { $slot }
every-dev-add = Add a device
every-dev-add-help = It goes in the first slot that takes it.
every-dev-add-choose = Choose…
# $device is its type, such as "audio".
every-dev-remove = Remove { $device }
every-dev-at = Slot
every-dev-name = Name
every-dev-backend = Connected to
every-dev-serial-backend = Connected to
every-dev-port = Port or device
every-dev-path = File or folder
every-dev-virtio-ports = Ports
every-dev-write-cache = Write cache
every-dev-overlay = Keep changes in a separate file
every-dev-resolution = Resolution
every-dev-model = Model
every-dev-raster-managers = Raster managers
every-dev-dump = Dump file
every-dev-run-config = Test run
every-dev-tag = Share name
every-dev-readonly = Read-only
every-dev-owners = File owners
every-dev-uid = User ID
every-dev-gid = Group ID
every-dev-uid-map = User ID map
every-dev-gid-map = Group ID map
every-dev-gain = Volume or sensitivity
every-dev-axes = Axes
every-dev-buttons = Buttons
every-dev-mac = Network address (MAC)
every-dev-standard = Video standard
every-dev-fit = A picture that isn't 4:3
every-dev-prebuf = Sound held ready (ms)
every-dev-latency = Host sound buffer (ms)
every-dev-channels = Speakers
every-dev-input = Records from
every-dev-input-first = First input channel
every-dev-output = Plays to
every-dev-output-first = First output channel
