## The running machine: power, saved states, discs, the status bar.

session-needs-stopped = Power off the machine first.
session-needs-running = The machine isn't running.
session-syncing = Disks are being synchronized.
session-no-nvram-reset = This machine keeps its PROM settings elsewhere.
session-state-name-invalid = A name can't contain / \ or : or start with a dot.
session-state-name-taken = A saved state with that name already exists.
session-screenshot-title = Save screenshot
session-insert-disc-title = Insert disc
session-disc-images = Disc images
session-save-state-title = Save state
session-save-state-prompt = Name:
session-rename-state-title = Rename saved state
session-delete-state-title = Delete saved state { $name }?
session-delete-state-body = The saved state is removed from the machine's folder. This can't be undone.
session-state-rename-failed = Couldn't rename the saved state: { $error }
session-state-delete-failed = Couldn't delete the saved state: { $error }
session-reset-nvram-title = Reset the PROM settings?
session-reset-nvram-body = The NVRAM goes back to its factory state, with this machine's own Ethernet address. Settings made at the PROM monitor (setenv) are lost.
session-reset-nvram-ok = Reset
status-starting = Starting
status-powered-off = Powered off
status-disk-tip = Disk { $id }: { $file }
status-cdrom-tip = CD-ROM { $id }: { $disc }
status-cdrom-empty-tip = CD-ROM { $id }: no disc
status-chd-sync-pending = Changes are merged into the disk image when the machine stops.
status-net-guest-ip = Guest address: { $ip }
status-audio-tip = Audio
status-audio-playing-tip = Audio: playing
status-serial-tip = Serial console
status-serial-connected-tip = Serial console: connected

# Setting the machine's Ethernet address (Tools > Set MAC Address).
session-set-mac-title = Set MAC address
# $chip is the NVRAM or EEPROM file the address is kept in.
session-set-mac-body = The address the PROM reports, kept in { $chip }.
session-set-mac-ok = Set
session-set-mac-invalid = That is not an Ethernet address; use 08:00:69:xx:xx:xx.
# $mac is the address written.
session-set-mac-done = Ethernet address set to { $mac }.

## A suspended machine, and states whose disks have changed

# Why a suspended machine's disk can't be edited, converted or rolled back.
session-suspended-disks = This machine is suspended and will resume with its disks as they are. Resume it and shut it down first.
session-suspended-name = The suspended state keeps its name.
session-resume-changed-title = Can't Resume Safely
session-resume-changed-body = Written to since the machine was suspended: { $disks }. Resuming could damage the disk, because IRIX would carry on from what it remembers of it.
session-resume-cut-body = IRIS could not finish suspending this machine, so there is no saved state to resume from.
session-resume-failed-title = Couldn't Resume the Machine
session-resume-failed-body = { $error }

    The suspended state is still there.
session-suspended = Suspended
session-discard-title = Discard the suspended state?
session-discard-body = Discarding it loses whatever was open. IRIX then starts as after a power cut and checks its disks.
session-discard-start = Discard and Power On
session-discard-ok = Discard
session-restore-changed-title = Restore { $name }?
session-restore-changed-body = Not saved in this state, and written to since: { $disks }. IRIX would carry on from what it remembers of the disk, which can ruin the filesystem. Copy-on-write disks (.raw or .img) are saved with a state.
session-restore-anyway = Restore Anyway
