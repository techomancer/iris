# Live network settings must survive backend restarts

A frontend could change the subnet, forwarding rules or capture interface
successfully, then lose the change when a peripheral restarted its backend.
Removed forwards could reappear after a guest reset.

`Link::renew` prepares the next link from the original configuration before
the running backend receives later edits. `NatControl`'s pending fields and
flags notify that backend once; consuming them does not update the next
link's configuration.

Retain explicit overrides on the shared control and overlay them when
`Link::backend` constructs a backend. Do not copy pending flags or use them
as the authoritative configuration. An empty forward list is an override,
and the capture interface needs to distinguish no override from an explicit
return to automatic selection. This preserves explicit frontend choices,
not transient connections or automatically adopted guest subnets.

The restart regressions run real `Session`s, wait for the old backend to
apply an edit, and check that added forwards remain and removed forwards
stay removed after restart. A configuration regression also covers a link
prepared before an edit, consumed notifications, and explicit clearing of
forward and interface overrides.
