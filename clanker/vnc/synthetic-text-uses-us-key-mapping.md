# Synthetic US text must bypass physical keyboard shape remapping

With an ISO or JIS host shape, monitor `key type` sent the non-US key for
backslash and pipe when the guest selected PS/2 scan set 3. Text already
mapped to US key positions was going through `push_kb`, which correctly
remaps the physical key beside Enter for those host shapes.

Use `push_kb_us` for keys derived from US text, including
`HostInput::type_text` and `Ps2Controller::type_char`. Keep `push_kb` for
physical input. Both paths share the guest's scanning and delivery logic;
do not temporarily change the controller's configured host shape.

`type_char` supports a smaller ASCII subset than `keysym::char_key` and does
not itself map backslash or pipe. The host-input regression exercises those
characters through `type_text`; the PS/2 regression tests the key API directly.
