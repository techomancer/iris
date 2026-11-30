#!/usr/bin/env python3
"""Will a configuration an older IRIS wrote still load today?

`MachineConfig` is both the live schema and the migration target for every
file any older version ever wrote, and it is `deny_unknown_fields`. So a key
that leaves the struct without a replacement turns every older file carrying
it into a hard parse error, which locks the front end out of its own machine
library (see clanker/gui/json-null-cannot-reach-a-toml-table.md).

This compares the configuration schema at one or more past revisions against
the working tree's and names every key that version could write and this one
would refuse. Run it before a release, and after retiring or renaming a key:

    tools/config-compat.py 49d77d4d                 # against one revision
    tools/config-compat.py v1.0.0 nightly.2026.08.31

A key is only a problem when the struct that would receive it is
`deny_unknown_fields`; serde ignores an unknown key anywhere else, which
loses the setting but still loads the file. Those are reported separately.

Exit status is 1 if any key would be refused, so this can gate a release.

This reads the structs as text rather than compiling them. It understands
`rename`, `alias`, `skip`, `skip_serializing` and `deny_unknown_fields`; it
does not understand a hand-written Deserialize impl or a flattened field, so
treat a clean run as good evidence rather than proof.
"""

import re
import subprocess
import sys

SOURCES = ("src/config.rs", "src/config/legacy.rs")

STRUCT = re.compile(r"((?:#\[[^\n]*\]\s*)*)pub struct (\w+) \{(.*?)\n\}", re.S)
FIELD = re.compile(r"((?:[ \t]*#\[serde\([^\]]*\)\]\s*)*)[ \t]*pub (\w+)\s*:\s*([^;\n]+)")
# Generic and leaf types that never name a config section of their own.
NOT_A_SECTION = {"Option", "Vec", "String", "PathBuf", "BTreeMap", "HashMap", "Arc", "Ipv4Addr"}


def read(rev, path):
    """One source file at `rev`, or the working tree when rev is None."""
    if rev is None:
        try:
            with open(path, encoding="utf-8") as f:
                return f.read()
        except FileNotFoundError:
            return ""
    out = subprocess.run(["git", "show", f"{rev}:{path}"], capture_output=True, text=True)
    return out.stdout if out.returncode == 0 else ""


def structs(rev):
    """Every `pub struct` in the config sources, by name."""
    table = {}
    for path in SOURCES:
        for m in STRUCT.finditer(read(rev, path)):
            attrs, name, body = m.group(1), m.group(2), m.group(3)
            fields = []
            for f in FIELD.finditer(body):
                field_attrs, field_name, ty = f.group(1), f.group(2), f.group(3).strip().rstrip(",")
                if re.search(r"serde\([^)]*\bskip\b", field_attrs):
                    continue  # not in the file at all
                rename = re.search(r'rename\s*=\s*"([^"]+)"', field_attrs)
                keys = {rename.group(1) if rename else field_name}
                keys |= set(re.findall(r'alias\s*=\s*"([^"]+)"', field_attrs))
                fields.append({
                    "keys": keys,
                    "type": ty,
                    # skip_serializing (without _if) is never written, so no
                    # older file can carry it.
                    "never_written": re.search(r"skip_serializing(?!_if)", field_attrs) is not None,
                })
            table[name] = {"strict": "deny_unknown_fields" in attrs, "fields": fields}
    return table


REFUSE = re.compile(r'refuse\(\s*"([^"]+)"\s*,\s*&\[([^\]]*)\]')


def refused_on_purpose(rev):
    """The keys `legacy.rs` refuses by name, with what to write instead.

    These are not breakage: the file is turned away with a message naming its
    replacement, which is the project's deliberate alternative to folding.
    """
    out = {}
    for m in REFUSE.finditer(read(rev, "src/config/legacy.rs")):
        sections = set(re.findall(r'"([^"]+)"', m.group(2)))
        out.setdefault(m.group(1), set()).update(sections)
    return out


def section_of(ty):
    """The struct a field's type names, if it names one."""
    for candidate in re.findall(r"\b([A-Z]\w+)", ty):
        if candidate not in NOT_A_SECTION:
            return candidate
    return None


def compare(old, new, on_purpose, root="MachineConfig"):
    """(broken, told, ignored) keys, as dotted paths from the config root."""
    broken, told, ignored, seen = [], [], [], set()

    def is_told(path, key):
        """Whether `legacy.rs` turns this key away with its replacement."""
        if key not in on_purpose:
            return False
        sections = on_purpose[key]
        if not sections:
            return True
        # `[o2] control_port` arrives as ".o2.control_port": the section is
        # the path element before the key, and an empty set means any section.
        parent = path.rsplit(".", 1)[-1]
        return parent in sections or "machine" in sections

    def walk(old_name, new_name, path):
        if (old_name, new_name) in seen:
            return
        seen.add((old_name, new_name))
        was, now = old.get(old_name), new.get(new_name)
        if was is None or now is None:
            return
        by_key = {k: f for f in now["fields"] for k in f["keys"]}
        for field in was["fields"]:
            if field["never_written"]:
                continue
            key = sorted(field["keys"])[0]
            shared = field["keys"] & set(by_key)
            if not shared:
                if is_told(path, key):
                    told.append(f"{path}.{key}")
                elif now["strict"]:
                    broken.append(f"{path}.{key}")
                else:
                    ignored.append(f"{path}.{key}")
                continue
            was_section = section_of(field["type"])
            now_section = section_of(by_key[next(iter(shared))]["type"])
            if was_section in old and now_section in new:
                walk(was_section, now_section, f"{path}.{key}")

    walk(root, root, "")
    return sorted(set(broken)), sorted(set(told)), sorted(set(ignored))


def main(argv):
    if not argv:
        print(__doc__.strip().split("\n\n")[0], file=sys.stderr)
        print(f"\nusage: {sys.argv[0]} <rev> [<rev> ...]", file=sys.stderr)
        return 2
    new = structs(None)
    if "MachineConfig" not in new:
        print("error: no MachineConfig in the working tree's config sources", file=sys.stderr)
        return 2
    worst = 0
    for rev in argv:
        old = structs(rev)
        if "MachineConfig" not in old:
            print(f"{rev}: no MachineConfig in its config sources; skipped")
            continue
        broken, told, ignored = compare(old, new, refused_on_purpose(None))
        print(f"\n=== {rev} -> working tree ===")
        if broken:
            worst = 1
            print("  BROKEN (the file will not load, and nothing says why):")
            for key in broken:
                print(f"    {key}")
        else:
            print("  BROKEN: none")
        if told:
            print("  refused on purpose (the file is turned away naming its replacement):")
            for key in told:
                print(f"    {key}")
        if ignored:
            print("  ignored (the file loads; the setting is silently lost):")
            for key in ignored:
                print(f"    {key}")
    return worst


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
