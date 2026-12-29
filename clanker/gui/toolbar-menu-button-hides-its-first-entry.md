# A toolbar menu that is filled as it opens loses its first entry

**Symptom:** the Video Source menu in the Mac app did not list the camera that
was on. The monitor's `video-source` listed it.

**Cause:** an `NSMenuToolbarItem` draws with a pull-down button, which takes the
first entry of its menu for its own title and hides it. A menu that has its
entries when it is given to the item is left alone; one that is empty then and
is filled in `menuNeedsUpdate:` gets its first entry hidden, every time. A
dummy entry put in beforehand does not help.

**Fix:** after filling the menu, `setHidden(false)` on its entries
(`iris-gui/frontends/appkit/src/toolbar.rs`).
