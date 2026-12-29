# OSC addresses

o2fx listens on UDP port 9000 (`-l`) and sends to 192.168.0.1:9001 (`-o`),
which is the Mac when it runs under IRIS. From the Mac, send to
`127.0.0.1:9000`; IRIS needs the port forward.

Numbers may be floats or integers, of 32 or 64 bits. The control on the panel
moves to what a message sets. A slider takes 0 to 1 from one end of its
range to the other. A switch is on from 0.5 up. A control moved on the panel is
sent to the `-o` address with the same meaning.

## Controls

### Picture

| Address | Control | Value | At start |
|---|---|---|---|
| `/picture/brightness` | Brightness | 0 to 1 (0 to 1) | 1 |
| `/picture/red` | Red | 0 to 1 (0 to 1) | 1 |
| `/picture/green` | Green | 0 to 1 (0 to 1) | 1 |
| `/picture/blue` | Blue | 0 to 1 (0 to 1) | 1 |
| `/picture/mirror` | Mirror | 0 or 1 | 0 |
| `/picture/flip` | Upside down | 0 or 1 | 0 |
| `/picture/freeze` | Freeze | 0 or 1 | 0 |
| `/picture/smooth` | Smooth | 0 or 1 | 1 |
| `/picture/crop` | Crop bars | 0 or 1 | 1 |
| `/picture/swap` | Swap fields | 0 or 1 | 0 |
| `/picture/hd` | HD input | 0 or 1 | 0 |

### Shape

| Address | Control | Value | At start |
|---|---|---|---|
| `/shape/type` | Shape | 0 to 17, below | 0 |
| `/shape/view` | View (Vmesh, Sound mesh and City) | 0 Sway, 1 Still, 2 Fly over, 3 Streets | 0 |
| `/shape/walls` | City walls | 0 Plain video, 1 Vivid video, 2 Lit windows | 0 |
| `/shape/size` | Size | 0 to 1 (0.2 to 2) | 0.44 |
| `/shape/speed` | Speed | 0 to 1 (-180 to 180) | 0.62 |
| `/shape/amount` | Amount | 0 to 1 (0 to 1) | 0.5 |
| `/shape/backdrop` | Backdrop | 0 to 1 (0 to 1) | 0 |

### Trails

| Address | Control | Value | At start |
|---|---|---|---|
| `/trails/on` | Trails | 0 or 1 | 0 |
| `/trails/length` | Length | 0 to 1 (0.5 to 1) | 0.8 |
| `/trails/zoom` | Zoom | 0 to 1 (0.9 to 1.1) | 0.6 |
| `/trails/turn` | Turn | 0 to 1 (-10 to 10) | 0.55 |
| `/trails/x` | Drift across | 0 to 1 (-0.05 to 0.05) | 0.5 |
| `/trails/y` | Drift up | 0 to 1 (-0.05 to 0.05) | 0.5 |

### Finish

| Address | Control | Value | At start |
|---|---|---|---|
| `/finish/mosaic` | Mosaic | 0 to 1 (1 to 48) | 0 |
| `/finish/posterise` | Posterise | 0 to 1 (0 to 7) | 0 |
| `/finish/stutter` | Stutter | 0 to 1 (1 to 30) | 0 |
| `/finish/glow` | Glow | 0 to 1 (0 to 1) | 0 |
| `/finish/rays` | Light rays | 0 to 1 | 0 |
| `/finish/colours` | Colour drift | 0 to 1 (0 to 1) | 0 |
| `/finish/glide` | Glide | 0 to 1 (0 to 10) | 0 |
| `/finish/fade` | Fade out | 0 to 1 (0 to 1) | 0 |
| `/show/auto` | Autopilot (leaves out Chrome titles) | 0 off, or every 1 four, 2 eight, 3 sixteen, 4 thirty-two beats | 0 |

### Shapes, for `/shape/type`

| | |
|---|---|
| 0 | Full |
| 1 | Shatter |
| 2 | Cube |
| 3 | Kaleidoscope |
| 4 | Rubber |
| 5 | Particles |
| 6 | Lake |
| 7 | Aurora |
| 8 | Slit scan |
| 9 | Time block |
| 10 | Ribbons |
| 11 | Blades |
| 12 | Vmesh |
| 13 | Sound mesh |
| 14 | City |
| 15 | Wormhole |
| 16 | Morph |
| 17 | Chrome titles |

## Actions

| Address | Value | Effect |
|---|---|---|
| `/beat` | none, or strength 0 to 1 | a kick; 0 does nothing |
| `/title` | text, up to 40 characters | the words of Chrome titles; `\|` starts a new line. Also sent when they are typed on the panel, and on `/refresh` |
| `/mesh/levels` | up to 32 numbers, 0 to 1 | levels of sound for Sound mesh and City, low notes first, all in one message; they come before the sound at the audio input |
| `/mesh/level/N` | 0 to 1 | the level of band N, from 1 to 32 |
| `/rubber/poke` | X and Y, 0 to 1 each | pokes the rubber or the particles there |
| `/preset/recall` | 1 to 8 | recalls a preset; all 8 are there from the start |
| `/preset/store` | 1 to 8 | stores a preset |
| `/refresh` | none | sends every control and the video source |

## Video source

These change the machine's video input and need an IRIS with the source
switcher.

| Address | Value | Effect |
|---|---|---|
| `/input/next` | none; 0 does nothing | the next source |
| `/input/select` | number, from 1 | that source in the list |
| `/input/name` | text | a source by name: `test_pattern`, `black`, `webcam:NAME`, `syphon:App/Server` |
| `/input/list` | none | sends one `/input/item` for each source |

The list changes as cameras and applications come and go, so `/input/name` is
the safer choice for a show. Choosing the source that is on opens it again.

o2fx sends:

| Address | Values | When |
|---|---|---|
| `/input/current` | text | the source changed through o2fx, or `/refresh` |
| `/input/item` | number, text | in answer to `/input/list` |
