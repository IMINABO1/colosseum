# Atlas

A fork of Blender 5.2 for designing real hardware: precise parts, schematic, wiring, circuit board and one set of rules over all of them. GPL, like Blender.

- **Start:** `build\bin\blender.exe`. Designs live in `Documents\Atlas`, one folder each. **File > Examples** has three.
- **One file:** everything is in `design.atlas.json`. You and the assistant change it through the same commands. You can undo anything; the assistant can only undo its own last change.
- **Build:** `build_atlas.bat` compiles. `sh sync_atlas.sh` copies Python changes into the built app without compiling.
- **Code:** `scripts/modules/atlas`: `elec` (circuit, solver, board), `mech` (parts, joints), `draw` (views), `ui` (the app), `agent` (assistant and MCP server).
- **Tests:** run each file in `tests/atlas` with the Python that comes with Blender 5.2 and `PYTHONPATH=scripts/modules`.

## What the rules expect

- **Joints that move** are followed through their limits. A joint with no limits is followed as far as it can go, so give a hinge or slide limits if something is meant to stop it.
- **Joined parts** must touch, or stand on something that touches both. A screw must end in a thread or a nut.
- **Materials** come from a fixed list, because weight and strength are worked out from them. Common names such as "aluminum" and "stainless steel" work.
- **Tracks** are sized for the current each one really carries, so the track that feeds several loads must be wider than the ones to each load.
- **A circuit with no steady answer** is reported as unsolved, and the drawings show no voltages or currents for it.
- **Shapes** of built-in parts are the ones they are sold in, with their legs in the real order, checked against KiCad's library or the maker's datasheet: TO-220 for power transistors and the LM78xx, TO-92 with its legs spread to 2.54 mm for small ones, and the right body for each diode. A transistor's legs change order between shapes, so `set_footprint` refuses to swap them; choose a part that is sold in the shape you want.
- **Boards made before the shapes were corrected** (23 December 2026) keep their old tracks, so the rules show short circuits at any part whose shape changed. Move parts that no longer fit, clear the tracks and route again.
- **Parts nobody sells:** the plain flip-flops and the SR latch are for simulating, and the 8-pin shape they have is only a stand-in. Use a 74HC part on a board.
- **Custom parts** need their electrical behaviour and highest voltage from the datasheet. Without them the part is marked NOT CHECKED, because no other rule can judge it. A plain connector only needs `amps_max`.
- **Part names** belong to their ratings. The regulator's name follows its voltage; a library part whose ratings you change goes by its plain title until you type the name of the real part.
- **Simulating:** press **Simulate** at the top of any tab, choose what to see, and the graphs open under the schematic. Move the mouse over them to read values, and press **Enlarge** to give them the whole window. The work is done by ngspice, which lives in `atlas_deps/ngspice` (unpack the Windows build from ngspice.sourceforge.io there). Everything else works without it.
- **What Simulate can show:** the circuit over time, over frequency, its spectrum and distortion, a part's value or the temperature swept, parts that aren't exact, which parts matter most, noise, gain and resistance, poles and zeros, and truth tables.
- **Simplified parts:** library parts behave like their datasheet's main numbers, not like a maker's full model. MOSFETs, op-amps and chips make no noise in the noise analysis, and only diodes, transistors and thermistors change with temperature.
- **Mains voltage** can be simulated, but Atlas doesn't check the gaps, fuses and insulation it needs, and says so.
- **What a simulation adds** to the steady answer: capacitors, coils, motors speeding up and kicking back, PWM as a square wave, op-amps at their real speed, relays, 555 timers and logic chips. It says when a part goes over its limit even for a moment. It doesn't run Arduino code, and it doesn't blow fuses or burn parts.
- **Boards** come as packs: one JSON file each, with every pin, what it can do, and its limits with their sources. Atlas comes with the Arduino Uno, Espressif's ESP32-DevKitC V4 and ESP32-S3-DevKitC-1, the Raspberry Pi 5 and the Jetson Orin Nano Developer Kit, in `scripts/modules/atlas/boards`. Put packs of your own in `Documents\Atlas\boards` and restart Atlas. A design that uses one needs it on every computer it is opened on.
- **What a pin can do** is checked for boards from packs: PWM only on PWM pins, a potentiometer or current monitor only on analog pins, and a warning when I²C or SPI is on other pins than the board's own.
- **Startup pins:** an ESP32 reads GPIO0, GPIO2 and GPIO12 as it starts, before your code runs; an ESP32-S3 reads GPIO0, GPIO45 and GPIO46. Atlas works out the voltage on them at that moment and says if the board wouldn't start or take new code. It also reports pins the board's own memory uses. On an ESP32-S3 those are GPIO35 to 37, and only on some versions: turn off `octal_psram` if yours is an N8 or N8R2. It doesn't know whether your code uses Wi-Fi, so the pins that can't read voltages then only get a note in `pins.h`.
- **Raspberry Pi 5:** its pins are named by GP number and all of them share 50 mA. It can't read voltages, so a potentiometer needs a converter chip. The 3.3 V limit of 600 mA is the Compute Module 5's, because none is published for the Pi 5. Turn off `usb` if your circuit powers the Pi through its 5V pins.
- **Jetson Orin Nano:** most of its pins go through level shifters that give only 20 µA, so they can switch a MOSFET but not light an LED, and a pull resistor on them must be above 50 kΩ. Atlas checks both. The place of the header in the wiring picture is approximate.
- **Add-on boards:** the footprint of a Pi or Jetson is a 40-pin socket on the underside, so your circuit board sits on top of the computer. Atlas doesn't draw the computer itself in 3D or check that your board clears its connectors and fan.
- **Importing parts:** press **Import** in the schematic, or give the assistant the file. Atlas reads KiCad 6 and later: `.kicad_sym` libraries, the parts inside a `.kicad_sch` schematic, and `.kicad_mod` footprints, which it looks for beside the symbol and in an installed KiCad. The part is saved inside the design. The same file always gives the same part.
- **What an imported part lacks:** KiCad files hold no electrical limits, so rule E16 marks the part as unchecked until the assistant adds them from the datasheet with `set_behaviour`. The part is drawn as a box, its height is a guess unless you give one, and footprints with slots, pads turned at odd angles or pads underneath are left out with the reason.
- **Importing a whole design:** choose **File, Import design** and pick the project's `.kicad_pro`, `.kicad_sch` or `.kicad_pcb`, or give the assistant the file. Atlas makes a new design with the parts, values, wiring from every sheet, and the board with its edge, holes, parts, tracks and ground fills. Your KiCad files aren't changed. After reading, Atlas compares every pin with KiCad's own nets and brings in nothing if one differs. The Checks tab lists what was assumed or left out.
- **What a whole design loses:** Atlas boards have two copper layers and parts on top only, so parts underneath, parts turned at odd angles, slots, and tracks on boards with more layers are left out. Imported chips are unchecked and can't be simulated until they get limits from their datasheets. Resistors, capacitors, inductors and LEDs work at once, with ratings Atlas assumed. Every part is a 2 mm block in 3D.
- **Files from other apps:** open Altium, Eagle, CADSTAR or EasyEDA files in KiCad, save them there and import the result. KiCad 10 also opens PADS and Allegro. Atlas has no way in for Multisim, Siemens or AutoCAD files yet. A new reader goes in `scripts/modules/atlas/importers`.
- **The parts window.** Press **Device**. Kinds of part are on the left, the parts in the middle, and the chosen one's symbol, tags and facts on the right. Type a kind (`voltage`, `battery`), a name (`NE555`) or what it does; every word must match. Under each heading are the first few; click the heading to see them all. Click a tag to find more parts like it. The wave icon marks parts that simulate. Ground and supply symbols are under Power sources. The assistant sees the same kinds. The sorting is in `browse.py`; it goes by KiCad's own sub-libraries and each part's words, so a few parts may sit under a neighbouring kind.
- **KiCad's library is built in.** Next to Atlas's own parts, which come first, are over 22,000 real ones from KiCad 10.0.9. They bring pins, KiCad's drawing where it shows every pin, a datasheet link and, for about three in four, a footprint. They have no limits or behaviour until the assistant adds them with `set_behaviour`, so prefer Atlas's own part when there is one.
- **The licence of KiCad's library** is CC-BY-SA 4.0. Its exception lets you use the parts in your designs freely. Anyone you give Atlas to must also get the licence and credit in `scripts/modules/atlas/libraries/kicad`.
- **`pins.h`** is written with every export, or when you ask the assistant for it. Copy it next to your sketch and add `#include "pins.h"`, so the code's pin numbers come from the schematic. A net's label names its pin: label the net on A0 `CURRENT` and the code gets `CURRENT_PIN`. For a Raspberry Pi or Jetson the file is `pins.py`: use `from pins import *`. Atlas doesn't read or compile the sketch itself.
- **A maker's SPICE model** can be pasted to the assistant for any part. Simulations then use it; the steady rules still use Atlas's own values.
- **Arrange** in the schematic tidies the selected parts, or the whole sheet when nothing is selected. Connections and values stay the same, and Ctrl Z puts the drawing back.
- **Etching at home:** tick **I'll etch it at home** in New board, or ask the assistant to set the board up for it and route it again. That gives 0.5 mm tracks and 0.3 mm gaps.
- **`board-etch.pdf`** is written with every export. It holds each copper side at actual size and already the right way round for toner transfer or photoresist, then a page of holes with drill sizes and the leads to solder on both sides. Print it at 100% and check the 50 mm line with a ruler.
- **Exporting again** removes files an earlier export wrote that the design no longer has. Files you added or edited stay.

## What the assistant sees

- **Your selection goes with every message**, along with the tab you're on, the face you clicked and what's hidden. The line above the message box shows it, so "hide those" or "make this thicker" means exactly that.
- **Select** by clicking, Shift-clicking, or dragging a box over several things, in the model and in the drawings.
- **Hiding** a part changes only what you see. It stays in the design and is still checked. You and the assistant can both do it.
- **Ask to see something** ("show me R2 on the model") and your view zooms to it, down to one resistor on the board. Whatever covers it is hidden; Alt H brings it back. If the tab you're on doesn't show that view, the right tab opens. F, or **Show in the model**, does the same without asking.
- **Your pictures**: paste one with Ctrl V, drop a file on the chat, or click **+ Picture**, up to six a message. Click one above the message box to take it off. Copies are kept in `.atlas/attached`.
- **Its pictures** appear in the chat. Click one to open it full size. They are kept in `.atlas/pictures` (the last 60).

## Keys

| Where | Keys |
|---|---|
| Schematic, wiring | drag a part; drag on empty paper to select a box; drag from a pin to wire; Shift A add; R rotate; X delete; E edit |
| Board | drag a part; T track; V via while drawing; R rotate; X delete |
| Model | click a face, then **Face** for holes, posts, sketches; **Join** and **Screw** in the header; H hides the selected parts, Shift H shows only them, Alt H shows all; F zooms to the selected part |
| Any drawing or model | wheel zooms; Home shows all; middle-button drag pans a drawing and turns a model |
| Chat | wheel, touchpad, Page Up and Page Down, or drag the bar at the right edge to scroll; Ctrl V pastes text or a picture |
| Anywhere | Ctrl Z undoes the last change, whoever made it |
