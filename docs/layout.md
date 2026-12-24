# From schematic to layout and back

**Lay out the chip** (main menu, or ⌘K) draws the photonic part of a schematic with
[gdsfactory](https://gdsfactory.github.io/gdsfactory/), reads the drawing back and shows
both in the Layout tab. **Open with parasitics** opens the same schematic with the
layout's lengths, couplings and wires, to be simulated like any other.

It matters. The ring transmitter of example 46 has a TDECQ of 2.2 dB as drawn; with its
bond pads and wires, 3.1 dB.

```bash
pip install -e '.[layout]'
python -m photonflux layout draw link.json -o chip.gds --after link_after.json
python -m photonflux layout read link.json chip.gds       # after editing it, in KLayout say
```

`read` exits with 1 when the layout is not joined like the schematic.

## What is drawn

- **On the chip:** couplers, splitters, rings, Mach-Zehnder and phase modulators,
  photodiodes, grating couplers, terminators and waveguides. Everything else (lasers,
  fibers, sources, transistors, resistors) stays outside. Light reaches it through grating
  couplers, which are added where the schematic has none, and current through bond pads.
- **Where:** devices keep the arrangement of the schematic. Two that you draw in one line
  end up in one line.
- **In what:** gdsfactory's generic process with 220 nm silicon, strips 0.42 µm (O band) or
  0.50 µm wide (C and L bands), bends of 10 µm, three metals. A ring couples through a
  straight stretch where a circle would need a gap below 0.2 µm.
- A splitter is drawn as a directional coupler with one end closed: its outputs are 90°
  apart, as they are in the simulation.

## Lengths

A schematic's couplers are points. On the chip light needs some way through and between
them, so a waveguide can rarely be exactly as long as drawn. What interferes is kept
instead: **the difference between two arms, and the round trip of a ring, to a few
nanometres**, also where an arm leads through a part off the chip. Short corrections move a
waveguide sideways, long ones fold it. The tab notes a ring that cannot be drawn as short as
the schematic wants it, with the difference.

## What is read back

| | How |
|---|---|
| Waveguide length, bends, width | from the outline of each waveguide between two devices |
| Coupling of couplers and rings | the measured gap, summed up along the waveguides with the coupling of two parallel strips from a mode solver |
| Radius, junction length | from the shapes |
| Wire resistance | KLayout's extractor, aluminium |
| Wire capacitance | area and edge to the substrate (Sakurai and Tamaru) |
| Wire inductance | of each wire by itself |
| What is joined to what | shapes that touch, through vias; compared with the schematic |

A waveguide keeps the loss that the schematic gives it for the length that it has there.
What the layout adds to it loses 2 dB/cm.

Reading uses the shapes and a few labels, not what the generator had in mind, so an edited
file is measured as it is. Keep the labels on layers 1/10 and 206/0 and the boxes on 68/0:
they name the devices and their ports, and move with them. `IO$LAS.p1` is the grating
coupler that was added for port `p1` of `LAS`.

Lengths that the layout adds have the index of the schematic's first waveguide in every arm,
so arms of different indices keep their difference in phase.

A file to read back has to be uncompressed GDS. Very large ones are refused, but one made to
keep the reader busy can still do that: open layouts from people you trust.

## Limits

- The devices are generic shapes, not a foundry's: the layout is a floor plan with
  realistic lengths and parasitics, not something to tape out. There is no design rule
  check beyond the distances the generator keeps.
- Not included: coupling between wires, the return path of the current, crosstalk between
  waveguides that only run side by side, and the loss of the added grating couplers.
- A net with several pins has a resistance and an inductance of its own to each pin. Metal
  that they share counts in each.
- The way through a Mach-Zehnder modulator is not in its model. The tab says so where it lies
  in one of several arms.
- Inside a device the reader checks its waveguides and that every layer is there. It does not
  notice a cut through a device's own metal or doping; a gap in the contacts makes a junction
  shorter.
- Bends count 0.01 dB for 90°, crossings 0.1 dB.
- A cavity between mirrors off the chip gets longer: its waveguide has to reach the grating
  couplers. The tab says by how much.
- A dense circuit may find no room for its waveguides or wires. Drawing the devices farther
  apart in the schematic helps.
