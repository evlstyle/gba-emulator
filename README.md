# PyGBA Emulator

A Game Boy Advance emulator with a **C** core for CPU/memory, **Cython** peripherals for speed, and a **Python** frontend for ease of development.

## Architecture

```
main.py (pygame display + sounddevice audio)
  └─► Emulator
        ├── CCPU        (C)   — ARM7TDMI interpreter (ARM + Thumb)
        ├── CMemory     (C)   — Full GBA memory map + I/O dispatch
        ├── PPU         (Cython) — Pixel Processing Unit (modes 0-5, sprites, windows, effects)
        ├── DMA         (Cython) — 4-channel DMA controller
        ├── Timers      (Cython) — 4 cascadable 16-bit timers
        ├── APU         (Cython) — Direct Sound audio (FIFO A/B)
        └── Input       (Python) — Joypad → KEYINPUT register
```

## Features

- **CPU**: ARM7TDMI — full ARM and Thumb instruction sets, all addressing modes
- **Graphics**: BG modes 0–5, regular/affine backgrounds, 128 sprites (OBJ), per-scanline rendering
- **Windowing**: WIN0, WIN1, OBJ window with per-layer enable bits
- **Color effects**: Alpha blending, brightness increase/decrease
- **DMA**: 4 channels with immediate, HBlank, VBlank, and FIFO triggers
- **Timers**: 4 timers with prescaler and cascade, driving Direct Sound
- **Audio**: Direct Sound channels A & B (timer-clocked FIFO DMA playback)
- **Save**: Flash 64K save type (auto-detected)
- **Input**: Keyboard-mapped joypad with active-low KEYINPUT register

## Requirements

- Python 3.10+
- [pygame](https://pypi.org/project/pygame/) — display and input
- [sounddevice](https://pypi.org/project/sounddevice/) — low-latency audio output
- [numpy](https://pypi.org/project/numpy/) — audio buffer reshaping
- [Cython](https://pypi.org/project/Cython/) — build only
- A C compiler (gcc / clang)

## Build

```bash
# Create a virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install pygame sounddevice numpy cython

# Compile Cython extensions + C core in-place
python setup.py build_ext --inplace
```

## Usage

```bash
.venv/bin/python3 main.py <rom.gba> [options]
```

| Option | Description |
|--------|-------------|
| `--bios PATH` | Load a GBA BIOS image (enables boot animation) |
| `--scale N` | Window scale factor (default: 3 → 720×480) |
| `--fps` | Show FPS counter overlay |
| `--no-audio` | Disable audio output |

## Controls

| GBA Button | Keyboard |
|-----------|----------|
| D-Pad | Arrow Keys |
| A | Z |
| B | X |
| L | A |
| R | S |
| Start | Enter |
| Select | Backspace |

## Project Structure

```
gba-emulator/
├── main.py                 # CLI entry point (pygame + sounddevice)
├── setup.py                # Cython/C build script
├── c_core/                 # C implementation of CPU & memory
│   ├── gba_core.h          #   shared header
│   ├── cpu.c               #   ARM7TDMI main loop & state
│   ├── arm.c               #   ARM instruction decoder/executor
│   ├── thumb.c             #   Thumb instruction decoder/executor
│   ├── memory.c            #   Memory bus (region dispatch, waitstates)
│   └── bios.c              #   HLE BIOS call implementations
├── gba/
│   ├── core_wrapper.pyx    # Cython bindings to c_core (CCPU, CMemory)
│   ├── ppu.pyx             # Pixel Processing Unit
│   ├── dma.pyx             # DMA controller
│   ├── timers.pyx          # Timer 0-3
│   ├── apu.pyx             # Audio Processing Unit (Direct Sound)
│   ├── io_registers.pyx    # I/O register read/write dispatch
│   ├── emulator.py         # Top-level orchestration
│   ├── input.py            # Keyboard → KEYINPUT mapping
│   └── constants.py        # Hardware constants & register addresses
└── tests/                  # Test suite
```

## Known Limitations

- **PSG audio** (channels 1–4) is not implemented — only Direct Sound FIFO playback
- **No serial/link** — multiplayer and link cable are unimplemented
- **No prefetch buffer** — CPU timing is instruction-accurate but not cycle-accurate
- **Mosaic effect** not yet implemented
- **RTC** (real-time clock, used by Pokémon) not implemented
