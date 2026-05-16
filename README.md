# PyGBA Emulator

A Game Boy Advance emulator written in Python.

## Features

- ARM7TDMI CPU emulation (ARM + Thumb instruction sets)
- Full GBA memory map
- PPU graphics rendering (Modes 0-5)
- DMA transfers
- Timer support
- Keyboard input

## Requirements

- Python 3.10+
- pygame

## Usage

```bash
pip install pygame
python main.py <rom_file.gba>
```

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
├── main.py              # Entry point
├── gba/
│   ├── emulator.py      # Main emulation loop
│   ├── cpu.py           # ARM7TDMI CPU
│   ├── arm.py           # ARM instruction decoder
│   ├── thumb.py         # Thumb instruction decoder
│   ├── memory.py        # Memory bus
│   ├── ppu.py           # Graphics rendering
│   ├── io_registers.py  # I/O register definitions
│   ├── dma.py           # DMA controller
│   ├── timers.py        # Timer 0-3
│   ├── input.py         # Joypad input
│   └── constants.py     # Hardware constants
└── tests/               # Test suite
```
