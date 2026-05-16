# PROJECT_BRIEF.md — PyGBA Emulator

> Last updated: 2026-05-15 | Sprint 1 | Status: In Progress

## 1. Project Overview

PyGBA is a Game Boy Advance emulator written in Python. It emulates the ARM7TDMI CPU,
GBA memory map, PPU graphics rendering, and joypad input. The target audience is
hobbyist developers and retro gaming enthusiasts who want a readable, hackable emulator.

## 2. Concept / Product Description

The emulator loads .gba ROM files and executes them in a cycle-accurate-enough manner
to run homebrew and simple commercial titles. It uses pygame for display output and
input handling. Key features:
- ARM7TDMI CPU with ARM (32-bit) and Thumb (16-bit) instruction sets
- Full GBA memory map (BIOS, EWRAM, IWRAM, I/O, Palette, VRAM, OAM, ROM)
- PPU rendering supporting bitmap modes (Mode 3, 4, 5) and tile modes (Mode 0, 1, 2)
- Joypad input mapping to keyboard
- DMA transfer support
- Timer support
- Interrupt handling

## 3. Tech Stack

- **Language:** Python 3.10+
- **Display:** pygame
- **Architecture:** Modular — each hardware component is a separate module
- **Testing:** pytest

## 4. Architecture

```
┌─────────────────────────────────────────────┐
│              Main Loop (emulator.py)         │
│  Tick CPU → Tick Timers → Tick PPU → Render  │
└──────┬──────────┬──────────┬────────────────┘
       │          │          │
┌──────▼───┐ ┌───▼────┐ ┌──▼──────────┐
│  CPU     │ │ Timers │ │ PPU         │
│ ARM7TDMI │ │ 0-3    │ │ Background  │
│ ARM+Thumb│ │        │ │ Sprites     │
└──────┬───┘ └───┬────┘ └──┬──────────┘
       │         │         │
┌──────▼─────────▼─────────▼──────────┐
│           Memory Bus                 │
│  BIOS│EWRAM│IWRAM│IO│PAL│VRAM│OAM│ROM│
└─────────────────────────────────────┘
```

## 5. Key Files Map

| Area | Path | Contents |
|------|------|----------|
| Entry point | `main.py` | CLI entry, ROM loading, window setup |
| Emulator core | `gba/emulator.py` | Main loop, component orchestration |
| CPU | `gba/cpu.py` | ARM7TDMI CPU emulation |
| ARM decoder | `gba/arm.py` | ARM (32-bit) instruction decoder/executor |
| Thumb decoder | `gba/thumb.py` | Thumb (16-bit) instruction decoder/executor |
| Memory | `gba/memory.py` | Memory bus, regions, R/W routing |
| PPU | `gba/ppu.py` | Graphics rendering, scanline-based |
| I/O Registers | `gba/io_registers.py` | Hardware register definitions |
| DMA | `gba/dma.py` | DMA transfer controller |
| Timers | `gba/timers.py` | Timer 0-3 emulation |
| Input | `gba/input.py` | Joypad → keyboard mapping |
| Constants | `gba/constants.py` | GBA hardware constants |
| Tests | `tests/` | pytest test suite |

## 6. Team Roles

| Agent | Name | Role |
|-------|------|------|
| Producer | Remy | Sprint plans, coordination, integration |
| Core/CPU Engineer | Sage | ARM7TDMI CPU, ARM & Thumb instruction sets |
| Systems Engineer | Milo | Memory bus, DMA, Timers, I/O registers |
| Graphics Engineer | Nova | PPU rendering, display output |
| Integration/QA | Ivy | Main loop, input, testing, polish |

## 7. Sprint Status

| Sprint | Name | Status | Scope |
|--------|------|--------|-------|
| 1 | Core Engine | 🔨 In Progress | CPU, Memory, PPU, Input, Main Loop |

## 8. Current State

**What works:** Project structure created, architecture defined.

**What doesn't work yet:** Everything — Sprint 1 is the full build.

**What's next:** Build all core modules in parallel, integrate, test.

## 9. Security Rules

1. No network access from the emulator.
2. ROM files are read-only — never write to user's ROM.

## 10. How to Run Locally

```bash
pip install pygame
python main.py <rom_file.gba>
```
