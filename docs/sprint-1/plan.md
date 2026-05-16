# Sprint 1 — Core Engine

> Sprint Goal: Build a working GBA emulator that can load ROMs and render graphics
> Branch: main
> Team: Sage (CPU), Milo (Memory/IO), Nova (PPU/Display), Ivy (Integration)

## Prioritized Task List

| # | Task | Owner | Description |
|---|------|-------|-------------|
| 1 | Constants & types | Milo | GBA hardware constants, memory regions |
| 2 | Memory bus | Milo | Full GBA memory map with R/W routing |
| 3 | I/O registers | Milo | Hardware register definitions and access |
| 4 | DMA controller | Milo | 4-channel DMA transfer |
| 5 | Timers | Milo | Timer 0-3 with cascade |
| 6 | ARM7TDMI CPU | Sage | Registers, pipeline, mode switching |
| 7 | ARM instruction set | Sage | 32-bit ARM instruction decoder/executor |
| 8 | Thumb instruction set | Sage | 16-bit Thumb instruction decoder/executor |
| 9 | PPU renderer | Nova | Scanline-based rendering, all modes |
| 10 | Display output | Nova | pygame window, framebuffer blit |
| 11 | Input handler | Ivy | Keyboard to joypad mapping |
| 12 | Main emulator loop | Ivy | Component orchestration, timing |
| 13 | CLI entry point | Ivy | ROM loading, argument parsing |

## Success Criteria

- [ ] Loads a .gba ROM file
- [ ] CPU executes ARM and Thumb instructions
- [ ] Memory bus routes reads/writes correctly
- [ ] PPU renders scanlines to framebuffer
- [ ] Display shows rendered output via pygame
- [ ] Keyboard input maps to GBA buttons
- [ ] DMA transfers work
- [ ] Timers tick correctly
