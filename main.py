#!/usr/bin/env python3
"""PyGBA — Game Boy Advance Emulator.

CLI entry point: loads a ROM, opens a pygame window, and runs the main loop.
"""

import sys
import argparse
import traceback

import numpy as np
import pygame
from gba.emulator import Emulator

SCREEN_WIDTH: int = 240
SCREEN_HEIGHT: int = 160
AUDIO_SAMPLE_RATE: int = 32768


def main() -> None:
    parser = argparse.ArgumentParser(description="PyGBA - Game Boy Advance Emulator")
    parser.add_argument("rom", help="Path to GBA ROM file (.gba)")
    parser.add_argument("--bios", help="Path to GBA BIOS file (optional)")
    parser.add_argument("--scale", type=int, default=3,
                        help="Display scale factor (default: 3)")
    parser.add_argument("--fps", action="store_true", help="Show FPS counter")
    parser.add_argument("--no-audio", action="store_true", help="Disable audio")
    args = parser.parse_args()

    # --- Pygame setup (skip mixer — we use sounddevice for audio) ---
    pygame.display.init()
    pygame.font.init()
    pygame.key.set_repeat()  # ensure key module is ready
    scale: int = args.scale
    screen = pygame.display.set_mode((SCREEN_WIDTH * scale, SCREEN_HEIGHT * scale))
    pygame.display.set_caption("PyGBA Emulator")
    clock = pygame.time.Clock()

    # --- Audio setup: sounddevice for gapless streaming ---
    audio_enabled = not args.no_audio
    sd_stream = None

    if audio_enabled:
        try:
            import sounddevice as sd
            sd_stream = sd.OutputStream(
                samplerate=AUDIO_SAMPLE_RATE,
                channels=2,
                dtype='int16',
                blocksize=0,
                latency='low',
            )
            sd_stream.start()
        except ImportError:
            print("WARNING: sounddevice not installed — audio disabled. "
                  "Install with: pip install sounddevice")
            sd_stream = None
            audio_enabled = False
        except Exception as e:
            print(f"WARNING: Audio init failed: {e}")
            sd_stream = None
            audio_enabled = False

    # --- Emulator setup ---
    emu = Emulator()

    if args.bios:
        emu.load_bios(args.bios)

    emu.load_rom(args.rom)

    running = True
    while running:
        # ---- Event handling ----
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                emu.input.key_down(event.key)
            elif event.type == pygame.KEYUP:
                emu.input.key_up(event.key)

        # ---- Emulate one frame ----
        try:
            emu.run_frame()
        except Exception as exc:
            print(f"Emulation error: {exc}")
            traceback.print_exc()
            pass

        # ---- Push audio samples ----
        if audio_enabled and sd_stream is not None:
            sample_data = emu.apu.flush_samples()
            if sample_data and len(sample_data) >= 4:
                arr = np.frombuffer(sample_data, dtype=np.int16).reshape(-1, 2)
                sd_stream.write(arr)

        # ---- Render framebuffer ----
        framebuffer = emu.get_framebuffer()
        try:
            buf_surface = pygame.image.frombuffer(
                bytes(framebuffer), (SCREEN_WIDTH, SCREEN_HEIGHT), "RGB",
            )
            scaled = pygame.transform.scale(
                buf_surface, (SCREEN_WIDTH * scale, SCREEN_HEIGHT * scale),
            )
            screen.blit(scaled, (0, 0))
        except Exception:
            screen.fill((0, 0, 0))

        # ---- Optional FPS overlay ----
        if args.fps:
            fps = clock.get_fps()
            font = pygame.font.SysFont(None, 24)
            fps_text = font.render(f"FPS: {fps:.1f}", True, (255, 255, 0))
            screen.blit(fps_text, (5, 5))

        pygame.display.flip()
        clock.tick(60)  # GBA runs at ~59.73 Hz

    if sd_stream is not None:
        sd_stream.stop()
        sd_stream.close()
    pygame.quit()
    sys.exit(0)


if __name__ == "__main__":
    main()
