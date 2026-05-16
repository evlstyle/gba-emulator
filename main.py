#!/usr/bin/env python3
"""PyGBA — Game Boy Advance Emulator.

CLI entry point: loads a ROM, opens a pygame window, and runs the main loop.
"""

import sys
import argparse
import traceback

import pygame
from gba.emulator import Emulator

SCREEN_WIDTH: int = 240
SCREEN_HEIGHT: int = 160
AUDIO_SAMPLE_RATE: int = 32768
AUDIO_BUFFER_SIZE: int = 2048
# Accumulate ~4 frames of audio before submitting to mixer (~67ms chunks)
AUDIO_CHUNK_BYTES: int = 4 * 549 * 4  # 4 frames × 549 samples × 4 bytes(stereo int16)


def main() -> None:
    parser = argparse.ArgumentParser(description="PyGBA - Game Boy Advance Emulator")
    parser.add_argument("rom", help="Path to GBA ROM file (.gba)")
    parser.add_argument("--bios", help="Path to GBA BIOS file (optional)")
    parser.add_argument("--scale", type=int, default=3,
                        help="Display scale factor (default: 3)")
    parser.add_argument("--fps", action="store_true", help="Show FPS counter")
    parser.add_argument("--no-audio", action="store_true", help="Disable audio")
    args = parser.parse_args()

    # --- Audio setup (before pygame.init) ---
    audio_enabled = not args.no_audio
    if audio_enabled:
        try:
            pygame.mixer.pre_init(
                frequency=AUDIO_SAMPLE_RATE,
                size=-16,      # signed 16-bit
                channels=2,    # stereo
                buffer=AUDIO_BUFFER_SIZE,
            )
        except Exception:
            audio_enabled = False

    # --- Pygame setup ---
    pygame.init()
    scale: int = args.scale
    screen = pygame.display.set_mode((SCREEN_WIDTH * scale, SCREEN_HEIGHT * scale))
    pygame.display.set_caption("PyGBA Emulator")
    clock = pygame.time.Clock()

    # Verify audio actually initialized
    if audio_enabled:
        try:
            mixer_info = pygame.mixer.get_init()
            if mixer_info is None:
                audio_enabled = False
            else:
                audio_channel = pygame.mixer.Channel(0)
                audio_accum = bytearray()
        except Exception:
            audio_enabled = False

    # --- Emulator setup ---
    emu = Emulator()

    if args.bios:
        emu.load_bios(args.bios)

    emu.load_rom(args.rom)

    # Reusable surface for the native-resolution framebuffer
    gb_surface = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT))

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
        if audio_enabled:
            try:
                sample_data = emu.apu.flush_samples()
                if sample_data:
                    audio_accum.extend(sample_data)

                # Submit chunks when we have enough accumulated audio
                while len(audio_accum) >= AUDIO_CHUNK_BYTES:
                    chunk = bytes(audio_accum[:AUDIO_CHUNK_BYTES])
                    del audio_accum[:AUDIO_CHUNK_BYTES]
                    snd = pygame.mixer.Sound(buffer=chunk)
                    if not audio_channel.get_busy():
                        audio_channel.play(snd)
                    elif audio_channel.get_queue() is None:
                        audio_channel.queue(snd)
                    else:
                        # Pipeline full — drop oldest accumulated data to stay near real-time
                        audio_accum.clear()
                        break
            except Exception:
                pass  # Don't let audio errors break emulation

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
            # Framebuffer may not be ready yet — show a black screen
            screen.fill((0, 0, 0))

        # ---- Optional FPS overlay ----
        if args.fps:
            fps = clock.get_fps()
            font = pygame.font.SysFont(None, 24)
            fps_text = font.render(f"FPS: {fps:.1f}", True, (255, 255, 0))
            screen.blit(fps_text, (5, 5))

        pygame.display.flip()
        clock.tick(60)  # GBA runs at ~59.73 Hz

    pygame.quit()
    sys.exit(0)


if __name__ == "__main__":
    main()
