"""Build script for Cython extensions.

Two-tier build:
    1. Pure Cython modules (_CYTHON_MODULES) — each .pyx file is compiled to a
       standalone .so with no external C dependencies. These implement the GBA
       peripherals (PPU, DMA, Timers, APU, etc.) in Cython for performance.

    2. core_wrapper — a special extension that compiles gba/core_wrapper.pyx
       *and* links it against the C sources in c_core/ (cpu.c, memory.c, arm.c,
       thumb.c, bios.c). This gives Python access to the C-level CPU and memory
       implementations via a thin Cython wrapper.

Compiler directives (applied to all extensions):
    • language_level=3   — use Python 3 semantics (no legacy str/bytes issues)
    • boundscheck=False  — skip array bounds checking for speed
    • wraparound=False   — disable negative-index wrapping for speed
    • cdivision=True     — use C division semantics (no ZeroDivisionError check),
                           important because the emulator does many divides in
                           pixel/timer math that are guaranteed non-zero
"""

import os
from setuptools import setup, Extension

# Try to use Cython; fall back to pre-generated .c files
USE_CYTHON = True
try:
    from Cython.Build import cythonize
except ImportError:
    USE_CYTHON = False

# C core source files (compiled into core_wrapper extension)
_C_CORE_SOURCES = [
    os.path.join("c_core", "memory.c"),
    os.path.join("c_core", "cpu.c"),
    os.path.join("c_core", "arm.c"),
    os.path.join("c_core", "thumb.c"),
    os.path.join("c_core", "bios.c"),
]

# Pure-Cython modules (no C core dependency)
_CYTHON_MODULES = [
    "gba.memory",
    "gba.cpu",
    "gba.arm",
    "gba.thumb",
    "gba.bios",
    "gba.io_registers",
    "gba.dma",
    "gba.timers",
    "gba.ppu",
    "gba.apu",
]

ext = ".pyx" if USE_CYTHON else ".c"

extensions = [
    Extension(mod, [mod.replace(".", os.sep) + ext], include_dirs=["."])
    for mod in _CYTHON_MODULES
]

# core_wrapper links all C core sources
extensions.append(
    Extension(
        "gba.core_wrapper",
        [os.path.join("gba", "core_wrapper" + ext)] + _C_CORE_SOURCES,
        include_dirs=["."],
    )
)

if USE_CYTHON:
    extensions = cythonize(
        extensions,
        compiler_directives={
            "language_level": "3",
            "boundscheck": False,
            "wraparound": False,
            "cdivision": True,
        },
    )

setup(
    packages=["gba"],
    ext_modules=extensions,
)
