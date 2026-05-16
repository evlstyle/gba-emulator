"""Build script for Cython extensions."""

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
