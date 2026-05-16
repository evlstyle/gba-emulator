"""Build script for Cython extensions."""

import os
from setuptools import setup, Extension

# Try to use Cython; fall back to pre-generated .c files
USE_CYTHON = True
try:
    from Cython.Build import cythonize
except ImportError:
    USE_CYTHON = False

# All .pyx modules to compile
_MODULES = [
    "gba.memory",
    "gba.io_registers",
    "gba.cpu",
    "gba.arm",
    "gba.thumb",
    "gba.ppu",
    "gba.dma",
    "gba.timers",
    "gba.bios",
]

ext = ".pyx" if USE_CYTHON else ".c"
extensions = [
    Extension(mod, [mod.replace(".", os.sep) + ext])
    for mod in _MODULES
]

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
    ext_modules=extensions,
)
