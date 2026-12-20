"""Volura - open source 3D modeller for 3D printing."""
from . import _glconfig        # before anything imports OpenGL: see volura/_glconfig.py

__version__ = "0.2.109"

_glconfig.apply_env()
