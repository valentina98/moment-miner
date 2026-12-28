"""Frame-accurate cutting: the frames next to a cut are encoded again and the rest
is copied.

From smartcut 1.7 (https://github.com/skeskinen/smartcut) by Santtu Keskinen, MIT,
see LICENSE. It is here because upstream gets no more fixes since February 2026.
What `mm` does not use is left out, and what it needs beside is written in."""

# The one version that the cuts are tested with. Speech installs PyAV too, in any version.
PYAV = "16.0.1"
