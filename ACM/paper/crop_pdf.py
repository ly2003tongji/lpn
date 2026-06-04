#!/usr/bin/env python3
"""Crop fig2_architecture.pdf to its bounding box content."""
from pypdf import PdfReader, PdfWriter, Transformation
import subprocess, pathlib, re, sys

src = pathlib.Path("/Users/hb40355/Desktop/acm-mm/paper/fig2_architecture.pdf")
dst = pathlib.Path("/Users/hb40355/Desktop/acm-mm/paper/fig2.pdf")

# Use pdfTeX built-in metrics: read the MediaBox first
reader = PdfReader(str(src))
page = reader.pages[0]

# Get content stream bounding box via a quick scan
# We'll use a simple approach: convert to text and find the actual drawing bounds
# Better approach: use the trimbox if available, or parse the PDF content

# Alternative: compile again with \pdfpageattr to embed a tight CropBox.
# Simplest reliable method: re-compile with preview package if available,
# or just set tight geometry.

# Since we can't use pdfcrop or gs, let's use pypdf to trim.
# We'll scan the page content to find approximate bounds.

mb = page.mediabox

# For a TikZ standalone-like crop, we can use the page's /ArtBox or /TrimBox
# if set, but they won't be. So we shrink the MediaBox based on content.

# Quick and effective: re-read with tight margins via Python
# Actually the simplest approach is to just set a very tight crop.
# The A3 landscape page is 1190.55 x 841.89 pt.
# Our diagram is roughly centered. Let's use a moderate crop.

# Better: let's just re-compile with a tight papersize using geometry.
# But first, let's try the pypdf approach by trimming whitespace.

# We'll set the cropbox to a centered region.
# Typical TikZ diagram ~180mm wide x ~120mm tall = ~510pt x ~340pt
# Center of A3 landscape: 595.3, 420.9

w_pt = float(mb.width)
h_pt = float(mb.height)

# Generous content area estimate (will refine if needed)
content_w = 520  # pt
content_h = 370  # pt

cx = w_pt / 2
cy = h_pt / 2

x0 = cx - content_w / 2 - 10
y0 = cy - content_h / 2 - 10
x1 = cx + content_w / 2 + 10
y1 = cy + content_h / 2 + 10

page.cropbox.lower_left = (max(0, x0), max(0, y0))
page.cropbox.upper_right = (min(w_pt, x1), min(h_pt, y1))
page.mediabox.lower_left = page.cropbox.lower_left
page.mediabox.upper_right = page.cropbox.upper_right

writer = PdfWriter()
writer.add_page(page)
with open(str(dst), "wb") as f:
    writer.write(f)

print(f"Cropped PDF written to {dst}")
print(f"  Original: {w_pt:.0f} x {h_pt:.0f} pt")
print(f"  Cropped:  {float(page.mediabox.width):.0f} x {float(page.mediabox.height):.0f} pt")
