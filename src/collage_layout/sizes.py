"""Canvas sizes and safe zones, in px."""

SIZES = {"post": (1080, 1350), "story": (1080, 1920)}
# x0, y0, x1, y1: where key content must stay (post: centre 3:4; story: clear of the top/bottom 250 px)
SAFE = {"post": (0, 135, 1080, 1215), "story": (0, 250, 1080, 1670)}
