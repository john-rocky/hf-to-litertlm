"""Static signatures for the pinned CPU pipeline, in host tensor order."""

CANVASES = [(1024, 768), (768, 1024), (1472, 2016), (1664, 1280)]
LINES = 256
MEMORY = 256
STEPS = 320
DEC_BATCH = 8
# (batch, height, width). Split the original batch without changing its right edge.
STRIPS = {
    "orient2_line": [(30, 32, 384)],
    "route_v2_enc": [(32, 32, 512)],
    "rec_base": [(8, 64, 768), (2, 64, 2688)],
    "rec_cjk": [(4, 64, 768), (1, 64, 2048)],
    "rec_rtl": [(4, 64, 768), (2, 64, 2304)],
    "rec_world": [(2, 64, 2688)],
    "rec_hw_latin": [(2, 64, 2688)],
    "math_enc": [(4, 96, MEMORY * 8)],
}
