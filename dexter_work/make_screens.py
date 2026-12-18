"""Draw the 12 fictional 1920x1080 desktop screenshots the checks use, with an instruction and a cursor history each."""
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

Path("oracle").mkdir(exist_ok=True)
tasks = [
    ("Lumafern", "Display settings", "Apply", "Preview", "Cancel"),
    ("Brindleby", "New collection", "Create", "Reset", "Cancel"),
    ("Orvellin", "Leave this workspace?", "Leave", "Stay", "Help"),
    ("Cindermint", "File", "Export", "Rename", "Duplicate"),
    ("Nimbrook", "Layout preferences", "Save changes", "Restore defaults", "Close"),
    ("Glintvale", "Invite a collaborator", "Send invite", "Copy link", "Back"),
    ("Wrenloft", "Remove draft?", "Remove", "Archive", "Keep draft"),
    ("Dapplemere", "Selection", "Move to folder", "Select all", "Clear selection"),
    ("Briarhue", "Reading options", "Update", "Reset", "Discard"),
    ("Quillshade", "Schedule a review", "Schedule", "Save draft", "Cancel"),
    ("Asterwell", "Ready to continue?", "Continue", "Go back", "Exit"),
    ("Hazelquay", "Workspace", "Open recent", "New project", "Close project"),
]
for i, (app, title, target, other, alt) in enumerate(tasks):
    im = Image.new(
        "RGB", (1920, 1080), ["#b7ced2", "#babbcf", "#c5d3bc", "#cad7ea"][i % 4]
    )
    d = ImageDraw.Draw(im)
    ink = "#243145"
    accent = ["#23617e", "#6041ad", "#227456"][i // 4]

    def label(x, y, s, n=26, color=ink, anchor="lm"):
        d.text(
            (x, y), s, font=ImageFont.load_default(size=n), fill=color, anchor=anchor
        )

    def rect(x, y, w, h, c="white", rad=9):
        d.rounded_rectangle((x, y, x + w, y + h), rad, c)
        return [x, y, x + w, y + h]

    X = 170 + (i * 47) % 260
    Y = 80 + (i * 31) % 108
    rect(X + 10, Y + 15, 1320, 770, "#8797a3", 18)
    rect(X, Y, 1320, 770, "#f6f8fb", 18)
    label(X + 40, Y + 45, app + "    /    Personal space", 30)
    label(X + 1240, Y + 45, "x")
    rect(X, Y + 88, 1320, 2, "#d3dae1")
    for j, s in enumerate(["Overview", "Folders", "Activity", "Settings"]):
        label(X + 40, Y + 158 + j * 76, s, 25, accent if j == i % 4 else ink)
    x, y = X + 288, Y + 128
    rect(x, y, 975, 584)
    label(x + 45, y + 60, title if i % 4 != 3 else "Notes", 38)
    if i % 4 in [0, 1]:
        for j, (name, value) in enumerate(
            [
                ("Name", "Spring sketches"),
                ("Location", "Personal folder"),
                ("Visibility", "Private"),
            ]
            if i % 4
            else [
                ("Theme", "Daylight"),
                ("Text size", "Medium"),
                ("Spacing", "Comfortable"),
            ]
        ):
            label(x + 50, y + 159 + j * 103, name)
            rect(x + 295, y + 126 + j * 103, 565, 65, "#eaf0f7")
            label(x + 320, y + 159 + j * 103, value)
    elif i % 4 == 2:
        label(x + 46, y + 171, "This change will affect the current project.", 28)
        label(x + 46, y + 236, "Choose an option below to proceed.", 25)
    else:
        label(x + 60, y + 164, title + "     v", 26, accent)
        rect(x + 40, y + 210, 387, 261, "#dae3ee")
        for j, s in enumerate(["Spring sketches", "Travel plans", "Ideas"]):
            label(x + 563, y + 243 + j * 91, s)
    for j, s in enumerate([target, other, alt]):
        col = (j + i // 4 + i % 4) % 3
        xx, yy, w = (
            (x + 50, y + 219 + col * 82, 367)
            if i % 4 == 3
            else (x + 43 + col * 303, y + 452, 277)
        )
        a = rect(xx, yy, w, 74, accent if j == 0 and i % 4 != 3 else "#ecf1f7")
        label(
            xx + w // 2, yy + 37, s, 27, "white" if j == 0 and i % 4 != 3 else ink, "mm"
        )
        if j == 0:
            box = a
    cursor = [(960, 540), (box[0] + 64, box[1] - 24), (80, 100), (1280, 420)][i % 4]
    meta = dict(
        instruction='Click the "'
        + target
        + ('" menu item' if i % 4 == 3 else '" button'),
        box=box,
        states=[[cursor[0] / 1920, cursor[1] / 1080, 0, 0, 0]] * 60,
        times=[j / 30 for j in range(60)],
    )
    f = Path("oracle") / f"{i + 1:02d}"
    im.save(f.with_suffix(".jpg"), quality=96, subsampling=0)
    f.with_suffix(".json").write_text(json.dumps(meta))
