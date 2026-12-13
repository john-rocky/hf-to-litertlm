"""Render the four fixed, single-tile document fixtures."""
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def main():
    FIXTURES.mkdir(exist_ok=True)
    serif = ImageFont.truetype("DejaVuSerif.ttf", 21)
    sans = ImageFont.truetype("DejaVuSans.ttf", 22)
    prompts = {}
    for name in ("paragraph", "table", "list", "formula"):
        page = Image.new("RGB", (512, 512), "white")
        draw = ImageDraw.Draw(page)
        if name == "paragraph":
            draw.multiline_text((38, 126),
                                "At sunrise the harbor was quiet.\nA blue boat waited by the stone pier.\n"
                                "Two gulls circled above the water\nbefore the first ferry arrived.",
                                font=serif, fill="black", spacing=10)
        elif name == "table":
            cells = [["Month", "North", "South"], ["April", "24", "31"], ["May", "28", "35"]]
            for i in range(4):
                draw.line((46, 150 + 56*i, 466, 150 + 56*i), fill="black", width=2)
                draw.line((46 + 140*i, 150, 46 + 140*i, 318), fill="black", width=2)
            for row, values in enumerate(cells):
                for col, value in enumerate(values):
                    draw.text((116 + 140*col, 178 + 56*row), value, font=sans, fill="black", anchor="mm")
        elif name == "list":
            draw.multiline_text((55, 138),
                                "1. Measure the empty cup.\n2. Add the cold water.\n"
                                "3. Record the total weight.\n4. Repeat the measurement.",
                                font=sans, fill="black", spacing=16)
        else:
            draw.text((256, 235), "f(x) = 3x² + 2x − 7", font=ImageFont.truetype("DejaVuSerif.ttf", 36),
                      fill="black", anchor="mm")
        filename = f"{name}.png"
        page.save(FIXTURES / filename)
        prompts[filename] = "<doclang>"
    (FIXTURES / "prompts.json").write_text(json.dumps(prompts, indent=2) + "\n")


if __name__ == "__main__":
    main()
