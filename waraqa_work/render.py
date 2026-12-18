"""Render original line fixtures with Pillow and libraqm."""
import hashlib
import json
from pathlib import Path
import re
import sys

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
LINES = [
    "مفتاح صغير",
    "تحت النافذة سلة من التين.",
    "هَلْ عَادَ طَائِرُنَا إِلَى العُشِّ؟",
    "خبزت أمي رغيفين، وملأت الدار برائحة الزعتر.",
    "في الدفتر ٣٧ صفحة بيضاء.",
    "رقم الحافلة 204 عند المحطة.",
    "قرأت الفصل (الثاني) في القطار.",
    "احفظ نسخة [هنا] قبل الخروج.",
    "رسمت كلمة Blue على باب المرسَم.",
    "يا لَها مِنْ لَيْلَةٍ هادِئَةٍ!",
    "للصندوق قفلان؛ أين المفتاح الآخر؟",
    "نصف الكوب ماء والنصف الآخر ضوء.",
    "على الرف: ورق، وحبر، وريشة.",
    "عندما انقشع الضباب عن طرف الميناء رأينا قاربا أزرق يقترب ببطء من الرصيف الخشبي القديم.",
    "جَمَعْتُ أَوْرَاقَ الخَرِيفِ فِي دَفْتَرِي.",
    ".",
]


def main(fonts):
    arabic = ImageFont.truetype(fonts / "NotoNaskhArabic-Regular.ttf", 64)
    fallback = ImageFont.truetype(fonts / "NotoSans-Regular.ttf", 46)
    rows = {}
    for i, text in enumerate(LINES, 1):
        # The Arabic face lacks Latin letters and ASCII brackets. Place
        # those runs on the same baseline, mirroring brackets for RTL.
        parts = re.split(r"([a-zA-Z]+|[()\[\]])", text)
        runs = [(part.translate(str.maketrans("()[]", ")(][")), fallback, "ltr")
                if j % 2 else (part, arabic, "rtl")
                for j, part in reversed(list(enumerate(parts))) if part]
        lengths = [font.getlength(s, direction=d) for s, font, d in runs]
        image = Image.new("L", (round(sum(lengths)) + 96, 144), 255)
        draw = ImageDraw.Draw(image)
        x = 48
        for (s, font, direction), length in zip(runs, lengths):
            draw.text((x, 92), s, font=font, fill=0, direction=direction, anchor="ls")
            x += length
        path = ROOT / "lines" / f"line{i:02}.png"
        image.save(path)
        rows[path.name] = dict(text=text, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (ROOT / "lines.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
