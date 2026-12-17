"""Render the page suite. Pass the extracted Noto font root (see ATTRIBUTION.md)."""
import hashlib
import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, features

HERE = Path(__file__).resolve().parent
PARAGRAPH = """The creek was low on Friday morning.
We walked upstream to the old bridge
and counted six herons on the bank.
Two more birds arrived just after noon.
We marked each sighting on the map
and left a copy at the ranger station.
Next week we will survey the marsh
and compare our notes with the team
that visited the lake last spring."""
TABLE = """Station|Morning|Evening
Harbor|1540|1390
Central|2675|2830
Garden|1200|1615
Summit|1080|1245"""
DENSE = """Field guide to the community seed exchange
The exchange opens in March and runs until the first frost.
Visitors can borrow seeds from the library on Market Street.
Take a paper envelope from the drawer beside the window.
Choose one variety and copy its name onto your envelope.
Write down the date and the number of seeds you collect.
Leave the rest in the jar and close the lid before you go.
Plant the seeds in a sunny corner of your garden in April.
Water them in the morning and keep the soil slightly damp.
Keep a record of the first leaves and the first flowers.
If a plant grows well, save a few seeds for next season.
Wait until the pods are dry before gathering your sample.
Spread the seeds on a clean towel away from direct light.
Check for moisture twice a week and discard damaged seeds.
Pack each variety separately and mark the year of harvest.
Bring the envelopes to the autumn fair in the town square.
Our volunteers will sort the packets and update the list.
A printed copy will be available in the library in January."""
PAGES = [
    ("paragraph", "en", 24, PARAGRAPH),
    ("table", "en", 30, TABLE),
    ("notice", "en", 32, "Library hours\nMonday to Friday\nOpen from nine to six\nClosed on holidays"),
    ("label", "en", 33, "RIVER GLASS\nBox number 4278\nHandle with care\nKeep upright"),
    ("meeting", "en", 26, "Meeting notes\nTuesday afternoon\nThe group reviewed the budget.\nMira will order the lights.\nAlex will reserve the hall.\nNext meeting on June 12"),
    ("dense", "en", 16, DENSE),
    ("photo", "en", 24, PARAGRAPH),
    ("chinese", "zh", 32, "社区图书馆通知\n本周六上午九点开门\n儿童读书会在二楼举行\n请带上自己的借书证"),
    ("vietnamese", "vi", 29, "Thông báo của thư viện\nPhòng đọc mở cửa lúc tám giờ\nVui lòng giữ trật tự\nTrả sách trước thứ sáu"),
    ("japanese", "ja", 32, "春の読書会\n土曜日の午後に集まります\n好きな本を一冊持って\n図書館に来てください"),
    ("korean", "ko", 32, "도서관 이용 안내\n토요일 오전에 문을 엽니다\n책은 이층에서 빌려 주세요\n감사합니다"),
    ("hindi", "hi", 34, "पुस्तकालय की सूचना\nशनिवार को सुबह दस बजे\nबच्चों की कहानी सभा होगी।\nअपनी पसंद की किताब लाएँ।"),
    ("nepali", "ne", 34, "सार्वजनिक पुस्तकालय\nशनिबार बिहान दस बजे\nबालबालिकाको कथा सभा हुनेछ।\nआफ्नो मनपर्ने किताब ल्याउनुहोस्।"),
    ("bengali", "bn", 34, "পাঠাগারের বিজ্ঞপ্তি\nশনিবার সকাল দশটায়\nশিশুদের গল্পের আসর বসবে।\nসঙ্গে প্রিয় বই নিয়ে আসুন।"),
    ("thai", "th", 32, "ประกาศจากห้องสมุด\nวันเสาร์เปิดเวลาเก้าโมงเช้า\nกรุณาคืนหนังสือที่เคาน์เตอร์\nขอบคุณที่ใช้บริการ"),
    ("arabic", "ar", 34, "إعلان المكتبة العامة\nيفتح باب المكتبة صباح السبت\nتبدأ ساعة القراءة عند الظهر\nيرجى إحضار كتابك المفضل"),
    ("russian", "ru", 29, "Городская библиотека\nВ субботу мы открыты\nс девяти часов утра\nЖдём вас в читальном зале"),
]


def render(root, name, lang, size, text):
    script = {"hi": "Devanagari", "ne": "Devanagari", "ar": "Arabic", "bn": "Bengali", "th": "Thai"}
    if lang in ("zh", "ja", "ko"):
        path, index = root / "opentype/noto/NotoSansCJK-Regular.ttc", ["ja", "ko", "zh"].index(lang)
    else:
        path, index = root / f"truetype/noto/NotoSans{script.get(lang, '')}-Regular.ttf", 0
    font = ImageFont.truetype(path, size, index=index, layout_engine=ImageFont.Layout.RAQM)
    image = Image.new("RGB", (560, 560), "white")
    draw = ImageDraw.Draw(image)
    lines = text.splitlines()
    pitch = min(82, 500 // len(lines), 2 * size)
    units = []
    for i, line in enumerate(lines):
        y = 280 + (2 * i + 1 - len(lines)) * pitch // 2
        cells = line.split("|")
        for j, cell in enumerate(cells):
            units.append(cell)
            left, right = (16 + j * 176, 192 + j * 176) if name == "table" else (22, 538)
            if name == "table":
                draw.rectangle((left, y - pitch // 2, right, y + pitch // 2), outline="black", width=2)
            centered = name in ("table", "notice", "label")
            x = (left + right) // 2 if centered else right if lang == "ar" else left
            anchor = "mm" if centered else "rm" if lang == "ar" else "lm"
            assert font.getlength(cell, language=lang) <= right - left, cell
            draw.text((x, y), cell, fill="black", font=font, anchor=anchor, language=lang)
    if name == "photo":
        image = image.rotate(2, Image.Resampling.BICUBIC, fillcolor="white")
        rng = random.Random(3791)
        image.putdata([tuple(max(0, min(255, c + delta)) for c in pixel)
                       for i, pixel in enumerate(image.get_flattened_data())
                       for delta in [round(rng.gauss(0, 4) - 42 * (i % 560) / 560 - 13 * i / 560**2)]])
    target = HERE / (name + ".png")
    image.save(target)
    return dict(file=target.name, sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                language=lang, prompt="OCR:", units=units)


if __name__ == "__main__":
    if not features.check("raqm"):
        raise RuntimeError("Pillow with libraqm required")
    pages = [render(Path(sys.argv[1]), *row) for row in PAGES]
    (HERE / "pages.json").write_text(
        json.dumps(pages, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
