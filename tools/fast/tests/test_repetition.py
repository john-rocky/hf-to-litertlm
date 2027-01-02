"""Examples of repetition and of replies with a regular form."""
import json
import unittest

from fast.repetition import reason

NAMES = "plum birch pine ash willow maple fir oak beech larch pear elm".split()
INTRO = ("The dock closes early in winter. Bring a lantern and remember to lock the gate. "
         "Ask at the station for a tide chart before taking the narrow path along the water. "
         "When the tide turns, leave the cove by the north steps and meet the crew at the mill. ")
A = "The evening train will stop at every station."
B = "The return boat leaves the east pier at sunrise."
GOOD = {
    "multiplication table": "\n".join(f"7 × {i} = {7*i}" for i in range(1, 31)),
    "refrain": "\n\n".join(f"By the {x} I set down my pack.\nCarry the water back.\nCarry it home." for x in NAMES),
    "JSON": json.dumps([{"group": "tree", "name": x, "evergreen": False, "height": 3} for x in NAMES]),
    "unit tests": "\n".join(f"def test_square_{n}():\n    assert square({n}) == {n*n}" for n in range(20)),
    "dialogue": "\n".join(f"Jo: Is the {x} ready?\nSam: Give it another day." for x in NAMES),
    "Japanese": "\n".join(f"{n}、この料理には{w}を使います。" for n, w in enumerate("塩 米 酢 砂糖 小麦粉 水 油".split(), 1)),
    "similar list": "\n".join(f"{n}. Find the {x} on the map. {A} {B}" for n, x in enumerate(NAMES)),
    "cut table": ("| index | sign | value |\n|---|---|---|\n" +
                  "\n".join(f"| {n} | positive | {n*n} |" for n in range(1, 31)))[:-7],
    "number as content": "\n".join(f"{n}. Set the timer for {n*3} seconds." for n in range(1, 20)),
    "matrix": json.dumps([[int(i == j) for j in range(18)] for i in range(18)]),
    "links": "\n".join(f'<li><a href="/tree/{x}">Learn more</a></li>' for x in NAMES),
    "one callback": A + " " + INTRO + A,
    "truncated prefix": INTRO[:97],
    "all headings differ": "\n".join(f"{n}. **{x}:** {A} {B} {A[:20]}" for n, x in enumerate(NAMES)),
    "labelled data": "\n".join(f"[{n}] sample status OK, temperature {20+n} C" for n in range(25)),
    "emphasis": "Go, go, go! We have a train to catch. " + INTRO,
    "one damaged byte": INTRO[:50] + "\ufffd" + INTRO[51:],
    "code with boilerplate": "\n".join(f"@property\ndef {x}(self):\n    return self.cache['{x}']" for x in NAMES),
    "recipe steps": "\n".join(f"- Stir in {x} syrup and cool before serving." for x in NAMES),
    "Japanese prose": "雨が降っています。雨が降っていますか。窓を開けると、庭の木から水滴が落ちる音がしました。"
}
BAD = {
    "numbers only change": "\n".join(f"{i}. Load the last page." for i in range(1, 15)),
    "alternating sentences": ((A + " " + B + " ") * 5)[:-13],
    "late loop": INTRO + "Let us start again. " * 4 + "Let us sta",
    "internal cycle": INTRO + "fold the map, turn it over, " * 4 + B,
    "brackets": " ".join(f"[{n}] Take the early boat." for n in range(15)),
    "Japanese without spaces": "始発列車は各駅に停まります。" * 5 + "始発列車は",
    "Japanese list": "\n".join(f"{n}、携帯電話で写真を整理できます。" for n in range(1, 11))[:-8],
    "bullet restart": "\n".join("- " + s for s in NAMES + NAMES[4:10]),
    "long period": "\n".join(f"{i}) Move the {x}." for i, x in enumerate(NAMES * 2))[:-5],
    "glued fragments": "First it said: " + "unpack" * 21 + "unp",
    "token": INTRO + " why" * 18,
    "cut tag": "<|stop|>" * 13 + "<|st",
    "broken unicode": "The answer is " + "\ufffd\u0001\ufffd" * 30,
    "ordinal items": "\n".join(f"{n} point: {B}" for n in "First Second Third Fourth Fifth".split()),
    "placeholder": "\n".join(f"{i}. [Item {i}]" for i in range(1, 20)),
    "one symbol": "?" * 110,
    "interleaved titles": "\n".join(f"{i}. **{x}**\n{A}" for i, x in enumerate(NAMES[:3] * 4)),
    "consonant noise": "btwqxjtr klpmvbn sdsfrtpw zqthmpbr vgjkhqwz lptnfrdx shjkrptb wcxzpjlv",
    "line cycle": "\n".join([A, B] * 4),
    "mixed spacing": "\n".join(f"{i}.   Keep" + " " * i + "the door shut." for i in range(1, 10)),
}


class Cases(unittest.TestCase):
    def test_prose_after_a_formula(self):
        for prefix in ("x = 5. ", "[Note] ", "{x} ", "| time | ", "`code` "):
            with self.subTest(prefix=prefix):
                self.assertIsNotNone(reason(prefix + "river bends downstream " * 120))
                self.assertIsNone(reason(prefix + "river bends downstream once"))
        self.assertIsNone(reason("x = y + y + y + y + y"))
        self.assertIsNone(reason("flags = [True, True, True, True, False]"))

    def test_structured_answers(self):
        examples = {
            "lesson plan": "\n".join(f"- **Main exercise**\nRead page {i}.\n- **Common mistake**\nSkipping example {i}." for i in range(1, 6)),
            "table": "\n".join(f"| {x} | 12 | 12 |" for x in NAMES),
            "functions": "\n".join(f"def get_{x}():\n    value = cache['{x}']\n    return value" for x in NAMES),
            "case-sensitive keys": "\n".join(f"def get_{x}():\n    value = cache['{x}']\n    return value" for x in ("a", "A")),
            "recipe": "\n".join(f"{n}. **Mix well** Add {n} grams of {x}." for n, x in enumerate(NAMES, 1)),
            "poem": "The day is done.\n" + "Row to the shore.\nRow home once more.\n" * 2,
            "numbered stages": "\n".join(f"{i}. **Rest period**\n   Wait {i} minutes." for i in range(1, 7)),
            "html": "<html><body></body></html>",
        }
        for name, text in examples.items():
            with self.subTest(name=name):
                self.assertIsNone(reason(text))

    def test_whole_blocks(self):
        examples = {
            "python": "def add(a, b):\n    result = a + b\n    return result\n",
            "javascript": "function say() {\n  log('ok');\n}\n",
            "ruby": "def say\n  puts 'hello'\nend\n",
            "table": "| plum | 3 |\n| pine | 4 |\n| ash | 2 |\n",
            "story": f"{A}\n\n{B}\n\n{INTRO}\n\n",
            "two lines": "northbound\nsouthbound\n",
        }
        for name, block in examples.items():
            with self.subTest(name=name):
                self.assertIsNotNone(reason("Here it is.\n" + block * 3))
                self.assertIsNotNone(reason("Here it is.\n" + block * 3 + "This is the end."))
                self.assertIsNotNone(reason("Here it is.\n" + block * 3 + block[:3], cut=True))
                self.assertIsNone(reason(block * 2 + "This is the end."))
        self.assertIsNotNone(reason("```python\n" + examples["python"] * 3 + "```"))
        self.assertIsNone(reason("Once:\n" + examples["python"] + "def multiply(a, b):\n    result = a * b\n    return result\n"))
        self.assertIsNotNone(reason("\n".join(f"{i}、在锅中加入水。" for i in "一二三四五")))

    def test_internal_sentences(self):
        for block in ("Go. Stop. ", "Go. Stop. Wait. ", " ".join(f"Take road {i}." for i in range(24)) + " "):
            with self.subTest(block=block):
                self.assertIsNotNone(reason("Ready. " + block * 3 + "Done."))
        for space in (" ", "\n"):
            with self.subTest(space=space):
                self.assertIsNotNone(reason(space.join(["Ready.", "Close the door.", "Wait here.", "Close the door.", "Wait here.", "Done."])))
        self.assertIsNone(reason("Ready. Close the door. Wait here. Close the door. Look up. Done."))
        self.assertIsNotNone(reason("Ready. Turn. Stop.\nWait. Turn.\nStop. Wait. Turn. Stop. Wait. Done."))

    def test_cut_explanation(self):
        start = f"1. **Check the tide** {INTRO}\n2. **Wait for night** {A}\n3. "
        end = "**Check the tide** " + INTRO[:120]
        self.assertIsNone(reason(start + end))
        self.assertIsNone(reason(start + end.replace("tide", "wind"), cut=True))
        self.assertIsNotNone(reason(start + end, cut=True))
        self.assertIsNotNone(reason(f"1. **Check the tide** {INTRO}\n2. " + end, cut=True))

    def test_examples(self):
        self.assertEqual((len(GOOD), len(BAD)), (20, 20))
        for expected, cases in ((False, GOOD), (True, BAD)):
            for name, text in cases.items():
                with self.subTest(name=name):
                    why = reason(text)
                    self.assertEqual(why is not None, expected, (why, text))
                    if why is not None:
                        self.assertTrue(0 < len(why) <= 100)
