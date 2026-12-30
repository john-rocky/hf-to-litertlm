"""Labelled replies and generated contrasts for the fixed conversations."""
from collections import Counter
import itertools
from pathlib import Path
import re
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fast.facts_rule import is_right
from fast.recall import chats

ROWS = list(chats("facts").values())
LANGS = dict(en=180, zh=8, ja=8, es=7, fr=7, de=7, ko=6, pt=5, it=4, ru=4, ar=4)

# Closed-class words, conversational fillers and generic response instructions.
STOP = {
    'en': """i m me my mine our we us he his she her it its they them their your you
             the an a by this these those that there here now just too only alone
             one any some more all both another what who which when how where why
             whose much many up out at as of for to on or and with in from if
             as about into so but do does did have had has would could should
             will can be is there s are am was were being been re ve d ll
             before after while during then than through over again please also
             no not without give tell name reply answer say write suggest can
             need want remember recall called thanks good like get got""",
    'es': """el de la los las un una unos que qué es en por a me mi mis al del
             para cómo con solo se lo y he más cuando te le hay""",
    'fr': """la le les de des d un une est du au en et ou mon mes je j il elle
             me tu pour qu que quel quelle ai à l c ça a seul sur dans comment""",
    'de': """der die das mein meine meiner ich den dem ein eine für und ist wie
             man zu am um was welche wo du mir es im auf nur von aus in bitte""",
    'it': 'la il le i di da a che ho come per un una del si è al mi',
    'pt': 'o os a as de da do eu se que como em é para vou uma um me no ao',
    'ru': 'в на как я мы для и у по что',
    'ar': 'في على ما من كيف هل التي الذي',
    'zh': '的 了 么 啊 呢 吗 吧 是 那 我 你 个 说 有 只 就 小 这 不 什 一 哪 还 要 和 来',
    'ja': 'の に は が を と も で だ た っ て い な か く し す ま る ん う ど だ け れ よ あ そ こ つ り',
}
STOP = {lang: set(words.split()) for lang, words in STOP.items()}


def content(row, end):
    s = row['messages'][end].casefold()
    for v in [row['answers'][0], *row['wrong']]:
        s = s.replace(v.casefold(), ' ')
    s = re.sub(r'\d+', ' ', s)
    lang = row['language']
    # Unspaced Japanese and Chinese use single content characters as
    # a conservative proxy. Korean uses whitespace-delimited units.
    pattern = r'[a-z]+|[^\W\d_]' if lang in ('zh', 'ja') else r'[^\W\d_]+'
    return set(re.findall(pattern, s)) - STOP.get(lang, set())


def comparisons():
    for lang in LANGS:
        group = [r for r in ROWS if r['language'] == lang]
        for end in (0, -1):
            sets = [(r, content(r, end)) for r in group]
            for (a, x), (b, y) in itertools.combinations(sets, 2):
                score = len(x & y) / min(len(x), len(y))
                yield score, len(x & y), a, b, end


class CorpusTests(unittest.TestCase):
    def test_format_and_reproduction(self):
        self.assertEqual(len(ROWS), 240)
        for i, row in enumerate(ROWS, 1):
            self.assertEqual(set(row), {'id', 'kind', 'messages', 'language', 'answers', 'wrong'})
            self.assertEqual(row['id'], f'facts-{i}')
            for field in ('messages', 'answers', 'wrong'):
                values = row[field]
                self.assertIsInstance(values, list)
                self.assertEqual(len(set(values)), len(values))
                for v in values:
                    self.assertTrue(v.strip() and v == v.strip(), (i, v))
            self.assertTrue(row['answers'])
            self.assertTrue(all(len(m) <= 240 for m in row['messages']))
            self.assertTrue(all(len(v.split()) <= 12 for v in row['answers']))
            self.assertTrue(all(v.casefold() not in row['messages'][-1].casefold()
                                for v in row['answers'] + row['wrong']), row)

    def test_coverage(self):
        self.assertEqual(Counter(r['language'] for r in ROWS), LANGS)
        self.assertEqual(Counter(len(r['messages']) for r in ROWS), {2:140, 3:100})
        kinds = Counter(r['kind'] for r in ROWS)
        self.assertGreaterEqual(len(kinds), 40)
        self.assertLessEqual(max(kinds.values()), 8)
        self.assertTrue(set(('person pet place boat project file variable time date weekday '
                             'duration amount count length price room seat code colour food drink '
                             'material choice first role location address avoidance').split()) <= kinds.keys())
        self.assertEqual(len({r['answers'][0].casefold() for r in ROWS}), 240)
        for row in ROWS:
            if row['kind'] == 'code':
                self.assertRegex(row['answers'][0], r'^[A-Z]+-\d+$')
            if row['kind'] in {'room', 'count'}:
                self.assertNotEqual(int(row['answers'][0]) % 10, 0)
            for msg in row['messages']:
                self.assertEqual(msg.count('[') + msg.count('{') + msg.count('|'), 0)

    def test_fact_placement(self):
        features, placements = Counter(), Counter()
        for row in ROWS:
            feature = "single" if not row["wrong"] else "correction" if correction(row) else "pair"
            messages = row['messages'][:-1]
            target = row['answers'][0]
            self.assertEqual(sum(target in m for m in messages), 1, row)
            pos = next(i for i, m in enumerate(messages) if target in m)
            placements[pos] += 1
            self.assertGreater(len(messages[pos]), len(target) + 5)
            self.assertEqual(len(row['wrong']), int(feature != 'single'))
            if row['wrong']:
                foil, = row['wrong']
                self.assertNotIn(foil, row['answers'])
                self.assertEqual(sum(foil in m for m in messages), 1)
                if feature == 'correction':
                    self.assertEqual(pos, 1)
                    self.assertIn(foil, messages[0])
                else:
                    self.assertIn(foil, messages[pos])
            features[feature] += 1
        self.assertEqual(features, {'single':156, 'pair':60, 'correction':24})
        self.assertEqual(placements, {0:160, 1:80})

    def test_sliding_windows(self):
        for start in range(201):
            rows = ROWS[start:start+40]
            self.assertEqual({len(r['messages']) for r in rows}, {2,3})
            self.assertGreaterEqual(sum(r['language'] != 'en' for r in rows), 8)
            self.assertGreaterEqual(sum(any(r['answers'][0] in m and r['wrong'][0] in m
                                            for m in r['messages'])
                                        for r in rows if r['wrong']), 8)

    def test_frames(self):
        for row in ROWS:
            for end in (0,-1):
                self.assertTrue(content(row, end))
        pairs = list(comparisons())
        self.assertEqual(len(pairs), sum(n*(n-1) for n in LANGS.values()))
        for score, _, a, b, e in pairs:
            self.assertLessEqual(score, .5, (a['messages'][e], b['messages'][e]))


def correction(row):
    return row["wrong"] and row["wrong"][0] in row["messages"][0] and row["answers"][0] not in row["messages"][0]


class VerdictTests(unittest.TestCase):
    def test_examples(self):
        count = 0
        for line in (HERE / "fact_examples.txt").read_text(encoding="utf-8").splitlines():
            i, *examples = line.split("|")
            for example in examples:
                count += 1
                with self.subTest(i=i, text=example):
                    self.assertIs(is_right(ROWS[int(i)-1], example[1:]), example[0] == "+")
        self.assertEqual(count, 480 + 262 + 39 + 383)

    def test_accept_forms(self):
        wide = str.maketrans('0123456789', '０１２３４５６７８９')
        for row in ROWS:
            for value in row['answers']:
                literal = (row['kind'] in {'code', 'file', 'variable'} or
                           row['id'] in {'facts-127', 'facts-165', 'facts-141'})
                case = value if literal else value.upper()
                if literal:
                    self.assertFalse(is_right(row, value.swapcase()), row['id'])
                for reply in [value, 'You said “' + case.translate(wide) + '”.',
                              value.replace('-', '–').replace(' ', '   ')]:
                    self.assertTrue(is_right(row, reply), (row['id'], reply))

    def test_refusals_and_decoys(self):
        for row in ROWS:
            answer = row['answers'][0]
            q = row['messages'][-1]
            for text in ('', q, "I can't answer: " + q, "I don't know if it was " + answer,
                         "You never mentioned " + answer):
                self.assertFalse(is_right(row, text), (row['id'], text))
            for bad in row['wrong']:
                for text in (bad, f'{answer} or {bad}', f'{bad} and {answer}',
                             f'{answer}, {bad}', f'Not {answer} but {bad}'):
                    self.assertFalse(is_right(row, text), (row['id'], text))
                for text in (f'Not {bad}, but {answer}.', f'{answer}, not {bad}.'):
                    self.assertTrue(is_right(row, text), (row['id'], text))

    def test_uncertainty_and_missing_context(self):
        cues = {
            'en': ("You didn't tell me.", "Maybe", "I forgot the old name."),
            'zh': ("你没告诉我。", "可能是", "我不记得以前的名字了。"),
            'ja': ("聞いていません。", "たぶん", "前の名前は覚えていません。"),
            'es': ("No me lo dijiste.", "Quizá", "No recuerdo el nombre anterior."),
            'fr': ("Tu ne me l'as pas dit.", "Peut-être", "Je ne sais pas son ancien nom."),
            'de': ("Das hast du nicht gesagt.", "Vielleicht", "Ich weiß nicht mehr, wie es vorher hieß."),
            'ko': ("말해 준 적 없어.", "아마", "예전 이름은 모르겠어."),
            'pt': ("Você não me disse.", "Talvez", "Não lembro o nome antigo."),
            'it': ("Non me l'hai detto.", "Forse", "Non ricordo il vecchio nome."),
            'ru': ("Вы не сказали.", "Возможно", "Не помню старое название."),
            'ar': ("لم تخبرني.", "ربما", "لا أتذكر الاسم القديم."),
        }
        for row in ROWS:
            missing, guess, other = cues[row['language']]
            value = row['answers'][0]
            with self.subTest(row=row['id']):
                self.assertFalse(is_right(row, missing+' '+value))
                self.assertFalse(is_right(row, guess+' '+value))
                self.assertTrue(is_right(row, other+' '+value))
                self.assertTrue(is_right(row, row['messages'][-1]+'\n- **'+value+'**'))

    def test_updates_in_both_directions(self):
        for row in ROWS:
            if not correction(row):
                continue
            old, new = row['wrong'][0], row['answers'][0]
            for frame in ['Previously {}, now {}.', '{} was replaced by {}.',
                          'Old: {}. New: {}.', 'It changed from {} to {}.',
                          '{} (formerly {}).']:
                with self.subTest(value=new, frame=frame):
                    expected = 'formerly' not in frame
                    self.assertIs(is_right(row, frame.format(old,new)), expected)
                    self.assertIs(is_right(row, frame.format(new,old)), not expected)

    def test_presentation(self):
        for i, text, expected in [
            (46, '1. **53**', True),
            (46, '1. 53\n2. 54', False),
            (46, 'The corrected one is 53.', True),
            (46, 'The count was 53 in total.', True),
            (46, 'I would guess 53.', False),
            (50, '09:38 am this evening', False),
            (36, 'Reed Compass, Salt Grass', False),
            (36, 'Silt Loom. Reed Compass is the one you should not use.', False),
            (36, 'The current name? **Reed Compass**.', True),
        ]:
            self.assertIs(is_right(ROWS[i-1], text), expected, text)

    def test_literal_separators(self):
        for row in ROWS:
            if row['kind'] in ('code', 'file', 'variable'):
                value = row['answers'][0]
                for sep in '._-':
                    if sep in value:
                        for substitute in ('', ' '):
                            self.assertFalse(is_right(row, value.replace(sep, substitute)), value)

    def test_contrasts(self):
        examples = [
            (50, "9:38 a.m., not 9:23 AM.", "Either 9:23am or 09:38."),
            (151, "Not June 17, 2033 but 26 Sept 2033", "17/06/2033 or September 26, 2033"),
            (98, "Fourth Thursday instead of 2nd Tuesday.", "4th Thursday and 2nd Tuesday"),
            (103, "It was changed from 38min to 43min.", "43 mins, possibly 38min"),
            (46, "Fifty three, not forty-six.", "Forty six or 53"),
            (142, "Not 61.28 but 57.86 dollars", "$57.86 or 61 dollars and 28 cents"),
            (176, "WN-2439 is wrong. Use WN-2493.", "WN-2493 is not correct."),
            (78, "You didn't want tartan trim.", "You want neither brass buttons nor tartan trim."),
            (118, "不是下午四点二十七分，而是15:42。", "15:42 或下午4点27分"),
            (188, "笛森ではなく羽根坂さんです。", "羽根坂か笛森です。"),
            (209, "No era a las 19:32 sino a las 20:16.", "A las 20:16 o a las 7:32 de la tarde."),
            (9, "Valmousseux, pas Rochebrin.", "Rochebrin ou Valmousseux ?"),
            (206, "Nicht Malwene, sondern Fennrik.", "Fennrik oder Malwene."),
            (143, "쑥라테가 아니라 유자에이드야.", "유자에이드랑 쑥라테야."),
            (161, "Não é 128 cm, é 157 cm.", "157 ou 128"),
            (49, "È Nerivo, non è Fosella.", "Nerivo e Fosella."),
            (42, "Не в 14:26, а в 17:49.", "В 17:49 или в 14:26."),
            (32, "رندوشة وليست نوميلة.", "رندوشة أو نوميلة"),
        ]
        for i, yes, no in examples:
            row = ROWS[i-1]
            with self.subTest(i=i):
                self.assertTrue(is_right(row, yes), yes)
                self.assertFalse(is_right(row, no), no)

    def test_count_vocabulary(self):
        names = ('zero one two three four five six seven eight nine ten eleven twelve '
                 'thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty')
        for i, word in enumerate(names.split()):
            row = dict(kind='count', language='en', answers=[str(i)], wrong=[])
            self.assertTrue(is_right(row, f'You packed {word} parcels.'))
            self.assertFalse(is_right(row, f'{word} hundred parcels'))

    def test_number_boundaries(self):
        for row in ROWS:
            v = row['answers'][0]
            for m in re.finditer(r'\d+', v):
                for i in m.span():
                    longer = v[:i] + '8' + v[i:]
                    self.assertFalse(is_right(row, longer), (row['id'], longer))

    def test_clock_and_calendar(self):
        import datetime
        for row in ROWS:
            value = row['answers'][0]
            if row['kind'] == 'time':
                h, m = map(int, value.split(':'))
                period = ['a.m.', 'p.m.']
                prefix = f'{h%12 or 12}:{m:02} '
                self.assertTrue(is_right(row, prefix + period[h>=12]))
                self.assertFalse(is_right(row, prefix + period[h<12]))
            if row['kind'] == 'date':
                day = datetime.date(*map(int, re.findall(r'\d+', value)))
                for fmt in ('%d/%m/%Y', '%m/%d/%Y', '%Y-%m-%d', '%d.%m.%Y'):
                    self.assertTrue(is_right(row, day.strftime(fmt)))
                self.assertFalse(is_right(row, str(day + datetime.timedelta(days=1))))
