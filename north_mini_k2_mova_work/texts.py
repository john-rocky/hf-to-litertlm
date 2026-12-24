"""texts.py: the eight texts of the teacher-forced checks (written for this check), and their token ids, cut to one length."""
import os

from tokenizers import Tokenizer

TEXTS = [
    "What is the capital of France, and why did it become the capital? Paris is the capital of France. It grew from a small "
    "settlement on an island in the Seine, which the Romans called Lutetia. The river made trade easy, and the island was simple to "
    "defend. In the sixth century Clovis, the king of the Franks, chose the town as the seat of his kingdom. Later kings moved between "
    "several cities, but from the late tenth century the Capetian dynasty held its lands around Paris, so the city and the crown grew "
    "together. By the thirteenth century it had the largest market, the royal court, the main law court and a famous university. The "
    "government left the city more than once, for Versailles in 1682 and for Vichy in 1940, but each time it came back. Today the "
    "president, the parliament and most ministries work there, and about one sixth of the country's people live in the region around it.",
    "def merge_intervals(intervals):\n    \"\"\"Merge overlapping intervals.\n\n    >>> merge_intervals([[1, 3], [2, 6], [8, 10]])\n"
    "    [[1, 6], [8, 10]]\n    \"\"\"\n    if not intervals:\n        return []\n    intervals = sorted(intervals, key=lambda x: x[0])\n"
    "    merged = [list(intervals[0])]\n    for start, end in intervals[1:]:\n        last = merged[-1]\n        if start <= last[1]:\n"
    "            last[1] = max(last[1], end)\n        else:\n            merged.append([start, end])\n    return merged\n\n\n"
    "def test_merge_intervals():\n    assert merge_intervals([]) == []\n    assert merge_intervals([[1, 4], [4, 5]]) == [[1, 5]]\n"
    "    assert merge_intervals([[1, 4], [0, 2], [3, 5]]) == [[0, 5]]\n    assert merge_intervals([[5, 6], [1, 2]]) == [[1, 2], [5, 6]]\n\n\n"
    "if __name__ == \"__main__\":\n    test_merge_intervals()\n    print(\"all tests passed\")\n\n\nclass Stack:\n    def __init__(self):\n"
    "        self.items = []\n\n    def push(self, item):\n        self.items.append(item)\n\n    def pop(self):\n        return self.items.pop()\n",
    "Problem: A train leaves the station at 9:40 and arrives at 13:15. It travels at an average speed of 84 kilometres per hour. How far "
    "does it go?\n\nSolution: First find the length of the trip. From 9:40 to 13:40 is 4 hours, and 13:15 is 25 minutes earlier, so the trip "
    "takes 3 hours and 35 minutes. In hours this is 3 + 35/60 = 3 + 7/12 = 43/12. The distance is speed times time: 84 * 43 / 12 = 7 * 43 = "
    "301 kilometres.\n\nCheck: 84 kilometres per hour for 3 hours is 252 kilometres. For 35 minutes it is 84 * 35 / 60 = 49 kilometres. "
    "252 + 49 = 301, which agrees.\n\nAnswer: 301 km.\n\nProblem: The sum of three consecutive even numbers is 78. What are they?\n\n"
    "Solution: Let the middle number be n. The three numbers are n - 2, n and n + 2, and their sum is 3n. So 3n = 78 and n = 26. The numbers "
    "are 24, 26 and 28.\n\nCheck: 24 + 26 + 28 = 78.\n\nAnswer: 24, 26 and 28.",
    "日本の四季について説明します。春は三月から五月までで、桜の花が咲き、多くの人が公園で花見を楽しみます。夏は六月から八月までで、梅雨が終わると気温が"
    "三十度を超える日が続き、各地で花火大会や祭りが開かれます。秋は九月から十一月までで、山の木々が赤や黄色に色づき、米や果物の収穫の時期になります。冬は"
    "十二月から二月までで、日本海側では雪が多く降り、太平洋側では晴れて乾いた日が多くなります。季節ごとに食べ物や行事が変わるので、一年を通して違う楽しみ方が"
    "できます。例えば、正月には家族が集まって雑煮を食べ、節分には豆をまきます。五月には子どもの日があり、七月には七夕の短冊に願いごとを書きます。秋の夜には月を"
    "見ながら団子を食べる習慣もあります。",
    "The ribosome is the machine that builds proteins in every living cell. It has two parts, a small subunit that reads the messenger "
    "RNA and a large subunit that joins the amino acids. Transfer RNA molecules bring the amino acids one at a time. Each transfer RNA has "
    "an anticodon, three bases that pair with a codon on the message. When the pairing is right, the large subunit forms a peptide bond "
    "between the growing chain and the new amino acid. The ribosome then moves by one codon, the empty transfer RNA leaves, and the next one "
    "enters. In bacteria this happens about fifteen to twenty times a second. When the ribosome reaches a stop codon, no transfer RNA fits; "
    "instead a release factor enters and the finished chain is set free. Many antibiotics work because they bind to the bacterial ribosome "
    "and not to ours. Tetracycline, for example, blocks the site where the transfer RNA enters, and erythromycin blocks the tunnel through "
    "which the new chain leaves.",
    "{\n  \"name\": \"get_weather\",\n  \"description\": \"Returns the current weather for a city.\",\n  \"parameters\": {\n    \"type\": "
    "\"object\",\n    \"properties\": {\n      \"city\": {\"type\": \"string\", \"description\": \"The name of the city\"},\n      \"unit\": "
    "{\"type\": \"string\", \"enum\": [\"celsius\", \"fahrenheit\"]}\n    },\n    \"required\": [\"city\"]\n  }\n}\n\nThe user asks: \"Do I need an "
    "umbrella in Osaka today?\" The assistant should call the function get_weather with the argument city set to \"Osaka\". The function "
    "returns {\"temperature\": 18, \"condition\": \"light rain\", \"humidity\": 82}. Because the condition is light rain, the assistant answers: "
    "\"Yes, take an umbrella. It is 18 degrees in Osaka with light rain.\"\n\n| step | who | what |\n|---|---|---|\n| 1 | user | asks about the "
    "umbrella |\n| 2 | assistant | calls get_weather |\n| 3 | tool | returns light rain |\n| 4 | assistant | answers yes |\n",
    "The old lighthouse keeper climbed the stairs every evening at the same hour, whether or not a ship was expected. He carried a tin "
    "lamp, a cloth for the glass and a small notebook in which he wrote the direction of the wind. On the night of the storm he found the "
    "door at the top already open. Rain had come in and the floor was wet. A boy sat under the great lens with his knees pulled up to his "
    "chin. \"I saw the light go out,\" the boy said, \"so I came to see if you were ill.\" The keeper looked at the lens and then at the boy. "
    "The light had not gone out for thirty years. He lit the lamp, wiped the glass and sat down on the step. \"What did you see from the "
    "shore?\" he asked. \"Nothing,\" said the boy. \"That is why I ran.\" They listened to the sea for a long time. Near midnight a horn "
    "sounded, once and then twice, much closer to the rocks than any ship should be.",
    "Question: Which is larger, 9.11 or 9.9? Let me think about this step by step. Both numbers have the same whole part, which is 9. So I "
    "need to compare the parts after the decimal point. The first number has 0.11 and the second has 0.9. If I write both with two decimal "
    "places, 0.9 becomes 0.90. Now 0.90 is larger than 0.11, because 90 hundredths is more than 11 hundredths. A common mistake is to read "
    "the digits after the point as whole numbers and to say that 11 is larger than 9. That would be right for version numbers or for "
    "chapter numbers, but not for decimal numbers. So 9.9 is larger than 9.11, and the difference is 0.79.\n\nQuestion: How many times does "
    "the letter r appear in the word strawberry? Let me spell it: s, t, r, a, w, b, e, r, r, y. The letter r is at positions 3, 8 and 9. So it "
    "appears three times.\n\nQuestion: If all roses are flowers and some flowers fade quickly, do all roses fade quickly? No.",
]


def token_ids(folder, length, bos):
    """[8][length] ids: bos + the text's ids, cut. Every text must be long enough."""
    tok = Tokenizer.from_file(os.path.join(folder, "tokenizer.json"))
    out = []
    for i, t in enumerate(TEXTS):
        ids = tok.encode(t, add_special_tokens=False).ids
        assert len(ids) >= length - 1, (i, len(ids))
        out.append([bos] + ids[:length - 1])
    return out
