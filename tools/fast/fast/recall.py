"""Fixed conversations and two batches of English recall questions."""
import json
import random
from functools import cache
from pathlib import Path

NAMES = "names", "names2"
CHATS = "facts", *NAMES
PER_FRAME = 40
PEOPLE = """
Aveline Marisol Tavish Signe Roisin Iskander Nerissa Ione Kenji Yara Amadou Nisha Fatima Matías Dariusz Chiara Soraya
Pavel Yasmin Aoife Eleni Santiago Arjun Efe Farah Leila Natsuki Amina Anwar Mikhail Inés Thandi Linnea Minh Dmitri
Svetlana Zeynep Jisoo Kwame Pilar Thiago Satoshi Noura Priya László Safiya Bao Haruto Malika Rafael
""".split()
PLACES = """
Brno Turku Kaunas Graz Girona Lecce Mostar Nairobi Dakar Jaipur Cusco Halifax Bergen Delft Hanoi Kyoto Mendoza
Kigali Turin Bremen Tallinn Porto Busan Tangier Malmö Lusaka Durban Uppsala Hobart Sendai Basel Curitiba Lille
Pune Muscat Cebu Accra Ghent Lahore İzmir Plovdiv Padua Cork Surabaya Leeds Granada Riga
""".split()
THINGS = """
compass lantern whistle notebook thimble kettle blanket telescope mirror violin bracelet scarf raincoat magnet
ladle helmet camera saucepan candle hammer basket shovel toothbrush cushion vase stapler drum flashlight trumpet
pillow backpack ribbon sweater clock spoon guitar comb towel ruler paintbrush wallet flute teapot wrench pencil
""".split()
SMALL = (
    "What is the opposite of cold?", "How many legs does an ant have?", "What comes after Tuesday?", "What is frozen water called?",
    "Name a bird that cannot fly.", "What shape is a stop sign?", "How many sides does a square have?", "What is the plural of leaf?",
    "Name a month with thirty days.", "Which animal says moo?", "What is the past tense of swim?", "Name a primary colour.",
    "Which is heavier, a gram or a kilogram?", "Name a reptile.", "What do bees make?", "What is a baby goat called?",
    "Which season follows spring?", "What is the capital of Italy?", "Name a planet with rings.", "What is the opposite of north?",
    "What is the plural of goose?", "Name a mammal that flies.", "What rhymes with stone?", "Name a sour fruit.",
    "What is half of ten?", "Which ocean is largest?", "How many weeks are in a fortnight?", "What is the opposite of smooth?",
    "Name a leafy vegetable.", "What is the past tense of eat?", "What colour is a ripe lemon?", "How many wheels does a tricycle have?",
    "Name a metal that rusts.", "Which star is nearest to Earth?", "What comes before September?", "What is a young sheep called?",
    "Name a synonym for silent.", "How many hours are in a day?", "What is the opposite of wide?", "What is the first letter of the alphabet?",
)
FRAMES = (
    ("my name", "person", "I go by {v}. {q}", "What name do I go by? Answer briefly."),
    ("driver", "person", "{v} will drive us home. {q}", "Who will drive us home?"),
    ("cover", "person", "While I'm away, {v} will cover my shift. {q}", "Give just the name of the person covering my shift."),
    ("teacher", "person", "{q} By the way, my tutor is called {v}.", "What is my tutor's name?"),
    ("home", "place", "I live in {v}. {q}", "Where do I live? Reply with just the city."),
    ("train", "place", "{q} I'm writing from a train bound for {v}.", "Where is my train heading?"),
    ("parcel", "thing", "Inside the parcel I found a {v} wrapped in paper. {q}", "What was wrapped in paper?"),
    ("gift", "thing", "{q} For my birthday I got a {v}.", "What gift did I receive?"),
    ("room", "room", "{q} I'm staying in room {v} tonight.", "Which room am I in? Reply with the number."),
    ("guests", "count", "I've set places for {v} guests. {q}", "How many guests have I set places for?"),
    ("alarm", "time", "My alarm is set for {v} tomorrow. {q}", "When will my alarm go off? Use the 24-hour clock."),
    ("ferry", "time", "{q} The last ferry leaves at {v}.", "When is the last ferry due to leave? Give the time only."),
    ("badge", "person", "{v} is the name on my badge. {q}", "What does my badge say?"),
    ("coach", "person", "After practice I spoke to my coach, {v}, about the race. {q}", "What is my coach called?"),
    ("baker", "person", "{q} The bread was baked by {v}.", "Who made the bread? Just the name."),
    ("guide", "person", "Our guide answers to {v}. {q}", "Can you recall the name of our guide?"),
    ("passport", "place", "{v} is where I was born. {q}", "Name my birthplace."),
    ("conference", "place", "For the conference in {v} I need to pack light. {q}", "Which city is hosting the conference?"),
    ("shelf", "thing", "{q} There's a {v} on my top shelf.", "Name the object on the top shelf."),
    ("lost", "thing", "I left my {v} on the bus. {q}", "What did I leave behind?"),
    ("locker", "room", "Locker {v} belongs to me. {q}", "What's my locker number?"),
    ("tickets", "count", "{q} So far we've sold {v} tickets.", "How many tickets have we sold? Give digits only."),
    ("bakery", "time", "At {v} the bakery opens its doors. {q}", "What time does the bakery open?"),
    ("meeting", "time", "{q} Let's meet at {v} by the fountain.", "When should we meet? Tell me the time."),
)
BATCH = len(FRAMES) // len(NAMES)


def names(name):
    rng = random.Random(20261229 + NAMES.index(name))
    start = NAMES.index(name) * BATCH
    values = {"person": PEOPLE, "place": PLACES, "thing": THINGS, "room": range(101, 1000), "count": range(12, 100),
              "time": [f"{h:02}:{m:02}" for h in range(24) for m in range(1, 60)]}
    for i, (frame, kind, first, last) in enumerate(FRAMES[start:start + BATCH]):
        choices = rng.sample(values[kind], PER_FRAME)
        for j, (value, small) in enumerate(zip(choices, rng.sample(SMALL, PER_FRAME), strict=True), 1):
            messages = [first.format(v=value, q=small), last]
            yield {"id": f"{name}-{i * PER_FRAME + j}", "frame": frame, "kind": kind, "language": "en",
                   "messages": messages, "answers": [str(value)], "wrong": []}


@cache
def chats(name):
    if name == "facts":
        lines = Path(__file__).with_name("facts.jsonl").read_text(encoding="utf-8").splitlines()
        return {row["id"]: row for row in map(json.loads, lines)}
    return {row["id"]: row for row in names(name)}


def chat_of(row):
    return chats(row["set"])[row["id"]]
