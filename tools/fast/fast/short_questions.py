"""Short calculations that the original answers itself while a rounded file learns from it. Small models lose short exact answers first, and longer
text says little about them. None of these is a calculation that `ask` counts, because a file must not have seen its questions."""
import random

from .questions import _sums

WORDS = (
    "{}?", "How much is {}?", "{} =", "Please compute {}.", "Give the result of {}.", "Quick check: {}. Just the number.",
    "Work out {} and give me just the result.", "I have a quick one for you: {}. Only the answer, please.",
    "Tell me {} in as few words as you can.", "Can you do {} for me? One number, nothing else.",
)  # fmt: skip
NAMES = "Alma Bjorn Celeste Dmitri Esra Farid Gwen Hiro Ines Jonas Kamala Lars Miriam Nils Odette Pavel Quinn Rania Sven Tamsin Ulrich Vera Wanda Xavier Yara Zeno".split()
TOWNS = "Aarhus Bergamo Cusco Dakar Eger Fukuoka Ghent Hobart Izmir Jaipur Kaunas Lviv Malaga Nantes Oulu Perth Quito Riga Split Turku Utrecht Varna Wroclaw Xalapa Zagreb".split()
THINGS = "green kettle|brass compass|red umbrella|wooden flute|silver scooter|blue notebook|old accordion|yellow kayak|striped blanket|glass teapot".split("|")
ASIDES = (("What is a synonym for happy?", "Joyful."), ("Name a fruit that is red.", "A strawberry."), ("What does a barometer measure?", "Air pressure."),
          ("Give me a rhyme for moon.", "Spoon."), ("How many legs does a spider have?", "Eight."), ("What is the capital of Norway?", "Oslo."))  # fmt: skip
TOLD = (  # what is said first, and what is asked for later
    ("Hello, {name} here.", "Which name did I give you? One word."),
    ("People call me {name}, and I live in {town}.", "Where do I live? Just the town."),
    ("I left my {thing} in {town}.", "What did I leave there? Only the thing."),
    ("The code for the shed is {number}.", "What was the code? Digits only."),
    ("My sister {name} moves to {town} next month.", "Who is moving? Just the name."),
    ("Our meeting point is {town} station, platform {small}.", "Which platform? Number only."),
    ("Please remember that my {thing} cost {number} euros.", "How much did it cost? Just the amount."),
    ("I am allergic to peanuts, and my neighbour {name} has a cat.", "What am I allergic to? One word."),
)
RANGES = (("+", 11, 89, 11, 89), ("+", 101, 899, 101, 899), ("+", 101, 899, 101, 899), ("-", 31, 599, 11, 599), ("times", 12, 640, 3, 12))
LENGTH = 48  # tokens of a question and its reply, about


def counted():
    """The pairs of numbers that `ask` asks for."""
    return {tuple(sorted(int(x) for x in text.split() if x.isdigit())) for text, _ in _sums()}


def told(count, seed=1230):
    """So many conversations of two turns: something is told first and asked for later. The same list each time."""
    draw, found = random.Random(seed), []
    for i in range(count):
        first, later = TOLD[i % len(TOLD)]
        aside, reply = draw.choice(ASIDES)
        number = draw.randint(120, 9870)
        first = first.format(name=draw.choice(NAMES), town=draw.choice(TOWNS), thing=draw.choice(THINGS), number=number, small=number % 17 + 1)
        found.append([{"role": "user", "content": f"{first} {aside}"}, {"role": "assistant", "content": reply}, {"role": "user", "content": later}])
    return found


def made(count, seed=1229):
    """So many questions, each with another pair of numbers. The same list each time."""
    draw, used, found = random.Random(seed), counted(), []
    while len(found) < count:
        op, low, high, least, most = RANGES[len(found) % len(RANGES)]
        a = draw.randint(low, high)
        b = draw.randint(least, min(most, a - 10) if op == "-" else most)
        if (pair := tuple(sorted((a, b)))) not in used:
            used.add(pair)
            found.append(draw.choice(WORDS).format(f"{a} {op} {b}"))
    return found
