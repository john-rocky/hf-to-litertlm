"""Calibration and held-out prompts for dynamic int8 sensitivity."""

NEW_TOKENS = 48

ARITHMETIC = (
    ("18 + 37", 55), ("46 + 29", 75), ("57 + 34", 91), ("68 + 47", 115),
    ("25 + 76", 101), ("62 - 28", 34), ("81 - 36", 45), ("73 - 49", 24),
    ("90 - 57", 33), ("26 - 41", -15),
)
FACTS = (
    "What is the largest planet in our solar system?",
    "Which ocean lies between Africa and Australia?",
    "What is the capital of Canada?",
    "What is the chemical symbol for gold?",
    "How many sides does a hexagon have?",
    "Which planet is closest to the Sun?",
    "What is the main gas in Earth's atmosphere?",
    "What is the standard freezing point of water in degrees Celsius?",
    "Which instrument measures atmospheric pressure?",
    "Who wrote The Hobbit?",
)
INSTRUCTIONS = (
    "Put these words in alphabetical order: pear, apple, plum.",
    "Reply with only the word cedar in uppercase.",
    "Reverse the order of these words: blue green red.",
    "Replace each letter a with o in the word banana. Output only the result.",
    "Copy this exactly, including the punctuation: Elm-7!",
    "Give the next two numbers in this sequence: 3, 6, 9, 12.",
    "Write the initials of Ada Grace Lee without spaces.",
    "Remove the middle word from this phrase: little silver bell.",
    "List only the even numbers from 5, 8, 11, 14, 19.",
    "Write the word river three times separated by commas.",
)
REWRITES = (
    "Rewrite in past tense: The birds fly over the lake.",
    "Rewrite in active voice: The cake was baked by Jo.",
    "Rewrite as a question: The train stops here.",
    "Rewrite in the plural: The child is holding a red kite.",
    "Rewrite without a contraction: She won't arrive before noon.",
    "Rewrite in the first person: Maya is ready to leave.",
    "Rewrite more politely: Send me the file now.",
    "Rewrite in simpler English: The meeting was postponed due to inclement weather.",
    "Rewrite as a negative sentence: We have enough chairs.",
    "Rewrite in the future tense: They walk home after school.",
)


def prompt_specs():
    groups = {
        "arithmetic": [(f"What is {expr}? Reply with just the integer.", n) for expr, n in ARITHMETIC],
        "fact": [(q + " Answer briefly.", None) for q in FACTS],
        "instruction": [(q, None) for q in INSTRUCTIONS],
        "rewrite": [(q, None) for q in REWRITES],
    }
    return [
        dict(label=f"{kind}-{i:02d}", kind=kind, prompt=question, expected=expected)
        for kind, group in groups.items()
        for i, (question, expected) in enumerate(group, 1)
    ]
