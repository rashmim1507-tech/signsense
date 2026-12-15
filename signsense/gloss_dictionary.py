"""Rule-based English -> ASL gloss translation.

This replaced the LLM translation layer during the hackathon: it is instant,
deterministic and never fails mid-demo. It applies a few simplified ASL
grammar rules (drop articles and "to be", move time words to the front and
wh-question words to the end), then maps each word to a known sign or falls
back to fingerspelling.
"""

from __future__ import annotations

import re

# gloss -> (emoji, how to make the sign). Descriptions are short memory aids,
# not a substitute for learning from Deaf signers.
SIGN_LEXICON: dict[str, tuple[str, str]] = {
    "HELLO": ("👋", "Flat hand at the forehead, move it outward like a salute."),
    "GOODBYE": ("👋", "Open hand, fold the fingers down and up a few times."),
    "THANK-YOU": ("🙏", "Fingertips of a flat hand at the chin, move forward and down."),
    "PLEASE": ("🙂", "Flat hand on the chest, rub in a circle."),
    "SORRY": ("😔", "A-hand (fist) on the chest, rub in a circle."),
    "YES": ("👍", "S-hand (fist) nods up and down like a head nodding."),
    "NO": ("✋", "Index and middle finger snap down onto the thumb."),
    "NOT": ("🚫", "Thumb of an A-hand under the chin, flick forward."),
    "ME": ("👆", "Point to your own chest."),
    "YOU": ("👉", "Point at the person you are talking to."),
    "MY": ("🫴", "Flat hand pressed on the chest."),
    "YOUR": ("🫲", "Flat palm pushed toward the other person."),
    "WE": ("👥", "Index finger touches one shoulder, then arcs to the other."),
    "HE-SHE": ("👉", "Point to the side, at the person being discussed."),
    "THEY": ("👉", "Point and sweep across several people to the side."),
    "NAME": ("✌️", "Two H-hands (two fingers flat); tap the top one on the other twice."),
    "WHAT": ("🤷", "Both palms up, shake slightly side to side."),
    "WHERE": ("☝️", "Index finger up, wag side to side."),
    "WHO": ("❓", "Index finger circles in front of the lips."),
    "WHY": ("🤔", "Touch the forehead, pull away into a Y-hand."),
    "HOW": ("🤲", "Knuckles of bent hands together, roll forward to palms up."),
    "WHEN": ("🕐", "One index finger circles, then lands on the other index tip."),
    "HELP": ("🤝", "A-hand (thumb up) on a flat palm; lift both together."),
    "WANT": ("🫳", "Claw hands, palms up, pull toward the body."),
    "NEED": ("☝️", "X-hand (bent index) bends down twice."),
    "LIKE": ("💗", "Thumb and middle finger at the chest, pull out and pinch."),
    "LOVE": ("❤️", "Cross both fists over the heart."),
    "I-LOVE-YOU": ("🤟", "Thumb, index and pinky extended, palm forward."),
    "KNOW": ("🧠", "Fingertips of a bent hand tap the forehead."),
    "UNDERSTAND": ("💡", "Fist near the forehead, flick the index finger up."),
    "LEARN": ("📖", "Pick up from the open palm and place at the forehead."),
    "SIGN": ("🤟", "Both index fingers circle alternately toward the body."),
    "GOOD": ("👌", "Flat hand from the chin moves down onto the other palm."),
    "BAD": ("👎", "Flat hand from the chin, flip down and away."),
    "FINE": ("🙂", "Open 5-hand, tap the thumb on the chest."),
    "HAPPY": ("😊", "Flat hand brushes up the chest twice."),
    "SAD": ("😢", "Open hands in front of the face, slide down."),
    "TIRED": ("😩", "Bent hands on the chest, roll down."),
    "SICK": ("🤒", "Middle fingers touch forehead and stomach."),
    "HUNGRY": ("🍽️", "C-hand at the chest moves down."),
    "EAT": ("🍎", "Flat-O hand taps the lips."),
    "DRINK": ("🥤", "C-hand tips toward the mouth like a cup."),
    "WATER": ("💧", "W-hand taps the chin."),
    "BATHROOM": ("🚻", "T-hand shakes side to side."),
    "HOME": ("🏠", "Flat-O hand touches the cheek near the mouth, then near the ear."),
    "SCHOOL": ("🏫", "Clap the top hand onto the lower palm twice."),
    "WORK": ("💼", "S-hand taps the back of the other S-hand twice."),
    "FRIEND": ("🧑‍🤝‍🧑", "Hook index fingers together, then swap."),
    "FAMILY": ("👨‍👩‍👧", "Two F-hands circle outward and meet."),
    "MOTHER": ("👩", "Thumb of an open 5-hand taps the chin."),
    "FATHER": ("👨", "Thumb of an open 5-hand taps the forehead."),
    "DEAF": ("🧏", "Index finger touches the ear, then the mouth."),
    "HEARING": ("👂", "Index finger circles forward in front of the mouth."),
    "DOCTOR": ("🩺", "M-hand taps the inside of the wrist."),
    "TODAY": ("📅", "Both Y-hands drop (NOW), then DAY sign."),
    "TOMORROW": ("➡️", "A-hand thumb at the cheek, arc forward."),
    "YESTERDAY": ("⬅️", "Y-hand at the cheek, arc backward toward the ear."),
    "NOW": ("⏱️", "Both bent/Y-hands drop down in front of the body."),
    "LATER": ("⏩", "L-hand on the palm, twist the index forward."),
    "TIME": ("⌚", "Tap the back of the wrist."),
    "MORNING": ("🌅", "Arm rises like the sun, other hand in the elbow crook."),
    "NIGHT": ("🌙", "Bent hand arcs down over the other wrist."),
    "GO": ("🚶", "Both index fingers point and arc forward."),
    "COME": ("🫴", "Both index fingers beckon toward the body."),
    "STOP": ("🛑", "Edge of a flat hand chops onto the other palm."),
    "WAIT": ("⏳", "Both open hands, palms up, wiggle the fingers."),
    "MORE": ("➕", "Flat-O hands tap fingertips together."),
    "AGAIN": ("🔁", "Bent hand arcs over and lands in the other palm."),
    "SLOW": ("🐢", "Slide one hand slowly up the back of the other."),
    "FAST": ("⚡", "Thumbs flick out of the index fingers quickly."),
    "MEET": ("🤝", "Two index fingers move together and touch."),
    "NICE": ("✨", "Flat hand slides across the other palm."),
    "HOUR": ("🕐", "Index finger circles around the other palm."),
    "PHONE": ("📱", "Y-hand at the ear."),
    "CALL": ("📞", "Y-hand at the ear, move outward."),
    "DAY": ("☀️", "Index arm arcs down across the body onto the other arm."),
    "OKAY": ("👌", "Fingerspell O-K."),
}

# Fingerspelling handshapes for the manual alphabet and digits.
LETTERS: dict[str, str] = {
    "A": "Fist, thumb resting along the side of the index finger.",
    "B": "Four fingers straight up together, thumb folded across the palm.",
    "C": "Curve the hand into a C shape.",
    "D": "Index up, other fingertips touch the thumb forming a circle.",
    "E": "Fingertips curled down onto the thumb tucked across the palm.",
    "F": "Index and thumb touch in a circle, other three fingers up.",
    "G": "Index and thumb point sideways, parallel.",
    "H": "Index and middle fingers point sideways together.",
    "I": "Pinky up, other fingers in a fist.",
    "J": "Pinky up and trace a J in the air.",
    "K": "Index and middle up in a V, thumb touching the middle finger.",
    "L": "Thumb and index make an L.",
    "M": "Thumb tucked under the first three fingers.",
    "N": "Thumb tucked under the first two fingers.",
    "O": "All fingertips touch the thumb in an O shape.",
    "P": "K handshape pointing down.",
    "Q": "G handshape pointing down.",
    "R": "Cross the index and middle fingers.",
    "S": "Fist with the thumb across the front of the fingers.",
    "T": "Thumb tucked between the index and middle fingers.",
    "U": "Index and middle fingers up, held together.",
    "V": "Index and middle fingers up, spread apart.",
    "W": "Index, middle and ring fingers up and spread.",
    "X": "Index finger bent like a hook.",
    "Y": "Thumb and pinky out, other fingers closed.",
    "Z": "Index finger traces a Z in the air.",
}
LETTERS.update({str(n): f"Show the number {n} on one hand." for n in range(10)})

STOPWORDS = {"a", "an", "the", "is", "are", "am", "was", "were", "be", "been", "being", "to", "of", "do", "does", "did"}
TIME_WORDS = {"TODAY", "TOMORROW", "YESTERDAY", "NOW", "LATER", "MORNING", "NIGHT"}
WH_WORDS = {"WHAT", "WHERE", "WHO", "WHY", "HOW", "WHEN"}

# Multi-word phrases are matched before single words.
PHRASES: dict[tuple[str, ...], list[str]] = {
    ("thank", "you"): ["THANK-YOU"],
    ("i", "love", "you"): ["I-LOVE-YOU"],
    ("good", "morning"): ["GOOD", "MORNING"],
    ("good", "night"): ["GOOD", "NIGHT"],
    ("see", "you", "later"): ["LATER"],
    ("nice", "to", "meet", "you"): ["NICE", "MEET", "YOU"],
    ("how", "are", "you"): ["HOW", "YOU"],
    ("excuse", "me"): ["SORRY"],
}

SYNONYMS: dict[str, str] = {
    "hi": "HELLO", "hey": "HELLO", "hello": "HELLO", "bye": "GOODBYE",
    "thanks": "THANK-YOU", "i": "ME", "me": "ME", "myself": "ME", "mine": "MY",
    "yours": "YOUR", "us": "WE", "our": "WE", "he": "HE-SHE", "she": "HE-SHE",
    "him": "HE-SHE", "her": "HE-SHE", "them": "THEY", "mom": "MOTHER", "mum": "MOTHER",
    "dad": "FATHER", "ok": "OKAY", "okay": "OKAY", "yeah": "YES", "yep": "YES",
    "nope": "NO", "dont": "NOT", "don't": "NOT", "can't": "NOT", "cannot": "NOT",
    "isn't": "NOT", "aren't": "NOT", "never": "NOT", "toilet": "BATHROOM",
    "restroom": "BATHROOM", "house": "HOME", "job": "WORK", "great": "GOOD",
    "well": "FINE", "quick": "FAST", "quickly": "FAST", "slowly": "SLOW",
    "telephone": "PHONE", "ate": "EAT", "went": "GO", "came": "COME", "knew": "KNOW",
    "learned": "LEARN", "learnt": "LEARN", "understood": "UNDERSTAND", "met": "MEET",
    "friends": "FRIEND", "signing": "SIGN", "signs": "SIGN",
}

_TOKEN = re.compile(r"[a-z0-9']+")


def _lemma(word: str) -> str | None:
    """Map an English word to a lexicon gloss, trying simple suffix stripping."""
    if word in SYNONYMS:
        return SYNONYMS[word]
    candidates = [word]
    for suffix, repl in (("ing", ""), ("ing", "e"), ("ed", ""), ("ed", "e"), ("es", ""), ("s", ""), ("'s", "")):
        if word.endswith(suffix) and len(word) - len(suffix) >= 2:
            candidates.append(word[: -len(suffix)] + repl)
    for c in candidates:
        if c.upper() in SIGN_LEXICON:
            return c.upper()
        if c in SYNONYMS:
            return SYNONYMS[c]
    return None


def english_to_gloss(text: str) -> list[str]:
    """Convert English text into a list of ASL gloss tokens, sentence by sentence.

    Unknown words are returned as fingerspelling tokens, e.g. "FS:JOHN".
    """
    gloss: list[str] = []
    for sentence in re.split(r"[.!?;]+", text):
        gloss.extend(_sentence_to_gloss(sentence))
    return gloss


def _sentence_to_gloss(sentence: str) -> list[str]:
    words = _TOKEN.findall(sentence.lower())
    gloss: list[str] = []
    i = 0
    while i < len(words):
        for phrase, signs in sorted(PHRASES.items(), key=lambda kv: -len(kv[0])):
            if tuple(words[i : i + len(phrase)]) == phrase:
                gloss.extend(signs)
                i += len(phrase)
                break
        else:
            word = words[i]
            i += 1
            if word in STOPWORDS:
                continue
            sign = _lemma(word)
            gloss.append(sign if sign else f"FS:{word.upper().replace(chr(39), '')}")

    # ASL tends to put time first and wh-question words at the end.
    times = [g for g in gloss if g in TIME_WORDS]
    whs = [g for g in gloss if g in WH_WORDS]
    rest = [g for g in gloss if g not in TIME_WORDS and g not in WH_WORDS]
    if whs and rest:
        return times + rest + whs
    return times + [g for g in gloss if g not in TIME_WORDS]


def render_tokens(gloss: list[str]) -> list[dict]:
    """Turn gloss tokens into display cards for the frontend."""
    tokens = []
    for g in gloss:
        if g.startswith("FS:") or g not in SIGN_LEXICON:
            word = g[3:] if g.startswith("FS:") else g.replace("-", "")
            letters = [{"letter": ch, "description": LETTERS[ch]} for ch in word if ch in LETTERS]
            if letters:
                tokens.append({"type": "fingerspell", "gloss": "-".join(word), "letters": letters})
        else:
            emoji, description = SIGN_LEXICON[g]
            tokens.append({"type": "sign", "gloss": g, "emoji": emoji, "description": description})
    return tokens


def display_gloss(gloss: list[str]) -> str:
    return " ".join(("fs-" + g[3:]) if g.startswith("FS:") else g for g in gloss)
