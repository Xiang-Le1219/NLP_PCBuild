"""Conservative, real-world English / Malay / Manglish PC request normalization.

Only a small, domain-specific vocabulary is fuzzy corrected. Prices, model IDs,
RAM capacities, user names and unknown terms are not guessed. All changes are
exposed to the user before build generation.
"""
from __future__ import annotations

import difflib
import re

# Spelling variations observed/plausible in short customer requests.
SPELLINGS = {
    "gamming": "gaming", "gamimg": "gaming", "gamin": "gaming", "gamng": "gaming",
    "gmaing": "gaming", "straming": "streaming", "stremaing": "streaming",
    "vidoe": "video", "vdeo": "video", "editting": "editing",
    "prgramming": "programming", "programing": "programming",
    "cording": "coding", "cooding": "coding", "stduy": "study",
    "comuter": "computer", "computr": "computer", "compter": "computer",
    "compuuter": "computer", "compuer": "computer", "pcbuild": "pc build",
    "budjet": "budget", "budegt": "budget", "bugdet": "budget",
    "bduget": "budget", "budgt": "budget", "bajet": "budget",
    "bajett": "budget", "bajett": "budget", "buget": "budget",
    "budjettt": "budget", "bjet": "budget", "bgt": "budget",
    "procesor": "processor", "proccessor": "processor", "processer": "processor",
    "prosesor": "processor", "prosesor": "processor", "ryzem": "ryzen",
    "rayzen": "ryzen", "ryzon": "ryzen", "intell": "intel", "inttel": "intel",
    "grahpics": "graphics", "grapics": "graphics", "grphics": "graphics",
    "gaphics": "graphics", "grafics": "graphics", "graphiccard": "graphics card",
    "nvdia": "nvidia", "nvida": "nvidia", "nivdia": "nvidia", "nvidai": "nvidia",
    "geforece": "geforce", "radeonn": "radeon",
    "moniter": "monitor", "montior": "monitor", "monotor": "monitor",
    "monitro": "monitor", "monitering": "monitoring", "monitr": "monitor",
    "keybord": "keyboard", "keybaord": "keyboard", "keybroad": "keyboard",
    "keybordd": "keyboard", "keyboad": "keyboard", "keybaordd": "keyboard",
    "wirless": "wireless", "wireles": "wireless", "wirelese": "wireless",
    "wirelss": "wireless", "wirreless": "wireless", "bluetooh": "bluetooth",
    "blutooth": "bluetooth", "blueooth": "bluetooth",
    "moues": "mouse", "mousse": "mouse", "mose": "mouse", "mous": "mouse",
    "motherbord": "motherboard", "mothboard": "motherboard",
    "motheboard": "motherboard", "motherbaord": "motherboard",
    "mainbaord": "mainboard", "moboard": "motherboard",
    "memmory": "memory", "memeory": "memory", "memeoryy": "memory",
    "raam": "ram", "ramm": "ram", "rams": "ram",
    "sssd": "ssd", "ssdd": "ssd", "sdd": "ssd", "ssdss": "ssd",
    "nvmee": "nvme", "nvem": "nvme", "nvmme": "nvme",
    "storag": "storage", "stoarge": "storage", "storge": "storage",
    "storeage": "storage", "storrage": "storage",
    "hardisk": "hard disk", "harddisc": "hard disk",
    "moduler": "modular", "tenkeyles": "tenkeyless",
    "coolling": "cooling", "coler": "cooler", "colourr": "colour",
    "whtie": "white", "blakc": "black", "balck": "black",
    "compatable": "compatible", "compatibile": "compatible",
    "power suply": "power supply", "psuu": "psu",
    "perfromance": "performance", "performace": "performance",
}

# Canonical phrases needed by the rule/structured attribute extractors.
# Scope aliases tightly; don't turn "4k monitor" into a monetary budget.
PHRASES = [
    (r"\bpapan\s+kekunci\b", "keyboard"),
    (r"\btetikus\b", "mouse"),
    (r"\bskrin\b", "monitor"),
    (r"\bkomputer\b", "computer"),
    (r"\bmemori\b", "memory"),
    (r"\b(?:utk|untk|untuk)\b", "for"),
    (r"\b(?:bawah|bwh|kurang\s+dari(?:pada)?)\b", "under"),
    (r"\b(?:lebih\s+kurang|lebih\s+kurang\s+dalam)\b", "around"),
    (r"\b(?:tak\s+payah|tak\s+perlu|tak\s+nak|x\s*nak|xnak)\b", "don't need"),
    (r"\b(?:jgn|jangan)\b", "don't"),
    (r"\b(?:nak|mahu|mau)\b", "want"),
    (r"\b(?:sekali|skali)\b", "also"),
    (r"\b(?:gb\s+of\s+ram)\b", "gb ram"),
    (r"\b(?:solid\s+state\s+disk)\b", "ssd"),
    (r"\b(?:solid\s+state\s+drive)\b", "ssd"),
    (r"\b(?:m\s*\.\s*2\s+nvme)\b", "nvme"),
    (r"\b(?:gigs?|gigabytes?)\b", "gb"),
    (r"\b(?:terabytes?|teras?)\b", "tb"),
    (r"\b(?:not\s+more\s+than|no\s+more\s+than)\b", "under"),
]

VOCAB = set(SPELLINGS.values()) | {
    "gaming", "streaming", "coding", "programming", "office", "editing",
    "computer", "keyboard", "monitor", "mouse", "budget", "bajet",
    "processor", "motherboard", "mainboard", "graphics", "geforce",
    "nvidia", "radeon", "ryzen", "intel", "storage", "memory", "wireless",
    "bluetooth", "cooler", "cooling", "modular", "tenkeyless",
    "performance", "compatible", "capacity", "mechanical", "refresh",
    "backlit", "white", "black", "colour", "display", "chassis",
    "workstation", "rendering", "ram", "ssd", "nvme",
}

# General-purpose English words near technical terms often look like typos;
# never silently rewrite them. Also protect brand/model specs separately.
PROTECT = {
    "wants", "want", "wanted", "working", "work", "worth", "wonder",
    "hello", "thanks", "please", "could", "would", "should", "some",
    "only", "year", "around", "about", "after", "before", "because",
    "rather", "really", "under", "with", "without", "from", "which",
    "there", "their", "these", "those", "right", "light", "also",
    "mainly", "little", "handle", "hundred", "thousand", "student",
    "school", "needed", "need", "actually", "already", "colourful",
    "maybe", "something", "anything", "everything", "latest", "price",
    "local", "locality", "game", "games", "steam", "store", "blackout",
}

TECH_CONTEXT = re.compile(
    r"\b(?:pc|cpu|gpu|ram|ssd|nvme|budget|bajet|rm\s?\d|ryzen|intel|gaming|game|"
    r"computer|monitor|keyboard|mouse|processor|storage|memory|grafik|"
    r"motherboard|video|graphics|build|laptop|setup|ddr[345]|rtx|gtx)\b",
    re.I,
)


def _distance(a: str, b: str, limit: int = 2) -> int:
    """Bounded edit distance, for protecting otherwise arbitrary words."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (ca != cb)))
        previous = current
        if min(current) > limit:
            return limit + 1
    return previous[-1]


def normalize(text: str):
    """Return (canonical string, human-readable change records)."""
    original = str(text or "")
    result = original.replace("’", "'").replace("×", "x")
    # Match product requirements regardless of omitted whitespace.
    result = re.sub(r"(?i)\b(ram|ssd|nvme|budget|bajet)(?=\d)", r"\1 ", result)
    result = re.sub(r"(?i)(?<=\d)(gb|tb)(?=(?:ram|ssd|nvme)\b)", r"\1 ", result)
    result = re.sub(r"(?i)\b(r\s*\.?\s*m\.?)(?=\s*\d)", "RM", result)
    # Common compact GPU/CPU product notation, e.g. RTX5070, Ryzen7.
    result = re.sub(r"(?i)\b(rtx|gtx|ryzen)(?=\d)", r"\1 ", result)
    # Don't fuzzy-correct quantities, technical IDs (RTX5070, 7800X3D, DDR5), or short words.
    context = bool(TECH_CONTEXT.search(result))

    for wrong, right in sorted(SPELLINGS.items(), key=lambda p: len(p[0]), reverse=True):
        result = re.sub(rf"(?i)\b{re.escape(wrong)}\b", right, result)

    if context:
        tokens = sorted(set(re.findall(r"[A-Za-z]{5,}", result)), key=len, reverse=True)
        for token in tokens:
            word = token.lower()
            if word in VOCAB or word in PROTECT:
                continue
            matches = difflib.get_close_matches(word, VOCAB, n=2, cutoff=0.87)
            if len(matches) != 1:
                continue  # ambiguous spelling; don't invent a requirement
            target = matches[0]
            if target in {"white", "black", "colour"}:
                continue  # false colours may impose strict catalogue filters
            if _distance(word, target) > (1 if len(word) <= 6 else 2):
                continue
            result = re.sub(rf"(?i)\b{re.escape(token)}\b", target, result)

    for pattern, replacement in PHRASES:
        result = re.sub(pattern, replacement, result, flags=re.I)
    # ``16GBRAM`` or ``1TBSSD`` are now readable by the capacity parser.
    result = re.sub(r"(?i)\b(\d+(?:\.\d+)?)\s*(gb|tb)\s*(ram|ssd|nvme)\b",
                    r"\1\2 \3", result)
    result = re.sub(r"\s{2,}", " ", result).strip()
    changes = ([{"original": original, "corrected": result}] if result != original else [])
    return result, changes
