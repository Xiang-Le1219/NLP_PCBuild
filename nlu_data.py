"""
nlu_data.py
===========
Natural-language understanding side of the PC Build Advisor.

* SCHEMA / canonical JSON format that OPT must produce
* Synthetic English / Malay / Manglish ("rojak") request generator
  - phrases starting with '*' are HELD OUT: they never appear in the
    training split and appear in ~50% of the test split, so the test
    set measures generalisation, not memorisation.
* Rule-based (regex / keyword) baseline extractor
* Prompt builders and evaluation metrics
"""
import json
import re
import random

KEYS = ["use_case", "budget", "currency", "cpu_brand", "gpu_brand",
        "ram_gb", "storage_gb", "extras", "compact"]

# ---------------------------------------------------------------- phrase banks
USE = {
    "gaming": [
        ("gaming", "en"), ("playing AAA games", "en"), ("esports", "en"),
        ("playing Valorant and CS2", "en"), ("*playing Cyberpunk and Elden Ring", "en"),
        ("main game", "ms"), ("game berat", "ms"), ("game online", "ms"),
        ("*main game FPS", "ms"), ("gaming lah", "mix"), ("play games one", "mix"),
        ("*game Dota", "mix")],
    "video_editing": [
        ("video editing", "en"), ("editing videos", "en"), ("3D rendering", "en"),
        ("content creation", "en"), ("*Premiere Pro and After Effects", "en"),
        ("edit video", "ms"), ("edit video YouTube", "ms"), ("*render video", "ms"),
        ("edit video lah", "mix"), ("do content creation", "mix"),
        ("*Davinci Resolve", "mix")],
    "office": [
        ("office work", "en"), ("Excel and Word", "en"), ("school assignments", "en"),
        ("*spreadsheets and emails", "en"), ("kerja pejabat", "ms"),
        ("buat assignment", "ms"), ("kerja office", "ms"), ("*kerja Excel", "ms"),
        ("office work only", "mix"), ("study one", "mix"), ("*do assignment", "mix")],
    "programming": [
        ("programming", "en"), ("coding", "en"), ("software development", "en"),
        ("*web development and Docker", "en"), ("buat coding", "ms"),
        ("develop aplikasi", "ms"), ("*program Python", "ms"),
        ("coding lah", "mix"), ("do programming", "mix"), ("*code Java", "mix")],
    "streaming": [
        ("streaming", "en"), ("live streaming on Twitch", "en"),
        ("game streaming", "en"), ("*streaming on YouTube", "en"),
        ("buat live stream", "ms"), ("streaming game", "ms"),
        ("*live stream TikTok", "ms"), ("stream game lah", "mix"),
        ("*stream Twitch", "mix")],
    "ai_ml": [
        ("machine learning", "en"), ("AI model training", "en"),
        ("deep learning", "en"), ("running local LLMs", "en"),
        ("*data science with PyTorch", "en"), ("belajar machine learning", "ms"),
        ("latih model AI", "ms"), ("*kerja deep learning", "ms"),
        ("do AI stuff", "mix"), ("run LLM", "mix"), ("*train neural network", "mix")],
    "general": [
        ("daily use", "en"), ("general use", "en"),
        ("browsing and watching Netflix", "en"), ("everyday tasks", "en"),
        ("*light everyday work", "en"), ("guna harian", "ms"), ("guna biasa", "ms"),
        ("tengok Netflix", "ms"), ("*guna rumah", "ms"), ("normal use only", "mix"),
        ("surf internet", "mix"), ("*basic use", "mix")],
}
OPEN = {
    "en": ["I want to build a PC for {u}.", "Can you recommend PC parts for {u}?",
           "Need a computer for {u}.", "Help me pick components for a {u} PC.",
           "*Looking to put together a desktop for {u}."],
    "ms": ["Saya nak build PC untuk {u}.", "Tolong cadangkan komponen komputer untuk {u}.",
           "Nak rakit PC untuk {u}.", "Boleh cadangkan PC untuk {u}?",
           "*Saya perlukan komputer baru untuk {u}."],
    "mix": ["Boss, I want build PC for {u} lah.", "Bro can recommend PC for {u} or not?",
            "Eh got any PC build for {u} ah?", "Wah need new PC for {u} la.",
            "*Hi ah, planning to build one PC for {u} leh."],
}
BUDGET = {
    ("MYR", "en"): ["My budget is RM{n}", "Budget RM{n}", "around RM{n}",
                    "under RM{n}", "*not more than RM{n}"],
    ("MYR", "ms"): ["bajet RM{n}", "bawah RM{n}", "dalam RM{n}",
                    "lebih kurang RM{n}", "*maksimum RM{n}", "bajet {n} ringgit"],
    ("MYR", "mix"): ["budget RM{n} only", "RM{n} can ah", "{n} ringgit la",
                     "budget {n} only", "*budget around RM{n} la"],
    ("USD", "en"): ["my budget is ${n}", "budget ${n}", "under ${n}",
                    "{n} USD", "*around {n} dollars"],
}
CPU = {"amd": ["AMD CPU", "Ryzen processor", "guna AMD", "*Ryzen only"],
       "intel": ["Intel CPU", "Intel Core processor", "guna Intel", "*Intel chip please"]}
GPU = {"nvidia": ["Nvidia GPU", "RTX card", "kad grafik Nvidia", "*NVIDIA graphics"],
       "amd": ["Radeon GPU", "AMD graphics card", "kad grafik Radeon", "*AMD GPU"],
       "intel": ["Intel Arc GPU", "Arc graphics"]}
BOTH = {("amd", "amd"): ["all AMD build", "semua AMD", "full AMD", "*AMD everything"],
        ("intel", "nvidia"): ["Intel and Nvidia combo", "Intel CPU with Nvidia card",
                              "*Intel + RTX"]}
RAM = ["{n}GB RAM", "RAM {n}GB", "{n} GB of memory", "ram {n}g", "*{n}gig memory"]
SSD = {500: ["500GB SSD", "storage 500GB", "SSD 500GB"],
       1000: ["1TB SSD", "storage 1TB", "SSD 1000GB", "*1 TB NVMe"],
       2000: ["2TB SSD", "2TB storage", "SSD 2000GB", "*2 TB NVMe"]}
EXTRA_WORDS = {"monitor": ["monitor", "monitor", "*display"],
               "keyboard": ["keyboard", "keyboard", "papan kekunci"],
               "mouse": ["mouse", "mouse", "tetikus"]}
EXTRA_JOIN = {"en": ["with {x}", "include {x}", "also need {x}"],
              "ms": ["dengan {x}", "nak {x} sekali"],
              "mix": ["{x} sekali", "{x} also can", "got {x} or not"]}
COMPACT = ["small form factor", "compact build", "mini ITX", "PC kecil",
           "small casing", "*as small as possible"]


def _pick(rng, items, mode, key=lambda x: x):
    """Train mode never sees '*' items; test mode sees them ~50% of the time."""
    star = [i for i in items if key(i).startswith("*")]
    normal = [i for i in items if not key(i).startswith("*")]
    if mode == "test" and star and rng.random() < 0.5:
        choice = rng.choice(star)
    else:
        choice = rng.choice(normal)
    return choice


def _clean(s):
    return s[1:] if s.startswith("*") else s


# ------------------------------------------------------------------ generator
def make_sample(rng, mode="train"):
    """Return (text, label_dict)."""
    lang = rng.choice(["en", "ms", "mix"], ) if False else rng.choice(["en", "ms", "mix"])
    uc = rng.choice(list(USE))
    uphrase, ulang = _pick(rng, USE[uc], mode, key=lambda t: t[0])
    uphrase = _clean(uphrase)
    opener = _clean(_pick(rng, OPEN[lang], mode)).format(u=uphrase)

    cur = "USD" if rng.random() < 0.15 else "MYR"
    if cur == "USD":
        n = rng.choice(range(500, 3501, 100))
        bl = "en"
    else:
        n = rng.choice(list(range(1500, 15001, 100)))
        bl = lang
    shown = str(n)
    r = rng.random()
    if n % 1000 == 0 and r < 0.35:
        shown = f"{n // 1000}k"
    elif n >= 1000 and r < 0.55:
        shown = f"{n:,}"
    elif cur == "MYR" and n % 500 == 0 and n >= 2000 and r < 0.75:
        shown = f"{n / 1000:g}k"
    if cur == "MYR" and bl != "en" and n % 1000 == 0 and rng.random() < 0.25:
        bphrase = rng.choice(["bajet {k} ribu", "dalam {k} ribu", "lebih kurang RM{k} ribu"]
                             ).format(k=n // 1000)
    else:
        bphrase = _clean(_pick(rng, BUDGET[(cur, bl)], mode)).format(n=shown)

    label = dict(use_case=uc, budget=n, currency=cur, cpu_brand="any",
                 gpu_brand="any", ram_gb=None, storage_gb=None, extras=[],
                 compact=False)
    clauses = [bphrase]

    if rng.random() < 0.40:
        t = rng.random()
        if t < 0.25:
            pair = rng.choice(list(BOTH))
            label["cpu_brand"], label["gpu_brand"] = pair
            clauses.append(_clean(_pick(rng, BOTH[pair], mode)))
        else:
            if rng.random() < 0.5:
                b = rng.choice(list(CPU))
                label["cpu_brand"] = b
                clauses.append(_clean(_pick(rng, CPU[b], mode)))
            if rng.random() < 0.7 or label["cpu_brand"] == "any":
                b = rng.choice(list(GPU))
                label["gpu_brand"] = b
                clauses.append(_clean(_pick(rng, GPU[b], mode)))
    if rng.random() < 0.35:
        g = rng.choice([8, 16, 32, 64])
        label["ram_gb"] = g
        clauses.append(_clean(_pick(rng, RAM, mode)).format(n=g))
    if rng.random() < 0.35:
        g = rng.choice([500, 1000, 2000])
        label["storage_gb"] = g
        clauses.append(_clean(_pick(rng, SSD[g], mode)))
    if rng.random() < 0.22:
        ex = [e for e in EXTRA_WORDS if rng.random() < 0.5] or [rng.choice(list(EXTRA_WORDS))]
        words = [_clean(_pick(rng, EXTRA_WORDS[e], mode)) for e in ex]
        label["extras"] = [e for e in EXTRA_WORDS if e in ex]
        x = ", ".join(words[:-1]) + (" and " if len(words) > 1 else "") + words[-1]
        clauses.append(_clean(rng.choice(EXTRA_JOIN[lang])).format(x=x))
    if rng.random() < 0.08:
        label["compact"] = True
        clauses.append(_clean(_pick(rng, COMPACT, mode)))

    rng.shuffle(clauses)
    tail = ""
    for i, c in enumerate(clauses):
        tail += ("" if i == 0 else rng.choice([", ", ". ", " and ", "; "])) + c
    text = opener + " " + tail.strip() + rng.choice([".", "", "!", " thanks."])
    if rng.random() < 0.12:
        text = text.lower()
    return text, label


def build_dataset(n, seed=0, mode="train"):
    rng = random.Random(seed)
    out, seen = [], set()
    while len(out) < n:
        t, l = make_sample(rng, mode)
        if t in seen:
            continue
        seen.add(t)
        out.append((t, l))
    return out


# ------------------------------------------------------- JSON / prompt format
def to_json(label):
    """Canonical compact JSON with fixed key order."""
    return json.dumps({k: label[k] for k in KEYS}, separators=(",", ":"))


def normalise(d):
    """Make a parsed dict comparable to the gold label (fill + coerce)."""
    out = dict(use_case="general", budget=None, currency="MYR", cpu_brand="any",
               gpu_brand="any", ram_gb=None, storage_gb=None, extras=[],
               compact=False)
    if not isinstance(d, dict):
        return out
    for k in KEYS:
        if k in d:
            out[k] = d[k]
    try:
        out["budget"] = int(float(out["budget"])) if out["budget"] is not None else None
    except (TypeError, ValueError, OverflowError):
        out["budget"] = None
    for k in ("ram_gb", "storage_gb"):
        try:
            out[k] = int(float(out[k])) if out[k] is not None else None
        except (TypeError, ValueError, OverflowError):
            out[k] = None
    if not isinstance(out["extras"], list):
        out["extras"] = []
    out["extras"] = sorted(set(str(e) for e in out["extras"]) & {"monitor", "keyboard", "mouse"})
    for key, choices, default in [
        ("use_case", set(USE), "general"), ("currency", {"MYR", "USD"}, "MYR"),
        ("cpu_brand", {"any", "intel", "amd"}, "any"),
        ("gpu_brand", {"any", "nvidia", "amd", "intel"}, "any")]:
        val = out[key]
        out[key] = val if isinstance(val, str) and val in choices else default
    for key in ("budget", "ram_gb", "storage_gb"):
        if out[key] is not None and out[key] <= 0:
            out[key] = None
    out["compact"] = out["compact"] is True or str(out["compact"]).lower() == "true"
    return out


def parse_model_output(text):
    """Extract the first JSON object from generated text. None if invalid."""
    text = text.strip()
    start = text.find("{")
    if start < 0:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


EXTRACT_HEAD = ("Extract the PC requirements from the customer message as JSON.\n"
                "Keys: use_case, budget, currency, cpu_brand, gpu_brand, ram_gb, "
                "storage_gb, extras, compact.\n"
                "IMPORTANT BUDGET RULES: Copy a budget only when the message explicitly states one. "
                "Interpret shorthand such as '5k', 'RM5k', or 'around 5k' as 5000. "
                "If no budget is explicitly stated, return budget: null. "
                "Never invent a budget or copy a numeric value from the examples.\n")


def extract_prompt(text):
    return f"{EXTRACT_HEAD}Message: {text}\nJSON:"

# The bundled LoRA adapter was trained on this shorter instruction in the
# previously supplied OPT-125M notebook. Preserve it for true adapter inference.
EXTRACT_HEAD_TRAINING = ("Extract the PC requirements from the customer message as JSON.\n"
                         "Keys: use_case, budget, currency, cpu_brand, gpu_brand, ram_gb, "
                         "storage_gb, extras, compact.\n")


def extract_prompt_training(text):
    return f"{EXTRACT_HEAD_TRAINING}Message: {text}\nJSON:"


def few_shot_prompt(text, shots):
    body = "".join(f"Message: {t}\nJSON: {to_json(l)}\n\n" for t, l in shots)
    return f"{EXTRACT_HEAD}\n{body}Message: {text}\nJSON:"


def explain_prompt(facts):
    return f"Recommended PC build:\n{facts}\nExplain why this build suits the customer:"


# ----------------------------------------------------------- rule baseline
_UC_RULES = [
    ("ai_ml", r"machine learning|deep learning|\bai\b|\bllm|neural|pytorch|data science|latih model|train(?:ing)? (?:a )?model|stable diffusion|local llama"),
    ("streaming", r"live[ -]?stream|streaming|\bstream\b|twitch|obs studio|siaran langsung"),
    ("video_editing", r"edit(?:ing)? (?:a )?video|video edit|render(?:ing)?|premiere|davinci|content creat|after effects|\bblender\b|photoshop|potong video|buat video|3d model"),
    ("programming", r"coding|devops|software dev|vscode|vs code|\bcode\b|programming|\bprogram\b|develop(?:er|ment)?|docker|web dev|software engineer|buat website|bina app|java|python projects"),
    ("gaming", r"gaming|gamer|genshin|apex legends|league of legends|lol(?: game)?|\bgame\b|\bgames\b|main game|\bmain\s+\b(?:valorant|pubg|dota|roblox)\b|play(?:ing)? (?:pc )?games?|esports|valorant|cs2|dota|fps|cyberpunk|fortnite|minecraft|pubg|roblox|elden ring|gta(?:\s*[v56])?"),
    ("office", r"office|kerja|work from home|wfh|schoolwork|excel|word|assignment|spreadsheet|pejabat|belajar|study|studying|studywork|student|school|homework|kelas online|zoom class|kerja pejabat|tugasan|microsoft 365"),
    ("general", r"daily|general|netflix|everyday|harian|biasa|browsing|surf|basic|rumah|youtube|tengok movie|watch(?:ing)? movies"),
]


def extract_budget_amount(text, default_currency="MYR"):
    """Conservative budget parser for Malaysian English, Malay and Manglish.

    Explicit money notation and budget phrases take precedence. Bare numbers
    only count in a PC/build context and must be plausible total budgets; GPU
    model numbers, RAM capacities and 4K screen resolutions are not budgets.
    """
    t = str(text or "").lower().replace("’", "'")
    number = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
    suffix = r"(?:k|thousand|ribu|grand)?"
    amount = rf"(?P<number>{number})\s*(?P<unit>k|thousand|ribu|grand)?(?![a-z])"
    patterns = [
        # Explicit currency should win even if another amount appears earlier.
        rf"\b(?P<currency>rm|myr|usd)\s*(?P<number>{number})\s*(?P<unit>k|thousand|ribu|grand)?(?![a-z])",
        rf"\$(?P<number>{number})\s*(?P<unit>k|thousand|ribu|grand)?(?![a-z])",
        rf"(?P<number>{number})\s*(?P<unit>k|thousand|ribu|grand)?\s*(?P<currency>ringgit|myr|usd|rm|dollars?)\b",
        # Explicit budget cue. Keep context tightly bounded to avoid taking
        # quantities from phrases such as 'budget for 16GB RAM'.
        rf"\b(?:budget|bajet|around|about|abt|roughly|approximately|approx|under|below|maximum|max|up to|not more than|not exceeding|spend|spending|within|price limit|spending limit|less than|at most|limit|can afford|can spend|below budget|sekitar)\b"
        rf"(?:\s+(?:is|of|about|around|at|only|up to|in|roughly|just|below|under))?\s*(?P<currency>rm|myr|usd)?\s*{amount}",
        rf"{amount}\s*(?:myr|rm)?\s*(?:budget|bajet|maximum|max|limit)\b",
        # 'PC for RM3000' or 'build pc 5k' / 'pc 2.5k'.
        rf"\b(?:pc|computer|build|setup|rig|tower)\b(?:\s+(?:for|at|around|about|of|under|below|cost|price))?\s*(?P<currency>rm|myr|usd)?\s*{amount}",
    ]
    for pat in patterns:
        for m in re.finditer(pat, t, re.I):
            groups = m.groupdict()
            try:
                value = float(groups["number"].replace(",", ""))
            except (TypeError, ValueError):
                continue
            unit = (groups.get("unit") or "").lower()
            if unit in {"k", "thousand", "ribu", "grand"}:
                value *= 1000
            amount_value = int(round(value))
            if not (100 <= amount_value <= 200000):
                continue  # avoid 4K resolution, RAM capacity, implausible budgets
            # Reject 'pc 4060' when plainly referring to an RTX product and
            # reject a model/spec accidentally caught after 'pc'.
            tail = t[m.end():m.end() + 24]
            # 'PC for 4K monitor' denotes a display resolution, not RM4000.
            if (re.match(r"(?:pc|computer|build|setup|rig|tower)\b", m.group(0))
                    and re.match(r"\s*(?:monitor|display|screen|resolution)\b", tail)):
                continue
            if re.match(r"\s*(?:gb|tb|mhz|hz|w|watts|ddr[345])\b", tail):
                continue
            cur = (groups.get("currency") or default_currency).upper()
            if cur in {"RM", "RINGGIT"}:
                cur = "MYR"
            elif cur in {"DOLLAR", "DOLLARS", "$"}:
                cur = "USD"
            if cur not in {"MYR", "USD"}:
                cur = default_currency
            return amount_value, cur
    # A trailing 2.5k / 3k amount is common in conversational PC requests
    # even without the word 'budget'. Exclude monitor resolutions.
    if re.search(r"\b(?:pc|computer|build|setup|rig|desktop|tower)\b", t):
        for m in re.finditer(r"\b(\d+(?:\.\d+)?)\s*(k|ribu|grand|thousand)\b", t):
            adjacent = t[max(0, m.start()-11):m.end()+13]
            if re.search(r"\b(?:monitor|display|screen|resolution|4k video|uhd)\b", adjacent):
                continue
            value = int(round(float(m.group(1)) * 1000))
            if 500 <= value <= 200000:
                return value, default_currency
    return None


def has_budget_mention(text):
    """True only when the message contains a budget-like cue plus an amount.

    Used as a cautious fallback for a fine-tuned extractor if a user's amount
    wording is unusual and the deterministic parser cannot normalize it.
    """
    text = str(text or "").lower()
    amount = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*(?:k|thousand|ribu)?"
    patterns = [
        rf"\b(?:budget|bajet|around|about|abt|roughly|approximately|approx|under|below|maximum|max|up to|not more than|not exceeding|spend|spending|within|price limit|spending limit|less than|at most|limit|can afford|can spend|below budget)\b.{{0,35}}?{amount}",
        rf"\b(?:rm|myr|usd)\s*{amount}",
        rf"\$\s*{amount}",
        rf"{amount}\s*(?:ringgit|myr|usd|dollars?)\b",
        rf"{amount}\s*(?:budget|bajet|maximum|max|limit)\b",
    ]
    return any(re.search(pattern, text, flags=re.I) for pattern in patterns)


def extract_memory_storage(text):
    """Identify explicit RAM and storage capacities without crossing components.

    Supports 16GB RAM, RAM 16, RAM at least 16GB, 2x8 RAM, SSD 512,
    512 NVMe, 1 TB storage and similar everyday forms. Does not guess
    unlabeled capacities, or equate '1k SSD' (ambiguous) with 1TB.
    """
    t = str(text or "").lower()
    gig = r"(?:gb|g|gig|gigs|gigabyte|gigabytes)"
    diskunit = r"(?:tb|gb|g|t)"
    ramname = r"(?:ram|system memory|memory)"
    diskname = r"(?:ssd|nvme|storage|solid state drive|hard drive|hard disk|disk space)"

    def _ram_number(value):
        try:
            x = int(value)
            return x if 4 <= x <= 1024 else None
        except (TypeError, ValueError):
            return None

    # Compare module matches in order; '2x8 RAM' and 'RAM 2x8' are both 16GB.
    ram = None
    module_patterns = [
        rf"\b([124])\s*x\s*(\d{{1,3}})\s*(?:{gig}\s*)?{ramname}\b",
        rf"\b{ramname}\s*(?:[:=]|of|at least|minimum|min|with|need|want|size|capacity)?\s*([124])\s*x\s*(\d{{1,3}})\s*(?:{gig})?\b",
    ]
    for pat in module_patterns:
        m = re.search(pat, t)
        if m:
            ram = _ram_number(int(m.group(1)) * int(m.group(2)))
            if ram:
                break

    if ram is None:
        # A label followed by its own quantity wins over numbers for a nearby
        # SSD, e.g. 'SSD 512GB RAM:32GB'. Don't consume unrelated tokens.
        prefixes = r"(?:[:=\-]|size|capacity|of|min(?:imum)?|at\s+least|at\s+min(?:imum)?|around|about|want|need|is|with|please|roughly)?"
        ram_patterns = [
            rf"\b{ramname}\s*[:=]\s*(\d{{1,3}})\s*{gig}\b",
            rf"\b(\d{{1,3}})\s*{gig}\s*(?:of\s+)?(?:ddr[345](?:[- ]?\d{{4,5}})?\s*)?{ramname}\b",
            r"\b(8|16|24|32|48|64|96|128)\s+(?:ram|system memory)\b",
            rf"\b(\d{{1,3}})\s*{gig}\s*ddr[345]\b",
            rf"\b{ramname}\s*{prefixes}\s*(\d{{1,3}})\s*{gig}\b",
            rf"\b{ramname}\s*{prefixes}\s*(8|16|24|32|48|64|96|128)\b(?!\s*(?:tb|gb)\s*(?:ssd|storage))",
        ]
        for pat in ram_patterns:
            m = re.search(pat, t)
            if m:
                ram = _ram_number(m.group(1))
                if ram:
                    break

    storage = None
    prefixes = r"(?:capacity|size|of|at\s+least|minimum|min|with|around|about|[:=\-])?"
    disk_patterns = [
        rf"\b{diskname}\s*{prefixes}\s*(\d+(?:\.\d+)?)\s*({diskunit})\b",
        rf"\b(\d+(?:\.\d+)?)\s*({diskunit})\s*(?:of\s+)?{diskname}\b",
        rf"\b(\d+(?:\.\d+)?)\s*({diskunit})\s*(?:disk space|drive space|disk drive)\b",
    ]
    # Explicit capacities with units take priority over bare labelled numbers.
    for pat_index, pat in enumerate(disk_patterns):
        for m in re.finditer(pat, t):
            # 'RAM 32GB SSD' must not turn into SSD=32GB.
            left = t[max(0, m.start()-24):m.start()]

            right = t[m.end():m.end()+16]

            value, unit = float(m.group(1)), m.group(2)
            calculated = int(round(value * (1000 if unit in {"tb", "t"} else 1)))
            if 64 <= calculated <= 100000:
                storage = calculated
                break
        if storage is not None:
            break

    if storage is None:
        # Bare quantities are accepted ONLY when directly tied to a storage
        # label and match common commercial capacity markings.
        for pat in [rf"\b{diskname}\s*(?:[:=\-]|size|capacity|of|at\s+least|minimum|min)?\s*(128|240|250|256|480|500|512|960|1000|1024|2000|2048|4000|4096|8000)\b",
                    rf"\b(128|240|250|256|480|500|512|960|1000|1024|2000|2048|4000|4096|8000)\s*{diskname}\b"]:
            m = re.search(pat, t)
            if m:
                storage = int(m.group(1))
                break
    return ram, storage


def rule_extract(text):
    """Keyword / regex baseline (no learning)."""
    t = text.lower()
    out = dict(use_case="general", budget=None, currency="MYR", cpu_brand="any",
               gpu_brand="any", ram_gb=None, storage_gb=None, extras=[], compact=False)
    for uc, pat in _UC_RULES:
        if re.search(pat, t):
            out["use_case"] = uc
            break
    budget_info = extract_budget_amount(t)
    if budget_info is not None:
        out["budget"], out["currency"] = budget_info
    if re.search(r"all amd|semua amd|full amd|amd everything", t):
        out["cpu_brand"] = out["gpu_brand"] = "amd"
    elif re.search(r"intel and nvidia|intel cpu with nvidia|intel \+ rtx", t):
        out["cpu_brand"], out["gpu_brand"] = "intel", "nvidia"
    else:
        if re.search(r"ryzen|amd cpu|guna amd|\br[3579]\s*\d{4,5}\b", t):
            out["cpu_brand"] = "amd"
        elif re.search(r"intel (cpu|core|chip)|guna intel|prefer intel|\bcore\s*i[3579]\b|\bi[3579][\- ]?\d{4,5}\b", t):
            out["cpu_brand"] = "intel"
        if re.search(r"nvidia|rtx|geforce", t):
            out["gpu_brand"] = "nvidia"
        elif re.search(r"radeon|amd graphics|amd gpu", t):
            out["gpu_brand"] = "amd"
        elif re.search(r"arc", t):
            out["gpu_brand"] = "intel"
    # 'no Nvidia' must never become a positive Nvidia preference.
    if re.search(r"\b(?:no|not|without|avoid|exclude|don't\s+(?:want|need))\s+(?:an?\s+)?(?:nvidia|geforce|rtx|radeon|amd\s+gpu|intel\s+arc)\b", t):
        out["gpu_brand"] = "any"
    if re.search(r"\b(?:no|not|without|avoid|exclude|don't\s+(?:want|need))\s+(?:an?\s+)?(?:intel|ryzen|amd\s+cpu)\b", t):
        out["cpu_brand"] = "any"
    out["ram_gb"], out["storage_gb"] = extract_memory_storage(t)
    # Determine which peripherals the customer wants *included* in the build.
    # Negated groups stop at a clause boundary (but / however / punctuation),
    # so 'no mouse but add a monitor' keeps the monitor.
    peripherals = {"monitor": r"\b(?:monitor|display|screen)\b",
                   "keyboard": r"\b(?:keyboard|papan kekunci)\b",
                   "mouse": r"\b(?:mouse|tetikus)\b"}
    negation = (r"(?:don't\s+need|dont\s+need|do\s+not\s+need|without|no|"
                r"already\s+have|have\s+my\s+own|exclude|skip|not|"
                r"tak\s+nak|tak\s+perlu|jangan|not\s+include|don't\s+include)")
    per = r"(?:monitor|display|screen|keyboard|papan kekunci|mouse|tetikus)"
    modifiers = (r"(?:(?:a|an|the|my|any|extra|wireless|wired|rgb|gaming|"
                 r"mechanical|black|white|new|old|big|small|high\s+refresh|"
                 r"\d{2}(?:-?inch)?|inch)\s+){0,3}")
    list_group = (rf"{modifiers}{per}"
                  rf"(?:\s*(?:,|and|or|&|dan|/)\s*{modifiers}{per})*")
    negatives = set()
    for match in re.finditer(rf"\b{negation}\s+{list_group}", t):
        segment = match.group(0)
        for key, pat in peripherals.items():
            if re.search(pat, segment):
                negatives.add(key)
    for key, pat in peripherals.items():
        # A clear positive confirmation takes priority over a comma-delimited
        # negation list: 'no monitor, keyboard yes'.
        positively_confirmed = bool(re.search(rf"{pat}\s+(?:yes|included)\b", t))
        if re.search(pat, t) and (key not in negatives or positively_confirmed):
            out["extras"].append(key)
    # Wide scope: these phrases explicitly exclude every peripheral.
    if re.search(r"\b(?:only\s+(?:pc\s+)?tower|just\s+(?:pc\s+)?tower|"
                 r"just\s+the\s+system\s+unit|pc\s+only|no\s+peripherals?|"
                 r"without\s+peripherals?|don't\s+need\s+peripherals?)\b", t):
        out["extras"] = []
    out["compact"] = bool(re.search(r"small form|compact|mini[ -]?itx|pc kecil|small casing|as small|sff|mini pc", t))
    return out


# ------------------------------------------------------------------ metrics
def evaluate(preds, golds):
    """preds: list of dict|None (None = invalid JSON). golds: label dicts."""
    n = len(golds)
    if n == 0 or len(preds) != n:
        raise ValueError("Predictions and gold labels must have equal nonzero length")
    valid = sum(p is not None for p in preds)
    field_ok = {k: 0 for k in KEYS}
    exact = 0
    for p, g in zip(preds, golds):
        pn, gn = normalise(p), normalise(g)
        ok_all = p is not None
        for k in KEYS:
            ok = (pn[k] == gn[k]) and p is not None
            field_ok[k] += ok
            ok_all &= ok
        exact += ok_all
    res = {"json_valid_%": 100 * valid / n, "exact_match_%": 100 * exact / n}
    for k in KEYS:
        res[f"{k}_%"] = 100 * field_ok[k] / n
    res["mean_field_acc_%"] = sum(100 * field_ok[k] / n for k in KEYS) / len(KEYS)
    return res


# ------------------------------------------------------------------ OOD set
def _L(uc, budget, cur="MYR", cpu="any", gpu="any", ram=None, ssd=None,
       extras=(), compact=False):
    return dict(use_case=uc, budget=budget, currency=cur, cpu_brand=cpu,
                gpu_brand=gpu, ram_gb=ram, storage_gb=ssd,
                extras=sorted(extras), compact=compact)


# Hand-written, natural-sounding requests that do NOT come from the generator
# templates. Used to measure out-of-distribution robustness.
OOD_SET = [
    ("my son wants a pc to play fortnite and minecraft, we can spend about rm3500", _L("gaming", 3500)),
    ("Looking for a workstation for Blender and Unreal Engine, 12k ringgit max, nvidia please", _L("video_editing", 12000, gpu="nvidia")),
    ("recommend me a build for my office staff, excel and chrome only, rm 2000", _L("office", 2000)),
    ("I'd like to train small neural nets at home, budget 1800 usd, prefer nvidia", _L("ai_ml", 1800, "USD", gpu="nvidia")),
    ("boss, rm5000 got any good gaming pc? intel cpu and 32gb ram", _L("gaming", 5000, cpu="intel", ram=32)),
    ("pc untuk edit video tiktok, bajet 4 ribu", _L("video_editing", 4000)),
    ("nak buat live stream dan main game, budget rm 6,500, nak monitor sekali", _L("streaming", 6500, extras=["monitor"])),
    ("Can I get a decent PC for web dev around $1,200? AMD CPU please", _L("programming", 1200, "USD", cpu="amd")),
    ("budget RM 3k, just for browsing youtube and zoom meetings", _L("general", 3000)),
    ("Need something small, mini itx, for gaming. rm4500.", _L("gaming", 4500, compact=True)),
    ("pls recommend pc 2tb ssd 64gb ram for data science, rm 14000", _L("ai_ml", 14000, ram=64, ssd=2000)),
    ("I have 8k to spend. want to edit 4k videos with keyboard and mouse included.", _L("video_editing", 8000, extras=["keyboard", "mouse"])),
    ("sis nak PC untuk kerja akaun, tak payah mahal, rm1800", _L("office", 1800)),
    ("gaming pc rm 2.5k, amd gpu", _L("gaming", 2500, gpu="amd")),
    ("Radeon only and ryzen, for playing Call of Duty, RM 6000", _L("gaming", 6000, cpu="amd", gpu="amd")),
    ("Trying to spec a PC to run Llama locally, 3000 USD, 64GB of RAM", _L("ai_ml", 3000, "USD", ram=64)),
    ("student pc for assignments and Zoom classes, RM 2200", _L("office", 2200)),
    ("wah my budget only 1.5k ah, can build gaming pc or not", _L("gaming", 1500)),
    ("twitch streamer here, need a build, ten thousand ringgit, 1tb ssd", _L("streaming", 10000, ssd=1000)),
    ("Recommend a PC for coding and docker containers, 16GB RAM enough, RM4000", _L("programming", 4000, ram=16)),
    ("build for editing youtube vids, budget about 5000 myr, nvidia gpu", _L("video_editing", 5000, gpu="nvidia")),
    ("cheap pc for my mom to watch netflix and facebook, below rm 1800", _L("general", 1800)),
    ("I want a high-end gaming rig, money is no object, about RM 20000", _L("gaming", 20000)),
    ("Budget: 4,500 ringgit. Use: coding. Intel CPU + RTX 4060", _L("programming", 4500, cpu="intel", gpu="nvidia")),
    ("pc game sekitar rm4k, ram 16gb, ssd 1tb", _L("gaming", 4000, ram=16, ssd=1000)),
    ("need pc for rendering in 3ds max and v-ray, budget USD 2200", _L("video_editing", 2200, "USD")),
    ("just a basic desktop for the shop counter, rm1600", _L("office", 1600)),
    ("I stream on Twitch daily, 9000 MYR, with monitor keyboard and mouse", _L("streaming", 9000, extras=["monitor", "keyboard", "mouse"])),
    ("Intel Arc GPU build for esports, 3000 ringgit", _L("gaming", 3000, gpu="intel")),
    ("Fine-tune LLMs at home, RM 15000, Nvidia only", _L("ai_ml", 15000, gpu="nvidia")),
    ("Can you suggest a quiet PC for general use? budget $900", _L("general", 900, "USD")),
    ("mak nak PC untuk tengok drama dan video call, bajet rm2k", _L("general", 2000)),
    ("program in C++ and run virtual machines, 32GB RAM, rm 5500", _L("programming", 5500, ram=32)),
    ("1TB SSD for office use, rm2300", _L("office", 2300, ssd=1000)),
    ("Gaming PC under 3k with Nvidia", _L("gaming", 3000, gpu="nvidia")),
    ("I'm into esports (Valorant), need a small PC, compact, budget RM 3500, ryzen", _L("gaming", 3500, cpu="amd", compact=True)),
    ("Computer for gaming and I also need a monitor, RM 6500", _L("gaming", 6500, extras=["monitor"])),
]
