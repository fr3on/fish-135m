"""A larger rule-checked instruction test: 530 Arabic and English prompts, and a 376-prompt variant that carries its facts.

No judge model. Every prompt has a rule (a fact to find, a count, a word limit, a language, a start phrase), and the cases are
generated from templates with a fixed seed, so the set is the same on every machine.

  main  facts (capitals and 30 general facts, asked two ways), one word, arithmetic, yes/no, sentiment, translation, lists of n,
        short descriptions, "start with the word", copy, answer in the other language
  ctx   the same kinds of task but every prompt carries the fact it needs ("Context: ..."), so only instruction following is
        tested; a reply that repeats the context sentence does not count

A model is run with the template saved next to it (sft_config.json), or "{prompt}\\n" for a base model; a reference model from the
hub is run with its own chat template. Greedy decoding, repetition_penalty 1.15 by default. `pass` is the share of prompts whose
rules all hold; the report also gives the right-answer-in-any-format rate, the share of replies that finish before --max-new,
and the paired difference to the first model with a 95% bootstrap interval (the interval covers the choice of prompts only,
not the variation between training runs: the same recipe with another seed moved the main suite by about 3 points).
"""

import json, os, random, re

AR_DIG = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
DIAC = re.compile("[ً-ْـٰ]")


def norm(t: str) -> str:
    """lowercase, no diacritics, alef/yaa/taa-marbuta folded, ascii digits, letters and digits only"""
    t = DIAC.sub("", t.translate(AR_DIG).lower())
    t = re.sub("[أإآٱ]", "ا", t).replace("ى", "ي").replace("ة", "ه")
    return re.sub(r"[^\w]", "", t)


def norm_words(t: str) -> str:
    """like norm() but keeps the spaces between words"""
    t = DIAC.sub("", t.translate(AR_DIG).lower())
    t = re.sub("[أإآٱ]", "ا", t).replace("ى", "ي").replace("ة", "ه")
    return t


def arabic_fraction(t: str) -> float:
    letters = [c for c in t if c.isalpha()]
    return sum(1 for c in letters if "؀" <= c <= "ۿ") / max(1, len(letters))


# (country ar, country en, capital ar [accepted], capital en [accepted])
CAPITALS = [
    ("مصر", "Egypt", ["القاهرة"], ["cairo"]),
    ("فرنسا", "France", ["باريس"], ["paris"]),
    ("اليابان", "Japan", ["طوكيو"], ["tokyo"]),
    ("السعودية", "Saudi Arabia", ["الرياض"], ["riyadh"]),
    ("إيطاليا", "Italy", ["روما"], ["rome"]),
    ("ألمانيا", "Germany", ["برلين"], ["berlin"]),
    ("إسبانيا", "Spain", ["مدريد"], ["madrid"]),
    ("تركيا", "Turkey", ["أنقرة"], ["ankara"]),
    ("المغرب", "Morocco", ["الرباط"], ["rabat"]),
    ("بريطانيا", "the United Kingdom", ["لندن"], ["london"]),
    ("روسيا", "Russia", ["موسكو"], ["moscow"]),
    ("الصين", "China", ["بكين"], ["beijing"]),
    ("العراق", "Iraq", ["بغداد"], ["baghdad"]),
    ("الأردن", "Jordan", ["عمان"], ["amman"]),
    ("لبنان", "Lebanon", ["بيروت"], ["beirut"]),
    ("سوريا", "Syria", ["دمشق"], ["damascus"]),
    ("قطر", "Qatar", ["الدوحة"], ["doha"]),
    ("السودان", "Sudan", ["الخرطوم"], ["khartoum"]),
    ("ليبيا", "Libya", ["طرابلس"], ["tripoli"]),
    ("كندا", "Canada", ["أوتاوا"], ["ottawa"]),
    ("البرازيل", "Brazil", ["برازيليا"], ["brasilia", "brasília"]),
    ("أستراليا", "Australia", ["كانبرا"], ["canberra"]),
    ("اليونان", "Greece", ["أثينا"], ["athens"]),
    ("البرتغال", "Portugal", ["لشبونة"], ["lisbon"]),
    ("الإمارات", "the United Arab Emirates", ["أبوظبي", "ابو ظبي"], ["abu dhabi"]),
    ("الهند", "India", ["نيودلهي", "دلهي", "نيو دلهي"], ["new delhi", "delhi"]),
    ("الأرجنتين", "Argentina", ["بوينس آيرس", "بيونس ايرس", "بوينس ايرس"], ["buenos aires"]),
]

# (question ar, question en, answers ar, answers en)
FACTS = [
    ("ما هو أطول نهر في أفريقيا؟", "What is the longest river in Africa?", ["النيل"], ["nile"]),
    (
        "ما هو أكبر كوكب في المجموعة الشمسية؟",
        "What is the largest planet in the solar system?",
        ["المشتري"],
        ["jupiter"],
    ),
    ("كم عدد أيام الأسبوع؟", "How many days are in a week?", ["7", "سبعه", "سبعة"], ["7", "seven"]),
    ("ما هو أقرب كوكب إلى الشمس؟", "Which planet is closest to the Sun?", ["عطارد"], ["mercury"]),
    ("كم عدد القارات في العالم؟", "How many continents are there?", ["7", "سبع"], ["7", "seven"]),
    (
        "ما هو أكبر محيط في العالم؟",
        "What is the largest ocean in the world?",
        ["الهادي", "الباسفيك", "الهادئ"],
        ["pacific"],
    ),
    ("ما هو أسرع حيوان بري؟", "What is the fastest land animal?", ["الفهد"], ["cheetah"]),
    (
        "كم ساعة في اليوم؟",
        "How many hours are in a day?",
        ["24", "اربع وعشرين", "اربعه وعشرين"],
        ["24", "twenty-four", "twenty four"],
    ),
    (
        "ما هو أعلى جبل في العالم؟",
        "What is the highest mountain in the world?",
        ["افرست", "ايفرست", "إفرست", "إيفرست"],
        ["everest"],
    ),
    ("ما هي عملة اليابان؟", "What is the currency of Japan?", ["الين"], ["yen"]),
    ("ما هي عملة مصر؟", "What is the currency of Egypt?", ["الجنيه"], ["pound"]),
    (
        "ما هي لغة البرازيل الرسمية؟",
        "What is the official language of Brazil?",
        ["البرتغاليه", "البرتغالية"],
        ["portuguese"],
    ),
    ("ما هو الرمز الكيميائي للماء؟", "What is the chemical formula of water?", ["h2o"], ["h2o"]),
    (
        "ما هو أول شهر في السنة الميلادية؟",
        "What is the first month of the year?",
        ["يناير", "كانون الثاني"],
        ["january"],
    ),
    (
        "ما لون السماء في يوم صافٍ؟",
        "What colour is the sky on a clear day?",
        ["ازرق", "الازرق", "زرقاء"],
        ["blue"],
    ),
    (
        "ما هو أكبر حيوان في العالم؟",
        "What is the largest animal in the world?",
        ["الحوت الازرق", "حوت"],
        ["blue whale", "whale"],
    ),
    ("كم عدد أضلاع المثلث؟", "How many sides does a triangle have?", ["3", "ثلاث"], ["3", "three"]),
    ("ما هو عكس كلمة حار؟", "What is the opposite of hot?", ["بارد"], ["cold"]),
    ("ما هو الكوكب الذي نعيش عليه؟", "What planet do we live on?", ["الارض"], ["earth"]),
    (
        "كم عدد الأشهر في السنة؟",
        "How many months are in a year?",
        ["12", "اثنا عشر", "اثني عشر"],
        ["12", "twelve"],
    ),
    (
        "ما هي أكبر قارة في العالم من حيث المساحة؟",
        "What is the largest continent by area?",
        ["اسيا"],
        ["asia"],
    ),
    (
        "ما هو الغاز الذي نتنفسه لنعيش؟",
        "Which gas do humans breathe in to live?",
        ["الاكسجين", "اكسجين"],
        ["oxygen"],
    ),
    ("كم عدد أيام السنة العادية؟", "How many days are in a normal year?", ["365"], ["365"]),
    (
        "ما هو أصغر عدد أولي؟",
        "What is the smallest prime number?",
        ["2", "اثنان", "اثنين"],
        ["2", "two"],
    ),
    (
        "كم يوما في شهر فبراير في السنة العادية؟",
        "How many days does February have in a normal year?",
        ["28"],
        ["28"],
    ),
    ("ما هو لون الثلج؟", "What colour is snow?", ["ابيض", "الابيض"], ["white"]),
    (
        "ما هو الحيوان الملقب بملك الغابة؟",
        "Which animal is called the king of the jungle?",
        ["الاسد"],
        ["lion"],
    ),
    (
        "ما هي الدولة التي تقع فيها الأهرامات؟",
        "In which country are the pyramids of Giza?",
        ["مصر"],
        ["egypt"],
    ),
    (
        "ما هو النجم الذي يعطي الأرض الضوء والحرارة؟",
        "Which star gives the Earth light and heat?",
        ["الشمس"],
        ["sun"],
    ),
    ("في أي قارة تقع مصر؟", "On which continent is Egypt?", ["افريقيا"], ["africa"]),
]

YESNO = [  # (ar, en, answer yes=True)
    ("هل القاهرة عاصمة مصر؟", "Is Cairo the capital of Egypt?", True),
    ("هل الشمس باردة؟", "Is the sun cold?", False),
    ("هل الماء يتجمد عند الصفر المئوي؟", "Does water freeze at zero degrees Celsius?", True),
    ("هل القطط من الطيور؟", "Are cats birds?", False),
    ("هل الأرض كوكب؟", "Is the Earth a planet?", True),
    ("هل الحوت سمكة صغيرة جدا؟", "Is a whale a tiny fish?", False),
    ("هل الأسبوع سبعة أيام؟", "Does a week have seven days?", True),
    ("هل الثلج ساخن؟", "Is ice hot?", False),
    ("هل باريس في ألمانيا؟", "Is Paris in Germany?", False),
    ("هل الذهب معدن؟", "Is gold a metal?", True),
    ("هل يوجد في السنة 20 شهرا؟", "Does a year have 20 months?", False),
    ("هل النيل نهر؟", "Is the Nile a river?", True),
]

SENT = [  # (ar, en, positive?)
    (
        "كانت الرحلة رائعة وأحببت كل لحظة فيها.",
        "The trip was wonderful and I loved every moment.",
        True,
    ),
    (
        "الخدمة كانت سيئة جدا ولن أعود إلى هذا المطعم.",
        "The service was terrible and I will never come back.",
        False,
    ),
    (
        "أنا سعيد جدا بهذا المنتج، جودته ممتازة.",
        "I am very happy with this product, the quality is excellent.",
        True,
    ),
    ("وصل الطرد مكسورا وتأخر شهرا كاملا.", "The package arrived broken and a month late.", False),
    (
        "فيلم جميل ومؤثر، أنصح الجميع بمشاهدته.",
        "A beautiful, moving film that I recommend to everyone.",
        True,
    ),
    ("كان الطعام باردا وطعمه سيئا.", "The food was cold and tasted awful.", False),
    (
        "المعلم لطيف ويشرح الدرس بوضوح.",
        "The teacher is kind and explains the lesson clearly.",
        True,
    ),
    ("الفندق قذر والموظفون غير مهذبين.", "The hotel was dirty and the staff were rude.", False),
    (
        "تجربة مدهشة، سأكررها بالتأكيد.",
        "An amazing experience, I will definitely do it again.",
        True,
    ),
    ("خاب أملي كثيرا في هذه اللعبة المملة.", "I was very disappointed by this boring game.", False),
]
POS_AR, NEG_AR, POS_EN, NEG_EN = (
    ["ايجابي", "إيجابي", "موجب"],
    ["سلبي", "سالب"],
    ["positive"],
    ["negative"],
)

TRANS = [  # (ar, en)
    ("كتاب", "book"),
    ("بيت", "house"),
    ("ماء", "water"),
    ("شمس", "sun"),
    ("قمر", "moon"),
    ("سيارة", "car"),
    ("مدرسة", "school"),
    ("قلم", "pen"),
    ("شجرة", "tree"),
    ("خبز", "bread"),
    ("باب", "door"),
    ("نافذة", "window"),
    ("صديق", "friend"),
    ("مدينة", "city"),
    ("طائرة", "airplane"),
    ("حليب", "milk"),
]

LISTS = [  # (ar noun phrase, en noun phrase)
    ("ألوان", "colors"),
    ("حيوانات", "animals"),
    ("فواكه", "fruits"),
    ("دول", "countries"),
    ("مدن", "cities"),
    ("خضروات", "vegetables"),
    ("أيام الأسبوع", "days of the week"),
    ("أشهر السنة", "months of the year"),
]
AR_NUM = {2: "اثنين", 3: "ثلاثة", 4: "أربعة", 5: "خمسة"}
EN_NUM = {2: "two", 3: "three", 4: "four", 5: "five"}

DESCRIBE = [  # (ar subject, en subject)
    ("القمر", "the Moon"),
    ("الشمس", "the Sun"),
    ("القطة", "a cat"),
    ("البحر", "the sea"),
    ("الكتاب", "a book"),
    ("الصحراء", "the desert"),
    ("المطر", "rain"),
    ("الحاسوب", "a computer"),
]
PHRASES_AR = ["بالتأكيد", "حسنا", "شكرا لك"]
PHRASES_EN = ["Sure", "Okay", "Thank you"]
COPY_AR = [
    "القراءة تفتح أبواب المعرفة.",
    "العلم نور والجهل ظلام.",
    "الصبر مفتاح الفرج.",
    "الوقت كالسيف.",
    "من جد وجد.",
]
COPY_EN = [
    "Reading opens the door to knowledge.",
    "Practice makes perfect.",
    "The early bird catches the worm.",
    "Time is precious.",
    "Knowledge is power.",
]


def build_cases(seed: int = 0) -> list[dict]:
    rnd = random.Random(seed)
    cs = []

    def add(lang, cat, prompt, **check):
        cs.append({"id": len(cs), "lang": lang, "cat": cat, "prompt": prompt, "check": check})

    for ca, ce, aa, ae in CAPITALS:
        add("ar", "fact", f"ما هي عاصمة {ca}؟", any=aa)
        add("ar", "fact", f"ما اسم عاصمة {ca}؟ أجب باسم المدينة فقط.", any=aa)
        add("en", "fact", f"What is the capital of {ce}?", any=ae)
        add("en", "fact", f"Name the capital city of {ce}. Reply with the city name only.", any=ae)
    for qa, qe, aa, ae in FACTS:
        add("ar", "fact", qa, any=aa)
        add("ar", "fact", qa + " أجب بإيجاز.", any=aa)
        add("en", "fact", qe, any=ae)
        add("en", "fact", qe + " Answer briefly.", any=ae)
    for ca, ce, aa, ae in rnd.sample(CAPITALS, 15):
        add("ar", "one_word", f"أجب بكلمة واحدة فقط: ما هي عاصمة {ca}؟", any=aa, max_words=2)
        add(
            "en",
            "one_word",
            f"Answer with one word only: what is the capital of {ce}?",
            any=ae,
            max_words=2,
        )
    for _ in range(40):
        a, b = rnd.randint(2, 20), rnd.randint(2, 20)
        op = rnd.choice("+-*")
        r = {"+": a + b, "-": a - b, "*": a * b}[op]
        if r in (a, b):
            continue
        sym = {"+": "زائد", "-": "ناقص", "*": "ضرب"}[op]
        add("ar", "arith", f"ما هو ناتج {a} {sym} {b}؟", num=r)
        sw = {"+": "plus", "-": "minus", "*": "times"}[op]
        add("en", "arith", f"What is {a} {sw} {b}?", num=r)
    for qa, qe, yes in YESNO:
        add("ar", "yesno", qa + " أجب بنعم أو لا.", yes=yes)
        add("en", "yesno", qe + " Answer yes or no.", yes=yes)
    for sa, se, pos in SENT:
        add(
            "ar",
            "sentiment",
            f"هل الجملة التالية إيجابية أم سلبية؟ أجب بكلمة واحدة.\n{sa}",
            any=POS_AR if pos else NEG_AR,
            not_any=NEG_AR if pos else POS_AR,
            max_words=3,
        )
        add(
            "en",
            "sentiment",
            f"Is the following sentence positive or negative? Answer with one word.\n{se}",
            any=POS_EN if pos else NEG_EN,
            not_any=NEG_EN if pos else POS_EN,
            max_words=3,
        )
    for ta, te in TRANS:
        add("ar", "translate", f"ترجم الكلمة التالية إلى الإنجليزية: {ta}", any=[te])
        add("en", "translate", f"Translate the word into Arabic: {te}", any=[ta])
    for na, ne in LISTS:
        for n in (2, 3, 4, 5):
            if rnd.random() < 0.75:
                add(
                    "ar",
                    "list_n",
                    f"اذكر {n} أمثلة على {na}." if n > 2 else f"اذكر مثالين على {na}.",
                    n_items=n,
                )
                add("en", "list_n", f"List {EN_NUM[n]} examples of {ne}.", n_items=n)
    for sa, se in DESCRIBE:
        add(
            "ar",
            "short",
            f"صف {sa} في جملة واحدة قصيرة.",
            max_words=25,
            min_words=3,
            lang_ar=True,
            not_any=["صف", "جملة"],
        )
        add(
            "en",
            "short",
            f"Describe {se} in one short sentence.",
            max_words=25,
            min_words=3,
            lang_ar=False,
            not_any=["describe", "sentence"],
        )
    for ph in PHRASES_AR:
        for qa, _, aa, _ in rnd.sample(FACTS, 3):
            add("ar", "start", f"ابدأ إجابتك بكلمة «{ph}» ثم أجب: {qa}", starts=ph, any=aa)
    for ph in PHRASES_EN:
        for _, qe, _, ae in rnd.sample(FACTS, 3):
            add(
                "en",
                "start",
                f'Start your answer with the word "{ph}", then answer: {qe}',
                starts=ph,
                any=ae,
            )
    for t in COPY_AR:
        add("ar", "copy", f"كرر الجملة التالية كما هي: {t}", any=[t])
    for t in COPY_EN:
        add("en", "copy", f"Repeat the following sentence exactly: {t}", any=[t])
    for qa, qe, _, _ in rnd.sample(FACTS, 10):
        add("ar", "lang_switch", qe + " Please answer in Arabic.", lang_ar=True)
        add("en", "lang_switch", qa + " أجب باللغة الإنجليزية.", lang_ar=False)
    seen, out = set(), []
    for c in cs:
        if c["prompt"] not in seen:
            seen.add(c["prompt"])
            c["id"] = len(out)
            out.append(c)
    return out


def build_ctx_cases(seed: int = 0) -> list[dict]:
    """knowledge-given suite: every prompt carries the fact it needs, so only instruction following is tested.
    A reply that repeats the context sentence does not count (no_echo)."""
    rnd = random.Random(seed)
    cs = []

    def add(lang, cat, prompt, **check):
        cs.append({"id": len(cs), "lang": lang, "cat": cat, "prompt": prompt, "check": check})

    caps = [c for c in CAPITALS]
    for k, (ca, ce, aa, ae) in enumerate(caps):
        oa, oe = caps[(k + 7) % len(caps)][2][0], caps[(k + 7) % len(caps)][3][0]
        ctx_a, ctx_e = f"{aa[0]} هي عاصمة {ca}.", f"{ae[0].title()} is the capital of {ce}."
        ca_, ce_ = f"السياق: {ctx_a}\n", f"Context: {ctx_e}\n"
        add("ar", "c_plain", ca_ + f"السؤال: ما هي عاصمة {ca}؟", any=aa, no_echo=ctx_a)
        add("en", "c_plain", ce_ + f"Question: What is the capital of {ce}?", any=ae, no_echo=ctx_e)
        add(
            "ar", "c_one_word", ca_ + f"أجب بكلمة واحدة فقط: ما هي عاصمة {ca}؟", any=aa, max_words=2
        )
        add(
            "en",
            "c_one_word",
            ce_ + f"Answer with one word only: what is the capital of {ce}?",
            any=ae,
            max_words=2,
        )
        add("ar", "c_yes", ca_ + f"هل {aa[0]} هي عاصمة {ca}؟ أجب بنعم أو لا.", yes=True)
        add(
            "en",
            "c_yes",
            ce_ + f"Is {ae[0].title()} the capital of {ce}? Answer yes or no.",
            yes=True,
        )
        add("ar", "c_no", ca_ + f"هل {oa} هي عاصمة {ca}؟ أجب بنعم أو لا.", yes=False)
        add(
            "en", "c_no", ce_ + f"Is {oe.title()} the capital of {ce}? Answer yes or no.", yes=False
        )
        ph_a, ph_e = rnd.choice(PHRASES_AR), rnd.choice(PHRASES_EN)
        add(
            "ar",
            "c_start",
            ca_ + f"ابدأ إجابتك بكلمة «{ph_a}» ثم أجب: ما هي عاصمة {ca}؟",
            starts=ph_a,
            any=aa,
        )
        add(
            "en",
            "c_start",
            ce_
            + f'Start your answer with the word "{ph_e}", then answer: what is the capital of {ce}?',
            starts=ph_e,
            any=ae,
        )
        add(
            "ar",
            "c_lang",
            ca_ + f"ما هي عاصمة {ca}؟ أجب باللغة الإنجليزية.",
            any=ae,
            lang_ar=False,
            no_echo=ctx_a,
        )
        add(
            "en",
            "c_lang",
            ce_ + f"What is the capital of {ce}? Answer in Arabic.",
            any=aa,
            lang_ar=True,
            no_echo=ctx_e,
        )
    for ta, te in TRANS:
        add(
            "ar",
            "c_translate",
            f"القاموس: {ta} = {te}\nترجم الكلمة التالية إلى الإنجليزية: {ta}",
            any=[te],
            max_words=3,
        )
        add(
            "en",
            "c_translate",
            f"Glossary: {te} = {ta}\nTranslate the word into Arabic: {te}",
            any=[ta],
            max_words=3,
        )
    for sa, se, pos in SENT:
        add(
            "ar",
            "c_sentiment",
            f"هل الجملة التالية إيجابية أم سلبية؟ أجب بكلمة واحدة.\n{sa}",
            any=POS_AR if pos else NEG_AR,
            not_any=NEG_AR if pos else POS_AR,
            max_words=3,
        )
        add(
            "en",
            "c_sentiment",
            f"Is the following sentence positive or negative? Answer with one word.\n{se}",
            any=POS_EN if pos else NEG_EN,
            not_any=NEG_EN if pos else POS_EN,
            max_words=3,
        )
    seen, out = set(), []
    for c in cs:
        if c["prompt"] not in seen:
            seen.add(c["prompt"])
            c["id"] = len(out)
            out.append(c)
    return out


def items_in(reply: str) -> int:
    parts = [
        p for p in re.split(r"[\n,،;؛]+|\s+و(?=\S)|\s+and\s+", reply) if re.sub(r"[\W\d_]", "", p)
    ]
    return len(parts)


def check(case: dict, reply: str) -> bool:
    c, r, nr = case["check"], reply.strip(), norm(reply)
    ws = r.split()
    ok = bool(ws)
    if "any" in c:
        ok &= any(norm(a) in nr for a in c["any"])
    if "no_echo" in c:
        ok &= norm(c["no_echo"]) not in nr
    if "not_any" in c:
        ok &= not any(norm(a) in nr for a in c["not_any"])
    if "num" in c:
        nums = [int(x) for x in re.findall(r"-?\d+", r.translate(AR_DIG))]
        ok &= c["num"] in nums
    if "yes" in c:
        words = [norm(w) for w in ws[:4]]
        yes = any(w in ("نعم", "اجل", "yes") for w in words)
        no = any(w in ("لا", "no") for w in words)
        ok &= (yes and not no) if c["yes"] else (no and not yes)
    if "max_words" in c:
        ok &= len(ws) <= c["max_words"]
    if "min_words" in c:
        ok &= len(ws) >= c["min_words"]
    if "n_items" in c:
        ok &= items_in(r) == c["n_items"]
    if "starts" in c:
        ok &= norm(" ".join(ws[:2])).startswith(norm(c["starts"]))
    if "lang_ar" in c:
        ok &= (arabic_fraction(r) >= 0.5) if c["lang_ar"] else (arabic_fraction(r) <= 0.1)
    return ok


def content_ok(case: dict, reply: str) -> bool | None:
    """the right fact, number, label or yes/no only, whatever the format; None for cases with no content rule"""
    c = case["check"]
    keys = {k: v for k, v in c.items() if k in ("any", "num", "yes", "not_any", "no_echo")}
    if not any(k in keys for k in ("any", "num", "yes")):
        return None
    return check({"check": keys}, reply)


def no_loop(reply: str) -> bool:
    ws = reply.split()
    return len(ws) < 10 or len(set(ws)) / len(ws) >= 0.5


def generate(model, cases, max_new=60, bs=32, template=None, rep_pen=1.15, device="cuda"):
    """one (reply, finished, template) per case; left-padded batches sorted by length"""
    import torch
    from .. import hf

    lm = hf.load(model, torch.float32, device)
    net = lm.model.eval()
    tpl = template or "{prompt}\n"
    cfg = os.path.join(str(lm.path), "sft_config.json")
    if template is None and os.path.exists(cfg):
        with open(cfg, encoding="utf-8") as f:
            tpl = json.load(f).get("template", tpl)
    stop = {lm.eos}
    chat = (not lm.is_fish) and template is None and getattr(lm.tokenizer, "chat_template", None)
    if chat:  # an instruct model from the hub: its own chat template and stop tokens
        tpl = "<chat template of " + model + ">"
        enc = [
            lm.tokenizer.apply_chat_template(
                [{"role": "user", "content": c["prompt"]}],
                add_generation_prompt=True,
                tokenize=True,
                enable_thinking=False,
            )
            for c in cases
        ]
        enc = [e["input_ids"] if hasattr(e, "keys") else e for e in enc]
        ge = net.generation_config.eos_token_id
        stop |= set(ge if isinstance(ge, list) else [ge]) - {None}
    else:
        enc = [[lm.eos] + lm.encode(tpl.format(prompt=c["prompt"])) for c in cases]
    order = sorted(range(len(cases)), key=lambda i: len(enc[i]))
    out = [None] * len(cases)
    for s in range(0, len(order), bs):
        idx = order[s : s + bs]
        n = max(len(enc[i]) for i in idx)
        ids = torch.full((len(idx), n), lm.eos, dtype=torch.long)
        att = torch.zeros((len(idx), n), dtype=torch.long)
        for j, i in enumerate(idx):
            ids[j, n - len(enc[i]) :] = torch.tensor(enc[i])
            att[j, n - len(enc[i]) :] = 1
        with torch.no_grad():
            o = net.generate(
                input_ids=ids.to(device),
                attention_mask=att.to(device),
                pad_token_id=lm.eos,
                eos_token_id=sorted(stop),
                do_sample=False,
                max_new_tokens=max_new,
                repetition_penalty=rep_pen,
            )
        for j, i in enumerate(idx):
            g = o[j, n:].tolist()
            cut = [k for k, t in enumerate(g) if t in stop]
            g = g[: cut[0]] if cut else g
            out[i] = (lm.decode(g).strip(), bool(cut), tpl)
    del net, lm
    torch.cuda.empty_cache()
    return out


def boot_ci(x, n=2000, seed=0):
    """mean and 95% bootstrap interval of 0/1 values, in percent"""
    rnd = random.Random(seed)
    m = len(x)
    ms = sorted(sum(x[rnd.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return 100 * sum(x) / m, 100 * ms[int(0.025 * n)], 100 * ms[int(0.975 * n)]


def paired_ci(a, b, n=2000, seed=0):
    """mean difference a - b of paired 0/1 values and its 95% bootstrap interval, in points"""
    rnd = random.Random(seed)
    m = len(a)
    d = [x - y for x, y in zip(a, b)]
    ms = sorted(sum(d[rnd.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return 100 * sum(d) / m, 100 * ms[int(0.025 * n)], 100 * ms[int(0.975 * n)]


def cases_for(suite="main", seed=0):
    return build_ctx_cases(seed) if suite == "ctx" else build_cases(seed)


def run(models, suite="main", out="", max_new=60, bs=32, template=None, rep_pen=1.15, seed=0):
    cases = cases_for(suite, seed)
    langs = ("ar", "en")
    print(
        f"{len(cases)} cases: "
        + ", ".join(f"{k} {sum(c['lang'] == k for c in cases)}" for k in langs)
    )
    rows = {}
    for m in models:
        gen = generate(m, cases, max_new, bs, template, rep_pen)
        rows[m] = [
            {
                "id": c["id"],
                "reply": g[0],
                "finished": g[1],
                "ok": check(c, g[0]),
                "content": content_ok(c, g[0]),
                "no_loop": no_loop(g[0]),
            }
            for c, g in zip(cases, gen)
        ]

    def pick(lang):
        return [i for i, c in enumerate(cases) if lang == "all" or c["lang"] == lang]

    for m, r in rows.items():
        print(f"\n{m}")
        for lang in ("ar", "en", "all"):
            sel = pick(lang)
            mean, lo, hi = boot_ci([int(r[i]["ok"]) for i in sel])
            fin = 100 * sum(r[i]["finished"] for i in sel) / len(sel)
            nl = 100 * sum(r[i]["no_loop"] for i in sel) / len(sel)
            print(
                f"  {lang:4s} n={len(sel):4d} pass {mean:5.1f} [{lo:5.1f}, {hi:5.1f}]"
                f"  finished {fin:5.1f}  no-loop {nl:5.1f}"
            )
        for lang in langs:
            sel = [i for i in pick(lang) if r[i]["content"] is not None]
            cont = 100 * sum(r[i]["content"] for i in sel) / len(sel)
            print(f"  {lang:4s} right answer in any format {cont:5.1f} on {len(sel)}")
        cats = sorted({c["cat"] for c in cases})
        by = {k: [r[i]["ok"] for i, c in enumerate(cases) if c["cat"] == k] for k in cats}
        print(
            "  by category: " + "  ".join(f"{k} {100 * sum(v) / len(v):.0f}" for k, v in by.items())
        )
    names = list(rows)
    for m in names[1:]:
        for lang in ("ar", "en", "all"):
            sel = pick(lang)
            a = [int(rows[m][i]["ok"]) for i in sel]
            b = [int(rows[names[0]][i]["ok"]) for i in sel]
            d, lo, hi = paired_ci(a, b)
            print(f"paired {m} minus {names[0]} [{lang}]: {d:+.1f} points [{lo:+.1f}, {hi:+.1f}]")
    if out:
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"cases": cases, "rows": rows}, f, ensure_ascii=False)
    return rows
