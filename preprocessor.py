"""
preprocessor.py: Regex Value Delexicalizer + FastText-style Character N-Gram,
Abbreviation-Aware Fuzzy Schema Linker, and Self-Contained Vocabulary.
Zero external tokenizer or ML dependencies (pure Python + numpy).
"""

import re
import json
from typing import Any, List, Tuple, Set, Dict, Union
import numpy as np


WORD_TO_NUM = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90
}

COMMON_ABBREVIATIONS = {
    "emp": "employees", "emps": "employees", "empl": "employees",
    "dpt": "departments", "dept": "departments", "depts": "departments",
    "slry": "salary", "salry": "salary", "sal": "salary",
    "studnt": "students", "studnts": "students", "stdnt": "students",
    "crdts": "credits", "tot_crdts": "tot_credits", "cred": "credits",
    "prdct": "products", "prdcts": "products", "prod": "products", "prods": "products",
    "prce": "price", "prc": "price",
    "stck": "stock_qty", "stock": "stock_qty", "stock_quantity": "stock_qty",
    "instrukter": "instructors", "instrukters": "instructors", "instr": "instructors",
    "acc": "accounts", "accs": "accounts", "acct": "accounts", "accts": "accounts",
    "blnc": "balance", "blnce": "balance", "bal": "balance",
    "doctr": "doctors", "doctrs": "doctors", "doc": "doctors", "docs": "doctors",
    "patnt": "patients", "patnts": "patients",
    "custmer": "customers", "custmers": "customers", "cust": "customers", "custs": "customers",
    "crdt_scr": "credit_score", "vids": "videos", "vid": "video",
    "ordr": "order", "ordrs": "orders",
    "tx": "transactions", "txn": "transactions", "txns": "transactions",
    "appt": "appointments", "appts": "appointments",
    "rx": "prescriptions",
    "nm": "name", "dsc": "desc", "asc": "asc",
    "qty": "quantity", "amt": "amount", "avg": "average",
    "bux": "dollars", "bucks": "dollars",
    "tckt": "tickets", "tckts": "tickets",
    "flt": "flights", "flts": "flights",
    "drvr": "drivers", "drvrs": "drivers",
    "mve": "movies", "mves": "movies",
    "usr": "users", "usrs": "users",
    "org": "organizations", "orgs": "organizations",
}

SCALE_MAP = {
    "k": 1_000,
    "thousand": 1_000,
    "m": 1_000_000,
    "million": 1_000_000,
    "b": 1_000_000_000,
    "billion": 1_000_000_000,
}

NATURAL_SYNONYM_STEMS = {
    "priciest": "price", "cheapest": "price", "cost": "price", "costs": "price", "costing": "price",
    "old": "age", "young": "age", "aged": "age", "youngest": "age", "oldest": "age",
    "stock": "stock_qty", "inventory": "stock_qty", "units": "stock_qty",
    "sold": "tickets_sold", "admissions": "tickets_sold", "payroll": "salary", "earn": "salary", "earns": "salary", "earning": "salary", "earnings": "salary",
    "grossing": "box_office", "box": "box_office",
    "staff": "employees", "workers": "employees", "clients": "customers",
    "films": "movies", "doctors": "doctors", "physicians": "doctors",
    "headquartered": "country", "based": "country",
}

_UNIT_PATTERNS = {
    "age": re.compile(r"\b(\d+)\s+years?\s+old\b|\baged?\s+(?:at\s+least|over|under|above|below|between)?\s*(\d+)\b", re.I),
    "star": re.compile(r"\b(\d+(?:\.\d+)?)\s*[\-\s]\s*stars?\b", re.I),
    "stock": re.compile(r"\b(\d+)\s+units?(?:\s+in\s+stock)?\b", re.I),
    "topk_super": re.compile(
        r"\b(one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+"
        r"(priciest|cheapest|youngest|oldest|highest|lowest|largest|smallest|longest|shortest|heaviest|lightest)\b",
        re.I,
    ),
}


def extract_numeric_unit_hints(text: str) -> Dict[str, Any]:
    """Extracts unit-tagged numeric cues ('40 years old', '5-star', '50 units in stock', 'two priciest')."""
    out: Dict[str, Any] = {"age_vals": set(), "star_vals": set(), "stock_vals": set(), "topk_word": None}
    for m in _UNIT_PATTERNS["age"].finditer(text or ""):
        v = m.group(1) or m.group(2)
        if v:
            out["age_vals"].add(int(v))
    for m in _UNIT_PATTERNS["star"].finditer(text or ""):
        try:
            fv = float(m.group(1))
            out["star_vals"].add(int(fv) if fv.is_integer() else fv)
        except Exception:
            pass
    for m in _UNIT_PATTERNS["stock"].finditer(text or ""):
        out["stock_vals"].add(int(m.group(1)))
    mk = _UNIT_PATTERNS["topk_super"].search(text or "")
    if mk:
        w = mk.group(1).lower()
        k_val = WORD_TO_NUM.get(w) if w in WORD_TO_NUM else (int(w) if w.isdigit() else None)
        if k_val:
            out["topk_word"] = (k_val, mk.group(2).lower())
    return out


MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8,
    "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12
}
_M_STR = "|".join(MONTHS.keys())
_DATE_P1 = re.compile(rf"\b({_M_STR})\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,)?\s+(\d{{4}})\b", re.IGNORECASE)
_DATE_P2 = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?(?:\s+of)?\s+({_M_STR})(?:,)?\s+(\d{{4}})\b", re.IGNORECASE)


def normalize_dates(text: str) -> str:
    """Normalizes natural language dates like 'October 15, 2023' or '15th Oct 2023' into ISO 'YYYY-MM-DD'."""
    def _r1(m: re.Match) -> str:
        mo = MONTHS[m.group(1).lower()]
        day = int(m.group(2))
        yr = int(m.group(3))
        return f"{yr:04d}-{mo:02d}-{day:02d}"

    def _r2(m: re.Match) -> str:
        day = int(m.group(1))
        mo = MONTHS[m.group(2).lower()]
        yr = int(m.group(3))
        return f"{yr:04d}-{mo:02d}-{day:02d}"

    text = _DATE_P1.sub(_r1, text)
    return _DATE_P2.sub(_r2, text)


def normalize_number_words(text: str) -> str:
    """Converts English number words, currency prefixes, commas, and metric abbreviations into digits."""
    text = normalize_dates(text)

    # Convert scientific notation like 1e5 -> 100000, 2.5e4 -> 25000
    def _expand_sci(m: re.Match) -> str:
        try:
            val = float(m.group(0))
            return str(int(val)) if val.is_integer() else str(val)
        except Exception:
            return m.group(0)

    text = re.sub(r"\b\d+(?:\.\d+)?[eE][+-]?\d+\b", _expand_sci, text)

    # Remove currency symbols before numbers: $50,000 -> 50000, $50k -> 50k
    text = re.sub(r"\$(\d)", r"\1", text)

    # Remove thousands-separator commas inside numbers: 1,000,000 -> 1000000, 50,000.50 -> 50000.50
    text = re.sub(r"\b(\d{1,3}(?:,\d{3})+)(?:\.(\d+))?\b", lambda m: m.group(1).replace(",", "") + (f".{m.group(2)}" if m.group(2) else ""), text)

    # Convert numeric + scale multipliers ('50k', '1 million', '30 million', '2.5b', '5 thousand')
    def _expand_metric(m: re.Match) -> str:
        val = float(m.group(1))
        suffix = m.group(2).lower()
        mult = SCALE_MAP.get(suffix, 1)
        res = val * mult
        return str(int(res)) if res.is_integer() else str(res)

    text = re.sub(r"\b(\d+(?:\.\d+)?)\s*(k|thousand|m|million|b|billion)\b", _expand_metric, text, flags=re.IGNORECASE)
    text = re.sub(
        r"\b(\d+(?:\.\d+)?)s\b",
        lambda m: f"{m.group(1)} seconds" if not re.fullmatch(r"(?:19|20)\d0", m.group(1)) else m.group(0),
        text,
    )

    # Convert compound/scaled word numbers like 'ninety thousand', 'two million', 'seventy-five thousand'
    single_word_nums = "|".join(WORD_TO_NUM.keys())
    scaled_word_pattern = re.compile(
        rf"\b({single_word_nums})(?:[\s\-]+(one|two|three|four|five|six|seven|eight|nine))?\s+(hundred|thousand|million|billion)\b",
        re.IGNORECASE,
    )

    def replace_compound(m: re.Match) -> str:
        base_1 = WORD_TO_NUM.get(m.group(1).lower(), 0)
        ones = WORD_TO_NUM.get(m.group(2).lower(), 0) if m.group(2) else 0
        base = base_1 + ones
        mult_w = m.group(3).lower()
        mult = 100 if mult_w == "hundred" else SCALE_MAP.get(mult_w, 1)
        return str(base * mult)

    text = scaled_word_pattern.sub(replace_compound, text)

    def replace_num(match: re.Match) -> str:
        prefix = match.group(1)
        word = match.group(2).lower()
        num = WORD_TO_NUM.get(word, word)
        return f"{prefix} {num}"

    # Convert "is zero" / "equals zero" explicitly and salary figure idioms ("six figures" -> 100000)
    text = re.sub(r"\b(is|equals?|equal to)\s+zero\b", r"\1 0", text, flags=re.IGNORECASE)
    text = re.sub(r"\bfive\s+figures\b", "10000", text, flags=re.IGNORECASE)
    text = re.sub(r"\bsix\s+figures\b", "100000", text, flags=re.IGNORECASE)
    text = re.sub(r"\bseven\s+figures\b", "1000000", text, flags=re.IGNORECASE)

    # Convert "<number-word> <superlative>" like "two priciest", "three cheapest", "four youngest" -> "2 priciest", ...
    text = re.sub(
        r"\b(one|two|three|four|five|six|seven|eight|nine|ten)\s+"
        r"(priciest|cheapest|youngest|oldest|highest|lowest|largest|smallest|longest|shortest|heaviest|lightest|top|best|worst|most\s+expensive|least\s+expensive)\b",
        lambda m: f"{WORD_TO_NUM[m.group(1).lower()]} {m.group(2)}",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(one|two|three|four|five|six|seven|eight|nine|ten)\s+"
        r"([a-zA-Z_]+\s+(?:with|who|whose|having|that)\s+(?:the\s+)?(?:most|least|highest|lowest|largest|smallest|best|worst|oldest|youngest|fastest|slowest|cheapest|priciest|longest|shortest|heaviest|lightest))\b",
        lambda m: f"{WORD_TO_NUM[m.group(1).lower()]} {m.group(2)}",
        text,
        flags=re.IGNORECASE,
    )

    # Match phrases like "more than one", "top three", "oldest two", "cheapest five"
    pattern = re.compile(
        r"\b(more than|greater than|less than|at least|at most|over|above|below|top|limit|first|last|exceeding|equal to|equals|oldest|youngest|cheapest|priciest|fastest|slowest|highest|lowest|smallest|largest|best|worst)\s+(zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)\b",
        re.IGNORECASE
    )
    return pattern.sub(replace_num, text)


def delexicalize(text: str) -> Tuple[str, List[Union[str, int, float]]]:
    """
    Extracts quoted strings, unquoted contextual values, ISO dates, floats, and integers
    in strict left-to-right positional order, replacing them with [VAL_0], [VAL_1], etc.
    """
    text = normalize_number_words(text)

    skip_words = {
        "the", "a", "an", "all", "each", "every", "and", "or", "not", "with", "for",
        "in", "of", "from", "to", "by", "at", "where", "is", "are", "was", "were",
        "than", "that", "who", "whose", "which", "what", "have", "has", "had",
        "greater", "less", "more", "fewer", "above", "below", "between", "under", "over",
        "order", "ordered", "sort", "sorted", "group", "grouped", "limit", "offset",
        "name", "names", "id", "budget", "salary", "price", "count", "sum", "avg",
        "average", "min", "max", "minimum", "maximum", "total", "null", "none", "no",
        "ascending", "descending", "asc", "desc", "neatly", "strictly", "currently",
        "only", "just", "also", "then", "else", "true", "false", "exceeds", "exceeding",
        "equal", "equals", "highest", "lowest", "having", "offered", "assigned", "held",
        "placed", "plan", "plans", "department", "departments", "dollars", "units",
        "table", "column", "record", "records", "rank", "ranking", "level", "levels",
        "points", "show", "find", "list", "get", "select", "retrieve", "fetch",
        "identify", "display", "locate", "compute", "calculate", "print", "return",
        "assign", "classify", "label", "combine", "construct", "build", "write",
        "create", "determine", "extract", "report", "summarize", "filter", "check",
        "compare", "present", "deduplicate", "delete", "update", "insert",
        "options", "option", "labels", "groups", "values", "value", "types", "type",
        "categories", "kinds", "entries", "entry", "items", "rows", "divisible",
        "odd", "even", "distinct", "unique", "other", "another", "multiple", "single",
        "same", "combined", "headcount", "heaviest", "lightest", "ids",
        "across", "after", "during", "since", "various", "remaining",
        "longest", "shortest", "priciest", "cheapest", "youngest", "oldest",
        "biggest", "largest", "smallest", "most", "least",
        "matches", "match", "matching", "differs", "differ", "differing",
        "belongs", "belong", "reports", "report", "owns", "own", "holds", "hold",
        "earns", "earn", "pays", "pay", "grossed", "cost", "costs",
        "km", "kms", "kilometer", "kilometers", "minute", "minutes", "mins",
        "hour", "hours", "hrs", "second", "seconds", "sec", "mile", "miles",
        "feet", "foot", "ft", "kg", "kgs", "lb", "lbs", "million", "millions",
        "billion", "billions", "thousand", "thousands",
        "ecommerce", "banking", "university", "healthcare", "airlines", "cinema", "motorsport", "enterprise_saas",
    }

    # Collect candidate spans (start, end, parsed_value) from both main literals and unquoted indicators
    # so [VAL_0], [VAL_1], ... always follow exact left-to-right text order.
    main_pattern = re.compile(
        r"(?<![A-Za-z0-9_])'(?P<s_single>[^']*)'|"
        r'"(?P<s_double>[^"]*)"|'
        r"\b(?P<date>\d{4}-\d{2}-\d{2}(?: \d{2}:\d{2}:\d{2})?)\b|"
        r"(?<![\w\.])(?P<float>-?\d+\.\d+)\b|"
        r"(?<![\w\.])(?P<int>-?\d+)\b"
    )

    # Titled person names: Dr. Gregory House, Dr. Alan Turing, Mr. John Doe
    titled_name_pattern = re.compile(
        r"\b(?:with|by|from|to|named|is|equals?|=)\s+((?:Dr|Mr|Ms|Mrs|Prof)\.\s+[A-Z][A-Za-z\-]+(?:\s+[A-Z][A-Za-z\-]+)*)(?=\s|$|[,.;!?])"
    )

    # Explicit capitalized multi-word or single capitalized entity after relational prepositions
    # Guard against "order by", "sort by", "group by", "partition by"
    prep_entity_pattern = re.compile(
        r"\b(?<!order\s)(?<!ordered\s)(?<!sort\s)(?<!sorted\s)(?<!group\s)(?<!grouped\s)(?<!partition\s)"
        r"(?:not\s+from|in|at|from|to|by|for|with|into|on|titled|called|named|starring|featuring|bought|ordered|purchased)\s+"
        r"([A-Z][A-Za-z0-9_\-]*(?:[+\-])?(?:\s+[A-Z][A-Za-z0-9_\-]*(?:[+\-])?)*)(?=\s|$|[,.;!?]|'s\b)"
    )

    # Multi-word items/products/titles after commerce/media verbs that may contain numbers (e.g. "bought MacBook Pro 16")
    named_item_pattern = re.compile(
        r"(?i:\bbought|ordered|purchased|titled|called|starring|featuring)\s+"
        r"([A-Z][A-Za-z0-9_\-]*(?:[+\-])?(?:\s+(?:[A-Z][A-Za-z0-9_\-]*|\d+(?:[a-zA-Z\-]*)?))*)(?=\s*$|\s+(?i:and|or|where|with|from|in|by)\b|[,.;!?])"
    )

    street_address_pattern = re.compile(
        r"\b(\d{1,5}\s+[A-Z][A-Za-z0-9.\-]*(?:\s+[A-Z][A-Za-z0-9.\-]*)?\s+(?:St|Ave|Rd|Blvd|Ln|Dr|Ct|Way|Pl|Pkwy))\b"
    )

    # Possessive capitalized entity: "Alice's salary", "Christopher Nolan's birth year"
    possessive_entity_pattern = re.compile(
        r"\b([A-Z][A-Za-z0-9_\-]*(?:\s+[A-Z][A-Za-z0-9_\-]*)*)'s\b"
    )

    # Month-year partial dates like "March 2024" -> "2024-03%"
    _MONTH_MAP = {
        "january": "01", "jan": "01", "february": "02", "feb": "02", "march": "03", "mar": "03",
        "april": "04", "apr": "04", "may": "05", "june": "06", "jun": "06",
        "july": "07", "jul": "07", "august": "08", "aug": "08", "september": "09", "sep": "09", "sept": "09",
        "october": "10", "oct": "10", "november": "11", "nov": "11", "december": "12", "dec": "12",
    }
    month_year_pattern = re.compile(
        r"\b(January|Jan|February|Feb|March|Mar|April|Apr|May|June|Jun|July|Jul|August|Aug|September|Sept|Sep|October|Oct|November|Nov|December|Dec)\.?\s+(\d{4})\b",
        re.IGNORECASE,
    )

    # Named attribute indicator pattern (multi-word proper noun after 'is', single token, dotted domain like .co.uk / example.com, or prefix/suffix LIKE)
    unquoted_indicator_pattern = re.compile(
        r"\b(?i:starts? with|starting with|begins? with|beginning with|ends? with|ending with|contains?|containing|mentions?|mentioning|includes?(?:\s+the\s+(?:letter|word|substring|character|text))?|named|name is|specializing in|specilizng in|"
        r"(?:origin|destination|genre|tier|status|department|dept|country|city|specialty|grade|priority|role|industry|nationality|account_type|seat_class|loyalty_tier|dnf_reason)(?:\s+is)?(?:\s+not)?|"
        r"[a-zA-Z_][a-zA-Z0-9_]*\s+is(?:\s+not)?)\s+"
        r"(?!(?:contains?|containing|mentions?|mentioning|includes?|including|starts?|starting|begins?|beginning|ends?|ending|named|called|titled|equals?|having|excluding|except|greater|less|more|higher|lower|above|below|under|over|between|not)\b)"
        r"([A-Z][A-Za-z0-9_\-]*(?:[+\-])?(?:\s+[A-Z][A-Za-z0-9_\-]*(?:[+\-])?)*|\.?[A-Za-z](?:[A-Za-z0-9_\-]|\.[A-Za-z0-9_\-])*(?:[+\-])?)(?=\s|$|[,.;!?])"
    )

    spans: List[Tuple[int, int, Union[str, int, float]]] = []
    occupied: List[Tuple[int, int]] = []

    def _overlaps(s: int, e: int) -> bool:
        return any(not (e <= os_ or s >= oe_) for os_, oe_ in occupied)

    def _add_span(s: int, e: int, val: Union[str, int, float]):
        if not _overlaps(s, e):
            spans.append((s, e, val))
            occupied.append((s, e))

    for m in named_item_pattern.finditer(text):
        _add_span(m.start(1), m.end(1), m.group(1).strip())

    for m in street_address_pattern.finditer(text):
        _add_span(m.start(1), m.end(1), m.group(1).strip())

    for m in month_year_pattern.finditer(text):
        mon_num = _MONTH_MAP.get(m.group(1).lower())
        yr_str = m.group(2)
        if mon_num:
            _add_span(m.start(), m.end(), f"{yr_str}-{mon_num}%")

    for m in main_pattern.finditer(text):
        s, e = m.start(), m.end()
        if m.group("s_single") is not None:
            val: Union[str, int, float] = m.group("s_single")
        elif m.group("s_double") is not None:
            val = m.group("s_double")
        elif m.group("date") is not None:
            val = m.group("date")
        elif m.group("float") is not None:
            val = float(m.group("float"))
        elif m.group("int") is not None:
            val = int(m.group("int"))
        else:
            val = m.group(0)
        _add_span(s, e, val)

    for m in titled_name_pattern.finditer(text):
        val_str = m.group(1)
        _add_span(m.start(1), m.end(1), val_str)

    for m in possessive_entity_pattern.finditer(text):
        val_str = m.group(1).strip()
        parts = val_str.split()
        while parts and parts[0].lower() in skip_words | {"show", "find", "list", "get", "what", "who", "select"}:
            parts.pop(0)
        if not parts:
            continue
        cleaned_str = " ".join(parts)
        if cleaned_str.lower() in skip_words:
            continue
        s = m.end(1) - len(cleaned_str)
        _add_span(s, m.end(1), cleaned_str)

    # Check multi-word proper nouns & capitalized entity mentions after prepositions
    for m in prep_entity_pattern.finditer(text):
        val_str = m.group(1).strip()
        # Trim trailing skip words if captured (e.g. if capitalized at boundary)
        parts = val_str.split()
        while parts and parts[-1].lower() in skip_words:
            parts.pop()
        if parts and re.search(r"[.?!]\s*$", text[:m.start(1)]):
            while parts and parts[0].lower() in skip_words:
                parts.pop(0)
        if not parts:
            continue
        cleaned_str = " ".join(parts)
        if cleaned_str.lower() in skip_words or all(p.lower() in skip_words for p in parts):
            continue
        # Don't grab preposition captures like "by Dr" alone if titled pattern already owns "Dr. Gregory House"
        s = m.start(1)
        e = s + len(cleaned_str)
        # Skip single words right before comparison phrase ("is Strict greater")
        tail_after = text[e:e + 20].lstrip().lower()
        if len(parts) == 1 and tail_after.startswith(("than ", "greater ", "less ", "higher ", "lower ", "more ", "equal ")):
            continue
        # Skip multi-word false positives after 'with' at sentence start e.g. 'with Salary'
        _add_span(s, e, cleaned_str)

    _connector_stop_words = {
        "named", "called", "titled", "contains", "contain", "containing", "mentions", "mention", "mentioning",
        "starts", "start", "starting",
        "begins", "begin", "beginning",
        "ends", "end", "ending", "having", "excluding", "except", "equals", "any", "some", "where",
        "who", "whose", "which", "that", "what", "older", "younger", "cheaper", "longer", "shorter",
        "faster", "slower", "earlier", "later", "greater", "less", "more", "higher", "lower",
        "recorded", "stored", "listed", "present", "found", "located", "available", "included",
        "options", "option", "levels", "level", "labels", "label", "groups", "group", "values", "value",
        "divisible", "odd", "even", "strictly", "equal", "other", "another", "exceeds", "exceeding",
        "above", "below", "under", "over", "and", "or", "with", "from", "to", "in", "by",
        "matches", "match", "matching", "differs", "differ", "differing", "belongs", "belong", "reports", "report",
    }
    for m in unquoted_indicator_pattern.finditer(text):
        parts_u = m.group(1).strip().split()
        while parts_u and parts_u[-1].lower() in skip_words:
            parts_u.pop()
        if parts_u and re.search(r"[.?!]\s*$", text[:m.start(1)]):
            while parts_u and parts_u[0].lower() in skip_words:
                parts_u.pop(0)
        if not parts_u:
            continue
        val_str = " ".join(parts_u)
        val_low = val_str.lower()
        is_like_or_grade = bool(re.match(r"^(?:starts?|starting|begins?|beginning|ends?|ending|contains?|containing|mentions?|mentioning|includes?|grade\b)", m.group(0).strip(), re.I))
        if val_low in _connector_stop_words or all(p.lower() in skip_words for p in parts_u):
            continue
        if not is_like_or_grade and val_low in skip_words:
            continue
        if is_like_or_grade and len(val_str) > 1 and val_low in skip_words:
            continue
        s_u = m.start(1)
        e_u = s_u + len(val_str)
        tail_after = text[e_u:e_u + 20].lstrip().lower()
        if tail_after.startswith(("than ", "and ", "or ")) and val_low in ("average", "avg", "more", "less"):
            continue
        if tail_after.startswith("than "):
            continue
        _add_span(s_u, e_u, val_str)

    # Capture chained capitalized entities like "from USA or Germany" or "in USA and Canada"
    chained_entity_pattern = re.compile(r"\s+(?:or|and|,)\s+([A-Z][A-Za-z0-9_\-]*(?:[+\-])?(?:\s+[A-Z][A-Za-z0-9_\-]*(?:[+\-])?)*)(?=\s|$|[,.;!?])")
    # Run iteratively over existing string spans
    added_chain = True
    while added_chain:
        added_chain = False
        for _, prev_e, prev_val in list(spans):
            if not isinstance(prev_val, str):
                continue
            m_ch = chained_entity_pattern.match(text, pos=prev_e)
            if m_ch:
                cand_str = m_ch.group(1).strip()
                if cand_str.lower() not in skip_words and not _overlaps(m_ch.start(1), m_ch.end(1)):
                    _add_span(m_ch.start(1), m_ch.end(1), cand_str)
                    added_chain = True

    spans.sort(key=lambda item: item[0])

    values: List[Union[str, int, float]] = []
    out_parts: List[str] = []
    cursor = 0
    for idx, (s, e, val) in enumerate(spans):
        out_parts.append(text[cursor:s])
        out_parts.append(f"[VAL_{idx}]")
        values.append(val)
        cursor = e
    out_parts.append(text[cursor:])

    return "".join(out_parts), values


def get_char_3grams(word: str) -> Set[str]:
    """
    Generates character 3-grams with word boundary markers <word>.
    e.g. 'cat' -> {'<ca', 'cat', 'at>'}
    """
    word_bounded = f"<{word.lower()}>"
    if len(word_bounded) < 3:
        return {word_bounded}
    return {word_bounded[i:i+3] for i in range(len(word_bounded) - 2)}


def jaccard_similarity(set_a: Set[str], set_b: Set[str]) -> float:
    """Computes Jaccard similarity between two sets of n-grams."""
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return float(intersection) / float(union) if union > 0 else 0.0


def levenshtein_distance(s1: str, s2: str) -> int:
    """Computes standard dynamic programming Levenshtein edit distance."""
    s1, s2 = s1.lower(), s2.lower()
    m, n = len(s1), len(s2)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    curr = [0] * (n + 1)
    for i in range(1, m + 1):
        curr[0] = i
        c1 = s1[i - 1]
        for j in range(1, n + 1):
            cost = 0 if c1 == s2[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[n]


def levenshtein_ratio(s1: str, s2: str) -> float:
    """Computes normalized Levenshtein similarity ratio between 0.0 and 1.0."""
    max_len = max(len(s1), len(s2))
    if max_len == 0:
        return 1.0
    dist = levenshtein_distance(s1, s2)
    return 1.0 - (dist / max_len)


def consonant_skeleton(word: str) -> str:
    """Extracts consonant skeleton (keeping first char) to match vowel-dropped slang like 'slry' -> 'salary'."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if len(w) <= 2:
        return w
    return w[0] + re.sub(r"[aeiou]", "", w[1:])


def _singularize(word: str) -> str:
    """Lightweight English plural-to-singular stemmer (cities->city, movies->movie, statuses->status)."""
    w = word.lower().strip()
    if len(w) <= 3:
        return w
    if w.endswith("uses") and len(w) > 5:
        return w[:-2]
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith(("sses", "shes", "ches", "xes", "zes")):
        return w[:-2]
    if w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def fuzzy_token_score(token: str, target: str) -> float:
    """
    Computes an abbreviation- and typo-aware similarity score in [0.0, 1.0]
    between a query token and a schema table/column identifier.
    """
    t_low = token.lower().strip()
    tgt_low = target.lower().strip()
    if not t_low or not tgt_low:
        return 0.0

    # Expand known shorthand abbreviations
    expanded = COMMON_ABBREVIATIONS.get(t_low, t_low)
    if (
        expanded == tgt_low
        or expanded.rstrip("s") == tgt_low.rstrip("s")
        or _singularize(expanded) == _singularize(tgt_low)
    ):
        return 1.0

    # Compare against raw, expanded, and singularized forms
    best = 0.0
    tgt_sing = _singularize(tgt_low)
    for cand in (t_low, expanded, _singularize(t_low), _singularize(expanded)):
        if cand == tgt_low or cand == tgt_sing:
            return 1.0
        jac = jaccard_similarity(get_char_3grams(cand), get_char_3grams(tgt_low))
        lev = levenshtein_ratio(cand, tgt_low)
        base = 0.45 * jac + 0.55 * lev

        # Consonant skeleton boost for vowel-dropped abbreviations (e.g. 'blnce' vs 'balance', 'prdcts' vs 'products')
        if len(cand) >= 3 and len(tgt_low) >= 4:
            sk_c = consonant_skeleton(cand)
            sk_t = consonant_skeleton(tgt_low)
            if sk_c and sk_t:
                sk_lev = levenshtein_ratio(sk_c, sk_t)
                if sk_c == sk_t or sk_t.startswith(sk_c) and len(sk_c) >= 3:
                    base = max(base, 0.85)
                elif sk_lev >= 0.78 and cand[0] == tgt_low[0]:
                    base = max(base, 0.5 * base + 0.5 * sk_lev)

        if base > best:
            best = base

    return float(min(1.0, best))


def compute_schema_linking(question_tokens: List[str], schema_items: List[str]) -> np.ndarray:
    """
    Computes a float alignment matrix [num_q_tokens, num_schema_items]
    combining Jaccard character 3-gram similarity, Levenshtein ratio, and abbreviation-aware fuzzy matching.
    """
    num_q = len(question_tokens)
    num_s = len(schema_items)
    link_scores = np.zeros((num_q, num_s), dtype=np.float32)

    if num_q == 0 or num_s == 0:
        return link_scores

    for j, schema_item in enumerate(schema_items):
        parts = schema_item.split(".")
        target_name = parts[-1] if len(parts) > 1 else parts[0]

        for i, q_tok in enumerate(question_tokens):
            if q_tok.startswith("[VAL_"):
                link_scores[i, j] = 0.0
                continue
            link_scores[i, j] = fuzzy_token_score(q_tok, target_name)

    return link_scores


def tokenize_text(text: str) -> List[str]:
    """
    Self-contained rule-based tokenizer:
    Splits punctuation while preserving [VAL_0] tokens, numbers, and identifiers.
    """
    token_pattern = re.compile(r"\[VAL_\d+\]|[a-zA-Z0-9_]+|[^\s\w]")
    return token_pattern.findall(text)


class TokenizerVocab:
    """
    Self-contained Vocabulary builder for words and character 3-grams.
    Does not require external tokenizer libraries.
    """
    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"
    BOS_TOKEN = "<BOS>"
    EOS_TOKEN = "<EOS>"
    SEP_TOKEN = "<SEP>"

    def __init__(self):
        self.word2id: Dict[str, int] = {}
        self.id2word: Dict[int, str] = {}
        self.ngram2id: Dict[str, int] = {}
        self.id2ngram: Dict[int, str] = {}

        self.pad_id = 0
        self.unk_id = 1
        self.bos_id = 2
        self.eos_id = 3
        self.sep_id = 4

        self._init_special_tokens()

    def _init_special_tokens(self):
        specials = [self.PAD_TOKEN, self.UNK_TOKEN, self.BOS_TOKEN, self.EOS_TOKEN, self.SEP_TOKEN]
        for idx, tok in enumerate(specials):
            self.word2id[tok] = idx
            self.id2word[idx] = tok

        # Reserve [VAL_0] to [VAL_31] (lowercased as well for consistent lookup)
        for i in range(32):
            val_tok = f"[val_{i}]"
            idx = len(self.word2id)
            self.word2id[val_tok] = idx
            self.id2word[idx] = val_tok

        # N-Gram special tokens
        self.ngram2id[self.PAD_TOKEN] = 0
        self.id2ngram[0] = self.PAD_TOKEN
        self.ngram2id[self.UNK_TOKEN] = 1
        self.id2ngram[1] = self.UNK_TOKEN

    def build_vocab(self, corpus_texts: List[str], min_freq: int = 1):
        """Builds word and char-ngram vocabulary from a list of texts."""
        word_freq: Dict[str, int] = {}
        ngram_freq: Dict[str, int] = {}

        for text in corpus_texts:
            tokens = tokenize_text(text)
            for tok in tokens:
                tok_lower = tok.lower()
                word_freq[tok_lower] = word_freq.get(tok_lower, 0) + 1
                if not tok_lower.startswith("[val_"):
                    ngrams = get_char_3grams(tok)
                    for ng in ngrams:
                        ngram_freq[ng] = ngram_freq.get(ng, 0) + 1

        for word, freq in word_freq.items():
            if freq >= min_freq and word not in self.word2id:
                idx = len(self.word2id)
                self.word2id[word] = idx
                self.id2word[idx] = word

        for ng, freq in ngram_freq.items():
            if freq >= min_freq and ng not in self.ngram2id:
                idx = len(self.ngram2id)
                self.ngram2id[ng] = idx
                self.id2ngram[idx] = ng

    def encode_tokens(self, tokens: List[str], add_bos_eos: bool = False) -> List[int]:
        """Encodes a list of tokens into word IDs."""
        ids: List[int] = []
        if add_bos_eos:
            ids.append(self.bos_id)
        for t in tokens:
            t_lower = t.lower()
            ids.append(self.word2id.get(t_lower, self.word2id.get(t, self.unk_id)))
        if add_bos_eos:
            ids.append(self.eos_id)
        return ids

    def decode_tokens(self, ids: List[int]) -> List[str]:
        """Decodes word IDs back to token strings."""
        return [self.id2word.get(i, self.UNK_TOKEN) for i in ids]

    def encode_char_ngrams(self, tokens: List[str], max_ngrams: int = 8) -> List[List[int]]:
        """
        Encodes each token into a list of its char 3-gram IDs, padded/truncated to max_ngrams.
        Returns shape [len(tokens), max_ngrams].
        """
        result: List[List[int]] = []
        for tok in tokens:
            if tok.lower().startswith("[val_"):
                result.append([self.pad_id] * max_ngrams)
                continue
            ngrams = sorted(get_char_3grams(tok))
            ng_ids = [self.ngram2id.get(ng, self.unk_id) for ng in ngrams[:max_ngrams]]
            if len(ng_ids) < max_ngrams:
                ng_ids.extend([self.pad_id] * (max_ngrams - len(ng_ids)))
            result.append(ng_ids)
        return result

    @property
    def vocab_size(self) -> int:
        return len(self.word2id)

    @property
    def ngram_vocab_size(self) -> int:
        return len(self.ngram2id)

    def save(self, filepath: str):
        data = {
            "word2id": self.word2id,
            "ngram2id": self.ngram2id,
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f)

    def load(self, filepath: str):
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.word2id = data["word2id"]
        self.id2word = {int(v): k for k, v in self.word2id.items()}
        self.ngram2id = data["ngram2id"]
        self.id2ngram = {int(v): k for k, v in self.ngram2id.items()}
