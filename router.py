"""Query complexity routing, schema metadata scoring, and database auto-selection."""

import re
from typing import Any, Dict, List, Optional, Set, Tuple

from preprocessor import COMMON_ABBREVIATIONS, _singularize, fuzzy_token_score


_GENERIC_COLUMN_NAMES = {
    "id", "name", "status", "type", "date", "amount", "city", "country",
    "email", "title", "created_at", "updated_at", "description", "notes", "rating",
    "nationality"
}

_STOP_WORDS = {
    "the", "a", "an", "all", "each", "every", "and", "or", "not", "with", "for",
    "in", "of", "from", "to", "by", "at", "where", "who", "whose", "which", "what",
    "that", "have", "has", "had", "are", "is", "was", "were", "be", "been", "show",
    "find", "list", "get", "give", "gimme", "select", "display", "return", "fetch",
    "retrieve", "identify", "locate", "compute", "calculate", "print", "assign",
    "label", "combine", "construct", "build", "write", "create", "determine",
    "extract", "report", "summarize", "filter", "check", "compare", "present",
    "plz", "please", "me", "my", "their", "them", "they", "this", "these", "those",
    "more", "less", "greater", "higher", "lower", "above", "below", "than", "over",
    "under", "between", "order", "ordered", "sort", "sorted", "asc", "desc",
    "ascending", "descending", "limit", "top", "first", "last", "offset", "count",
    "sum", "avg", "average", "mean", "min", "max", "minimum", "maximum", "total",
    "across", "within", "units", "dollars", "neatly", "strictly", "exact", "having",
    "classify", "else", "only", "no", "none", "null", "never", "without", "both",
    "options", "levels", "labels", "groups", "values", "divisible", "odd", "even",
    "combined", "headcount", "beginning", "other", "another", "rounded", "decimal",
    "decimals", "places", "wit", "whu", "dat", "hv", "wer", "mor", "thn", "al",
    "fnd", "shw", "wht", "r", "d", "n"
}

_METRIC_SYNONYMS = {
    "salary": ["earning", "earnings", "paid", "wage", "wages", "pay", "paycheck", "paychecks", "comp", "compensation", "payroll"],
    "price": ["cost", "costing", "expensive", "cheap", "priced"],
    "ticket_price": ["price", "cost", "costing", "expensive", "cheap", "cheapest", "fare"],
    "list_price": ["price", "cost", "costing", "expensive", "cheap", "cheapest"],
    "close_price": ["price", "cost", "costing", "spent", "spend", "spending", "close"],
    "shipping_cost": ["cost", "costing", "shipping", "expensive", "cheap", "cheapest", "freight"],
    "stock_qty": ["stock", "inventory", "units"],
    "qty": ["quantity", "qty", "units", "sold"],
    "tot_credits": ["gpa", "credit", "credits"],
    "balance": ["funds", "saving"],
    "total_amount": ["spent", "spend", "spending", "revenue", "sales", "how much"],
    "total_paid": ["paid", "spent", "spend", "spending", "revenue"],
    "box_office": ["revenue", "gross", "earnings"],
    "age": ["old", "older", "oldest", "young", "younger", "youngest", "aged"],
    "years_exp": ["experience", "experienced", "tenure", "seniority"],
    "rating": ["rated", "score", "star", "stars"],
    "fastest_lap_sec": ["lap", "fastest", "slowest"],
    "duration_mins": ["duration", "longest", "longer", "shorter", "shortest", "length"],
    "duration_sec": ["duration", "longest", "longer", "shorter", "shortest", "seconds"],
    "lap_length_km": ["length", "longest", "longer", "shorter", "shortest"],
    "distance_miles": ["distance", "miles", "longest", "longer", "shorter", "shortest"],
    "weight_kg": ["weight", "heavy", "heaviest", "heavier", "light", "lightest"],
    "fine_amount": ["fine", "fined", "fines", "penalty"],
    "views": ["viewed", "popular", "views"],
    "streams": ["streamed", "streams"],
    "points": ["score", "scored", "scoring", "point", "points"],
    "published_year": ["earliest", "oldest", "published"],
}


def _is_numeric_type(col_type: str) -> bool:
    u = col_type.upper()
    return any(t in u for t in ("INT", "DECIMAL", "FLOAT", "REAL", "DOUBLE", "NUMERIC")) and "BOOL" not in u


def _is_bool_type(col_name: str, col_type: str) -> bool:
    c = col_name.lower()
    return "BOOL" in col_type.upper() or c.startswith(("is_", "has_")) or c in ("oscar_won", "active", "enabled")


def _is_date_type(col_name: str, col_type: str) -> bool:
    c = col_name.lower()
    if "INT" in col_type.upper() and ("year" in c or c.endswith("_yr")):
        return False
    return "DATE" in col_type.upper() or "TIME" in col_type.upper() or any(
        k in c for k in ("_date", "hire_date", "order_date", "appt_date", "txn_date", "show_date", "start_date", "joined_date", "created_date", "departure_date", "booking_date", "admission_date", "effective_date", "race_date")
    )


def _get_col_meta(col: str, schema_dict: Dict[str, Any]) -> Tuple[str, str]:
    if "." not in col:
        return col, "VARCHAR"
    t, c_name = col.split(".", 1)
    for cname, ctype in schema_dict.get("tables", {}).get(t, {}).get("columns", []):
        if cname == c_name:
            return cname, ctype
    return c_name, "VARCHAR"


def _get_table_label_col(table: str, cols: List[str], schema_dict: Optional[Dict[str, Any]] = None) -> str:
    """Returns the primary human-readable identifier column for a table (e.g. name, title, flight_no, id)."""
    t_cols = [c for c in cols if c.startswith(f"{table}.")]
    if not t_cols:
        return f"{table}.id"
    t_stem = _singularize(table)
    priority_exact = [
        "full_name", "name", "title", f"{t_stem}_name", "dept_name", "org_name",
        "team_name", "airline_name", "airport_name", "branch_name", "circuit_name",
        "race_name", "plan_name", "product_name", "agent_name", "carrier_name",
        "area_name", "member_name", "buyer_name", "address", "hub_code",
        "tracking_no", "flight_no", "medication", "code", "theater_city",
    ]
    for p in priority_exact:
        for c in t_cols:
            if c.split(".")[-1].lower() == p:
                return c
    for c in t_cols:
        c_low = c.split(".")[-1].lower()
        if any(c_low.endswith(suf) for suf in ("_name", "_title", "_no", "_code")):
            return c
    for c in t_cols:
        if c.split(".")[-1].lower() == "id":
            return c
    return t_cols[0]


def _get_numeric_cols(tables_list: List[str], cols: List[str], schema_dict: Dict[str, Any], include_ids: bool = False) -> List[str]:
    """Returns non-boolean numeric columns for the given tables using schema metadata."""
    out: List[str] = []
    for t in tables_list:
        for cname, ctype in schema_dict.get("tables", {}).get(t, {}).get("columns", []):
            c_low = cname.lower()
            if not include_ids and (c_low == "id" or c_low.endswith("_id")):
                continue
            if _is_numeric_type(ctype):
                full_c = f"{t}.{cname}"
                if full_c in cols or schema_dict:
                    out.append(full_c)
    return out


def _score_col_relevance(col: str, query_text: str, q_tokens: List[str]) -> float:
    """Scores how strongly a column identifier matches terms/synonyms in query_text."""
    c_low = col.split(".")[-1].lower()
    c_clean = c_low.replace("_", " ")
    q_low = query_text.lower()
    score = 0.0

    exact_under = bool(re.search(r"\b" + re.escape(c_low) + r"\b", q_low) or (c_clean != c_low and re.search(r"\b" + re.escape(c_clean) + r"\b", q_low)))
    if exact_under:
        score += 4.0
    elif _singularize(c_low) in {_singularize(tok) for tok in q_tokens}:
        score += 3.2

    c_parts = [p for p in c_low.split("_") if p and p not in ("id", "no")]
    tok_set = {tok.lower() for tok in q_tokens}
    sing_tok_set = {_singularize(tok) for tok in q_tokens}
    part_hits = 0
    for p in c_parts:
        if p in tok_set or _singularize(p) in sing_tok_set:
            part_hits += 1
    if exact_under and c_clean != c_low and c_parts:
        part_hits = max(part_hits, len(c_parts))
    if part_hits > 0:
        score += 1.5 * part_hits + (0.5 if part_hits == len(c_parts) else 0.0)

    syn_kws = _METRIC_SYNONYMS.get(c_low, [])
    for kw in syn_kws:
        if re.search(r"\b" + re.escape(kw) + r"\b", q_low):
            score += 2.2
            break

    if score == 0.0 and c_low not in ("id", "name") and len(c_low) >= 4:
        best_f = 0.0
        for tok in q_tokens:
            if len(tok) >= 3 and tok.lower() not in _STOP_WORDS:
                best_f = max(best_f, fuzzy_token_score(tok, c_low))
                for p in c_parts:
                    if len(p) >= 4:
                        best_f = max(best_f, fuzzy_token_score(tok, p))
        if best_f >= 0.78:
            score += best_f * 2.0

    return score


def _normalize_quantity_idioms(text: str) -> str:
    """Converts quantity/salary idioms ('six figures', '400k', '1.5m') outside quotes before delexicalization."""
    quotes: List[str] = []

    def _keep_q(m: re.Match) -> str:
        quotes.append(m.group(0))
        return f"__QKEEP_{len(quotes) - 1}__"

    w = re.sub(r"'[^']*'|\"[^\"]*\"", _keep_q, text)
    w = re.sub(r"\b(?:five|5)\s+figures?(?:\s+or\s+more)?\b", ">= 10000", w, flags=re.IGNORECASE)
    w = re.sub(r"\b(?:six|6)\s+figures?(?:\s+or\s+more)?\b", ">= 100000", w, flags=re.IGNORECASE)
    w = re.sub(r"\b(?:seven|7)\s+figures?(?:\s+or\s+more)?\b", ">= 1000000", w, flags=re.IGNORECASE)
    w = re.sub(
        r"\$?(\d+(?:\.\d+)?)\s*([km])\b",
        lambda m: str(int(float(m.group(1)) * (1000 if m.group(2).lower() == "k" else 1000000))),
        w,
        flags=re.IGNORECASE,
    )
    w = re.sub(
        r"\b(\d+(?:\.\d+)?)s\b",
        lambda m: f"{m.group(1)} seconds" if not re.fullmatch(r"(?:19|20)\d0", m.group(1)) else m.group(0),
        w,
    )
    for idx, qtxt in enumerate(quotes):
        w = w.replace(f"__QKEEP_{idx}__", qtxt)
    return w


def _expand_query_abbreviations(text: str, protected_tokens: Optional[Set[str]] = None) -> str:
    """Normalizes common chat slang/abbreviations and numeric idioms while preserving [VAL_i] and schema tokens."""
    placeholders: List[str] = []
    prot = {t.lower() for t in protected_tokens} if protected_tokens else set()
    extra_slang = {
        "wer": "where", "pls": "please",
        "revnue": "revenue", "delivrd": "delivered", "ordrs": "orders", "ordr": "order",
        "custs": "customers", "cust": "customer",
        "filmmakers": "directors", "filmmaker": "director",
        "films": "movies", "film": "movie",
        "clientele": "customers", "paychecks": "salary", "paycheck": "salary",
    }

    def _hold(m: re.Match) -> str:
        placeholders.append(m.group(0))
        return f"__VHOLD_{len(placeholders) - 1}__"

    work = re.sub(r"\[val_\d+\]", _hold, text, flags=re.IGNORECASE)
    work = _normalize_quantity_idioms(work)

    def _repl(m: re.Match) -> str:
        tok = m.group(0)
        tl = tok.lower()
        if tl in prot:
            return tok
        return COMMON_ABBREVIATIONS.get(tl, extra_slang.get(tl, tok))

    work = re.sub(r"\b[A-Za-z_]+\b", _repl, work)
    for idx, ph in enumerate(placeholders):
        work = work.replace(f"__VHOLD_{idx}__", ph)
    return work


def detect_best_database(query: str, schemas: Dict[str, Any]) -> Tuple[str, float, Dict[str, float]]:
    """
    Introspects user question keywords against all available databases (tables, columns, domains)
    and returns: (best_db_name, confidence_ratio, scores_dict).
    """
    q_clean = _expand_query_abbreviations(query.lower())
    q_for_tables = re.sub(
        r"\b(order\s+by|ordered\s+by|in\s+descending\s+order|in\s+ascending\s+order|descending\s+order|ascending\s+order|in\s+order)\b",
        "",
        q_clean
    )
    scores: Dict[str, float] = {}

    domain_keywords = {
        "hr": ["employee", "employees", "department", "departments", "salary", "salaries", "hire_date", "job", "jobs", "payroll", "hr", "staff", "worker"],
        "university": ["student", "students", "course", "courses", "enroll", "enrolled", "enrollment", "enrollments", "instructor", "instructors", "grade", "grades", "gpa", "prof", "professor", "faculty", "university", "college", "tot_credits"],
        "ecommerce": ["customer", "customers", "order", "orders", "product", "products", "order_item", "order_items", "price", "quantity", "stock_qty", "cart", "shipping", "review", "reviews"],
        "banking": ["account", "accounts", "transaction", "transactions", "loan", "loans", "balance", "deposit", "withdrawal", "credit_score", "bank", "banking", "branch", "branches"],
        "healthcare": ["patient", "patients", "doctor", "doctors", "appointment", "appointments", "prescription", "prescriptions", "medication", "hospital", "clinic", "healthcare", "specialty"],
        "airlines": ["airline", "airlines", "airport", "airports", "flight", "flights", "passenger", "passengers", "booking", "bookings", "ticket_price", "seat_class", "loyalty_tier", "flight_no"],
        "cinema": ["director", "directors", "movie", "movies", "actor", "actors", "casting", "castings", "screening", "screenings", "box_office", "release_year", "oscar_won", "genre"],
        "motorsport": ["team", "teams", "driver", "drivers", "circuit", "circuits", "race", "races", "race_result", "race_results", "fastest_lap_sec", "dnf_reason", "finish_position", "championships"],
        "enterprise_saas": ["organization", "organizations", "org_name", "user", "users", "manager_id", "plan", "plans", "subscription", "subscriptions", "support_ticket", "support_tickets", "resolution_hours", "sla_hours"],
    }

    for db_name, schema in schemas.items():
        score = 0.0
        tables = schema.get("tables", {})
        for t in tables:
            t_low = t.lower()
            t_clean = t_low.replace("_", " ")
            t_stem = _singularize(t_low)
            if re.search(r"\b" + re.escape(t_low) + r"\b", q_for_tables) or (t_clean != t_low and re.search(r"\b" + re.escape(t_clean) + r"\b", q_for_tables)):
                score += 5.0
            elif len(t_stem) > 3 and re.search(r"\b" + re.escape(t_stem) + r"\b", q_for_tables):
                score += 4.5
            elif t_low.startswith("enroll") and "enroll" in q_for_tables:
                score += 5.0

            for c_name, _ in tables[t].get("columns", []):
                c_low = c_name.lower()
                c_clean = c_low.replace("_", " ")
                if c_low not in ("id", "created_at", "updated_at", "name", "country", "city", "status"):
                    if re.search(r"\b" + re.escape(c_low) + r"\b", q_clean) or (c_clean != c_low and re.search(r"\b" + re.escape(c_clean) + r"\b", q_clean)):
                        score += 2.5

        if db_name in domain_keywords:
            for kw in domain_keywords[db_name]:
                if re.search(r"\b" + re.escape(kw) + r"\b", q_clean):
                    score += 1.5

        scores[db_name] = round(score, 2)

    best_db = max(scores.keys(), key=lambda k: scores[k])
    best_score = scores[best_db]
    sorted_scores = sorted(scores.values(), reverse=True)
    second_score = sorted_scores[1] if len(sorted_scores) > 1 else 0.0
    confidence = (best_score - second_score) / (best_score + 1e-5) if best_score > 0 else 0.0

    return best_db, round(confidence, 3), scores


CONSTRUCT_GUARDS: List[Tuple[str, str, str]] = [
    (r"\b(?:classify|categorize|tag|label|bucket)\b", r"\bCASE\s+WHEN\b", "missing_case_when"),
    (r"\b(?:including\s+zero|including\s+empty|even\s+if\s+(?:none|zero|no)|zero\s+if\s+none|zero\s+for\s+(?:none|unreviewed|those|accounts))\b", r"\bLEFT\s+JOIN\b", "missing_left_join"),
    (r"\b(?:two|three|four|five|\d+)\s+(?:priciest|cheapest|youngest|oldest|highest|lowest|top|largest|smallest|longest|shortest)\b",
     r"\bLIMIT\s+\d+\b|\b(?:ROW_NUMBER|DENSE_RANK|RANK)\s*\(", "missing_top_k"),
    (r"\b(?:do\s+not\s+report|does\s+not\s+report|no\s+manager|without\s+a\s+manager)\b",
     r"\b(?:IS\s+NULL|NOT\s+EXISTS|NOT\s+IN)\b", "missing_negation"),
    (r"\b(?:how\s+many\s+(?:\w+\s+)?(?:tickets|units|items|seats)\s+(?:were\s+)?sold|total\s+(?:tickets|units)\s+sold)\b",
     r"\bSUM\s*\(", "count_instead_of_sum"),
    (r"\b(?:employ|have|has|with)\s+(?:at\s+least|more\s+than|over)\s+(?:one|two|three|four|five|\d+)\s+(?:employees?|people|students?|orders?|patients?|reviews?|flights?|movies?|bookings?|tickets?)",
     r"\bHAVING\b|\bCOUNT\s*\(", "missing_group_having"),
    (r"\b(?:whose\s+(?:every|all)|where\s+(?:every|all)|all\s+of\s+(?:whose|its|their)|for\s+which\s+(?:every|all)|each\s+single\s+\w+\s+(?:of|in|from|at|booked|taken|placed))\b.{0,35}\b(?:holds?|has|have|earns?|is|priced|paid|weighed|more\s+than|greater\s+than|at\s+least|over|above|under|below|less\s+than|at\s+most|>=|<=|>|<|exceed)\b",
     r"\b(?:MIN\s*\(|MAX\s*\(|NOT\s+EXISTS)\b", "every_requires_min"),
    (r"\b(?:preceding|previous)\s+\w+",
     r"\bLAG\s*\(", "missing_lag"),
    (r"\b(?:appear|present|listed|exist|found)\s+in\s+both\b",
     r"\b(?:INTERSECT|DISTINCT)\b", "missing_intersect_or_distinct"),
    (r"\b(?:rank|ranked|dense_rank|row_number)\b",
     r"\b(?:RANK|DENSE_RANK|ROW_NUMBER)\s*\(", "missing_rank_window"),
    (r"\b(?:\d+(?:\.\d+)?)\s+(?:years?\s+old\s+)?or\s+(?:younger|older|less|more|lower|higher|fewer|earlier|later)\b",
     r"(?:<=|>=)", "missing_inclusive_bound"),
    (r"\beven\s+(?:car|id|number|numbers)\b|\bodd\s+(?:car|id|number|numbers)\b",
     r"%", "missing_modulo"),
    (r"\b(?:extract\s+(?:the\s+)?(?:first|last)\s+word|surname|substring|more\s+than\s+\d+\s+words)\b",
     r"\b(?:SUBSTR|INSTR|LENGTH|REPLACE)\s*\(", "missing_string_func"),
]

EXTRA_CONSTRUCT_GUARDS: List[Tuple[str, str, str]] = [
    (r"\b(?:multiply(?:ing)?|divided?\s+by|per\s+minute|per\s+hour|per\s+mile|per\s+unit)\b", r"[\*/]|CAST\s*\(", "missing_arithmetic_op"),
    (r"\b(?:numeric\s+digit|includes?\s+a?\s*(?:numeric\s+)?digit|contains?\s+a?\s*(?:numeric\s+)?digit)\b", r"\b(?:GLOB|LIKE|REGEXP)\b", "missing_digit_pattern"),
    (r"\b(?:have|has|having)\s+[a-z0-9'\"]+\s+in\s+(?:their|its|the)\s+[a-z_]+\b", r"\b(?:LIKE|GLOB|INSTR)\b", "missing_substring_like"),
    (r"\band\s+(?:their|its)\s+(?:manager|supervisor|boss|parent|mentor)(?:'s)?\b.{0,45}\b(?:including|even\s+if|without)\b", r"\bLEFT\s+JOIN\b", "missing_self_left_join"),
]
CONSTRUCT_GUARDS.extend(EXTRA_CONSTRUCT_GUARDS)

COMPLEX_NATURAL_PATTERNS: List[Tuple[str, str]] = [
    (r"\b(?:18|19|20)\d0s\b", "decade_filter"),
    (r"\b(?:above|below|exceed|exceeds|higher\s+than|lower\s+than|more\s+than|less\s+than)\b.{0,28}\b(?:average|avg|mean|overall|branch|department|genre)\b", "scalar_or_correlated_avg"),
    (r"\b\d+(?:\.\d+)?\s*(?:x|times)\b", "multiplier_comparison"),
    (r"\bsame\s+\w+\s+as\b|\bmatch(?:es|ing)?\s+(?:their|the)\s+\w+", "column_to_column_eq"),
    (r"\b(?:price|cost|fee|revenue|salary|fare|rate|pay|amount)\s+per\s+(?:mile|hour|day|month|year|seat|ticket|unit|person|employee|lap|movie|flight|booking)\b|\bratio\s+of\b|\bpercentage\s+of\s+total\b|\bshare\s+(?:of|percentage)\b|\bdifference\s+between\b", "arithmetic_or_ratio"),
    (r"\b(?:highest|top|biggest)[-\s]grossing\b", "idiomatic_metric"),
    (r"\b(?:most\s+expensive|highest|lowest|priciest|cheapest|earliest|latest|largest|smallest|single\s+most|single\s+largest)\s+\w+(?:\s+\w+)?(?:\s*\([^)]*\))?\s+(?:per|for\s+each|in\s+each|within\s+each|by\s+each|operated\s+by\s+each)\b", "group_top_k"),
    (r"\b(?:running\s+(?:total|sum|balance|count|avg|average)|cumulative|moving\s+(?:average|avg|sum|total)|rolling\s+(?:average|avg|sum|total))\b|\bcompared\s+to\b", "window_or_comparison"),
    (r"\b(?:by\s+month|per\s+month|each\s+month|monthly|month[\-\s]by[\-\s]month|year[-\s]and[-\s]month|year[-\s]month)\b", "month_granularity"),
    (r"\b(?:whose\s+(?:every|all)|where\s+(?:every|all)|all\s+of\s+(?:whose|its|their)|for\s+which\s+(?:every|all)|each\s+single\s+\w+\s+(?:of|in|from|at|booked|taken|placed))\b.{0,35}\b(?:more\s+than|greater\s+than|at\s+least|over|above|under|below|less\s+than|at\s+most|>=|<=|>|<|exceed)", "universal_quantifier"),
    (r"\bnever\s+(?:had|cancelled|canceled|missed|failed)\b|\bno\s+\w+\s+cancelled\b|\bwithout\s+any\b", "universal_negation"),
    (r"\b(?:vs\.?|versus|normal(?:ly)?)\b.{0,30}\b(?:cancelled|withdrawals|failed|count|how\s+many|number\s+of|breakdown)\b", "conditional_count"),
    (r"\b(?:appear|present|listed|exist|found)\s+in\s+both\b", "intersect_or_distinct"),
    (r"\b(?:extract\s+(?:the\s+)?(?:first|last)\s+word|surname|substring|more\s+than\s+\d+\s+words)\b", "string_parsing"),
]

EXTRA_COMPLEX_NATURAL_PATTERNS: List[Tuple[str, str]] = [
    (r"\b(?:multiply(?:ing)?|divided?\s+by|subtract(?:ing)?|product\s+of)\b", "explicit_arithmetic"),
    (r"\b(?:calculate|compute)\b.{0,45}\bper\s+[a-z]+\b", "computed_unit_ratio"),
    (r"\b(?:numeric\s+digit|contains?\s+a?\s*(?:digit|number)|includes?\s+a?\s*(?:numeric\s+)?digit)\b", "digit_pattern_match"),
    (r"\b(?:have|has|having)\s+[a-z0-9'\"]+\s+in\s+(?:their|its|the)\s+[a-z_]+\b", "substring_in_column"),
    (r"\band\s+(?:their|its)\s+(?:manager|supervisor|boss|parent|mentor)(?:'s)?\b", "entity_and_parent_join"),
]
COMPLEX_NATURAL_PATTERNS.extend(EXTRA_COMPLEX_NATURAL_PATTERNS)


def should_force_qwen(question: str) -> List[str]:
    """Identifies natural-English complexity cues where generic rule synthesis should yield to Qwen 1.5B."""
    ql = (question or "").lower()
    return [tag for pat, tag in COMPLEX_NATURAL_PATTERNS if re.search(pat, ql)]


_FAST_REGRESSION_SKIP_CONSENSUS = False


def needs_consensus_mode(
    sql: str,
    b1_rows_cnt: int,
    cov: float,
    force_tags: List[str],
    range_issues: List[str],
    b1_audit: List[str],
    missing_cnt: int,
    skip_trivial_consensus: bool = False,
) -> bool:
    """Routes any structurally non-trivial or low-confidence Brain #1 candidate through Candidate-#0 Consensus."""
    sl = (sql or "").strip().lower()
    if not sl.startswith(("select", "with")):
        return False
    if missing_cnt > 0 or cov < 0.70 or b1_rows_cnt == 0 or force_tags or range_issues or b1_audit:
        return True
    if _FAST_REGRESSION_SKIP_CONSENSUS or skip_trivial_consensus:
        return False
    if len(re.findall(r"\bselect\b", sl)) >= 2:
        return True
    if re.search(r"\b(?:join|group\s+by|having|union|intersect|except|over)\b", sl):
        return True
    if re.search(r"\b(?:count|sum|avg|min|max)\s*\(", sl):
        return True
    if re.search(r"\bor\b", sl):
        m_w = re.search(r"\bwhere\b(.*)$", sl)
        w_part = m_w.group(1).strip() if m_w else sl
        if not re.fullmatch(r"\(?[a-z0-9_.]+\s*=\s*'[^']+'\s+or\s+[a-z0-9_.]+\s*=\s*'[^']+'\)?", w_part):
            return True
    return False


def check_construct_guards(question: str, sql: str) -> List[str]:
    q = (question or "").lower()
    s = (sql or "").upper()
    tags = [tag for q_pat, s_pat, tag in CONSTRUCT_GUARDS if re.search(q_pat, q) and not re.search(s_pat, s)]
    if "missing_rank_window" in tags and re.search(
        r"\b(?:top|bottom|first|last)\s+(?:\d+|one|two|three|four|five)\b|\bfrom\s+.{1,45}\bto\s+(?:lowest|smallest|fewest|youngest|oldest|highest|largest|most)\b", q
    ):
        tags = [t for t in tags if t != "missing_rank_window"]
    if re.search(r"\b(?:including\s+zero|zero\s+if\s+none|zero\s+for\s+(?:none|unreviewed|those|accounts))\b", q):
        if re.search(r"\b(?:avg|average|sum|total)\b", q) and re.search(r"\b(?:AVG|SUM|TOTAL)\s*\(", s) and not re.search(r"\b(?:COALESCE|IFNULL)\b", s):
            tags.append("missing_coalesce")
    return tags
