"""The one level-word list every model uses (owner: Nic).

Every model reads text masked by ``mask_text()``, so this file decides what
"level words removed" means for the whole project. After the Fri Nov 20
cut-off, a change here needs the group's agreement and a new split version
(``SPLIT_VERSION`` in data.py), because every result depends on it.
"""

import re

MASK_TOKEN = "[LEVEL]"

# The starting list from the execution plan. Matching is case-insensitive.
# Record every addition (and the evidence for it) in the change log below.
LEVEL_TERMS = [
    "entry level",
    "senior",
    "junior",
    "intern",
    "director",
    "Sr.",
    "Jr.",
    "new grad",
    "mid-senior",
]

# Change log: term, who, date, evidence (e.g. "top-30 Mid-Senior feature in the leak audit")
# - "new grad": also matches "new graduate(s)" (pattern change, no new term), Nic,
#   2026-12-03, mask review: "New Graduate Program" passed the mask unchanged.
# - "mid-senior": WayOfVishu, 2026-12-03, mask review: "Mid-Senior level" (the
#   posted label's own name) was masked as "Mid-[LEVEL] level", leaving "Mid-" as a
#   cue for the Mid-Senior class. Split version bumped to v2.

# Candidates to review during the leak audit (notebook 01, section 3). These are
# NOT masked unless moved into LEVEL_TERMS. Some carry real signal from the
# requirements (e.g. "lead a team of five"), which is what the models should
# learn, so only mask a term when it names the level itself.
CANDIDATE_TERMS = [
    "mid level",
    "executive",
    "vp",
    "vice president",
    "chief",
    "head of",
    "principal",
    "staff",
    "lead",
    "graduate",
    "trainee",
    "apprentice",
    "associate",
]


def build_pattern(terms=LEVEL_TERMS):
    """Compile one case-insensitive regex that matches any of the level terms.

    args:
        terms: list of level phrases
    outputs:
        pattern: a compiled re.Pattern
    """
    ####################################
    # Your implementation starts here. #
    ####################################
    # Things to get right (notebook 00, section 5 checks each one):
    # - escape each term (re.escape), and try longer terms first, so that a
    #   phrase is matched before a shorter term inside it;
    # - match whole words only: "intern" must not match "internal", and
    #   "director" must not match "directory";
    # - decide which variants each term covers, e.g. "entry level",
    #   "entry-level", and "entrylevel"; "intern", "interns", and "internship";
    #   "Sr." and "Sr" (a trailing "." needs care with \b);
    # - re.IGNORECASE.

    variants = {
        "entry level": r"entry[\s–—-]*level",
        "intern": r"intern(?:ships?|s)?",
        "director": r"directors?",
        "new grad": r"new[\s–—-]+grad(?:uate)?s?",
        "mid-senior": r"mid[\s–—-]*senior",
        "sr.": r"sr\.?",
        "jr.": r"jr\.?",
    }
    alternatives = []
    for term in sorted(terms, key=len, reverse=True):
        term = term.strip()
        if term:
            words = [re.escape(word) for word in term.split()]
            phrase = r"[\s–—-]+".join(words)
            alternatives.append(variants.get(term.casefold(), phrase))

    if not alternatives:
        return re.compile(r"(?!)")

    return re.compile(
        r"(?<!\w)(?:" + "|".join(alternatives) + r")(?!\w)",
        flags=re.IGNORECASE,
    )

    ##################################
    # Your implementation ends here. #
    ##################################


_DEFAULT_PATTERN = None


def mask_text(text, pattern=None):
    """Replace every level term in the text with MASK_TOKEN.

    args:
        text: a cleaned description
        pattern: a compiled pattern from build_pattern(); None uses LEVEL_TERMS
    outputs:
        masked: the text with each match replaced by MASK_TOKEN
    """
    global _DEFAULT_PATTERN
    if pattern is None:
        if _DEFAULT_PATTERN is None:
            _DEFAULT_PATTERN = build_pattern(LEVEL_TERMS)
        pattern = _DEFAULT_PATTERN

    ####################################
    # Your implementation starts here. #
    ####################################
    return pattern.sub(MASK_TOKEN, text)
    ##################################
    # Your implementation ends here. #
    ##################################


def find_unmasked(texts, terms=LEVEL_TERMS):
    """Find level words that survived masking, for the "grep 200 rows" sanity check.

    Search more loosely than build_pattern() does, e.g. a plain
    case-insensitive substring search for each term (without its punctuation),
    so that this catches variants the pattern misses. A person then reviews
    the hits: some are false alarms, such as "internal".

    args:
        texts: list of masked texts
        terms: the terms to look for
    outputs:
        hits: list of (position, matched_text, snippet) tuples, where position
              is the index in texts and snippet shows about 40 characters on
              either side of the match; MASK_TOKEN itself is never a hit
    """
    ####################################
    # Your implementation starts here. #
    ####################################
    alternatives = []
    for term in sorted(terms, key=len, reverse=True):
        words = term.strip().rstrip(".").split()
        if not words:
            continue
        phrase = r"[\s–—-]*".join(re.escape(word) for word in words)
        if len(phrase) <= 2:
            phrase = rf"(?<!\w){phrase}(?!\w)"
        alternatives.append(phrase)

    if not alternatives:
        return []

    audit_pattern = re.compile("|".join(alternatives), flags=re.IGNORECASE)
    mask_pattern = re.compile(re.escape(MASK_TOKEN), flags=re.IGNORECASE)
    hits = []
    for position, text in enumerate(texts):
        searchable = mask_pattern.sub(" " * len(MASK_TOKEN), text)
        for match in audit_pattern.finditer(searchable):
            start, end = match.span()
            snippet = text[max(0, start - 40):end + 40]
            hits.append((position, text[start:end], snippet))
    return hits
    ##################################
    # Your implementation ends here. #
    ##################################
