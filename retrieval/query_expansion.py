import re

# Add more as your questions/eval set need them.
ACRONYMS = {
    "AMF": "Access and Mobility Management Function",
    "SMF": "Session Management Function",
    "UPF": "User Plane Function",
    "PCF": "Policy Control Function",
    "UDM": "Unified Data Management",
    "AUSF": "Authentication Server Function",
    "NSSF": "Network Slice Selection Function",
    "NRF": "Network Repository Function",
    "PDU": "Protocol Data Unit",
    "QoS": "Quality of Service",
    "RAN": "Radio Access Network",
    "5QI": "5G QoS Identifier",
}

_REVERSE = {v.lower(): k for k, v in ACRONYMS.items()}
_ACRONYM_RE = re.compile(
    r"\b(" + "|".join(re.escape(a) for a in ACRONYMS) + r")\b",
    re.IGNORECASE,
)


def expand_query(query: str) -> str:
    """
    A query for "AMF" won't lexically match text that only ever spells
    out "Access and Mobility Management Function" (and vice versa).
    Append the alternate form so both dense and BM25 retrieval see it.
    """
    additions = []

    for match in _ACRONYM_RE.finditer(query):
        acronym = match.group(1).upper()
        full_form = ACRONYMS.get(acronym)
        if full_form and full_form.lower() not in query.lower():
            additions.append(full_form)

    for full_form, acronym in _REVERSE.items():
        if full_form in query.lower() and acronym not in query.upper():
            additions.append(acronym)

    if not additions:
        return query

    return query + " " + " ".join(additions)
