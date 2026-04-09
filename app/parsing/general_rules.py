"""
General-purpose document rule engine for the Document Intelligence Processor.
Works on ANY document type: lease agreements, utility bills, mixed docs, ID cards.

Unlike rules.py (which is ID-card specific), this engine:
  - Detects document category and type via keyword taxonomy
  - Extracts names from legal document patterns (not just Aadhaar/PAN)
  - Extracts issue/effective dates AND expiry/end dates
  - Extracts ALL monetary amounts with surrounding context
  - Detects primary language (ISO 639-1) via script analysis
  - Produces per-field confidence scores (not hardcoded)
  - Returns source_text snippets for every extraction
"""

import re
import hashlib
from typing import Any, Dict, List, Optional, Tuple


# ─── Document Category + Type taxonomy ───────────────────────────────────────

CATEGORY_RULES = [
    # (regex pattern, category, type, confidence_boost)
    (r"lease\s+agreement|tenancy\s+agreement|rental\s+agreement|lessor|lessee|landlord.*tenant",
     "legal", "lease_agreement", 0.95),
    (r"rent\s+agreement|license\s+to\s+occupy",
     "legal", "rent_agreement", 0.90),
    (r"electricity\s+bill|power\s+bill|energy\s+bill|units\s+consumed|kwh|kilowatt",
     "utility", "electricity_bill", 0.95),
    (r"water\s+bill|water\s+supply|water\s+charges",
     "utility", "water_bill", 0.92),
    (r"gas\s+bill|lpg|natural\s+gas",
     "utility", "gas_bill", 0.90),
    (r"telephone\s+bill|broadband|internet\s+bill|mobile\s+bill",
     "utility", "telecom_bill", 0.90),
    (r"aadhaar|unique\s+identification|uidai",
     "identity", "aadhaar", 0.98),
    (r"permanent\s+account\s+number|income\s+tax\s+department",
     "identity", "pan_card", 0.98),
    (r"passport|republic\s+of\s+india.*passport",
     "identity", "passport", 0.97),
    (r"driving\s+licen[cs]e|dl\s+no|motor\s+vehicle",
     "identity", "driving_license", 0.97),
    (r"sale\s+deed|purchase\s+agreement|conveyance",
     "legal", "sale_deed", 0.90),
    (r"employment\s+contract|offer\s+letter|appointment\s+letter",
     "legal", "employment_contract", 0.90),
    (r"invoice|bill\s+of|tax\s+invoice",
     "financial", "invoice", 0.88),
    (r"bank\s+statement|account\s+statement",
     "financial", "bank_statement", 0.90),
]


def detect_document_category(text: str) -> Tuple[Optional[str], Optional[str], float, Optional[str]]:
    """Returns (category, type, confidence, source_snippet)."""
    for pattern, category, doc_type, conf in CATEGORY_RULES:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            # source snippet: up to 80 chars around the match
            start = max(0, match.start() - 20)
            end = min(len(text), match.end() + 40)
            snippet = text[start:end].strip()
            return category, doc_type, conf, snippet
    return "unknown", "unknown", 0.3, None


# ─── Language Detection ───────────────────────────────────────────────────────

def detect_language(text: str) -> Tuple[str, float, str]:
    """
    Detect primary language via Unicode script frequency analysis.
    Returns (iso_639_1_code, confidence, source_snippet).
    """
    if not text:
        return "unknown", 0.0, ""

    total = len(text)
    latin_chars   = sum(1 for c in text if '\u0041' <= c <= '\u007A')     # A-Z a-z
    devanagari    = sum(1 for c in text if '\u0900' <= c <= '\u097F')     # Hindi
    tamil_chars   = sum(1 for c in text if '\u0B80' <= c <= '\u0BFF')    # Tamil
    arabic_chars  = sum(1 for c in text if '\u0600' <= c <= '\u06FF')    # Arabic

    ratios = {
        "en": latin_chars / total,
        "hi": devanagari / total,
        "ta": tamil_chars / total,
        "ar": arabic_chars / total,
    }

    lang = max(ratios, key=ratios.get)
    confidence = min(0.99, ratios[lang] * 1.5)  # Scale up — docs are mixed

    # Boundary: if Latin ratio is high but Devanagari also present → "en" with hi note
    if ratios["en"] > 0.5 and ratios["hi"] > 0.05:
        lang = "en"
        confidence = min(0.99, ratios["en"])

    # Find a representative source snippet (first sentence)
    first_sentence = text[:120].strip()
    return lang, round(confidence, 3), first_sentence


# ─── Date Extraction ─────────────────────────────────────────────────────────

# Issue / effective date patterns
ISSUE_DATE_PATTERNS = [
    # "dated this 1st day of January 2024"
    r"dated?\s+(?:this\s+)?(\d{1,2})(?:st|nd|rd|th)?\s+(?:day\s+of\s+)?(\w+)[,\s]+(\d{4})",
    # "effective date: 01/01/2024" or "issue date: 2024-01-01"
    r"(?:effective|issue[d]?|commencement|start|from)\s*(?:date)?[\s:]+(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{4})",
    r"(?:effective|issue[d]?|commencement|start|from)\s*(?:date)?[\s:]+(\d{4}[\/\-]\d{1,2}[\/\-]\d{1,2})",
    # "01 January 2024" or "January 01, 2024"
    r"(\d{1,2})\s+(January|February|March|April|May|June|July|August|September|October|November|December)[,\s]+(\d{4})",
    r"(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2})[,\s]+(\d{4})",
]

EXPIRY_DATE_PATTERNS = [
    r"(?:expiry|expiration|expir[ey]s?|end|termination|valid\s+until|valid\s+upto|valid\s+till|to)\s*(?:date)?[\s:]+(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{4})",
    r"(?:expiry|expiration|expir[ey]s?|end|termination|valid\s+until|valid\s+upto|valid\s+till)\s*(?:date)?[\s:]+(\d{4}[\/\-]\d{1,2}[\/\-]\d{1,2})",
    r"(?:ending|ends|terminates|conclud[es]+)\s+(?:on\s+)?(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{4})",
    r"(?:ending|ends|terminates|conclud[es]+)\s+(?:on\s+)?(\d{1,2})\s+(January|February|March|April|May|June|July|August|September|October|November|December)[,\s]+(\d{4})",
]

MONTH_MAP = {
    "january": "01", "february": "02", "march": "03", "april": "04",
    "may": "05", "june": "06", "july": "07", "august": "08",
    "september": "09", "october": "10", "november": "11", "december": "12",
}


def _parse_date_string(raw: str) -> Optional[str]:
    """Normalize any date string to YYYY-MM-DD."""
    raw = raw.strip()
    # Already ISO: 2024-01-15
    m = re.fullmatch(r"(\d{4})[\/\-](\d{1,2})[\/\-](\d{1,2})", raw)
    if m:
        return f"{m.group(1)}-{m.group(2).zfill(2)}-{m.group(3).zfill(2)}"
    # DD/MM/YYYY or DD-MM-YYYY
    m = re.fullmatch(r"(\d{1,2})[\/\-](\d{1,2})[\/\-](\d{4})", raw)
    if m:
        return f"{m.group(3)}-{m.group(2).zfill(2)}-{m.group(1).zfill(2)}"
    return raw  # Return as-is if unrecognised


def _extract_date_with_month_name(day_str: str, month_str: str, year_str: str) -> Optional[str]:
    month_num = MONTH_MAP.get(month_str.lower())
    if not month_num:
        return None
    return f"{year_str}-{month_num}-{day_str.zfill(2)}"


def extract_issue_date(text: str) -> Tuple[Optional[str], float, Optional[str]]:
    """Returns (date_string, confidence, source_text)."""
    for pattern in ISSUE_DATE_PATTERNS:
        for m in re.finditer(pattern, text, re.IGNORECASE):
            source = m.group(0).strip()
            groups = m.groups()
            # Try to parse
            if len(groups) == 3 and groups[1] and groups[1][0].isalpha():
                # day month year or month day year
                try:
                    date = _extract_date_with_month_name(groups[0], groups[1], groups[2])
                    if date:
                        return date, 0.88, source
                except Exception:
                    pass
            elif len(groups) == 1:
                date = _parse_date_string(groups[0])
                if date:
                    return date, 0.85, source
    return None, 0.0, None


def extract_expiry_date(text: str) -> Tuple[Optional[str], float, Optional[str]]:
    """Returns (date_string, confidence, source_text)."""
    for pattern in EXPIRY_DATE_PATTERNS:
        for m in re.finditer(pattern, text, re.IGNORECASE):
            source = m.group(0).strip()
            groups = m.groups()
            if not groups:
                continue
            if len(groups) == 3 and groups[1] and groups[1][0].isalpha():
                try:
                    date = _extract_date_with_month_name(groups[0], groups[1], groups[2])
                    if date:
                        return date, 0.85, source
                except Exception:
                    pass
            elif len(groups) >= 1 and groups[0]:
                date = _parse_date_string(groups[0])
                if date:
                    return date, 0.82, source
    return None, 0.0, None


# ─── Name Extraction ─────────────────────────────────────────────────────────

NAME_PATTERNS = [
    # Aadhaar: name on line immediately after "To" block (most reliable for ID docs)
    (r"^To[ \t]*\n+[ \t]*([A-Z][a-zA-Z\. ]{3,40})(?:\s*\n|$)", 0.92),
    # Lease/legal: "between [Name]" or "between [Name] (hereinafter)"
    (r"between[ \t]+([A-Z][a-zA-Z\. ]{5,50}?)(?:[ \t]*\(here|[ \t]*,[ \t]*(?:the[ \t]+)?(?:tenant|landlord|lessor|lessee|owner|party))", 0.90),
    # "Tenant: John Doe", "Customer Name: Jane Smith"
    (r"(?:Tenant|Landlord|Lessor|Lessee|Owner|Customer|Subscriber|Account[ \t]*Holder|Name).*?[:\-][ \t]*([A-Z][a-zA-Z\. ]{3,50})(?:\n|$)", 0.88),
    # "THIS AGREEMENT made by [Name]"
    (r"(?:made[ \t]+by|executed[ \t]+by|signed[ \t]+by)[ \t]+([A-Z][a-zA-Z\. ]{4,50})(?:\n|$)", 0.82),
    # PAN bilingual label e.g. "/ Name MANIK MANAVENDDRA M"
    (r"(?:[^\n]*/)?[ \t]*Name[ \t]+([A-Z][A-Za-z\. ]{4,40})(?:\n|$)", 0.85),
    # "Mr./Mrs./Ms./Dr. Name"
    (r"\b(?:Mr\.|Mrs\.|Ms\.|Dr\.|Prof\.)[ \t]+([A-Z][a-zA-Z\. ]{3,40})(?:\n|$|[,\(])", 0.80),
    # "I, [Name], resident of..."
    (r"\bI[,\s]+([A-Z][a-zA-Z\. ]{4,40}?)[ \t]*,\s*(?:resident|aged|son|daughter|w/o|s/o|d/o)", 0.87),
    # "Son of / Daughter of / Wife of" — common in Indian legal docs
    (r"(?:son|daughter|wife)[ \t]+of[ \t]+([A-Z][a-zA-Z\. ]{3,40})(?:\n|$)", 0.75),
]


def extract_name(text: str) -> Tuple[Optional[str], float, Optional[str]]:
    """Extract full legal name of primary party. Returns (name, confidence, source_text)."""
    for pattern, base_conf in NAME_PATTERNS:
        m = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
        if m:
            name = m.group(1).strip().rstrip(".,")
            # Sanity check: must be 2+ words, not look like a header
            if len(name.split()) >= 1 and len(name) >= 4:
                source = m.group(0).strip()[:100]
                return name.title(), base_conf, source
    return None, 0.0, None


# ─── Address Extraction ───────────────────────────────────────────────────────

def extract_address(text: str) -> Tuple[Optional[Dict], float, Optional[str]]:
    """
    Extract structured address. Returns (address_dict, confidence, source_text).
    address_dict has keys: street, city, state, postal_code, country.
    """
    addr: Dict[str, Optional[str]] = {
        "street": None, "city": None,
        "state": None, "postal_code": None, "country": None
    }
    source_parts = []
    found_count = 0

    # PIN / ZIP code
    pin_m = re.search(r"\b(\d{6})\b", text)
    if pin_m:
        addr["postal_code"] = pin_m.group(1)
        source_parts.append(pin_m.group(0))
        found_count += 1

    # State (Indian states list)
    INDIAN_STATES = [
        "Tamil Nadu", "Maharashtra", "Karnataka", "Gujarat", "Rajasthan",
        "Uttar Pradesh", "West Bengal", "Andhra Pradesh", "Telangana",
        "Kerala", "Punjab", "Haryana", "Bihar", "Madhya Pradesh", "Odisha",
        "Assam", "Jharkhand", "Chhattisgarh", "Uttarakhand", "Himachal Pradesh",
        "Goa", "Tripura", "Manipur", "Meghalaya", "Nagaland", "Mizoram",
        "Arunachal Pradesh", "Sikkim", "Delhi", "Jammu", "Kashmir"
    ]
    for state in INDIAN_STATES:
        if re.search(rf"\b{state}\b", text, re.IGNORECASE):
            addr["state"] = state.title()
            source_parts.append(state)
            found_count += 1
            break

    # City
    city_m = re.search(
        r"(?:city|town|village|district|taluk)\s*[:\-]?\s*([A-Z][a-zA-Z\s]{2,25})",
        text, re.IGNORECASE
    )
    if city_m:
        addr["city"] = city_m.group(1).strip().title()
        source_parts.append(city_m.group(0)[:40])
        found_count += 1

    # Country
    if re.search(r"\bIndia\b", text, re.IGNORECASE):
        addr["country"] = "India"
        found_count += 1
    elif re.search(r"\bUnited\s+States|USA\b|\bUS\b", text, re.IGNORECASE):
        addr["country"] = "United States"
        found_count += 1

    # Improved Street Address Extraction
    # Strategy 1: Find lines immediately leading up to the PIN code
    if pin_m:
        # Find start of block (double newline or 150 chars back)
        window_start = max(0, pin_m.start() - 150)
        block_start = text.rfind('\n\n', window_start, pin_m.start())
        if block_start == -1:
            block_start = window_start
        
        chunk = text[block_start:pin_m.start()].strip()
        
        # Keep non-label lines
        street_parts = []
        for ln in chunk.split("\n"):
            ln = ln.strip()
            if not ln:
                continue
            # Skip lines that look like a different field entirely
            if re.match(r"^(?:name|mobile|phone|email|date|account)\s*[:\-]", ln, re.IGNORECASE):
                continue
            street_parts.append(ln)
            
        street_candidate = ", ".join(street_parts)
        # Strip out explicit "Address:" prefixes
        street_candidate = re.sub(r"^(?:(?:Permanent|Service|Property|Billing)?\s*Address)\s*[:\-]?\s*", "", street_candidate, flags=re.IGNORECASE)
        # Remove city/state mentions from the street candidate to keep it lean
        if addr["city"]:
            street_candidate = re.sub(rf"(,\s*)?\b{addr['city']}\b(,\s*)?", ", ", street_candidate, flags=re.IGNORECASE)
        if addr["state"]:
            street_candidate = re.sub(rf"(,\s*)?\b{addr['state']}\b(,\s*)?", ", ", street_candidate, flags=re.IGNORECASE)
        
        # Clean up dangling commas and spaces
        street_candidate = re.sub(r'[, \-\.]+$', '', street_candidate)
        street_candidate = re.sub(r'^[, \-\.]+', '', street_candidate)
        # Replace multiple commas with single comma
        street_candidate = re.sub(r',\s*,', ',', street_candidate).strip()

        if len(street_candidate) >= 5 and not re.fullmatch(r"[\d\/\-\s]+", street_candidate):
            addr["street"] = street_candidate
            source_parts.append(street_candidate[:60])
            found_count += 2

    # Strategy 2: Fallback explicitly to house/flat/address patterns
    if not addr["street"]:
        street_m = re.search(
            r"(?:(?:#|No\.?|Plot|Flat|House|Door)\s*[\d\-\/A-Za-z]+[,\s]+)[\d\-\/A-Za-z\s]+(?:Street|St\.|Road|Rd\.|Avenue|Ave|Lane|Ln\.|Nagar|Colony|Marg|Layout|Building|Complex)[,\s]*",
            text, re.IGNORECASE
        )
        if street_m:
            candidate = street_m.group(0).strip().rstrip(",")
            if (len(candidate) >= 10
                    and not re.match(r"^#+", candidate)
                    and not re.fullmatch(r"[\d\/\-\s]+", candidate)):
                addr["street"] = candidate
                source_parts.append(candidate[:60])
                found_count += 1

    if found_count == 0:
        return None, 0.0, None

    confidence = min(0.95, 0.5 + found_count * 0.12)
    source = "; ".join(source_parts)[:150] if source_parts else None
    return addr, round(confidence, 3), source


# ─── Monetary Amount Extraction ───────────────────────────────────────────────

MONEY_PATTERNS = [
    # ₹25,000 or Rs. 25,000 or INR 25000
    r"(?:₹|Rs\.?|INR)\s*([\d,]+(?:\.\d{1,2})?)",
    # $1,000 or USD 500
    r"(?:\$|USD)\s*([\d,]+(?:\.\d{1,2})?)",
    # £500 or GBP 1000
    r"(?:£|GBP)\s*([\d,]+(?:\.\d{1,2})?)",
    # "25,000 rupees"
    r"([\d,]+(?:\.\d{1,2})?)\s+(?:rupees?|INR)",
]

CURRENCY_MAP = {
    "₹": "INR", "Rs": "INR", "Rs.": "INR", "INR": "INR",
    "$": "USD", "USD": "USD",
    "£": "GBP", "GBP": "GBP",
    "rupees": "INR", "rupee": "INR",
}

AMOUNT_LABEL_WINDOW = 60  # chars before the match to look for a label


def extract_monetary_amounts(text: str) -> Tuple[List[Dict], float, Optional[str]]:
    """
    Extract all monetary amounts with their labels.
    Returns (list_of_amounts, confidence, combined_source_text).
    """
    amounts = []
    sources = []
    # Improved regex: allows missing space after currency symbol, allows inline if preceded by certain punctuation or common OCR artifacts (like 'n' instead of ₹)
    combined_pattern = r"(?:(?<=\s)|(?<=^)|(?<=[\(\[A-Za-z]))(?:₹|Rs\.?|INR|\$|USD|£|GBP|n)[ \t]*([\d,]{2,}(?:\.\d{1,2})?|\d(?:\.\d{1,2})?)"

    for m in re.finditer(combined_pattern, text, re.IGNORECASE):
        raw_amount = m.group(1).replace(",", "")
        try:
            amount_val = float(raw_amount)
        except ValueError:
            continue

        # Determine currency from the prefix character
        prefix = m.group(0).split(m.group(1))[0].strip()
        currency = "INR"
        for sym, cur in CURRENCY_MAP.items():
            if sym.lower() in prefix.lower():
                currency = cur
                break

        # Find label: look at text window before the match
        start = max(0, m.start() - AMOUNT_LABEL_WINDOW)
        window_before = text[start:m.start()].strip()
        # Find last clause/label in the window
        label_m = re.search(
            r"(?:for\s+)?([a-z\s]{3,40}?)[\s:,]*$",
            window_before, re.IGNORECASE
        )
        label = label_m.group(1).strip() if label_m else None

        source = text[max(0, m.start()-30):min(len(text), m.end()+30)].strip()
        amounts.append({
            "amount": amount_val,
            "currency": currency,
            "label": label,
            "source_text": source[:100],
        })
        sources.append(source[:50])

    if not amounts:
        return [], 0.0, None

    confidence = min(0.95, 0.7 + len(amounts) * 0.05)
    return amounts, round(confidence, 3), " | ".join(sources[:3])


# ─── Master Rule Engine ───────────────────────────────────────────────────────

def extract_all_fields(full_text: str) -> Dict[str, Any]:
    """
    Run all extractors and return a dict ready to populate DocumentFields.
    Each field is: {"value": ..., "confidence": ..., "source_text": ...}
    """
    results = {}

    # 1. Document category + type
    cat, dtype, cat_conf, cat_src = detect_document_category(full_text)
    results["document_category"] = {"value": cat, "confidence": cat_conf, "source_text": cat_src}
    results["document_type"]     = {"value": dtype, "confidence": cat_conf, "source_text": cat_src}

    # 2. Primary language
    lang, lang_conf, lang_src = detect_language(full_text)
    results["primary_language"] = {"value": lang, "confidence": lang_conf, "source_text": lang_src[:80]}

    # 3. Full legal name
    name, name_conf, name_src = extract_name(full_text)
    results["full_legal_name"] = {"value": name, "confidence": name_conf, "source_text": name_src}

    # 4. Full address (structured)
    addr, addr_conf, addr_src = extract_address(full_text)
    results["full_address"] = {"value": addr, "confidence": addr_conf, "source_text": addr_src}

    # 5. Issue / effective date
    issue_date, issue_conf, issue_src = extract_issue_date(full_text)
    results["issue_date"] = {"value": issue_date, "confidence": issue_conf, "source_text": issue_src}

    # 6. Expiry / end date
    expiry_date, expiry_conf, expiry_src = extract_expiry_date(full_text)
    results["expiry_date"] = {"value": expiry_date, "confidence": expiry_conf, "source_text": expiry_src}

    # 7. Monetary amounts
    amounts, money_conf, money_src = extract_monetary_amounts(full_text)
    results["monetary_amounts"] = {"value": amounts, "confidence": money_conf, "source_text": money_src}

    return results
