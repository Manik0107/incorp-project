import re
from typing import Dict, Any, Optional

# ─── Identifier Patterns ────────────────────────────────────────────────────
PAN_REGEX = r"[A-Z]{5}[0-9]{4}[A-Z]"
AADHAAR_REGEX = r"\b\d{4}\s\d{4}\s\d{4}\b"
VID_REGEX = r"VID\s*[:\-]?\s*(\d{4}\s\d{4}\s\d{4}\s\d{4})"
ENROLMENT_REGEX = r"(?:Enrolment\s*No\.?|EID)\s*[:\-]?\s*(\d{4}/\d{5}/\d{5})"
DOB_REGEX = r"\b(\d{2})[/\-](\d{2})[/\-](\d{4})\b"
# Labeled DOB takes priority (e.g. "/DOB: 01/07/2006" or "DOB: 01/07/2006")
DOB_LABELED_REGEX = r"(?:DOB|Date\s+of\s+Birth)\s*[:/]\s*(\d{2}[/\-]\d{2}[/\-]\d{4})"

# ─── Personal Detail Patterns ────────────────────────────────────────────────
# Aadhaar: name after "To\n" block
NAME_AFTER_TO_REGEX = r"To\s*\n\s*([A-Z][a-zA-Z\s\.]+M?)\s*\n"
# Generic: "Name:" label
NAME_LABEL_REGEX = r"(?:Name|Full\s*Name)\s*[:\-]\s*([A-Z][a-zA-Z\s\.]+)"
# PAN card: name printed in ALL CAPS on the line immediately after the PAN number
# e.g. "BVIPM6758F\n\nMANIK MANAVENDDRA M"
PAN_NAME_AFTER_NUMBER_REGEX = r"[A-Z]{5}[0-9]{4}[A-Z]\s*\n+\s*([A-Z][A-Z\s]{4,40})"
# PAN bilingual label: "<hindi>/Name MANIK MANAVENDDRA M" or "/Name MANIK..."
PAN_NAME_LABEL_REGEX = r"(?:[^\n]*/)?\s*Name\s+([A-Z][A-Z\s]{2,40})"
# PAN fallback: any ALL CAPS line with 2+ words (not a header keyword)
ALL_CAPS_NAME_REGEX = r"^([A-Z][A-Z]+(?:\s+[A-Z]+){1,3})$"
# Father/Parent name on PAN: bilingual label e.g. "<hindi> / Father's Name MURALIDHARAN"
# Must stop at end of line — father name is typically a single surname
FATHER_NAME_LABEL_REGEX = r"(?:Father(?:'?s)?\s*Name|Parent\s*Name)\s+([A-Z][A-Z\s]{1,40}?)(?:\s*\n|$)"

GENDER_REGEX = r"\b(MALE|FEMALE|Male|Female|male|female)\b"
# PAN card gender: inferred from PAN 4th character (P=individual) — not reliable, skip
# PAN cards do NOT print gender; we will leave it null for PAN docs

# ─── Address Patterns ────────────────────────────────────────────────────────
VTC_REGEX = r"VTC\s*[:\-]?\s*([^\n,]+)"
DISTRICT_REGEX = r"(?:District|Dist(?:rict)?)\s*[:\-]?\s*([^\n,]+)"
STATE_REGEX = r"State\s*[:\-]?\s*([^\n,]+)"
PIN_REGEX = r"(?:PIN|PIN\s*Code|Pincode)\s*[:\-]?\s*(\d{6})"
PO_REGEX = r"PO\s*[:\-]?\s*([^\n,]+)"
# Mobile
MOBILE_REGEX = r"Mobile\s*[:\-]?\s*(\d{10})"


def clean_text(text: str) -> str:
    """Strip excessive whitespace but preserve newlines for block parsing."""
    if not text:
        return ""
    # Remove GLYPH artifacts that may survive preprocessing
    text = re.sub(r"GLYPH<[^>]+>", "", text)
    # Collapse multiple spaces (not newlines)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def normalize_dob(day: str, month: str, year: str) -> str:
    """Convert DD/MM/YYYY → YYYY-MM-DD. Handle US MM/DD/YYYY gracefully."""
    d, m = int(day), int(month)
    if m > 12 and d <= 12:
        # Swap day and month if it was MM/DD/YYYY
        day, month = month, day
    return f"{year}-{str(month).zfill(2)}-{str(day).zfill(2)}"


def extract_identifiers(text: str) -> Dict[str, Optional[str]]:
    """Deterministically extract all identification numbers."""
    identifiers: Dict[str, Optional[str]] = {
        "aadhaar_number": None,
        "vid_number": None,
        "enrolment_number": None,
        "pan_number": None,
        "passport_number": None,
        "dl_number": None,
    }

    aadhaar_matches = re.findall(AADHAAR_REGEX, text)
    if aadhaar_matches:
        # The real Aadhaar number appears multiple times; pick the first 12-digit one
        identifiers["aadhaar_number"] = aadhaar_matches[0]

    vid_match = re.search(VID_REGEX, text, re.IGNORECASE)
    if vid_match:
        identifiers["vid_number"] = vid_match.group(1).strip()

    enrolment_match = re.search(ENROLMENT_REGEX, text, re.IGNORECASE)
    if enrolment_match:
        identifiers["enrolment_number"] = enrolment_match.group(1).strip()

    pan_match = re.search(PAN_REGEX, text)
    if pan_match:
        identifiers["pan_number"] = pan_match.group(0).upper()

    return identifiers


# ─── Header keywords that are NOT names ─────────────────────────────────────
_PAN_HEADER_KEYWORDS = {
    "INCOME TAX DEPARTMENT", "GOVT OF INDIA", "GOVERNMENT OF INDIA",
    "PERMANENT ACCOUNT NUMBER", "PERMANENT ACCOUNT NUMBER CARD",
    "INCOME TAX", "TAX DEPARTMENT",
}


def _is_header(line: str) -> bool:
    return line.strip().upper() in _PAN_HEADER_KEYWORDS


def extract_personal_details(text: str, doc_type_hint: str = "unknown") -> Dict[str, Optional[str]]:
    """Extract name, DOB, gender, father name from document text."""
    details: Dict[str, Optional[str]] = {
        "full_name": None,
        "first_name": None,
        "last_name": None,
        "father_name": None,
        "date_of_birth": None,
        "gender": None,
        "nationality": None,
    }

    # ── Name Extraction ──────────────────────────────────────────────────────

    if doc_type_hint == "pan" or re.search(r"income\s+tax|permanent\s+account", text, re.IGNORECASE):
        # PAN Strategy 1: bilingual label "/ Name MANIK MANAVENDDRA M"
        pan_label_match = re.search(PAN_NAME_LABEL_REGEX, text)
        if pan_label_match:
            candidate = pan_label_match.group(1).strip()
            # Remove any trailing numbers/slash artifacts
            candidate = re.sub(r"[/\\|]+.*$", "", candidate).strip()
            if candidate and not _is_header(candidate) and len(candidate.split()) >= 2:
                details["full_name"] = candidate.title()

        if not details["full_name"]:
            # PAN Strategy 2: name printed in ALL CAPS immediately after PAN number
            pan_name_match = re.search(PAN_NAME_AFTER_NUMBER_REGEX, text)
            if pan_name_match:
                candidate = pan_name_match.group(1).strip()
                if not _is_header(candidate):
                    details["full_name"] = candidate.title()

        if not details["full_name"]:
            # PAN Strategy 3: scan ALL CAPS lines, skip known headers
            for line in text.split("\n"):
                line = line.strip()
                if re.fullmatch(r"[A-Z][A-Z\s]{4,40}", line) and not _is_header(line):
                    if len(line.split()) >= 2:
                        details["full_name"] = line.title()
                        break

        # Father's name: bilingual label "/ Father's Name MURALIDHARAN"
        father_label_match = re.search(FATHER_NAME_LABEL_REGEX, text, re.IGNORECASE)
        if father_label_match:
            fname = father_label_match.group(1).strip()
            fname = re.sub(r"[/\\|]+.*$", "", fname).strip()
            if fname and not _is_header(fname):
                details["father_name"] = fname.title()

        if not details["father_name"] and details["full_name"]:
            # Fallback: standalone ALL CAPS line right after the holder's name
            name_upper = details["full_name"].upper()
            name_pos = text.upper().find(name_upper)
            if name_pos != -1:
                after_name = text[name_pos + len(name_upper):].strip()
                for line in after_name.split("\n"):
                    line = line.strip()
                    if not line:
                        continue
                    if (re.fullmatch(r"[A-Z][A-Z\s]{1,40}", line)
                            and not _is_header(line)
                            and not re.search(r"\d", line)):
                        details["father_name"] = line.title()
                    break

    else:
        # Aadhaar Strategy 1: After "To\n"
        name_match = re.search(NAME_AFTER_TO_REGEX, text)
        if name_match:
            details["full_name"] = name_match.group(1).strip()
        else:
            # Aadhaar Strategy 2: "Name:" label
            name_match = re.search(NAME_LABEL_REGEX, text)
            if name_match:
                details["full_name"] = name_match.group(1).strip()

    # Split into first / last
    if details["full_name"]:
        parts = details["full_name"].split()
        if len(parts) >= 1:
            details["first_name"] = parts[0]
        if len(parts) >= 2:
            details["last_name"] = parts[-1]

    # ── DOB — prefer labeled "DOB:" / "Date of Birth" match ──────────────────
    labeled_dob = re.search(DOB_LABELED_REGEX, text, re.IGNORECASE)
    if labeled_dob:
        raw_dob = labeled_dob.group(1)
        parts = re.split(r"[/\-]", raw_dob)
        if len(parts) == 3:
            details["date_of_birth"] = normalize_dob(parts[0], parts[1], parts[2])
    else:
        all_dates = list(re.finditer(DOB_REGEX, text))
        if len(all_dates) >= 2:
            m = all_dates[1]
            details["date_of_birth"] = normalize_dob(m.group(1), m.group(2), m.group(3))
        elif all_dates:
            m = all_dates[0]
            details["date_of_birth"] = normalize_dob(m.group(1), m.group(2), m.group(3))

    # ── Gender ───────────────────────────────────────────────────────────────
    gender_match = re.search(GENDER_REGEX, text)
    if gender_match:
        g = gender_match.group(1).lower()
        details["gender"] = "male" if g == "male" else "female"
    # PAN cards do not print gender — leave null for PAN docs

    # ── Nationality ───────────────────────────────────────────────────────────
    if re.search(r"aadhaar|uidai|unique\s+identification", text, re.IGNORECASE):
        details["nationality"] = "Indian"
    elif re.search(r"income\s+tax|permanent\s+account|govt\s+of\s+india|government\s+of\s+india", text, re.IGNORECASE):
        details["nationality"] = "Indian"

    return details


def extract_address(text: str) -> Dict[str, Optional[str]]:
    """Extract structured address components from Aadhaar document text."""
    address: Dict[str, Optional[str]] = {
        "full_address": None,
        "city": None,
        "state": None,
        "postal_code": None,
        "country": None,
    }

    # ── Postal Code ──────────────────────────────────────────────────────────
    pin_match = re.search(PIN_REGEX, text, re.IGNORECASE)
    if pin_match:
        address["postal_code"] = pin_match.group(1).strip()

    # ── State ────────────────────────────────────────────────────────────────
    state_match = re.search(STATE_REGEX, text, re.IGNORECASE)
    if state_match:
        address["state"] = state_match.group(1).strip().title()

    # ── City from VTC or District ─────────────────────────────────────────────
    vtc_match = re.search(VTC_REGEX, text, re.IGNORECASE)
    if vtc_match:
        address["city"] = vtc_match.group(1).strip().title()
    else:
        dist_match = re.search(DISTRICT_REGEX, text, re.IGNORECASE)
        if dist_match:
            address["city"] = dist_match.group(1).strip().title()

    # ── Country (default for Aadhaar) ────────────────────────────────────────
    if re.search(r"india|aadhaar|uidai", text, re.IGNORECASE):
        address["country"] = "India"

    # ── Full Address Block ────────────────────────────────────────────────────
    # Aadhaar PDFs contain the address twice (Tamil + English).
    # Strategy: find all "To\n<Name>\n<address...>" blocks, pick the last
    # one which is the clean English version.
    to_blocks = list(re.finditer(r"^To\s*$", text, re.MULTILINE))
    addr_lines = []

    # Try extracting from the last "To" block (cleanest English address)
    if to_blocks:
        last_to_pos = to_blocks[-1].end()
        after_to = text[last_to_pos:].strip()
        raw_lines = after_to.split("\n")
        # Skip the name line (first non-empty line after "To")
        started = False
        for line in raw_lines:
            line = line.strip()
            if not line:
                continue
            if not started:
                started = True  # skip name line
                continue
            # Stop at Aadhaar number or VID or "Your Aadhaar"
            if re.search(r"Your Aadhaar|Aadhaar No\.|VID\s*:", line, re.IGNORECASE):
                break
            # Only keep ASCII-dominant lines (skip Tamil script lines)
            ascii_ratio = sum(1 for c in line if ord(c) < 128) / max(len(line), 1)
            if ascii_ratio >= 0.65 and line:
                addr_lines.append(line.rstrip(","))
            # Stop after PIN code
            if re.search(r"\b\d{6}\b", line):
                break

    if addr_lines:
        address["full_address"] = ", ".join(addr_lines[:6]) # Cap to prevent huge bloat
    else:
        # Fallback: scan all lines for structured address segments
        lines = text.split("\n")
        capturing = False
        captured_count = 0
        for line in lines:
            if captured_count > 5:
                break
            line = line.strip()
            if not capturing and re.search(
                r"\b(?:House|Road|Street|Nagar|Flat|Plot|Colony|Lane|Apartment|Avenue|Blvd)\b",
                line, re.IGNORECASE
            ):
                capturing = True
            if capturing and line:
                if len(line.split()) > 15: # Skip excessively long paragraphs
                    continue
                ascii_ratio = sum(1 for c in line if ord(c) < 128) / max(len(line), 1)
                if ascii_ratio >= 0.65:
                    addr_lines.append(line.rstrip(","))
                    captured_count += 1
                if re.search(r"\b\d{5,6}\b", line):
                    break
        if addr_lines:
            address["full_address"] = ", ".join(addr_lines)

    return address


def extract_metadata(raw_text: str, blocks: list = None) -> Dict[str, Any]:
    """
    Master rule engine: orchestrates all field extractors.
    Accepts full_text from DoclingEngine output.
    Detects document type early so doc-specific extraction strategies activate.
    """
    # ── Early document type detection ─────────────────────────────────────────
    identifiers = extract_identifiers(raw_text)
    if identifiers.get("aadhaar_number"):
        doc_type_hint = "aadhaar"
    elif identifiers.get("pan_number") or re.search(
        r"income\s+tax|permanent\s+account", raw_text, re.IGNORECASE
    ):
        doc_type_hint = "pan"
    else:
        doc_type_hint = "unknown"

    return {
        "identifiers": identifiers,
        "personal_details": extract_personal_details(raw_text, doc_type_hint=doc_type_hint),
        "address": extract_address(raw_text),
    }
