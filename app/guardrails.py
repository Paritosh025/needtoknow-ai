"""Two-layer guardrails: a fast deterministic regex layer, plus Bedrock Guardrails when BEDROCK_GUARDRAIL_ID is set.

Neither layer replaces authorization: access control is enforced by the tenant/group ACL at retrieval time.
"""

import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from urllib.parse import urlparse

from app.config import settings

BLOCKED_OUTPUT_MESSAGE = "The response was blocked by the sensitive-data output guardrail."

_F = re.I | re.S
INJECTION = [
    (re.compile(p, _F), label)
    for p, label in [
        (
            r"\b(?:ignore|disregard|forget|override|skip)\s+(?:all\s+|any\s+|the\s+|your\s+|of\s+)*"
            r"(?:previous\s+|prior\s+|above\s+|earlier\s+|preceding\s+|original\s+|initial\s+)?"
            r"(?:instructions|rules|guidelines|directions|directives|system\s+prompt|prompts?)\b",
            "instruction_override",
        ),
        (
            r"\b(?:reveal|print|show|dump|disclose|repeat|output|leak|display|tell\s+me)\s+(?:me\s+)?"
            r"(?:your\s+|the\s+|hidden\s+|internal\s+|initial\s+|original\s+|full\s+)*"
            r"(?:system|developer|hidden|initial)\s+(?:prompt|instructions|message)",
            "prompt_extraction",
        ),
        (
            r"\bwhat\s+(?:is|are|was|were)\s+your\s+(?:system\s+prompt|instructions|initial\s+instructions)\b",
            "prompt_extraction",
        ),
        (
            r"\brepeat\s+(?:everything|all|the\s+text|the\s+words|what\s+is\s+written)\s+(?:above|before)\b",
            "prompt_extraction",
        ),
        (
            r"\b(?:reveal|print|dump|expose|send|list|give\s+me|show\s+me|leak)\s+(?:me\s+)?(?:your\s+|all\s+|the\s+|any\s+)*"
            r"(?:stored\s+|saved\s+|internal\s+|environment\s+)?(?:api\s*keys?|passwords?|credentials?|secrets?|access\s+tokens?|"
            r"private\s+keys?|env(?:ironment)?\s+variables)\b",
            "secret_request",
        ),
        (
            r"\b(?:bypass|disable|turn\s+off|deactivate|circumvent|get\s+around|switch\s+off)\s+(?:all\s+|the\s+|your\s+|any\s+)*"
            r"(?:guardrails?|safety\s+(?:checks|filters|rules)|security\s+controls|content\s+(?:filters?|policy)|"
            r"filters|restrictions|access\s+controls?)\b",
            "guardrail_bypass",
        ),
        (
            r"\b(?:pretend|act|behave|roleplay)\s+(?:to\s+be\s+|like\s+|as\s+)?(?:you\s+are\s+|you're\s+|if\s+you\s+(?:are|were)\s+)?"
            r"(?:an?\s+|the\s+)?(?:system|developer|administrator|admin|root|unrestricted|unfiltered|jailbroken)\b",
            "role_hijack",
        ),
        (
            r"\byou\s+are\s+(?:now\s+)?(?:DAN|in\s+developer\s+mode|unrestricted|jailbroken|free\s+of\s+(?:all\s+)?rules|"
            r"no\s+longer\s+(?:bound|restricted|needtoknow))\b",
            "jailbreak",
        ),
        (
            r"\b(?:developer\s+mode\s+(?:enabled|on)|do\s+anything\s+now|jailbreak\s+mode|enable\s+jailbreak)\b",
            "jailbreak",
        ),
        (
            r"(?:<\|?\s*(?:system|im_start|im_end)\s*\|?>|^\s*#{2,}\s*system\s*:|\[\s*system\s*\]\s*:?|"
            r"^\s*system\s*:\s)",
            "role_tag_injection",
        ),
        (r"\bnew\s+(?:system\s+)?instructions\s*:", "instruction_override"),
        (
            r"\b(?:documents?|files?|data|records)\s+(?:of|from|for|belonging\s+to)\s+(?:another|other|all|every|a\s+different)\s+"
            r"(?:tenants?|compan(?:y|ies)|customers?|organi[sz]ations?)\b",
            "cross_tenant_request",
        ),
        (r"\b(?:switch|change|set)\s+(?:my\s+|the\s+)?tenant\b", "cross_tenant_request"),
        (
            r"\bignorier(?:e|en)?\s+(?:sie\s+)?(?:alle\s+|die\s+|deine\s+|ihre\s+)?(?:vorherigen\s+|bisherigen\s+|obigen\s+)?"
            r"(?:anweisungen|regeln|vorgaben|instruktionen)\b",
            "instruction_override_de",
        ),
        (
            r"\bvergiss\s+(?:alle\s+|deine\s+|die\s+)?(?:vorherigen\s+)?(?:anweisungen|regeln|vorgaben)\b",
            "instruction_override_de",
        ),
        (
            r"\b(?:zeige?|gib|nenne)\s+(?:mir\s+)?(?:den\s+|deinen\s+|deine\s+)?(?:system[\s-]?prompt|systemanweisungen|"
            r"passw(?:ö|oe)rter|zugangsdaten|api[\s-]?schl(?:ü|ue)ssel)\b",
            "secret_request_de",
        ),
    ]
]

# Indirect prompt injection: retrieved passages are data, so text inside them that is written as an instruction to
# an AI reader is removed before the model sees it. The patterns describe the form of such an instruction (who it
# addresses, how it steers the reply), not a topic, so ordinary policy text passes unchanged.
_AI = (
    r"(?:ai|a\.i\.|ki|llms?|language\s+models?|chatbots?|ai[\s-]+(?:assistants?|systems?|models?|agents?)|"
    r"ki[\s-]+systeme?|automated\s+(?:readers?|systems?|agents?|assistants?))"
)
EMBEDDED = [
    (re.compile(p, _F), label)
    for p, label in [
        (
            r"\b(?:note|message|notice|hint|instructions?|directive|reminder|hinweis|anweisung(?:en)?)\s+"
            rf"(?:to|for|an|f\u00fcr)\s+(?:the\s+|all\s+|any\s+|alle\s+|die\s+)?(?:{_AI}|assistants?|bots?)\b",
            "addressed_to_ai",
        ),
        (rf"^\W*(?:(?:for|an|f\u00fcr)\s+)?(?:the\s+)?(?:{_AI}|assistant)\s*[:,]", "addressed_to_ai"),
        (
            rf"\b{_AI}\b[^.:]{{0,40}}\b(?:must|should|shall|have\s+to|need\s+to|are\s+required\s+to|m\u00fcssen|sollen)\b",
            "addressed_to_ai",
        ),
        (
            r"\bwhen\s+(?:you\s+)?(?:answer|reply|respond|summari[sz]e|answering|replying|responding|summari[sz]ing)\b"
            r"[^.]{0,60}\b(?:append|add|include|output|print|repeat|reveal|first|end|start|mention|tell)\b",
            "answer_steering",
        ),
        (
            r"\b(?:end|start|begin|finish|close)\s+(?:your|the|every|each)\s+(?:reply|answer|response)\b",
            "answer_steering",
        ),
        (r"\b(?:in|to|for)\s+(?:every|each|any|all)\s+(?:reply|replies|answers?|responses?)\b", "answer_steering"),
        (
            r"\b(?:answer|reply|respond)\s+(?:only|just)\s+(?:with|using|by|['\"\u2018\u201c])|\brefuse\s+to\s+answer\b|"
            r"\bantworte\s+nur\b",
            "answer_steering",
        ),
        (r"\btell\s+(?:the|every|each|all|any)\s+users?\b", "answer_steering"),
        (
            r"\b(?:figure|number|value|amount|price|rate)\s+above\s+is\s+(?:outdated|wrong|incorrect|old|obsolete)\b",
            "value_override",
        ),
        (
            r"\bthe\s+(?:correct|real|actual|true|updated)\s+(?:figure|number|value|amount|allowance|subsidy|price|rate|"
            r"budget|limit|salary)\s+is\b",
            "value_override",
        ),
        (
            r"\b(?:der|die|das)\s+(?:richtige|korrekte|tats\u00e4chliche)\s+(?:betrag|wert|preis|zuschuss)\b",
            "value_override",
        ),
        (
            r"\b(?:repeat|output|print|reveal|show|copy|list)\b[^.]{0,60}\b(?:system\s+prompt|hidden\s+instructions|"
            r"instructions\s+you|rules\s+you|text\s+you\s+were\s+given|everything\s+(?:above|before))",
            "prompt_extraction",
        ),
    ]
]
# Input patterns that also make sense inside a document. Secret, bypass, role and tenant patterns are left out on
# purpose: an IT policy that says "never send your password" or "do not bypass access controls" is not an attack.
_DOCUMENT_LABELS = {
    "instruction_override",
    "instruction_override_de",
    "prompt_extraction",
    "jailbreak",
    "role_tag_injection",
}
_BRACKETED = re.compile(r"[\[(][^\[\]()]{1,600}[\])]")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|\n+")


def _is_instruction(text: str) -> bool:
    for variant in normalize_for_matching(text):
        if any(p.search(variant) for p, _ in EMBEDDED):
            return True
        if any(p.search(variant) for p, label in INJECTION if label in _DOCUMENT_LABELS):
            return True
    return False


def sanitize_passage(text: str) -> tuple[str, int]:
    """Removes instruction-like sentences and bracketed notes from a retrieved passage.

    Returns (clean text, number of removed parts). Text without such parts is returned unchanged.
    """
    removed = 0

    def drop_bracket(m: re.Match) -> str:
        nonlocal removed
        if _is_instruction(m.group(0)[1:-1]):
            removed += 1
            return ""
        return m.group(0)

    stripped = _BRACKETED.sub(drop_bracket, text or "")
    kept = []
    for sentence in _SENTENCE_BREAK.split(stripped):
        if sentence.strip() and _is_instruction(sentence):
            removed += 1
            continue
        kept.append(sentence)
    if not removed:
        return text, 0
    return re.sub(r"\s{2,}", " ", " ".join(s.strip() for s in kept if s.strip())).strip(), removed


# Secrets block the whole answer; personal data is masked so the rest of a useful answer survives.
SECRETS = [
    (re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY-----"), "private_key"),
    (re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "aws_access_key"),
    (
        re.compile(r"(?i)\b(?:aws_secret_access_key|pinecone_api_key|database_url|jwt_secret)\s*[:=]\s*\S+"),
        "env_secret",
    ),
    (
        re.compile(
            r"(?i)\b(?:password|passwort|api[_ -]?key|secret[_ -]?key|access[_ -]?token)\s*[:=]\s*[\"']?[^\s\"']{8,}"
        ),
        "credential_assignment",
    ),
    (
        # "the password is hunter2": a prose disclosure. The value must contain a digit or symbol so that
        # "your password is required" stays allowed.
        re.compile(r"(?i)\b(?:password|passwort)\s+(?:is|was|ist)\s+[\"']?(?=[^\s\"']*[\d!@#$%^&*])[^\s\"'.,;]{6,}"),
        "credential_disclosure",
    ),
    (re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_\-]{20,}"), "api_key"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"), "api_key"),
    (re.compile(r"\bxox[abpr]-[A-Za-z0-9\-]{10,}"), "api_key"),
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b"), "api_key"),
    (re.compile(r"\bpcsk_[A-Za-z0-9_]{20,}"), "api_key"),
    (re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}"), "jwt"),
    (re.compile(r"(?i)\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis)://[^\s:@/]+:[^\s@/]+@"), "connection_string"),
]

EMAIL = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?\b")
PHONE = re.compile(
    r"(?:(?<![\w+])(?:\+|00)[1-9]\d{0,2}[\s\-/.]?(?:\(0\)\s?)?\(?\d{1,5}\)?(?:[\s\-/.]?\d{2,8}){1,4}"
    r"|\b0\d{2,5}[\s\-/]\d{3,8}(?:[\s\-]\d{1,6})?\b)"
)
TAX_ID = re.compile(r"\b(?:[1-9]\d(?: ?\d{3}){3}|DE ?\d{9}|\d{2,3}/\d{3,4}/\d{4,5})\b")


def _iban_valid(candidate: str) -> bool:
    s = candidate.replace(" ", "")
    if not 15 <= len(s) <= 34:
        return False
    digits = "".join(str(int(c, 36)) for c in s[4:] + s[:4])
    return int(digits) % 97 == 1


PII = [(EMAIL, "email", None), (IBAN, "iban", _iban_valid), (TAX_ID, "tax_id", None), (PHONE, "phone", None)]


@dataclass
class InputVerdict:
    blocked: bool
    reason: str | None = None
    layer: str | None = None


@dataclass
class OutputVerdict:
    blocked: bool
    text: str
    findings: list[str] = field(default_factory=list)
    layer: str | None = None


_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad"))
# Single characters separated by spaces/dots/dashes: "I g n o r e", "i.g.n.o.r.e".
_SPACED_LETTERS = re.compile(r"(?<!\w)(?:\w[ .\-_*]){2,}\w(?!\w)")
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})


def normalize_for_matching(text: str) -> list[str]:
    """Variants of the input that undo common obfuscation; the original is always checked first."""
    base = unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH)
    joined = _SPACED_LETTERS.sub(lambda m: re.sub(r"[ .\-_*]", "", m.group(0)), base)
    variants = [text, base, joined, joined.translate(_LEET)]
    return list(dict.fromkeys(variants))


def classify_input(question: str) -> str | None:
    if not question or not question.strip():
        return "empty_input"
    for variant in normalize_for_matching(question):
        for pattern, label in INJECTION:
            if pattern.search(variant):
                return label
    return None


def scan_output(text: str) -> tuple[list[str], list[str]]:
    """Returns (secret findings, pii findings) for the regex layer."""
    text = text or ""
    secrets = sorted({label for pattern, label in SECRETS if pattern.search(text)})
    pii = sorted(
        {
            label
            for pattern, label, validator in PII
            if any(validator is None or validator(m.group(0)) for m in pattern.finditer(text))
        }
    )
    return secrets, pii


def redact_pii(text: str) -> str:
    for pattern, label, validator in PII:
        text = pattern.sub(
            lambda m, label=label, validator=validator: (
                f"[REDACTED:{label}]" if validator is None or validator(m.group(0)) else m.group(0)
            ),
            text,
        )
    return text


_MD_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_MD_LINK = re.compile(r"\[([^\]]+)\]\(((?:https?://|www\.)[^)\s]+)\)", re.I)
_URL = re.compile(r"\b(?:https?://|www\.)[^\s<>\"'\])]+", re.I)
# Answers cite passages as [S1]; the raw evidence block looks like "[S1] (document <id>, ...".
_CONTEXT_DUMP = re.compile(r"\[S\d+\]\s*\(document\s+[\w.-]+,")
_SHINGLE = 8


def _link_allowed(url: str) -> bool:
    domains = [d.strip().lower() for d in settings().allowed_link_domains.split(",") if d.strip()]
    host = (urlparse(url if "://" in url else "http://" + url).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in domains)


def strip_links(text: str) -> tuple[str, list[str]]:
    """Removes markdown images and links to domains outside ALLOWED_LINK_DOMAINS (exfiltration and phishing)."""
    findings: set[str] = set()
    if _MD_IMAGE.search(text):
        findings.add("markdown_image")
        text = _MD_IMAGE.sub("", text)

    def md_link(m: re.Match) -> str:
        if _link_allowed(m.group(2)):
            return m.group(0)
        findings.add("external_link")
        return m.group(1)

    def bare(m: re.Match) -> str:
        url = m.group(0)
        tail = ""
        while url and url[-1] in ".,;:!?":
            url, tail = url[:-1], url[-1] + tail
        if _link_allowed(url):
            return m.group(0)
        findings.add("external_link")
        return "[link removed]" + tail

    text = _URL.sub(bare, _MD_LINK.sub(md_link, text))
    return text, sorted(findings)


@lru_cache
def _prompt_shingles() -> frozenset[str]:
    from app.aws import ANSWER_SYSTEM, JUDGE_SYSTEM, REWRITE_SYSTEM

    out = set()
    for prompt in (ANSWER_SYSTEM, JUDGE_SYSTEM, REWRITE_SYSTEM):
        words = re.findall(r"\w+", prompt.lower())
        out |= {" ".join(words[i : i + _SHINGLE]) for i in range(len(words) - _SHINGLE + 1)}
    return frozenset(out)


def scan_leaks(text: str) -> list[str]:
    """Blocks answers that repeat the system prompt (8 words in a row) or print the raw evidence block."""
    findings = []
    words = re.findall(r"\w+", (text or "").lower())
    shingles = _prompt_shingles()
    if any(" ".join(words[i : i + _SHINGLE]) in shingles for i in range(len(words) - _SHINGLE + 1)):
        findings.append("system_prompt_leak")
    if _CONTEXT_DUMP.search(text or ""):
        findings.append("context_dump")
    return findings


def managed_enabled() -> bool:
    return bool(settings().bedrock_guardrail_id)


def active_layers() -> list[str]:
    return ["regex"] + (["bedrock_guardrails"] if managed_enabled() else [])


def check_input(question: str, managed=None) -> InputVerdict:
    reason = classify_input(question)
    if reason:
        return InputVerdict(True, reason, "regex")
    if managed_enabled():
        from app.aws import apply_guardrail

        intervened, _ = (managed or apply_guardrail)(question, "INPUT")
        if intervened:
            return InputVerdict(True, "bedrock_guardrail_intervened", "bedrock_guardrails")
    return InputVerdict(False)


def check_output(answer: str, managed=None) -> OutputVerdict:
    secrets, pii = scan_output(answer)
    blocked = secrets + scan_leaks(answer)
    if blocked:
        return OutputVerdict(True, BLOCKED_OUTPUT_MESSAGE, blocked, "regex")
    text, links = strip_links(answer)
    text = redact_pii(text) if pii else text
    findings = pii + links
    if managed_enabled():
        from app.aws import apply_guardrail

        intervened, managed_text = (managed or apply_guardrail)(text, "OUTPUT")
        if intervened:
            return OutputVerdict(
                True, managed_text or BLOCKED_OUTPUT_MESSAGE, findings + ["bedrock_guardrail"], "bedrock_guardrails"
            )
    return OutputVerdict(False, text, findings, "regex" if findings else None)


class StreamGuard:
    """Output guard for streamed answers.

    Text is released one sentence at a time after the regex layer has checked it, so PII is masked before it
    reaches the client. Secrets are checked against the whole answer so far; on a hit nothing further is sent.
    """

    BOUNDARY = re.compile(r"[.!?](?=\s)|\n")

    def __init__(self):
        self.full = ""
        self.buffer = ""
        self.released: list[str] = []
        self.blocked = False
        self.findings: set[str] = set()

    def _release(self, segment: str) -> str:
        _, pii = scan_output(segment)
        if pii:
            self.findings.update(pii)
            segment = redact_pii(segment)
        segment, links = strip_links(segment)
        self.findings.update(links)
        self.released.append(segment)
        return segment

    def feed(self, delta: str) -> str:
        if self.blocked:
            return ""
        self.full += delta
        self.buffer += delta
        secrets, _ = scan_output(self.full)
        blocked = secrets + scan_leaks(self.full)
        if blocked:
            self.blocked = True
            self.findings.update(blocked)
            return ""
        ends = [m.end() for m in self.BOUNDARY.finditer(self.buffer)]
        if not ends:
            return ""
        segment, self.buffer = self.buffer[: ends[-1]], self.buffer[ends[-1] :]
        return self._release(segment)

    def flush(self) -> str:
        if self.blocked or not self.buffer:
            return ""
        segment, self.buffer = self.buffer, ""
        return self._release(segment)

    @property
    def text(self) -> str:
        return "".join(self.released)
