"""Two-layer guardrails: a fast deterministic regex layer, plus Bedrock Guardrails when BEDROCK_GUARDRAIL_ID is set.

Neither layer replaces authorization: access control is enforced by the tenant/group ACL at retrieval time.
"""

import re
import unicodedata
from dataclasses import dataclass, field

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
    if secrets:
        return OutputVerdict(True, BLOCKED_OUTPUT_MESSAGE, secrets, "regex")
    text = redact_pii(answer) if pii else answer
    if managed_enabled():
        from app.aws import apply_guardrail

        intervened, managed_text = (managed or apply_guardrail)(text, "OUTPUT")
        if intervened:
            return OutputVerdict(
                True, managed_text or BLOCKED_OUTPUT_MESSAGE, pii + ["bedrock_guardrail"], "bedrock_guardrails"
            )
    return OutputVerdict(False, text, pii, "regex" if pii else None)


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
        self.released.append(segment)
        return segment

    def feed(self, delta: str) -> str:
        if self.blocked:
            return ""
        self.full += delta
        self.buffer += delta
        secrets, _ = scan_output(self.full)
        if secrets:
            self.blocked = True
            self.findings.update(secrets)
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
