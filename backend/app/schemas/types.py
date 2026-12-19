"""Custom field types shared by the API schemas."""
from __future__ import annotations

from typing import Annotated

from email_validator import EmailNotValidError, validate_email
from pydantic import AfterValidator

# Reserved suffixes that are legitimate on an air-gapped network. ``email_validator``
# refuses these outright because mail cannot be routed to them on the public
# Internet - which is true, and irrelevant here: Skyguard never sends mail, and an
# on-premises deployment names its accounts after the local domain.
ALLOWED_SPECIAL_USE_SUFFIXES = frozenset({"local", "localhost", "internal", "lan", "home.arpa"})

# Stand-in used only to borrow the library's syntax rules; never stored or shown.
_SYNTAX_PROBE_TLD = "example.com"

MAX_EMAIL_LENGTH = 320
MAX_LOCAL_PART_LENGTH = 64
MAX_DOMAIN_LENGTH = 255


def _special_use_suffix(domain: str) -> str | None:
    lowered = domain.lower()
    for suffix in ALLOWED_SPECIAL_USE_SUFFIXES:
        if lowered == suffix or lowered.endswith("." + suffix):
            return suffix
    return None


def _normalise_account_email(value: str) -> str:
    """Validate an account's login address and normalise it to lower case.

    Why not ``pydantic.EmailStr``: it rejects reserved domain names such as
    ``.local``. Skyguard is deployed air-gapped, where ``admin@skyguard.local``
    is the normal form of an account name and no message is ever sent to it, so
    deliverability is not a meaningful test. Syntax, length and normalisation
    still are, and those are what this enforces.

    Addresses on a permitted reserved suffix are syntax-checked by validating a
    copy whose domain ends in a public TLD, so the library's full rule set still
    applies. The original domain is what gets stored.
    """
    candidate = value.strip()
    if len(candidate) > MAX_EMAIL_LENGTH:
        raise ValueError(f"must be at most {MAX_EMAIL_LENGTH} characters long")
    if candidate.count("@") != 1:
        raise ValueError("must contain exactly one @-sign")

    local_part, _, domain = candidate.partition("@")
    if not local_part:
        raise ValueError("must have something before the @-sign")
    if len(local_part) > MAX_LOCAL_PART_LENGTH:
        raise ValueError(f"the part before the @-sign must be at most {MAX_LOCAL_PART_LENGTH} characters")
    if not domain:
        raise ValueError("must have a domain after the @-sign")
    if len(domain) > MAX_DOMAIN_LENGTH:
        raise ValueError(f"the domain must be at most {MAX_DOMAIN_LENGTH} characters")

    suffix = _special_use_suffix(domain)
    if suffix is None:
        probe = candidate
    else:
        # Replace only the reserved suffix, keeping the rest of the domain so
        # that label-level rules (length, hyphens, illegal characters) still run.
        stem = domain[: len(domain) - len(suffix)].rstrip(".")
        probe_domain = f"{stem}.{_SYNTAX_PROBE_TLD}" if stem else _SYNTAX_PROBE_TLD
        probe = f"{local_part}@{probe_domain}"

    try:
        result = validate_email(probe, check_deliverability=False)
    except EmailNotValidError as exc:
        raise ValueError(f"is not a valid address: {exc}") from exc

    if suffix is None:
        return result.normalized.lower()
    # Keep the real (reserved) domain; the probe existed only to validate syntax.
    return f"{result.normalized.split('@', 1)[0]}@{domain}".lower()


AccountEmail = Annotated[str, AfterValidator(_normalise_account_email)]
"""An account's login address: syntax-checked, lower-cased, deliverability not required."""
