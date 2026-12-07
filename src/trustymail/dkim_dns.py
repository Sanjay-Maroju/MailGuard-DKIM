"""Selector-based DKIM DNS TXT record lookup and validation."""

# Standard Python Libraries
from collections import OrderedDict
from dataclasses import dataclass
from enum import Enum
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Third-Party Libraries
import dns.exception
import dns.resolver

from .dkim import DKIMRecord, DKIMRecordError, parse_dkim_record
from .dkim_keys import (
    DKIMKeyStatus,
    DKIMKeyValidationResult,
    validate_dkim_record_key,
)

# Conservative heuristic list of commonly used DKIM selector candidates.
# Note: DKIM selectors cannot be universally discovered via a finite list;
# these are best-effort defaults when the caller does not supply selectors.
DEFAULT_DKIM_SELECTORS = (
    "default",
    "google",
    "selector1",
    "selector2",
    "k1",
    "s1",
    "s2",
    "mail",
)

# RFC 6376 Section 3.1 / RFC 5321 sub-domain DNS label: 1-63 LDH characters
_DNS_LABEL_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?$")
_MAX_DNS_NAME_LENGTH = 253

# Unquotes TXT presentation strings without inserting whitespace
_TXT_QUOTE_RE = re.compile(r'^"|"$|" +"')


class InvalidSelectorError(ValueError):
    """Raised when a DKIM selector violates DNS label or RFC 6376 syntax."""


class DKIMSelectorStatus(Enum):
    """Combined DNS lookup and DKIM record/key validation status."""

    VALID = "valid"
    REVOKED = "revoked"
    UNSUPPORTED_KEY_TYPE = "unsupported_key_type"
    INVALID_BASE64 = "invalid_base64"
    INVALID_KEY_STRUCTURE = "invalid_key_structure"
    MALFORMED_RECORD = "malformed_record"
    IGNORED_UNSUPPORTED_VERSION = "ignored_unsupported_version"
    NXDOMAIN = "nxdomain"
    NO_ANSWER = "no_answer"
    TIMEOUT = "timeout"
    NO_NAMESERVERS = "no_nameservers"
    DNS_ERROR = "dns_error"
    MULTIPLE_RECORDS = "multiple_records"
    INVALID_SELECTOR = "invalid_selector"


_KEY_STATUS_MAP = {
    DKIMKeyStatus.VALID: DKIMSelectorStatus.VALID,
    DKIMKeyStatus.REVOKED: DKIMSelectorStatus.REVOKED,
    DKIMKeyStatus.UNSUPPORTED_KEY_TYPE: DKIMSelectorStatus.UNSUPPORTED_KEY_TYPE,
    DKIMKeyStatus.INVALID_BASE64: DKIMSelectorStatus.INVALID_BASE64,
    DKIMKeyStatus.INVALID_KEY_STRUCTURE: DKIMSelectorStatus.INVALID_KEY_STRUCTURE,
}


@dataclass(frozen=True)
class DKIMSelectorResult:
    """Structured result for a single DKIM selector DNS lookup and check.

    Note that a ``VALID`` status indicates DNS record syntax and public-key
    structural conformance only; it does not verify any email signature.
    """

    domain: str
    selector: str
    query_name: Optional[str]
    status: DKIMSelectorStatus
    raw_record: Optional[str] = None
    raw_records: Optional[Tuple[str, ...]] = None
    parsed_record: Optional[DKIMRecord] = None
    key_validation: Optional[DKIMKeyValidationResult] = None
    error: Optional[str] = None

    @property
    def is_valid(self) -> bool:
        """Return True if the selector has a valid, non-revoked DKIM key."""
        return self.status == DKIMSelectorStatus.VALID

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the selector result to a JSON-compatible dictionary."""
        return OrderedDict(
            [
                ("selector", self.selector),
                ("query_name", self.query_name),
                ("status", self.status.value),
                ("raw_record", self.raw_record),
                (
                    "raw_records",
                    list(self.raw_records) if self.raw_records is not None else None,
                ),
                (
                    "key_type",
                    self.parsed_record.key_type if self.parsed_record else None,
                ),
                (
                    "key_validation_status",
                    self.key_validation.status.value if self.key_validation else None,
                ),
                ("error", self.error),
            ]
        )


def validate_selector(selector: str) -> str:
    """Validate a DKIM selector according to RFC 6376 and DNS label rules.

    Parameters
    ----------
    selector : str
        DKIM selector string (single-label or dotted multi-label).

    Returns
    -------
    str
        Validated selector string.

    Raises
    ------
    InvalidSelectorError
        If the selector is empty, contains invalid characters or whitespace,
        has empty labels, or exceeds DNS label length limits.
    """
    if not isinstance(selector, str) or not selector:
        raise InvalidSelectorError("DKIM selector must be a non-empty string")

    labels = selector.split(".")
    for label in labels:
        if not label:
            raise InvalidSelectorError(
                f"DKIM selector contains an empty label: {selector!r}"
            )
        if not _DNS_LABEL_RE.match(label):
            raise InvalidSelectorError(
                f"Invalid DNS label {label!r} in DKIM selector {selector!r}"
            )

    return selector


def build_dkim_query_name(selector: str, domain_name: str) -> str:
    """Construct and validate ``<selector>._domainkey.<domain>``.

    Parameters
    ----------
    selector : str
        DKIM selector string.
    domain_name : str
        Target domain name.

    Returns
    -------
    str
        Canonical lowercase DNS query name.

    Raises
    ------
    InvalidSelectorError
        If the selector, domain name, or resulting DNS name is invalid.
    """
    validate_selector(selector)

    normalized_domain = domain_name.strip().rstrip(".").lower()
    if not normalized_domain:
        raise InvalidSelectorError("Target domain name must be non-empty")

    query_name = f"{selector.lower()}._domainkey.{normalized_domain}"
    if len(query_name) > _MAX_DNS_NAME_LENGTH:
        raise InvalidSelectorError(
            f"DKIM query name exceeds {_MAX_DNS_NAME_LENGTH} characters: "
            f"{query_name!r}"
        )

    return query_name


def _extract_txt_rdata(record: Any) -> str:
    """Extract and concatenate character strings from a single TXT RDATA."""
    if hasattr(record, "strings"):
        raw_bytes = b"".join(record.strings)
        try:
            return raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise DKIMRecordError(
                f"DKIM TXT record contains invalid UTF-8 bytes: {exc}"
            ) from exc

    return _TXT_QUOTE_RE.sub("", record.to_text())


def _consume_fws(text: str, index: int) -> int:
    """Advance ``index`` past zero or more RFC 6376 FWS sequences in O(n) time."""
    length = len(text)
    while index < length:
        pos = index
        while pos < length and text[pos] in (" ", "\t"):
            pos += 1
        if pos + 1 < length and text[pos] == "\r" and text[pos + 1] == "\n":
            crlf_end = pos + 2
            if crlf_end < length and text[crlf_end] in (" ", "\t"):
                pos = crlf_end
                while pos < length and text[pos] in (" ", "\t"):
                    pos += 1
                index = pos
                continue
        if pos > index:
            index = pos
            continue
        break
    return index


def _strip_trailing_fws(text: str, start: int, end: int) -> str:
    """Return ``text[start:end]`` with valid trailing RFC 6376 FWS removed."""
    while end > start:
        pos = end
        while pos > start and text[pos - 1] in (" ", "\t"):
            pos -= 1
        if pos == end:
            break
        if pos >= start + 2 and text[pos - 2 : pos] == "\r\n":
            end = pos - 2
            continue
        end = pos
        break
    return text[start:end]


def _has_unsupported_version_prefix(record_text: str) -> Optional[str]:
    """Return the version string if record starts with ``v=`` other than DKIM1."""
    idx = _consume_fws(record_text, 0)
    if idx >= len(record_text) or record_text[idx] != "v":
        return None
    idx = _consume_fws(record_text, idx + 1)
    if idx >= len(record_text) or record_text[idx] != "=":
        return None
    idx = _consume_fws(record_text, idx + 1)

    end = record_text.find(";", idx)
    if end == -1:
        end = len(record_text)

    version = _strip_trailing_fws(record_text, idx, end)
    if "\r" in version or "\n" in version:
        return None
    if version != "DKIM1":
        return version
    return None


def lookup_dkim_selector(
    resolver: dns.resolver.Resolver,
    domain_name: str,
    selector: str,
) -> DKIMSelectorResult:
    """Query DNS for a single DKIM selector and validate any retrieved record.

    Parameters
    ----------
    resolver : dns.resolver.Resolver
        Configured dnspython resolver instance to reuse.
    domain_name : str
        Domain name being scanned.
    selector : str
        DKIM selector to query at ``<selector>._domainkey.<domain_name>``.

    Returns
    -------
    DKIMSelectorResult
        Structured lookup and validation result for the selector.
    """
    normalized_domain = domain_name.strip().rstrip(".").lower()
    try:
        query_name = build_dkim_query_name(selector, normalized_domain)
    except InvalidSelectorError as exc:
        return DKIMSelectorResult(
            domain=normalized_domain,
            selector=selector,
            query_name=None,
            status=DKIMSelectorStatus.INVALID_SELECTOR,
            error=str(exc),
        )

    try:
        # Use TCP, consistent with Trustymail's MX, SPF, and DMARC queries.
        answer = resolver.query(query_name, "TXT", tcp=True)
        records = list(answer)
    except dns.resolver.NXDOMAIN as exc:
        return DKIMSelectorResult(
            domain=normalized_domain,
            selector=selector,
            query_name=query_name,
            status=DKIMSelectorStatus.NXDOMAIN,
            error=str(exc),
        )
    except dns.resolver.NoAnswer as exc:
        return DKIMSelectorResult(
            domain=normalized_domain,
            selector=selector,
            query_name=query_name,
            status=DKIMSelectorStatus.NO_ANSWER,
            error=str(exc),
        )
    except dns.exception.Timeout as exc:
        return DKIMSelectorResult(
            domain=normalized_domain,
            selector=selector,
            query_name=query_name,
            status=DKIMSelectorStatus.TIMEOUT,
            error=str(exc),
        )
    except dns.resolver.NoNameservers as exc:
        return DKIMSelectorResult(
            domain=normalized_domain,
            selector=selector,
            query_name=query_name,
            status=DKIMSelectorStatus.NO_NAMESERVERS,
            error=str(exc),
        )
    except dns.exception.DNSException as exc:
        return DKIMSelectorResult(
            domain=normalized_domain,
            selector=selector,
            query_name=query_name,
            status=DKIMSelectorStatus.DNS_ERROR,
            error=str(exc),
        )

    if not records:
        return DKIMSelectorResult(
            domain=normalized_domain,
            selector=selector,
            query_name=query_name,
            status=DKIMSelectorStatus.NO_ANSWER,
            error="DNS query returned an empty TXT RRset",
        )

    if len(records) > 1:
        extracted_records: List[str] = []
        extraction_errors: List[str] = []
        for record in records:
            try:
                extracted_records.append(_extract_txt_rdata(record))
            except DKIMRecordError as exc:
                extraction_errors.append(str(exc))
        error_msg = f"Expected 1 TXT record for {query_name}, found {len(records)}"
        if extraction_errors:
            error_msg += f" (extraction error: {'; '.join(extraction_errors)})"
        return DKIMSelectorResult(
            domain=normalized_domain,
            selector=selector,
            query_name=query_name,
            status=DKIMSelectorStatus.MULTIPLE_RECORDS,
            raw_records=tuple(extracted_records) if extracted_records else None,
            error=error_msg,
        )

    try:
        raw_record = _extract_txt_rdata(records[0])
    except DKIMRecordError as exc:
        return DKIMSelectorResult(
            domain=normalized_domain,
            selector=selector,
            query_name=query_name,
            status=DKIMSelectorStatus.MALFORMED_RECORD,
            error=str(exc),
        )

    unsupported_version = _has_unsupported_version_prefix(raw_record)
    if unsupported_version is not None:
        return DKIMSelectorResult(
            domain=normalized_domain,
            selector=selector,
            query_name=query_name,
            status=DKIMSelectorStatus.IGNORED_UNSUPPORTED_VERSION,
            raw_record=raw_record,
            error=(
                f"Ignored record with unsupported DKIM version: "
                f"{unsupported_version!r}"
            ),
        )

    try:
        parsed_record = parse_dkim_record(raw_record)
    except DKIMRecordError as exc:
        return DKIMSelectorResult(
            domain=normalized_domain,
            selector=selector,
            query_name=query_name,
            status=DKIMSelectorStatus.MALFORMED_RECORD,
            raw_record=raw_record,
            error=str(exc),
        )

    key_validation = validate_dkim_record_key(parsed_record)
    status = _KEY_STATUS_MAP[key_validation.status]

    return DKIMSelectorResult(
        domain=normalized_domain,
        selector=selector,
        query_name=query_name,
        status=status,
        raw_record=raw_record,
        parsed_record=parsed_record,
        key_validation=key_validation,
        error=key_validation.error,
    )


def deduplicate_selectors(selectors: Sequence[str]) -> List[str]:
    """Return selectors in original order with case-insensitive duplicates removed."""
    seen = set()
    unique: List[str] = []
    for selector in selectors:
        key = selector.lower()
        if key not in seen:
            seen.add(key)
            unique.append(selector)
    return unique


def lookup_dkim_selectors(
    resolver: dns.resolver.Resolver,
    domain_name: str,
    selectors: Optional[Sequence[str]] = None,
) -> List[DKIMSelectorResult]:
    """Query DNS independently for each selector in ``selectors``.

    Parameters
    ----------
    resolver : dns.resolver.Resolver
        Configured dnspython resolver instance to reuse.
    domain_name : str
        Domain name being scanned.
    selectors : Optional[Sequence[str]]
        Ordered sequence of DKIM selectors to test. If ``None``, uses
        ``DEFAULT_DKIM_SELECTORS``.

    Returns
    -------
    List[DKIMSelectorResult]
        Independent result objects, one per unique selector.
    """
    candidates = DEFAULT_DKIM_SELECTORS if selectors is None else selectors
    unique_selectors = deduplicate_selectors(candidates)
    return [
        lookup_dkim_selector(resolver, domain_name, selector)
        for selector in unique_selectors
    ]
