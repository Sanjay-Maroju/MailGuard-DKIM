"""DKIM DNS TXT record parser and tag-level validator (RFC 6376 / RFC 8463)."""

# Standard Python Libraries
from dataclasses import dataclass
import re
from types import MappingProxyType
from typing import Dict, FrozenSet, List, Mapping, Optional, Tuple

# RFC 6376 Section 3.2: tag-name = ALPHA *ALNUMPUNC (ALNUMPUNC = ALPHA / DIGIT / "_")
_TAG_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")

# RFC 6376 Section 2.8: FWS = [*WSP CRLF] 1*WSP, where WSP = SP / HTAB
_FWS_PATTERN = r"(?:[ \t]*\r\n)?[ \t]+"
_LEADING_FWS_RE = re.compile(rf"^(?:{_FWS_PATTERN})+")
_TRAILING_FWS_RE = re.compile(rf"(?:{_FWS_PATTERN})+$")
_ONLY_FWS_RE = re.compile(rf"^(?:{_FWS_PATTERN})+$")

# RFC 6376 Section 3.6.1 ("rsa") and RFC 8463 ("ed25519")
SUPPORTED_KEY_TYPES: FrozenSet[str] = frozenset({"rsa", "ed25519"})

# RFC 6376 Section 3.6.1 public-key record tags
KNOWN_DKIM_TAGS: FrozenSet[str] = frozenset({"v", "h", "k", "n", "p", "s", "t"})


class DKIMRecordError(ValueError):
    """Raised when a DKIM DNS TXT record fails syntax or tag validation."""


@dataclass(frozen=True)
class DKIMRecord:
    """Represent a parsed DKIM DNS public-key TXT record.

    Attributes
    ----------
    raw_record : str
        Original unparsed DKIM TXT record string.
    tags : Mapping[str, str]
        Read-only mapping of all parsed tag-value pairs with case-sensitive
        tag names.
    version : Optional[str]
        The ``v=`` tag value if present, otherwise ``None``.
    key_type : str
        The ``k=`` key type, defaulting to ``"rsa"`` when omitted.
    public_key_data : str
        The ``p=`` tag value (empty string indicates a revoked key).
    is_revoked : bool
        ``True`` if ``p=`` is empty, indicating key revocation.
    is_supported_key_type : bool
        ``True`` if ``key_type`` is in ``SUPPORTED_KEY_TYPES``.
    unknown_tags : Mapping[str, str]
        Read-only mapping of parsed tags not defined in RFC 6376 Section 3.6.1.
    """

    raw_record: str
    tags: Mapping[str, str]
    version: Optional[str]
    key_type: str
    public_key_data: str
    is_revoked: bool
    is_supported_key_type: bool
    unknown_tags: Mapping[str, str]


def _validate_chars_and_fws(record_text: str) -> None:
    """Validate characters and RFC 6376 folding whitespace in a DKIM record.

    Rejects ASCII control characters (except TAB, CR, and LF when part of valid
    CRLF folding), DEL (0x7F), bare CR, bare LF, and CRLF not followed by WSP.

    Parameters
    ----------
    record_text : str
        Raw DKIM TXT record text.

    Raises
    ------
    DKIMRecordError
        If an invalid control character, DEL, or invalid line break is found.
    """
    length = len(record_text)
    for index, char in enumerate(record_text):
        code = ord(char)
        if code == 0x7F:
            raise DKIMRecordError("Invalid DEL character in DKIM record")
        if code < 0x20 and char not in ("\t", "\r", "\n"):
            raise DKIMRecordError(
                f"Invalid ASCII control character (0x{code:02x}) in DKIM record"
            )
        if char == "\r":
            if (
                index + 2 >= length
                or record_text[index + 1] != "\n"
                or record_text[index + 2] not in (" ", "\t")
            ):
                raise DKIMRecordError(
                    "Invalid CR or CRLF folding whitespace in DKIM record"
                )
        elif char == "\n":
            if index == 0 or record_text[index - 1] != "\r":
                raise DKIMRecordError("Bare LF is not permitted in DKIM record")


def _strip_edge_fws(value: str) -> str:
    """Strip permitted RFC 6376 folding whitespace from the edges of a string.

    Parameters
    ----------
    value : str
        Input string potentially bounded by FWS.

    Returns
    -------
    str
        String with leading and trailing FWS removed, preserving internal text.
    """
    value = _LEADING_FWS_RE.sub("", value)
    return _TRAILING_FWS_RE.sub("", value)


def _parse_tag_list(record_text: str) -> List[Tuple[str, str]]:
    """Split a DKIM tag-value list into validated (tag_name, tag_value) pairs.

    Parameters
    ----------
    record_text : str
        Raw DKIM TXT record text.

    Returns
    -------
    List[Tuple[str, str]]
        Ordered list of parsed ``(tag_name, tag_value)`` pairs.

    Raises
    ------
    DKIMRecordError
        If the record is empty, contains invalid characters or line breaks,
        contains malformed segments, has invalid or empty tag names, or
        contains duplicate tag names.
    """
    _validate_chars_and_fws(record_text)

    if not record_text or _ONLY_FWS_RE.match(record_text):
        raise DKIMRecordError("DKIM record is empty")

    segments = record_text.split(";")
    # RFC 6376 Section 3.2 allows a single optional trailing semicolon.
    if segments and (segments[-1] == "" or _ONLY_FWS_RE.match(segments[-1])):
        segments.pop()

    if not segments:
        raise DKIMRecordError("DKIM record contains no tag-value pairs")

    seen_tags = set()
    parsed: List[Tuple[str, str]] = []

    for segment in segments:
        if "=" not in segment:
            raise DKIMRecordError(
                f"Malformed DKIM tag without '=' delimiter: {segment!r}"
            )

        raw_name, raw_value = segment.split("=", 1)
        tag_name = _strip_edge_fws(raw_name)
        if not tag_name:
            raise DKIMRecordError("Empty DKIM tag name")

        if not _TAG_NAME_RE.match(tag_name):
            raise DKIMRecordError(f"Invalid DKIM tag name: {tag_name!r}")

        if tag_name in seen_tags:
            raise DKIMRecordError(f"Duplicate DKIM tag name: {tag_name!r}")

        seen_tags.add(tag_name)
        # Strip surrounding FWS while preserving internal whitespace in values.
        parsed.append((tag_name, _strip_edge_fws(raw_value)))

    return parsed


def parse_dkim_record(record_text: str) -> DKIMRecord:
    """Parse and validate a DKIM DNS public-key TXT record.

    Follows RFC 6376 Section 3.2 (tag-value syntax) and Section 3.6.1
    (public-key record tags), with awareness of the ``ed25519`` key type from
    RFC 8463. This function validates record syntax and tag rules only; it does
    not perform Base64 decoding, cryptographic key parsing, or DNS lookups.

    Parameters
    ----------
    record_text : str
        The DKIM DNS TXT record text to parse.

    Returns
    -------
    DKIMRecord
        Structured representation of the parsed DKIM record.

    Raises
    ------
    DKIMRecordError
        If the record violates RFC 6376 tag-value syntax or tag constraints.
    """
    pairs = _parse_tag_list(record_text)
    tags: Dict[str, str] = dict(pairs)

    for index, (tag_name, tag_value) in enumerate(pairs):
        if tag_name == "v":
            if index != 0:
                raise DKIMRecordError(
                    "DKIM 'v' tag must be the first tag in the record"
                )
            if tag_value != "DKIM1":
                raise DKIMRecordError(
                    f"Invalid DKIM version {tag_value!r}; expected 'DKIM1'"
                )

    if "p" not in tags:
        raise DKIMRecordError("DKIM record missing mandatory 'p' tag")

    version = tags.get("v")
    key_type = tags.get("k", "rsa")
    public_key_data = tags["p"]
    unknown_tags = {k: v for k, v in tags.items() if k not in KNOWN_DKIM_TAGS}

    return DKIMRecord(
        raw_record=record_text,
        tags=MappingProxyType(tags),
        version=version,
        key_type=key_type,
        public_key_data=public_key_data,
        is_revoked=(public_key_data == ""),
        is_supported_key_type=(key_type in SUPPORTED_KEY_TYPES),
        unknown_tags=MappingProxyType(unknown_tags),
    )
