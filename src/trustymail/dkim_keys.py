"""Base64 decoding and structural public-key validation for DKIM records."""

# Standard Python Libraries
import base64
import binascii
from dataclasses import dataclass
from enum import Enum
import re
from typing import Optional, Tuple

from .dkim import DKIMRecord

# RFC 6376 Section 2.8: FWS = [*WSP CRLF] 1*WSP, where WSP = SP / HTAB
_FWS_RE = re.compile(r"(?:[ \t]*\r\n)?[ \t]+")

# ASN.1 DER universal tag numbers used in PKCS#1 RSAPublicKey
_DER_TAG_INTEGER = 0x02
_DER_TAG_SEQUENCE = 0x30

# RFC 8463: Ed25519 public keys are 32-byte raw public keys
_ED25519_PUBLIC_KEY_LENGTH = 32


class DKIMBase64Error(ValueError):
    """Raised when DKIM public-key Base64 decoding fails."""


class DKIMKeyStructureError(ValueError):
    """Raised when a decoded DKIM public key fails structural validation."""


class DKIMKeyStatus(Enum):
    """Classification of DKIM public-key validation outcomes."""

    VALID = "valid"
    REVOKED = "revoked"
    UNSUPPORTED_KEY_TYPE = "unsupported_key_type"
    INVALID_BASE64 = "invalid_base64"
    INVALID_KEY_STRUCTURE = "invalid_key_structure"


@dataclass(frozen=True)
class DKIMKeyValidationResult:
    """Structured outcome of DKIM public-key decoding and structural checks.

    Attributes
    ----------
    status : DKIMKeyStatus
        High-level validation classification.
    key_type : str
        DKIM key type from the record (e.g. ``"rsa"``, ``"ed25519"``).
    decoded_length : Optional[int]
        Byte length of the Base64-decoded key, or ``None`` if not decoded.
    error : Optional[str]
        Human-readable error description when validation fails, else ``None``.
    """

    status: DKIMKeyStatus
    key_type: str
    decoded_length: Optional[int]
    error: Optional[str]

    @property
    def is_valid(self) -> bool:
        """Return True if the public key passed structural validation."""
        return self.status == DKIMKeyStatus.VALID


def decode_dkim_public_key(public_key_data: str) -> bytes:
    """Strictly decode a DKIM ``p=`` Base64 public-key string.

    Removes only permitted RFC 6376 folding whitespace (``[*WSP CRLF] 1*WSP``)
    before performing strict ASCII Base64 decoding.

    Parameters
    ----------
    public_key_data : str
        The ``p=`` tag value from a parsed DKIM record.

    Returns
    -------
    bytes
        The decoded public-key bytes.

    Raises
    ------
    DKIMBase64Error
        If the input is empty, contains non-ASCII characters, or fails strict
        Base64 decoding (invalid characters or malformed padding).
    """
    cleaned = _FWS_RE.sub("", public_key_data)
    if not cleaned:
        raise DKIMBase64Error("DKIM public key Base64 data is empty")

    try:
        ascii_bytes = cleaned.encode("ascii")
    except UnicodeEncodeError as exc:
        raise DKIMBase64Error(
            "DKIM public key Base64 data contains non-ASCII characters"
        ) from exc

    try:
        decoded = base64.b64decode(ascii_bytes, validate=True)
    except binascii.Error as exc:
        raise DKIMBase64Error(f"Invalid DKIM Base64 public key: {exc}") from exc

    if base64.b64encode(decoded) != ascii_bytes:
        raise DKIMBase64Error(
            "Invalid DKIM Base64 public key: noncanonical or excessive padding"
        )

    return decoded


def _read_der_tlv(data: bytes, offset: int) -> Tuple[int, bytes, int]:
    """Read a single ASN.1 DER Tag-Length-Value element at ``offset``.

    Parameters
    ----------
    data : bytes
        DER-encoded byte buffer.
    offset : int
        Starting byte offset within ``data``.

    Returns
    -------
    Tuple[int, bytes, int]
        A tuple of ``(tag, value_bytes, next_offset)``.

    Raises
    ------
    DKIMKeyStructureError
        If the DER element is truncated, uses indefinite length, or uses
        noncanonical length encoding.
    """
    if offset >= len(data):
        raise DKIMKeyStructureError("Truncated DER structure: expected tag")

    tag = data[offset]
    offset += 1

    if tag & 0x1F == 0x1F:
        raise DKIMKeyStructureError(f"Unsupported high-tag-number DER tag: 0x{tag:02x}")

    if offset >= len(data):
        raise DKIMKeyStructureError("Truncated DER structure: expected length")

    length_byte = data[offset]
    offset += 1

    if length_byte == 0x80:
        raise DKIMKeyStructureError("Indefinite DER length is not permitted")

    if length_byte < 0x80:
        length = length_byte
    else:
        num_octets = length_byte & 0x7F
        if num_octets == 0x7F:
            raise DKIMKeyStructureError("Reserved DER length byte 0xFF")
        if offset + num_octets > len(data):
            raise DKIMKeyStructureError("Truncated DER length octets")

        length_bytes = data[offset : offset + num_octets]
        offset += num_octets

        if length_bytes[0] == 0:
            raise DKIMKeyStructureError(
                "Noncanonical DER length encoding: leading zero byte"
            )

        length = int.from_bytes(length_bytes, "big")
        if length < 0x80:
            raise DKIMKeyStructureError(
                "Noncanonical DER length encoding: short form required"
            )

    if offset + length > len(data):
        raise DKIMKeyStructureError("Truncated DER value")

    value = data[offset : offset + length]
    return tag, value, offset + length


def _validate_der_positive_integer(raw_int: bytes, field_name: str) -> None:
    """Validate a canonical positive ASN.1 DER INTEGER value.

    Parameters
    ----------
    raw_int : bytes
        The value octets of a DER ``INTEGER`` element.
    field_name : str
        Field label used in error messages (e.g. ``"modulus"``).

    Raises
    ------
    DKIMKeyStructureError
        If the integer is empty, negative, zero, or noncanonically encoded.
    """
    if not raw_int:
        raise DKIMKeyStructureError(f"Empty DER INTEGER for {field_name}")

    if raw_int[0] & 0x80:
        raise DKIMKeyStructureError(
            f"Negative DER INTEGER is not valid for {field_name}"
        )

    if len(raw_int) > 1 and raw_int[0] == 0x00 and (raw_int[1] & 0x80) == 0:
        raise DKIMKeyStructureError(
            f"Noncanonical DER INTEGER encoding for {field_name}"
        )

    if int.from_bytes(raw_int, "big") == 0:
        raise DKIMKeyStructureError(f"Zero DER INTEGER is not valid for {field_name}")


def validate_rsa_public_key_der(key_bytes: bytes) -> None:
    """Validate PKCS#1 ASN.1 DER ``RSAPublicKey`` structure.

    Checks the structure::

        RSAPublicKey ::= SEQUENCE {
            modulus         INTEGER,
            publicExponent  INTEGER
        }

    Note: This validates PKCS#1 ``RSAPublicKey`` directly, not X.509
    ``SubjectPublicKeyInfo`` (which wraps the key in an outer ``SEQUENCE``
    with an ``AlgorithmIdentifier`` and ``BIT STRING``). It verifies structural
    conformance only and makes no claim about RSA key strength.

    Parameters
    ----------
    key_bytes : bytes
        Base64-decoded RSA public-key bytes.

    Raises
    ------
    DKIMKeyStructureError
        If the bytes are not a canonical DER ``RSAPublicKey`` structure.
    """
    if not key_bytes:
        raise DKIMKeyStructureError("RSA public key data is empty")

    top_tag, seq_bytes, top_next = _read_der_tlv(key_bytes, 0)
    if top_tag != _DER_TAG_SEQUENCE:
        raise DKIMKeyStructureError(
            f"Expected top-level DER SEQUENCE (0x30), got 0x{top_tag:02x}"
        )
    if top_next != len(key_bytes):
        raise DKIMKeyStructureError(
            "Unexpected trailing bytes after RSAPublicKey SEQUENCE"
        )

    mod_tag, mod_bytes, seq_offset = _read_der_tlv(seq_bytes, 0)
    if mod_tag != _DER_TAG_INTEGER:
        raise DKIMKeyStructureError(
            f"Expected INTEGER (0x02) for RSA modulus, got 0x{mod_tag:02x}"
        )
    _validate_der_positive_integer(mod_bytes, "modulus")

    exp_tag, exp_bytes, seq_offset = _read_der_tlv(seq_bytes, seq_offset)
    if exp_tag != _DER_TAG_INTEGER:
        raise DKIMKeyStructureError(
            f"Expected INTEGER (0x02) for RSA publicExponent, got 0x{exp_tag:02x}"
        )
    _validate_der_positive_integer(exp_bytes, "publicExponent")

    if seq_offset != len(seq_bytes):
        raise DKIMKeyStructureError(
            "Unexpected additional fields or trailing bytes in RSAPublicKey"
        )


def validate_ed25519_public_key(key_bytes: bytes) -> None:
    """Validate an RFC 8463 Ed25519 raw public key length.

    Parameters
    ----------
    key_bytes : bytes
        Base64-decoded Ed25519 public-key bytes.

    Raises
    ------
    DKIMKeyStructureError
        If the decoded key is not exactly 32 bytes.
    """
    if len(key_bytes) != _ED25519_PUBLIC_KEY_LENGTH:
        raise DKIMKeyStructureError(
            f"Ed25519 public key must be {_ED25519_PUBLIC_KEY_LENGTH} bytes, "
            f"got {len(key_bytes)}"
        )


def validate_dkim_record_key(record: DKIMRecord) -> DKIMKeyValidationResult:
    """Decode and structurally validate the public key of a parsed DKIM record.

    Parameters
    ----------
    record : DKIMRecord
        A parsed DKIM DNS public-key record from ``parse_dkim_record()``.

    Returns
    -------
    DKIMKeyValidationResult
        Structured validation outcome distinguishing valid, revoked,
        unsupported key type, invalid Base64, and invalid key structure.
    """
    if record.is_revoked:
        return DKIMKeyValidationResult(
            status=DKIMKeyStatus.REVOKED,
            key_type=record.key_type,
            decoded_length=None,
            error=None,
        )

    if not record.is_supported_key_type:
        return DKIMKeyValidationResult(
            status=DKIMKeyStatus.UNSUPPORTED_KEY_TYPE,
            key_type=record.key_type,
            decoded_length=None,
            error=f"Unsupported DKIM key type: {record.key_type!r}",
        )

    try:
        decoded = decode_dkim_public_key(record.public_key_data)
    except DKIMBase64Error as exc:
        return DKIMKeyValidationResult(
            status=DKIMKeyStatus.INVALID_BASE64,
            key_type=record.key_type,
            decoded_length=None,
            error=str(exc),
        )

    try:
        if record.key_type == "rsa":
            validate_rsa_public_key_der(decoded)
        elif record.key_type == "ed25519":
            validate_ed25519_public_key(decoded)
    except DKIMKeyStructureError as exc:
        return DKIMKeyValidationResult(
            status=DKIMKeyStatus.INVALID_KEY_STRUCTURE,
            key_type=record.key_type,
            decoded_length=len(decoded),
            error=str(exc),
        )

    return DKIMKeyValidationResult(
        status=DKIMKeyStatus.VALID,
        key_type=record.key_type,
        decoded_length=len(decoded),
        error=None,
    )
