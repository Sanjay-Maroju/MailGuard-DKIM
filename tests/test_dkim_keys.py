"""Tests for DKIM Base64 decoding and public-key structural validation."""

# Standard Python Libraries
import base64

# Third-Party Libraries
import pytest

# cisagov Libraries
from trustymail.dkim import parse_dkim_record
from trustymail.dkim_keys import (
    DKIMBase64Error,
    DKIMKeyStatus,
    DKIMKeyStructureError,
    decode_dkim_public_key,
    validate_dkim_record_key,
    validate_ed25519_public_key,
    validate_rsa_public_key_der,
)


def _der_len(length: int) -> bytes:
    """Encode a canonical ASN.1 DER length."""
    if length < 0x80:
        return bytes([length])
    raw = length.to_bytes((length.bit_length() + 7) // 8, "big")
    return bytes([0x80 | len(raw)]) + raw


def _der_tlv(tag: int, value: bytes) -> bytes:
    """Build a canonical ASN.1 DER TLV element."""
    return bytes([tag]) + _der_len(len(value)) + value


def _build_rsa_pubkey_der(modulus: bytes, exponent: bytes) -> bytes:
    """Build a canonical PKCS#1 RSAPublicKey DER structure."""
    mod_tlv = _der_tlv(0x02, modulus)
    exp_tlv = _der_tlv(0x02, exponent)
    return _der_tlv(0x30, mod_tlv + exp_tlv)


# --- Base64 tests ---


def test_base64_valid_decoding():
    """Decode valid Base64 public-key data with and without canonical padding."""
    assert decode_dkim_public_key("QUJD") == b"ABC"
    assert decode_dkim_public_key("QUJDRA==") == b"ABCD"
    assert decode_dkim_public_key("QUJDRQ==") == b"ABCE"
    assert decode_dkim_public_key("QUJDREVGRw==") == b"ABCDEFG"


def test_base64_invalid_characters_rejected():
    """Reject non-Base64 characters under strict decoding."""
    with pytest.raises(DKIMBase64Error):
        decode_dkim_public_key("QUJD$===")


@pytest.mark.parametrize("bad_b64", ["QUJD=", "QUJD==", "QUJE==", "Q==="])
def test_base64_invalid_padding_rejected(bad_b64):
    """Reject malformed, noncanonical, or excessive Base64 padding."""
    with pytest.raises(DKIMBase64Error):
        decode_dkim_public_key(bad_b64)


def test_base64_non_ascii_rejected():
    """Reject non-ASCII characters in Base64 input."""
    with pytest.raises(DKIMBase64Error, match="non-ASCII"):
        decode_dkim_public_key("QUJD\u00e9")


def test_base64_empty_input_rejected():
    """Reject empty input when decoding directly."""
    with pytest.raises(DKIMBase64Error):
        decode_dkim_public_key("")


def test_base64_permitted_folding_whitespace_removed():
    """Remove permitted DKIM folding whitespace before Base64 decoding."""
    assert decode_dkim_public_key("QU\r\n JD\tRA= =") == b"ABCD"


def test_base64_bare_lf_not_stripped_and_rejected():
    """Reject bare LF inside Base64 key data instead of silently stripping it."""
    with pytest.raises(DKIMBase64Error):
        decode_dkim_public_key("QU\nJDRA==")


# --- RSA DER structural tests ---


def test_rsa_valid_der_structure():
    """Accept a valid canonical PKCS#1 RSAPublicKey DER structure."""
    # Use a 129-byte positive modulus (leading 0x00 + 0x80...) to exercise
    # long-form DER length encoding and signed-bit padding.
    modulus = b"\x00\x80" + b"\x01" * 127
    exponent = b"\x01\x00\x01"  # 65537
    der = _build_rsa_pubkey_der(modulus, exponent)

    validate_rsa_public_key_der(der)

    b64 = base64.b64encode(der).decode("ascii")
    record = parse_dkim_record(f"v=DKIM1; k=rsa; p={b64}")
    result = validate_dkim_record_key(record)
    assert result.status == DKIMKeyStatus.VALID
    assert result.is_valid is True
    assert result.key_type == "rsa"
    assert result.decoded_length == len(der)
    assert result.error is None


def test_rsa_incorrect_top_level_tag_rejected():
    """Reject a top-level ASN.1 tag other than SEQUENCE (0x30)."""
    bad = _der_tlv(0x04, b"\x02\x01\x03\x02\x01\x05")
    with pytest.raises(DKIMKeyStructureError, match="SEQUENCE"):
        validate_rsa_public_key_der(bad)


def test_rsa_missing_modulus_rejected():
    """Reject an empty SEQUENCE missing both modulus and exponent."""
    with pytest.raises(DKIMKeyStructureError, match="Truncated"):
        validate_rsa_public_key_der(_der_tlv(0x30, b""))


def test_rsa_missing_exponent_rejected():
    """Reject a SEQUENCE containing only modulus without publicExponent."""
    only_mod = _der_tlv(0x30, _der_tlv(0x02, b"\x05"))
    with pytest.raises(DKIMKeyStructureError, match="Truncated"):
        validate_rsa_public_key_der(only_mod)


def test_rsa_additional_unexpected_fields_rejected():
    """Reject a SEQUENCE containing extra fields beyond modulus and exponent."""
    extra = _der_tlv(
        0x30,
        _der_tlv(0x02, b"\x05") + _der_tlv(0x02, b"\x03") + _der_tlv(0x02, b"\x07"),
    )
    with pytest.raises(DKIMKeyStructureError, match="additional"):
        validate_rsa_public_key_der(extra)


def test_rsa_negative_integer_rejected():
    """Reject a negative DER INTEGER (MSB set) for modulus or exponent."""
    neg_mod = _build_rsa_pubkey_der(b"\x80\x01", b"\x03")
    with pytest.raises(DKIMKeyStructureError, match="Negative"):
        validate_rsa_public_key_der(neg_mod)

    neg_exp = _build_rsa_pubkey_der(b"\x05", b"\xff")
    with pytest.raises(DKIMKeyStructureError, match="Negative"):
        validate_rsa_public_key_der(neg_exp)


def test_rsa_zero_integer_rejected():
    """Reject zero DER INTEGER values for modulus or exponent."""
    zero_mod = _build_rsa_pubkey_der(b"\x00", b"\x03")
    with pytest.raises(DKIMKeyStructureError, match="Zero"):
        validate_rsa_public_key_der(zero_mod)

    zero_exp = _build_rsa_pubkey_der(b"\x05", b"\x00")
    with pytest.raises(DKIMKeyStructureError, match="Zero"):
        validate_rsa_public_key_der(zero_exp)


def test_rsa_truncated_sequence_rejected():
    """Reject a truncated DER SEQUENCE."""
    valid = _build_rsa_pubkey_der(b"\x05\x05", b"\x01\x00\x01")
    with pytest.raises(DKIMKeyStructureError, match="Truncated"):
        validate_rsa_public_key_der(valid[:-2])


@pytest.mark.parametrize(
    "bad_der",
    [
        # Indefinite length SEQUENCE (0x80)
        b"\x30\x80\x02\x01\x05\x02\x01\x03\x00\x00",
        # Noncanonical long-form length for < 128 bytes (0x81 0x06)
        b"\x30\x81\x06\x02\x01\x05\x02\x01\x03",
        # Leading zero byte in multi-byte length (0x82 0x00 0x06)
        b"\x30\x82\x00\x06\x02\x01\x05\x02\x01\x03",
    ],
)
def test_rsa_invalid_length_encoding_rejected(bad_der):
    """Reject indefinite and noncanonical DER length encodings."""
    with pytest.raises(DKIMKeyStructureError, match="length"):
        validate_rsa_public_key_der(bad_der)


def test_rsa_unexpected_trailing_bytes_rejected():
    """Reject trailing bytes after the RSAPublicKey SEQUENCE."""
    valid = _build_rsa_pubkey_der(b"\x05", b"\x03")
    with pytest.raises(DKIMKeyStructureError, match="trailing"):
        validate_rsa_public_key_der(valid + b"\x00")


def test_rsa_noncanonical_integer_encoding_rejected():
    """Reject redundant leading zero bytes in DER INTEGER."""
    noncanonical = _build_rsa_pubkey_der(b"\x00\x05", b"\x03")
    with pytest.raises(DKIMKeyStructureError, match="Noncanonical"):
        validate_rsa_public_key_der(noncanonical)


def test_rsa_subject_public_key_info_not_accepted_as_pkcs1():
    """Reject X.509 SubjectPublicKeyInfo when PKCS#1 RSAPublicKey is expected."""
    # SubjectPublicKeyInfo starts with SEQUENCE { AlgorithmIdentifier, BIT STRING }
    spki_like = _der_tlv(
        0x30,
        _der_tlv(0x30, b"\x06\x09\x2a\x86\x48\x86\xf7\x0d\x01\x01\x01\x05\x00")
        + _der_tlv(0x03, b"\x00\x30\x06\x02\x01\x05\x02\x01\x03"),
    )
    with pytest.raises(DKIMKeyStructureError, match="INTEGER"):
        validate_rsa_public_key_der(spki_like)


# --- Ed25519 tests ---


def test_ed25519_valid_32_byte_key():
    """Accept an Ed25519 key with exactly 32 decoded bytes."""
    raw_key = b"\xab" * 32
    validate_ed25519_public_key(raw_key)

    b64 = base64.b64encode(raw_key).decode("ascii")
    record = parse_dkim_record(f"v=DKIM1; k=ed25519; p={b64}")
    result = validate_dkim_record_key(record)
    assert result.status == DKIMKeyStatus.VALID
    assert result.is_valid is True
    assert result.key_type == "ed25519"
    assert result.decoded_length == 32
    assert result.error is None


def test_ed25519_31_byte_key_rejected():
    """Reject a truncated 31-byte Ed25519 public key."""
    b64 = base64.b64encode(b"\xab" * 31).decode("ascii")
    record = parse_dkim_record(f"v=DKIM1; k=ed25519; p={b64}")
    result = validate_dkim_record_key(record)
    assert result.status == DKIMKeyStatus.INVALID_KEY_STRUCTURE
    assert result.is_valid is False
    assert result.decoded_length == 31
    assert "32 bytes" in (result.error or "")


def test_ed25519_33_byte_key_rejected():
    """Reject an oversized 33-byte Ed25519 public key."""
    b64 = base64.b64encode(b"\xab" * 33).decode("ascii")
    record = parse_dkim_record(f"v=DKIM1; k=ed25519; p={b64}")
    result = validate_dkim_record_key(record)
    assert result.status == DKIMKeyStatus.INVALID_KEY_STRUCTURE
    assert result.is_valid is False
    assert result.decoded_length == 33
    assert "32 bytes" in (result.error or "")


def test_ed25519_invalid_base64_rejected():
    """Classify invalid Base64 on an Ed25519 record as INVALID_BASE64."""
    record = parse_dkim_record("v=DKIM1; k=ed25519; p=not!valid!")
    result = validate_dkim_record_key(record)
    assert result.status == DKIMKeyStatus.INVALID_BASE64
    assert result.decoded_length is None
    assert result.error is not None


# --- Status distinction tests ---


def test_revoked_record_status():
    """Classify an empty p= record as REVOKED rather than INVALID_BASE64."""
    record = parse_dkim_record("v=DKIM1; k=rsa; p=")
    result = validate_dkim_record_key(record)
    assert result.status == DKIMKeyStatus.REVOKED
    assert result.is_valid is False
    assert result.decoded_length is None
    assert result.error is None


def test_unsupported_key_type_status():
    """Classify an unknown k= value as UNSUPPORTED_KEY_TYPE."""
    record = parse_dkim_record("v=DKIM1; k=dsa; p=QUJD")
    result = validate_dkim_record_key(record)
    assert result.status == DKIMKeyStatus.UNSUPPORTED_KEY_TYPE
    assert result.is_valid is False
    assert result.key_type == "dsa"
    assert result.decoded_length is None
    assert "dsa" in (result.error or "")


def test_rsa_invalid_structure_status():
    """Classify valid Base64 with invalid RSA DER as INVALID_KEY_STRUCTURE."""
    record = parse_dkim_record("v=DKIM1; k=rsa; p=QUJD")
    result = validate_dkim_record_key(record)
    assert result.status == DKIMKeyStatus.INVALID_KEY_STRUCTURE
    assert result.decoded_length == 3
    assert result.error is not None
