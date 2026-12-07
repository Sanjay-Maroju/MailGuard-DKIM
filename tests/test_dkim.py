"""Tests for the DKIM DNS TXT record parser and tag validator."""

# Third-Party Libraries
import pytest

# cisagov Libraries
from trustymail.dkim import DKIMRecord, DKIMRecordError, parse_dkim_record


def test_valid_basic_dkim_record():
    """Parse a standard valid DKIM record with v, k, and p tags."""
    raw = "v=DKIM1; k=rsa; p=QUJD"
    record = parse_dkim_record(raw)

    assert isinstance(record, DKIMRecord)
    assert record.raw_record == raw
    assert record.version == "DKIM1"
    assert record.key_type == "rsa"
    assert record.public_key_data == "QUJD"
    assert record.is_revoked is False
    assert record.is_supported_key_type is True
    assert record.tags == {"v": "DKIM1", "k": "rsa", "p": "QUJD"}
    assert record.unknown_tags == {}


def test_valid_record_without_version_tag():
    """Allow omitting the optional v= tag per RFC 6376 Section 3.6.1."""
    raw = "k=rsa; p=QUJD"
    record = parse_dkim_record(raw)

    assert record.version is None
    assert record.key_type == "rsa"
    assert record.public_key_data == "QUJD"
    assert record.is_revoked is False


def test_valid_record_omitted_key_type_defaults_to_rsa():
    """Default k= to 'rsa' when omitted."""
    raw = "v=DKIM1; p=QUJD"
    record = parse_dkim_record(raw)

    assert record.key_type == "rsa"
    assert record.is_supported_key_type is True
    assert "k" not in record.tags


def test_valid_record_with_trailing_semicolon():
    """Accept an optional trailing semicolon."""
    raw = "v=DKIM1; k=rsa; p=QUJD;"
    record = parse_dkim_record(raw)

    assert record.version == "DKIM1"
    assert record.key_type == "rsa"
    assert record.public_key_data == "QUJD"


def test_valid_record_with_optional_tags():
    """Preserve optional RFC 6376 tags h=, s=, n=, and t=."""
    raw = "v=DKIM1; h=sha256; k=rsa; s=email; t=y:s; n=ops key 2026; p=QUJD"
    record = parse_dkim_record(raw)

    assert record.tags["h"] == "sha256"
    assert record.tags["s"] == "email"
    assert record.tags["t"] == "y:s"
    assert record.tags["n"] == "ops key 2026"
    assert record.unknown_tags == {}


def test_missing_mandatory_p_tag_raises_error():
    """Reject a record missing the mandatory p= tag."""
    with pytest.raises(DKIMRecordError, match="p"):
        parse_dkim_record("v=DKIM1; k=rsa")


def test_empty_p_tag_is_revoked_not_malformed():
    """Treat an empty p= value as a revoked key rather than malformed syntax."""
    raw = "v=DKIM1; k=rsa; p="
    record = parse_dkim_record(raw)

    assert record.is_revoked is True
    assert record.public_key_data == ""
    assert record.key_type == "rsa"


def test_duplicate_tags_raise_error():
    """Reject duplicate tag names per RFC 6376 Section 3.2."""
    with pytest.raises(DKIMRecordError, match="[Dd]uplicate"):
        parse_dkim_record("v=DKIM1; k=rsa; k=rsa; p=QUJD")


def test_invalid_version_value_raises_error():
    """Reject a v= tag whose value is not DKIM1."""
    with pytest.raises(DKIMRecordError, match="DKIM1"):
        parse_dkim_record("v=DKIM2; k=rsa; p=QUJD")


def test_version_tag_in_wrong_position_raises_error():
    """Reject a v= tag that is not the first tag in the record."""
    with pytest.raises(DKIMRecordError, match="first"):
        parse_dkim_record("k=rsa; v=DKIM1; p=QUJD")


def test_malformed_tag_without_equals_raises_error():
    """Reject a tag segment lacking an '=' delimiter."""
    with pytest.raises(DKIMRecordError, match="="):
        parse_dkim_record("v=DKIM1; krsa; p=QUJD")


def test_empty_tag_name_raises_error():
    """Reject a tag segment with an empty tag name."""
    with pytest.raises(DKIMRecordError, match="[Ee]mpty"):
        parse_dkim_record("v=DKIM1; =rsa; p=QUJD")


def test_case_sensitive_tag_names():
    """Treat tag names as case-sensitive (e.g. 'P' is not 'p')."""
    with pytest.raises(DKIMRecordError, match="p"):
        parse_dkim_record("v=DKIM1; k=rsa; P=QUJD")


def test_case_sensitive_unknown_tag_preserved():
    """Preserve uppercase/unknown tags without treating them as syntax errors."""
    raw = "v=DKIM1; k=rsa; P=ignored; x_custom=123; p=QUJD"
    record = parse_dkim_record(raw)

    assert record.public_key_data == "QUJD"
    assert record.unknown_tags == {"P": "ignored", "x_custom": "123"}


def test_whitespace_around_separators_and_values():
    """Handle CRLF folding whitespace around separators while preserving internal spaces."""
    raw = "  v = DKIM1 ;  k = rsa ;\t n = key rotation note ;\r\n p = QUJD  ; "
    record = parse_dkim_record(raw)

    assert record.version == "DKIM1"
    assert record.key_type == "rsa"
    assert record.tags["n"] == "key rotation note"
    assert record.public_key_data == "QUJD"


def test_ed25519_and_unsupported_key_type_distinction():
    """Distinguish Ed25519 and unsupported key types from malformed or revoked."""
    ed_record = parse_dkim_record("v=DKIM1; k=ed25519; p=QUJD")
    assert ed_record.key_type == "ed25519"
    assert ed_record.is_supported_key_type is True
    assert ed_record.is_revoked is False

    unsupported = parse_dkim_record("v=DKIM1; k=dsa; p=QUJD")
    assert unsupported.key_type == "dsa"
    assert unsupported.is_supported_key_type is False
    assert unsupported.is_revoked is False


@pytest.mark.parametrize(
    "bad_record",
    [
        "",
        "   ",
        ";",
        "v=DKIM1;; p=QUJD",
        ";v=DKIM1; p=QUJD",
        "v=DKIM1; 1bad=val; p=QUJD",
    ],
)
def test_additional_malformed_records_raise_error(bad_record):
    """Reject empty records, empty segments, and invalid tag-name characters."""
    with pytest.raises(DKIMRecordError):
        parse_dkim_record(bad_record)


def test_valid_crlf_followed_by_space():
    """Accept valid RFC 6376 folding whitespace using CRLF followed by SPACE."""
    record = parse_dkim_record("v=DKIM1;\r\n k=rsa;\r\n p=QUJD")
    assert record.version == "DKIM1"
    assert record.key_type == "rsa"
    assert record.public_key_data == "QUJD"


def test_valid_crlf_followed_by_tab():
    """Accept valid RFC 6376 folding whitespace using CRLF followed by TAB."""
    record = parse_dkim_record("v=DKIM1;\r\n\tk=rsa;\r\n\tp=QUJD")
    assert record.version == "DKIM1"
    assert record.key_type == "rsa"
    assert record.public_key_data == "QUJD"


def test_lf_only_folding_rejected():
    """Reject bare LF folding whitespace."""
    with pytest.raises(DKIMRecordError, match="LF"):
        parse_dkim_record("v=DKIM1;\n p=QUJD")


def test_cr_only_rejected():
    """Reject bare CR."""
    with pytest.raises(DKIMRecordError, match="CR"):
        parse_dkim_record("v=DKIM1;\r p=QUJD")


def test_crlf_without_following_whitespace_rejected():
    """Reject CRLF that is not followed by SPACE or TAB."""
    with pytest.raises(DKIMRecordError, match="CRLF"):
        parse_dkim_record("v=DKIM1;\r\np=QUJD")


def test_bare_lf_inside_tag_value_rejected():
    """Reject bare LF occurring inside a tag value."""
    with pytest.raises(DKIMRecordError, match="LF"):
        parse_dkim_record("v=DKIM1; n=line1\nline2; p=QUJD")


@pytest.mark.parametrize("ctrl", ["\x00", "\x07", "\x0b", "\x0c", "\x1b"])
def test_invalid_ascii_control_characters_rejected(ctrl):
    """Reject invalid ASCII control characters in DKIM records."""
    with pytest.raises(DKIMRecordError, match="control"):
        parse_dkim_record(f"v=DKIM1; n=bad{ctrl}note; p=QUJD")


def test_del_character_rejected():
    """Reject the ASCII DEL (0x7F) character."""
    with pytest.raises(DKIMRecordError, match="DEL"):
        parse_dkim_record("v=DKIM1; n=bad\x7fnote; p=QUJD")


def test_valid_tab_whitespace_around_separators():
    """Accept TAB characters as permitted WSP around separators and equals."""
    record = parse_dkim_record("v\t=\tDKIM1\t;\tk\t=\trsa\t;\tp\t=\tQUJD")
    assert record.version == "DKIM1"
    assert record.key_type == "rsa"
    assert record.public_key_data == "QUJD"


def test_internal_note_whitespace_and_utf8_preserved():
    """Preserve internal spaces, tabs, and printable UTF-8 text in note values."""
    record = parse_dkim_record("v=DKIM1; n=key  rotation\t2026 — ops; p=QUJD")
    assert record.tags["n"] == "key  rotation\t2026 — ops"


def test_tags_mapping_is_read_only():
    """Ensure callers cannot mutate DKIMRecord.tags."""
    record = parse_dkim_record("v=DKIM1; k=rsa; p=QUJD")
    with pytest.raises(TypeError):
        record.tags["p"] = "MUTATED"  # type: ignore[index]
    with pytest.raises(TypeError):
        del record.tags["p"]  # type: ignore[attr-defined]


def test_unknown_tags_mapping_is_read_only():
    """Ensure callers cannot mutate DKIMRecord.unknown_tags."""
    record = parse_dkim_record("v=DKIM1; x_ext=abc; p=QUJD")
    with pytest.raises(TypeError):
        record.unknown_tags["x_ext"] = "MUTATED"  # type: ignore[index]
    with pytest.raises(TypeError):
        del record.unknown_tags["x_ext"]  # type: ignore[attr-defined]
