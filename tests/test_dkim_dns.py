"""Mocked DNS tests for selector-based DKIM TXT lookup and validation."""

# Standard Python Libraries
import base64
from unittest.mock import Mock

# Third-Party Libraries
import dns.exception
import dns.resolver
import pytest

# cisagov Libraries
from trustymail.dkim_dns import (
    DKIMSelectorResult,
    DKIMSelectorStatus,
    InvalidSelectorError,
    build_dkim_query_name,
    lookup_dkim_selector,
    lookup_dkim_selectors,
)


class _FakeTxtRecord:
    """Minimal dnspython TXT RDATA stub supporting multi-string chunks."""

    def __init__(self, *chunks: bytes) -> None:
        self.strings = tuple(chunks)

    def to_text(self) -> str:
        return " ".join(f'"{chunk.decode("utf-8")}"' for chunk in self.strings)


def _valid_rsa_b64() -> str:
    """Return Base64-encoded canonical PKCS#1 RSAPublicKey DER."""
    der = b"\x30\x08\x02\x02\x01\x01\x02\x02\x01\x01"
    return base64.b64encode(der).decode("ascii")


def _valid_ed25519_b64() -> str:
    """Return Base64-encoded 32-byte Ed25519 public key."""
    return base64.b64encode(b"\x11" * 32).decode("ascii")


def _make_resolver(side_effect):
    """Create a mock dnspython resolver with the given query side effect."""
    resolver = Mock(spec=dns.resolver.Resolver)
    resolver.query.side_effect = side_effect
    return resolver


# --- Query construction tests ---


def test_query_name_single_and_dotted_selectors():
    """Construct valid query names for single-label and dotted selectors."""
    assert (
        build_dkim_query_name("google", "example.com")
        == "google._domainkey.example.com"
    )
    assert (
        build_dkim_query_name("selector1", "Example.COM.")
        == "selector1._domainkey.example.com"
    )
    assert (
        build_dkim_query_name("foo.bar", "example.com")
        == "foo.bar._domainkey.example.com"
    )


@pytest.mark.parametrize(
    "bad_selector",
    [
        "",
        "   ",
        ".google",
        "google.",
        "foo..bar",
        "-bad",
        "bad-",
        "bad selector",
        "bad;selector",
        "bad\nselector",
        "a" * 64,
        "under_score",
    ],
)
def test_invalid_selectors_rejected(bad_selector):
    """Reject empty, malformed, overly long, or malicious selector strings."""
    with pytest.raises(InvalidSelectorError):
        build_dkim_query_name(bad_selector, "example.com")


def test_excessively_long_query_name_rejected():
    """Reject a query name exceeding 253 DNS characters."""
    long_selector = ".".join(["a" * 60] * 4)
    with pytest.raises(InvalidSelectorError, match="253"):
        build_dkim_query_name(long_selector, "example.com")


def test_lookup_invalid_selector_returns_structured_result():
    """Return INVALID_SELECTOR without calling the DNS resolver."""
    resolver = _make_resolver(AssertionError("resolver should not be called"))
    result = lookup_dkim_selector(resolver, "example.com", "bad;sel")

    assert result.status == DKIMSelectorStatus.INVALID_SELECTOR
    assert result.query_name is None
    assert result.is_valid is False
    assert result.error is not None
    resolver.query.assert_not_called()


# --- TXT handling tests ---


def test_txt_multi_string_single_rdata_concatenated_without_whitespace():
    """Concatenate multiple character strings in one TXT RDATA with no spaces."""
    b64 = _valid_rsa_b64()
    part1 = f"v=DKIM1; k=rsa; p={b64[:6]}".encode("ascii")
    part2 = b64[6:].encode("ascii")

    def query(qname, rdtype, tcp):
        assert qname == "sel1._domainkey.example.com"
        assert rdtype == "TXT"
        assert tcp is True
        return [_FakeTxtRecord(part1, part2)]

    resolver = _make_resolver(query)
    result = lookup_dkim_selector(resolver, "example.com", "sel1")

    assert result.status == DKIMSelectorStatus.VALID
    assert result.is_valid is True
    assert result.raw_record == f"v=DKIM1; k=rsa; p={b64}"
    assert result.parsed_record is not None
    assert result.key_validation is not None


def test_txt_multiple_distinct_rrs_rejected_as_ambiguous():
    """Report MULTIPLE_RECORDS and retain each TXT RDATA separately."""
    b64 = _valid_rsa_b64()
    rr1_part1 = b"v=DKIM1; k=rsa; "
    rr1_part2 = f"p={b64}".encode("ascii")
    rr2 = b"v=DKIM1; k=ed25519; p=AAAA"
    resolver = _make_resolver(
        lambda qname, rdtype, tcp: [
            _FakeTxtRecord(rr1_part1, rr1_part2),
            _FakeTxtRecord(rr2),
        ]
    )
    result = lookup_dkim_selector(resolver, "example.com", "sel1")

    assert result.status == DKIMSelectorStatus.MULTIPLE_RECORDS
    assert result.is_valid is False
    assert result.raw_record is None
    assert result.raw_records == (
        f"v=DKIM1; k=rsa; p={b64}",
        "v=DKIM1; k=ed25519; p=AAAA",
    )
    assert result.to_dict()["raw_records"] == [
        f"v=DKIM1; k=rsa; p={b64}",
        "v=DKIM1; k=ed25519; p=AAAA",
    ]
    assert "found 2" in (result.error or "")


def test_txt_multiple_rrs_extraction_failure_handled_gracefully():
    """Handle invalid UTF-8 in one of multiple TXT RRs without crashing."""
    resolver = _make_resolver(
        lambda qname, rdtype, tcp: [
            _FakeTxtRecord(b"v=DKIM1; k=rsa; p=QUJD"),
            _FakeTxtRecord(b"\xff\xfe"),
        ]
    )
    result = lookup_dkim_selector(resolver, "example.com", "sel1")

    assert result.status == DKIMSelectorStatus.MULTIPLE_RECORDS
    assert result.raw_records == ("v=DKIM1; k=rsa; p=QUJD",)
    assert "extraction error" in (result.error or "")


def test_txt_empty_answer_returns_no_answer():
    """Return NO_ANSWER when DNS returns an empty TXT RRset."""
    resolver = _make_resolver(lambda qname, rdtype, tcp: [])
    result = lookup_dkim_selector(resolver, "example.com", "sel1")
    assert result.status == DKIMSelectorStatus.NO_ANSWER


def test_txt_unsupported_dkim_version_ignored():
    """Classify non-DKIM1 version prefix as IGNORED_UNSUPPORTED_VERSION."""
    resolver = _make_resolver(
        lambda qname, rdtype, tcp: [_FakeTxtRecord(b"v=DKIM2; k=rsa; p=QUJD")]
    )
    result = lookup_dkim_selector(resolver, "example.com", "sel1")

    assert result.status == DKIMSelectorStatus.IGNORED_UNSUPPORTED_VERSION
    assert result.raw_record == "v=DKIM2; k=rsa; p=QUJD"
    assert result.parsed_record is None


# --- DNS exception tests ---


@pytest.mark.parametrize(
    ("exc", "expected_status"),
    [
        (dns.resolver.NXDOMAIN(), DKIMSelectorStatus.NXDOMAIN),
        (dns.resolver.NoAnswer(), DKIMSelectorStatus.NO_ANSWER),
        (dns.exception.Timeout(), DKIMSelectorStatus.TIMEOUT),
        (dns.resolver.NoNameservers(), DKIMSelectorStatus.NO_NAMESERVERS),
        (dns.exception.DNSException("boom"), DKIMSelectorStatus.DNS_ERROR),
    ],
)
def test_dns_exceptions_mapped_to_statuses(exc, expected_status):
    """Map dnspython exceptions to structured DKIMSelectorStatus values."""
    resolver = _make_resolver(exc)
    result = lookup_dkim_selector(resolver, "example.com", "sel1")

    assert result.status == expected_status
    assert result.query_name == "sel1._domainkey.example.com"
    assert result.is_valid is False


# --- Integration with parser & key validator ---


def test_integration_valid_rsa_and_ed25519():
    """Validate RSA and Ed25519 DNS TXT records end-to-end."""
    rsa_rec = f"v=DKIM1; k=rsa; p={_valid_rsa_b64()}".encode("ascii")
    ed_rec = f"v=DKIM1; k=ed25519; p={_valid_ed25519_b64()}".encode("ascii")

    records = {
        "rsa._domainkey.example.com": [_FakeTxtRecord(rsa_rec)],
        "ed._domainkey.example.com": [_FakeTxtRecord(ed_rec)],
    }
    resolver = _make_resolver(lambda q, t, tcp: records[q])

    rsa_res = lookup_dkim_selector(resolver, "example.com", "rsa")
    ed_res = lookup_dkim_selector(resolver, "example.com", "ed")

    assert rsa_res.status == DKIMSelectorStatus.VALID
    assert ed_res.status == DKIMSelectorStatus.VALID
    assert ed_res.key_validation is not None
    assert ed_res.key_validation.decoded_length == 32


@pytest.mark.parametrize(
    ("txt_bytes", "expected_status"),
    [
        (b"v=DKIM1; k=rsa; p=", DKIMSelectorStatus.REVOKED),
        (b"v=DKIM1; k=rsa", DKIMSelectorStatus.MALFORMED_RECORD),
        (b"v=DKIM1; k=rsa; p=bad!base64!", DKIMSelectorStatus.INVALID_BASE64),
        (b"v=DKIM1; k=rsa; p=QUJD", DKIMSelectorStatus.INVALID_KEY_STRUCTURE),
        (
            (
                "v=DKIM1; k=ed25519; p="
                f"{base64.b64encode(b'x' * 31).decode('ascii')}"
            ).encode("ascii"),
            DKIMSelectorStatus.INVALID_KEY_STRUCTURE,
        ),
        (b"v=DKIM1; k=dsa; p=QUJD", DKIMSelectorStatus.UNSUPPORTED_KEY_TYPE),
    ],
)
def test_integration_record_and_key_failure_statuses(txt_bytes, expected_status):
    """Preserve parser and key-validator failure statuses through DNS lookup."""
    resolver = _make_resolver(lambda q, t, tcp: [_FakeTxtRecord(txt_bytes)])
    result = lookup_dkim_selector(resolver, "example.com", "sel1")
    assert result.status == expected_status
    assert result.is_valid is False


# --- Multiple selectors tests ---


def test_multiple_selectors_independent_results():
    """Test multiple selectors independently despite failures on some selectors."""
    rsa_rec = f"v=DKIM1; k=rsa; p={_valid_rsa_b64()}".encode("ascii")
    ed_rec = f"v=DKIM1; k=ed25519; p={_valid_ed25519_b64()}".encode("ascii")

    def query(qname, rdtype, tcp):
        if qname == "s1._domainkey.example.com":
            return [_FakeTxtRecord(rsa_rec)]
        if qname == "missing._domainkey.example.com":
            raise dns.resolver.NXDOMAIN()
        if qname == "timedout._domainkey.example.com":
            raise dns.exception.Timeout()
        if qname == "s2._domainkey.example.com":
            return [_FakeTxtRecord(ed_rec)]
        raise AssertionError(f"Unexpected query: {qname}")

    resolver = _make_resolver(query)
    results = lookup_dkim_selectors(
        resolver, "example.com", ["s1", "missing", "timedout", "s2"]
    )

    assert len(results) == 4
    assert all(isinstance(r, DKIMSelectorResult) for r in results)
    assert [r.status for r in results] == [
        DKIMSelectorStatus.VALID,
        DKIMSelectorStatus.NXDOMAIN,
        DKIMSelectorStatus.TIMEOUT,
        DKIMSelectorStatus.VALID,
    ]
    assert resolver.query.call_count == 4


@pytest.mark.parametrize(
    ("raw_record", "expected_status"),
    [
        ("v=DKIM1; k=rsa; p=", DKIMSelectorStatus.REVOKED),
        ("v=DKIM2; k=rsa; p=QUJD", DKIMSelectorStatus.IGNORED_UNSUPPORTED_VERSION),
        ("v=spf1 -all", DKIMSelectorStatus.IGNORED_UNSUPPORTED_VERSION),
        (" \t\r\n v=DKIM2; p=QUJD", DKIMSelectorStatus.IGNORED_UNSUPPORTED_VERSION),
        (
            "v \t=\r\n\tDKIM2 \r\n ; p=QUJD",
            DKIMSelectorStatus.IGNORED_UNSUPPORTED_VERSION,
        ),
        ("v=DKIM1\r\n; k=rsa; p=QUJD", DKIMSelectorStatus.MALFORMED_RECORD),
        ("v=DKIM2\r\n; p=QUJD", DKIMSelectorStatus.MALFORMED_RECORD),
        (
            ("\t" * 50000) + "v=DKIM2; p=QUJD",
            DKIMSelectorStatus.IGNORED_UNSUPPORTED_VERSION,
        ),
    ],
)
def test_version_prefix_fws_and_redos_resilience(raw_record, expected_status):
    """Handle version prefix FWS, malformed CRLF, and large tab inputs in O(n) time."""
    resolver = _make_resolver(
        lambda q, t, tcp: [_FakeTxtRecord(raw_record.encode("ascii"))]
    )
    result = lookup_dkim_selector(resolver, "example.com", "sel1")
    assert result.status == expected_status
