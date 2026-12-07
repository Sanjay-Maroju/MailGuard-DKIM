"""Integration tests for DKIM CLI, scan orchestration, Domain model, and export."""

# Standard Python Libraries
import base64
import csv
import json
from unittest.mock import Mock

# Third-Party Libraries
import dns.resolver
import docopt
import pytest

# cisagov Libraries
from trustymail import cli, trustymail
from trustymail.dkim_dns import DEFAULT_DKIM_SELECTORS, DKIMSelectorStatus


class _FakeTxtRecord:
    """Minimal dnspython TXT RDATA stub."""

    def __init__(self, *chunks: bytes) -> None:
        self.strings = tuple(chunks)

    def to_text(self) -> str:
        return " ".join(f'"{chunk.decode("utf-8")}"' for chunk in self.strings)


def _valid_rsa_b64() -> str:
    """Return Base64-encoded canonical PKCS#1 RSAPublicKey DER."""
    return base64.b64encode(b"\x30\x08\x02\x02\x01\x01\x02\x02\x01\x01").decode("ascii")


def _valid_ed25519_b64() -> str:
    """Return Base64-encoded 32-byte Ed25519 public key."""
    return base64.b64encode(b"\x22" * 32).decode("ascii")


@pytest.fixture
def isolated_psl(monkeypatch):
    """Avoid network PSL fetches and reset Domain.base_domains cache."""
    monkeypatch.setattr("trustymail.domain.get_public_suffix", lambda d: "example.test")
    monkeypatch.setattr(trustymail.Domain, "base_domains", {})


# --- CLI tests ---


def test_cli_dkim_and_selectors_parsing():
    """Parse --dkim and --dkim-selectors while preserving existing CLI flags."""
    args = docopt.docopt(
        cli.__doc__,
        argv=[
            "example.test",
            "--dkim",
            "--dkim-selectors=google, selector1, google",
            "--json",
            "--dns=8.8.8.8",
        ],
    )
    assert args["INPUT"] == ["example.test"]
    assert args["--dkim"] is True
    assert args["--json"] is True
    assert args["--dns"] == "8.8.8.8"
    assert cli.parse_dkim_selectors(args["--dkim-selectors"], args["--dkim"]) == [
        "google",
        "selector1",
    ]


def test_cli_dkim_without_selectors_uses_defaults():
    """Return None from parse_dkim_selectors when --dkim-selectors is omitted."""
    args = docopt.docopt(cli.__doc__, argv=["example.test", "--dkim"])
    assert args["--dkim"] is True
    assert args["--dkim-selectors"] is None
    assert cli.parse_dkim_selectors(None, True) is None


@pytest.mark.parametrize(
    "bad_selectors", ["", "   ", "google,", "google,,s1", "bad;sel"]
)
def test_cli_rejects_empty_or_invalid_dkim_selectors(bad_selectors):
    """Reject empty entries and invalid DNS selector syntax in CLI args."""
    with pytest.raises(docopt.DocoptExit):
        cli.parse_dkim_selectors(bad_selectors, True)


def test_cli_rejects_dkim_selectors_without_dkim_flag():
    """Reject --dkim-selectors when --dkim is not enabled."""
    with pytest.raises(docopt.DocoptExit, match="--dkim"):
        cli.parse_dkim_selectors("google", False)


# --- Scan orchestration tests ---


def test_scan_dkim_selective_only(monkeypatch, isolated_psl):
    """Run only dkim_scan when only dkim=True is requested."""
    mx_mock = Mock()
    starttls_mock = Mock()
    spf_mock = Mock()
    dmarc_mock = Mock()
    dkim_mock = Mock()
    monkeypatch.setattr(trustymail, "mx_scan", mx_mock)
    monkeypatch.setattr(trustymail, "starttls_scan", starttls_mock)
    monkeypatch.setattr(trustymail, "spf_scan", spf_mock)
    monkeypatch.setattr(trustymail, "dmarc_scan", dmarc_mock)
    monkeypatch.setattr(trustymail, "dkim_scan", dkim_mock)

    trustymail.scan(
        "example.test",
        5,
        5,
        "localhost",
        [25],
        False,
        {
            "mx": False,
            "starttls": False,
            "spf": False,
            "dmarc": False,
            "dkim": True,
        },
        None,
        ["google", "s1"],
    )

    mx_mock.assert_not_called()
    starttls_mock.assert_not_called()
    spf_mock.assert_not_called()
    dmarc_mock.assert_not_called()
    dkim_mock.assert_called_once()
    assert dkim_mock.call_args[0][2] == ["google", "s1"]


def test_scan_full_scan_includes_dkim_once(monkeypatch, isolated_psl):
    """Run all scans including dkim_scan once when no scan flags are set."""
    mx_mock = Mock()
    starttls_mock = Mock()
    spf_mock = Mock()
    dmarc_mock = Mock()
    dkim_mock = Mock()
    monkeypatch.setattr(trustymail, "mx_scan", mx_mock)
    monkeypatch.setattr(trustymail, "starttls_scan", starttls_mock)
    monkeypatch.setattr(trustymail, "spf_scan", spf_mock)
    monkeypatch.setattr(trustymail, "dmarc_scan", dmarc_mock)
    monkeypatch.setattr(trustymail, "dkim_scan", dkim_mock)

    trustymail.scan(
        "example.test",
        5,
        5,
        "localhost",
        [25],
        False,
        {"mx": False, "starttls": False, "spf": False, "dmarc": False},
        None,
    )

    mx_mock.assert_called_once()
    starttls_mock.assert_called_once()
    spf_mock.assert_called_once()
    dmarc_mock.assert_called_once()
    dkim_mock.assert_called_once()
    assert dkim_mock.call_args[0][2] is None


def test_scan_backward_compatible_selective_without_dkim_key(monkeypatch, isolated_psl):
    """Preserve selective scans when scan_types omits the 'dkim' key."""
    spf_mock = Mock()
    dkim_mock = Mock()
    monkeypatch.setattr(trustymail, "spf_scan", spf_mock)
    monkeypatch.setattr(trustymail, "dkim_scan", dkim_mock)

    domain = trustymail.scan(
        "example.test",
        5,
        5,
        "localhost",
        [25],
        False,
        {"mx": False, "starttls": False, "spf": True, "dmarc": False},
        None,
    )

    spf_mock.assert_called_once()
    dkim_mock.assert_not_called()
    assert domain.dkim_results is None


def test_dkim_scan_uses_default_selectors_and_keeps_domain_live(
    monkeypatch, isolated_psl
):
    """Use DEFAULT_DKIM_SELECTORS when None and keep is_live=True on NXDOMAIN."""
    queried = []

    class FakeResolver:
        def __init__(self, configure=True):
            self.retry_servfail = False
            self.timeout = 5.0
            self.lifetime = 5.0
            self.nameservers = ["192.0.2.53"]

        def query(self, qname, rdtype, tcp=False):
            queried.append(qname)
            raise dns.resolver.NXDOMAIN()

    monkeypatch.setattr(dns.resolver, "Resolver", FakeResolver)

    domain = trustymail.scan(
        "example.test",
        5,
        5,
        "localhost",
        [25],
        False,
        {
            "mx": False,
            "starttls": False,
            "spf": False,
            "dmarc": False,
            "dkim": True,
        },
        ["192.0.2.53"],
    )

    assert domain.is_live is True
    assert queried == [
        f"{sel}._domainkey.example.test" for sel in DEFAULT_DKIM_SELECTORS
    ]
    assert domain.has_dkim() is False
    assert domain.generate_results()["DKIM Scan Performed"] is True
    assert domain.generate_results()["DKIM Records Found"] is False
    assert domain.generate_results()["DKIM Valid Selectors"] is None


# --- Domain model & inheritance tests ---


def test_subdomain_does_not_inherit_dkim_from_base_domain(monkeypatch, isolated_psl):
    """Ensure parent DMARC-only scan does not run DKIM or leak DKIM to subdomains."""
    monkeypatch.setattr(trustymail, "dmarc_scan", Mock())
    monkeypatch.setattr(trustymail, "dkim_scan", Mock())

    sub = trustymail.scan(
        "sub.example.test",
        5,
        5,
        "localhost",
        [25],
        False,
        {"mx": False, "starttls": False, "spf": False, "dmarc": True},
        None,
    )

    parent = trustymail.Domain.base_domains["example.test"]
    parent.dkim_results = ["should-not-inherit"]
    assert sub.dkim_results is None
    assert sub.has_dkim() is None


def test_consistent_result_keys_between_scanned_and_unscanned(
    monkeypatch, isolated_psl
):
    """Produce identical result keys regardless of whether DKIM was scanned."""
    monkeypatch.setattr(trustymail, "spf_scan", Mock())

    unscanned = trustymail.scan(
        "example.test",
        5,
        5,
        "localhost",
        [25],
        False,
        {"mx": False, "starttls": False, "spf": True, "dmarc": False},
        None,
    )

    class FakeResolver:
        def __init__(self, configure=True):
            self.nameservers = ["192.0.2.53"]

        def query(self, qname, rdtype, tcp=False):
            raise dns.resolver.NXDOMAIN()

    monkeypatch.setattr(dns.resolver, "Resolver", FakeResolver)
    scanned = trustymail.scan(
        "example.test",
        5,
        5,
        "localhost",
        [25],
        False,
        {
            "mx": False,
            "starttls": False,
            "spf": False,
            "dmarc": False,
            "dkim": True,
        },
        None,
        ["google"],
    )

    assert list(unscanned.generate_results().keys()) == list(
        scanned.generate_results().keys()
    )


# --- JSON & CSV reporting tests ---


def test_json_and_csv_reporting_with_multiple_selectors(
    monkeypatch, isolated_psl, tmp_path
):
    """Serialize multi-selector DKIM results cleanly in both JSON and CSV."""
    rsa_txt = f"v=DKIM1; k=rsa; p={_valid_rsa_b64()}".encode("ascii")
    ed_txt = f"v=DKIM1; k=ed25519; p={_valid_ed25519_b64()}".encode("ascii")

    class FakeResolver:
        def __init__(self, configure=True):
            self.nameservers = ["192.0.2.53"]

        def query(self, qname, rdtype, tcp=False):
            if qname == "rsa1._domainkey.example.test":
                return [_FakeTxtRecord(rsa_txt)]
            if qname == "revoked1._domainkey.example.test":
                return [_FakeTxtRecord(b"v=DKIM1; k=rsa; p=")]
            if qname == "ed1._domainkey.example.test":
                return [_FakeTxtRecord(ed_txt)]
            raise dns.resolver.NXDOMAIN()

    monkeypatch.setattr(dns.resolver, "Resolver", FakeResolver)

    domain = trustymail.scan(
        "example.test",
        5,
        5,
        "localhost",
        [25],
        False,
        {
            "mx": False,
            "starttls": False,
            "spf": False,
            "dmarc": False,
            "dkim": True,
        },
        None,
        ["rsa1", "revoked1", "ed1", "missing1"],
    )

    # JSON output
    parsed_json = json.loads(trustymail.generate_json([domain]))[0]
    assert parsed_json["Domain"] == "example.test"
    assert parsed_json["DKIM Scan Performed"] is True
    assert parsed_json["DKIM Selectors Tested"] == "rsa1, revoked1, ed1, missing1"
    assert parsed_json["DKIM Records Found"] is True
    assert parsed_json["DKIM Valid Selectors"] == "rsa1, ed1"

    dkim_entries = parsed_json["DKIM Results"]
    assert isinstance(dkim_entries, list)
    assert [entry["status"] for entry in dkim_entries] == [
        DKIMSelectorStatus.VALID.value,
        DKIMSelectorStatus.REVOKED.value,
        DKIMSelectorStatus.VALID.value,
        DKIMSelectorStatus.NXDOMAIN.value,
    ]
    assert dkim_entries[0]["key_type"] == "rsa"
    assert dkim_entries[2]["key_type"] == "ed25519"

    # CSV output
    csv_path = tmp_path / "results.csv"
    trustymail.generate_csv([domain], csv_path)
    with csv_path.open(newline="", encoding="utf-8") as stream:
        row = next(csv.DictReader(stream))

    assert row["DKIM Scan Performed"] == "True"
    assert row["DKIM Valid Selectors"] == "rsa1, ed1"
    csv_dkim = json.loads(row["DKIM Results"])
    assert len(csv_dkim) == 4
    assert csv_dkim[1]["status"] == "revoked"
    assert "<DKIMSelectorResult" not in row["DKIM Results"]


def test_json_and_csv_retain_raw_records_for_multiple_txt_rrs(
    monkeypatch, isolated_psl, tmp_path
):
    """Retain raw_records diagnostics in JSON and CSV for MULTIPLE_RECORDS."""

    class FakeResolver:
        def __init__(self, configure=True):
            self.nameservers = ["192.0.2.53"]

        def query(self, qname, rdtype, tcp=False):
            return [
                _FakeTxtRecord(b"v=DKIM1; k=rsa; ", b"p=QUJD"),
                _FakeTxtRecord(b"v=DKIM1; k=rsa; p=WXYZ"),
            ]

    monkeypatch.setattr(dns.resolver, "Resolver", FakeResolver)

    domain = trustymail.scan(
        "example.test",
        5,
        5,
        "localhost",
        [25],
        False,
        {
            "mx": False,
            "starttls": False,
            "spf": False,
            "dmarc": False,
            "dkim": True,
        },
        None,
        ["dup"],
    )

    parsed_json = json.loads(trustymail.generate_json([domain]))[0]
    entry = parsed_json["DKIM Results"][0]
    assert entry["status"] == "multiple_records"
    assert entry["raw_record"] is None
    assert entry["raw_records"] == [
        "v=DKIM1; k=rsa; p=QUJD",
        "v=DKIM1; k=rsa; p=WXYZ",
    ]

    csv_path = tmp_path / "results.csv"
    trustymail.generate_csv([domain], csv_path)
    with csv_path.open(newline="", encoding="utf-8") as stream:
        row = next(csv.DictReader(stream))
    csv_entry = json.loads(row["DKIM Results"])[0]
    assert csv_entry["raw_records"] == [
        "v=DKIM1; k=rsa; p=QUJD",
        "v=DKIM1; k=rsa; p=WXYZ",
    ]


@pytest.mark.parametrize(
    ("argv", "expected_scan_types", "expected_selectors"),
    [
        (
            ["trustymail", "example.test", "--json"],
            {
                "mx": False,
                "starttls": False,
                "spf": False,
                "dmarc": False,
                "dkim": False,
            },
            None,
        ),
        (
            ["trustymail", "example.test", "--dkim", "--json"],
            {
                "mx": False,
                "starttls": False,
                "spf": False,
                "dmarc": False,
                "dkim": True,
            },
            None,
        ),
        (
            [
                "trustymail",
                "example.test",
                "--dkim",
                "--dkim-selectors=google,selector1",
                "--json",
            ],
            {
                "mx": False,
                "starttls": False,
                "spf": False,
                "dmarc": False,
                "dkim": True,
            },
            ["google", "selector1"],
        ),
        (
            ["trustymail", "example.test", "--spf", "--json"],
            {
                "mx": False,
                "starttls": False,
                "spf": True,
                "dmarc": False,
                "dkim": False,
            },
            None,
        ),
        (
            ["trustymail", "example.test", "--dmarc", "--json"],
            {
                "mx": False,
                "starttls": False,
                "spf": False,
                "dmarc": True,
                "dkim": False,
            },
            None,
        ),
    ],
)
def test_cli_main_end_to_end_dispatch(
    monkeypatch, capsys, argv, expected_scan_types, expected_selectors
):
    """Exercise cli.main() end-to-end with mocked trustymail.scan()."""
    captured = {}

    def fake_scan(
        domain_name,
        timeout,
        smtp_timeout,
        smtp_localhost,
        smtp_ports,
        smtp_cache,
        scan_types,
        dns_hostnames,
        dkim_selectors=None,
    ):
        captured["domain_name"] = domain_name
        captured["scan_types"] = scan_types
        captured["dkim_selectors"] = dkim_selectors
        return Mock()

    monkeypatch.setattr("sys.argv", argv)
    monkeypatch.setattr(trustymail, "scan", fake_scan)
    monkeypatch.setattr(trustymail, "generate_json", lambda domains: '[{"ok": true}]')

    cli.main()
    out = capsys.readouterr().out
    assert json.loads(out) == [{"ok": True}]
    assert captured["domain_name"] == "example.test"
    assert captured["scan_types"] == expected_scan_types
    assert captured["dkim_selectors"] == expected_selectors


def test_json_and_csv_all_dkim_outcomes_and_existing_fields(
    monkeypatch, isolated_psl, tmp_path
):
    """Verify JSON and CSV output across all 7 DKIM outcomes and existing fields."""
    rsa_txt = f"v=DKIM1; k=rsa; p={_valid_rsa_b64()}".encode("ascii")
    ed_txt = f"v=DKIM1; k=ed25519; p={_valid_ed25519_b64()}".encode("ascii")

    class FakeResolver:
        def __init__(self, configure=True):
            self.nameservers = ["192.0.2.53"]

        def query(self, qname, rdtype, tcp=False):
            mapping = {
                "rsa1._domainkey.example.test": [_FakeTxtRecord(rsa_txt)],
                "ed1._domainkey.example.test": [_FakeTxtRecord(ed_txt)],
                "rev1._domainkey.example.test": [_FakeTxtRecord(b"v=DKIM1; k=rsa; p=")],
                "bad1._domainkey.example.test": [_FakeTxtRecord(b"v=DKIM1; k=rsa")],
                "unsup1._domainkey.example.test": [
                    _FakeTxtRecord(b"v=DKIM1; k=dsa; p=QUJD")
                ],
                "multi1._domainkey.example.test": [
                    _FakeTxtRecord(b"v=DKIM1; k=rsa; p=QUJD"),
                    _FakeTxtRecord(b"v=DKIM1; k=rsa; p=WXYZ"),
                ],
            }
            if qname in mapping:
                return mapping[qname]
            raise dns.resolver.NXDOMAIN()

    monkeypatch.setattr(dns.resolver, "Resolver", FakeResolver)

    selectors = ["rsa1", "ed1", "miss1", "rev1", "bad1", "unsup1", "multi1"]
    domain = trustymail.scan(
        "example.test",
        5,
        5,
        "localhost",
        [25],
        False,
        {
            "mx": False,
            "starttls": False,
            "spf": False,
            "dmarc": False,
            "dkim": True,
        },
        None,
        selectors,
    )

    json_obj = json.loads(trustymail.generate_json([domain]))[0]
    for legacy_key in (
        "Domain",
        "Base Domain",
        "Live",
        "MX Record",
        "SPF Record",
        "DMARC Record",
    ):
        assert legacy_key in json_obj

    entries = json_obj["DKIM Results"]
    assert [e["status"] for e in entries] == [
        "valid",
        "valid",
        "nxdomain",
        "revoked",
        "malformed_record",
        "unsupported_key_type",
        "multiple_records",
    ]
    assert entries[6]["raw_records"] == [
        "v=DKIM1; k=rsa; p=QUJD",
        "v=DKIM1; k=rsa; p=WXYZ",
    ]

    csv_path = tmp_path / "all_outcomes.csv"
    trustymail.generate_csv([domain], csv_path)
    with csv_path.open(newline="", encoding="utf-8") as stream:
        row = next(csv.DictReader(stream))
    assert row["Domain"] == "example.test"
    assert row["DKIM Valid Selectors"] == "rsa1, ed1"
    assert len(json.loads(row["DKIM Results"])) == 7
