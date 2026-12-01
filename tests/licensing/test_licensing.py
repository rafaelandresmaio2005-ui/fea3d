"""Licences (pedido 40): Ed25519 keys, plans, the beta."""

import base64
import datetime as dt
import json

import pytest

import fea3d.licensing as licensing
from fea3d.licensing import BETA, LicenseError, install, read_key
from fea3d.licensing.ed25519 import public_key, sign, verify

# RFC 8032, section 7.1, test 1.
SECRET = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
PUBLIC = "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"
SIGNATURE = (
    "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701c"
    "f9b46bd25bf5f0595bbe24655141438e7a100b"
)


def test_rfc8032_vector():
    assert public_key(SECRET).hex() == PUBLIC
    assert sign(SECRET, b"").hex() == SIGNATURE
    assert verify(bytes.fromhex(PUBLIC), b"", bytes.fromhex(SIGNATURE))
    assert not verify(bytes.fromhex(PUBLIC), b"x", bytes.fromhex(SIGNATURE))


def make_key(data: dict, secret: bytes = SECRET) -> str:
    encoded = base64.urlsafe_b64encode(json.dumps(data).encode()).decode().rstrip("=")
    signed = f"key/{encoded}"
    signature = base64.urlsafe_b64encode(sign(secret, signed.encode())).decode().rstrip("=")
    return f"{signed}.{signature}"


def test_a_signed_key_gives_its_plan():
    future = (dt.datetime.now(dt.UTC) + dt.timedelta(days=30)).isoformat()
    key = make_key(
        {"license": {"id": "L1", "expiry": future, "name": "Rafael"}, "policy": {"name": "Basic"}}
    )
    licence = read_key(key, PUBLIC)
    assert licence.plan == "basic"
    assert licence.allows("n1")
    assert not licence.allows("n2")
    past = make_key({"license": {"id": "L2", "expiry": "2020-01-01T00:00:00Z"}})
    assert read_key(past, PUBLIC).expired
    assert not read_key(past, PUBLIC).allows("n1")


def test_forged_or_damaged_keys_are_refused():
    other = bytes(range(32))
    forged = make_key({"license": {"id": "X"}}, secret=other)
    with pytest.raises(LicenseError, match="signature"):
        read_key(forged, PUBLIC)
    with pytest.raises(LicenseError, match="not a FEA3D licence key"):
        read_key("hello", PUBLIC)


def test_beta_until_there_is_a_public_key(tmp_path, monkeypatch):
    monkeypatch.setenv("FEA3D_USER_DATA", str(tmp_path))
    monkeypatch.setattr(licensing, "PUBLIC_KEY", "")
    assert licensing.current() is BETA
    assert licensing.allowed("recommend")
    monkeypatch.setattr(licensing, "PUBLIC_KEY", PUBLIC)
    assert not licensing.allowed("n1")  # no key yet
    install(make_key({"license": {"id": "L3"}, "policy": {"name": "Pro"}}))
    assert licensing.current().plan == "pro"
    assert licensing.allowed("n2")
    assert len(licensing.fingerprint()) == 64
