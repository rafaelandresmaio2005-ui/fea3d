"""Licences, activation and what each plan allows (pedido 40).

Licences are Keygen keys signed with Ed25519 (Keygen's "ED25519_SIGN" scheme): the key
is ``key/<data>.<signature>``, both base64url, where the data is JSON (the licence's id,
plan, expiry...) and the signature is over the text ``key/<data>``. FEA3D checks the
signature offline with the product's public key, so a licence works without internet;
:func:`activate` registers this Mac with Keygen when there is internet.

What a licence allows is a set of features by plan (``PLANS``). **Until the product's
public key is set (``PUBLIC_KEY``, from the Keygen account), FEA3D runs as the beta:
every feature on, no key asked.** The pricing decides the plans; these are a start.
"""

import base64
import datetime as dt
import hashlib
import json
import os
import platform
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from fea3d.licensing.ed25519 import verify

#: The Keygen product's Ed25519 public key (hex). Empty: beta, everything allowed.
PUBLIC_KEY = os.environ.get("FEA3D_LICENSE_PUBLIC_KEY", "")
#: The Keygen account, for online activation.
KEYGEN_ACCOUNT = os.environ.get("FEA3D_KEYGEN_ACCOUNT", "")

FEATURES = ("n1", "n2", "bolts", "load_cases", "recommend", "report", "calibration")
PLANS: dict[str, tuple[str, ...]] = {
    "beta": FEATURES,
    "trial": FEATURES,
    "pro": FEATURES,
    "basic": ("n1", "load_cases", "report"),
}


class LicenseError(Exception):
    pass


@dataclass(frozen=True)
class License:
    id: str
    plan: str
    expiry: dt.datetime | None = None
    name: str = ""
    features: tuple[str, ...] = field(default_factory=tuple)

    @property
    def expired(self) -> bool:
        return self.expiry is not None and self.expiry < dt.datetime.now(dt.UTC)

    def allows(self, feature: str) -> bool:
        return not self.expired and feature in (self.features or PLANS.get(self.plan, ()))


BETA = License(id="beta", plan="beta", name="Beta")


def _b64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def read_key(key: str, public_key: str = "") -> License:
    """The licence in a signed key; LicenseError when it is not a valid one."""
    public_key = public_key or PUBLIC_KEY
    key = key.strip()
    if not key.startswith("key/") or "." not in key:
        raise LicenseError("not a FEA3D licence key")
    signed, _, signature = key.rpartition(".")
    if not public_key:
        raise LicenseError("this build has no licence public key")
    try:
        ok = verify(bytes.fromhex(public_key), signed.encode(), _b64(signature))
        data = json.loads(_b64(signed[len("key/") :]))
    except (ValueError, json.JSONDecodeError) as error:
        raise LicenseError("the licence key is damaged") from error
    if not ok:
        raise LicenseError("the licence key's signature does not match")
    licence = data.get("license", data)
    expiry = licence.get("expiry")
    plan = data.get("policy", {}).get("name") or licence.get("plan") or "pro"
    return License(
        id=str(licence.get("id", "")),
        plan=str(plan).lower(),
        expiry=None if not expiry else dt.datetime.fromisoformat(expiry.replace("Z", "+00:00")),
        name=str(licence.get("name", "")),
        features=tuple(data.get("entitlements", ())),
    )


def license_path() -> Path:
    from fea3d.paths import user_data

    return user_data() / "license.key"


def current() -> License:
    """The licence in force: the beta while there is no public key, else the saved key."""
    if not PUBLIC_KEY:
        return BETA
    path = license_path()
    if not path.exists():
        raise LicenseError("no licence: enter a key in Help > Licence")
    return read_key(path.read_text("utf-8"))


def install(key: str) -> License:
    """Check ``key`` and keep it for the next starts."""
    licence = read_key(key)
    path = license_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(key.strip(), encoding="utf-8")
    return licence


def allowed(feature: str) -> bool:
    try:
        return current().allows(feature)
    except LicenseError:
        return False


def fingerprint() -> str:
    """This Mac, as Keygen's machine fingerprint: a hash of its hardware id."""
    node = f"{uuid.getnode():x}-{platform.machine()}-{platform.node()}"
    return hashlib.sha256(node.encode()).hexdigest()


def activate(key: str, timeout: float = 10.0) -> dict:  # pragma: no cover - needs Keygen
    """Register this Mac for the licence with Keygen (online)."""
    import urllib.request

    if not KEYGEN_ACCOUNT:
        raise LicenseError("no Keygen account set for activation")
    body = json.dumps(
        {
            "data": {
                "type": "machines",
                "attributes": {"fingerprint": fingerprint(), "platform": platform.platform()},
            }
        }
    ).encode()
    request = urllib.request.Request(
        f"https://api.keygen.sh/v1/accounts/{KEYGEN_ACCOUNT}/machines",
        data=body,
        headers={
            "Content-Type": "application/vnd.api+json",
            "Accept": "application/vnd.api+json",
            "Authorization": f"License {key.strip()}",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())
