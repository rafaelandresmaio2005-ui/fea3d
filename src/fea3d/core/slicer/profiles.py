"""Printer, filament and process profiles of Bambu Studio and Orca Slicer (pedido 22).

Both slicers keep their presets ("profiles") as JSON files, one per preset, in folders
by vendor and kind::

    <profiles>/BBL.json                      vendor index (version, model list)
    <profiles>/BBL/machine/*.json            printers
    <profiles>/BBL/filament/*.json           filaments (Orca: also sub-folders)
    <profiles>/BBL/process/*.json            processes (layer height, walls, speeds...)
    <user>/<account>/{machine,filament,process}/*.json   the user's own presets

A preset only holds what differs from its parent, named by ``inherits``; the chain ends
at a ``fdm_*_common`` preset. ``include`` names template presets (Bambu keeps the long
G-code snippets apart) whose keys come in before the preset's own. User presets have no
``type``: it comes from the folder. Names are looked up in the preset's own vendor
first, because every vendor has its own ``fdm_filament_common``; then in the filament
library (Orca's ``OrcaFilamentLibrary``) and in any vendor.

:func:`installed_libraries` finds the profiles of the slicers installed on this Mac:
the ones in the app, the newer copy the app downloads to Application Support (the
newest version of each vendor wins) and the user's. :meth:`ProfileLibrary.project_settings`
puts a printer, a process and filaments together the way a project's
``project_settings.config`` holds them, so :class:`~fea3d.core.slicer.settings.SlicerSettings`
reads them like a 3MF.
"""

import argparse
import json
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

KINDS = ("machine", "filament", "process")
#: Keys about the preset file itself, not settings.
META_KEYS = frozenset(
    {
        "type",
        "name",
        "inherits",
        "from",
        "instantiation",
        "setting_id",
        "include",
        "version",
        "description",
        "base_id",
        "renamed_from",
        "is_custom_defined",
        "filament_id",
        "updated_time",
        "user_id",
    }
)
#: The key that names the preset in a project, for each kind.
ID_KEYS = {
    "machine": "printer_settings_id",
    "process": "print_settings_id",
    "filament": "filament_settings_id",
}
#: Orca's shared filament presets, which other vendors inherit from.
LIBRARY_VENDORS = ("OrcaFilamentLibrary",)
USER = "user"

SLICERS = {
    "bambu": ("BambuStudio.app", "BambuStudio"),
    "orca": ("OrcaSlicer.app", "OrcaSlicer"),
}


class ProfileError(ValueError):
    """A preset is missing, or its chain of parents is broken."""


@dataclass(frozen=True)
class Profile:
    kind: str
    name: str
    vendor: str
    data: dict[str, Any]
    path: Path

    @property
    def parent(self) -> str | None:
        return self.data.get("inherits") or None

    @property
    def includes(self) -> list[str]:
        include = self.data.get("include") or []
        return [include] if isinstance(include, str) else list(include)

    @property
    def is_user(self) -> bool:
        return self.vendor == USER

    @property
    def instantiable(self) -> bool:
        """Can be chosen in the slicer (not an abstract base or template)."""
        return self.is_user or str(self.data.get("instantiation", "true")).lower() == "true"

    def settings(self) -> dict[str, Any]:
        return {k: v for k, v in self.data.items() if k not in META_KEYS}


@dataclass(frozen=True)
class Resolved:
    """A preset with everything it inherits: ``values`` and the chain, root first."""

    kind: str
    name: str
    values: dict[str, Any]
    chain: tuple[str, ...]

    def __getitem__(self, key: str) -> Any:
        return self.values[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.values.get(key, default)


def _version(text: str) -> tuple[int, ...]:
    try:
        return tuple(int(part) for part in str(text).split("."))
    except ValueError:
        return (0,)


def _kind_of(path: Path, data: dict[str, Any]) -> str | None:
    kind = data.get("type")
    if kind in KINDS:
        return kind
    if kind is not None:
        return None  # vendor index, printer model ("machine_model")...
    for part in reversed(path.parent.parts):
        if part in KINDS:
            return part
    return None


@dataclass
class ProfileLibrary:
    """Every preset found in some folders, by kind and name."""

    profiles: dict[tuple[str, str], list[Profile]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    #: Version of each vendor's system presets loaded (e.g. BBL: (2, 9, 0, 89)).
    vendor_versions: dict[str, tuple[int, ...]] = field(default_factory=dict)

    # ----- loading -----

    def add_vendor_folder(self, root: str | Path, vendor: str) -> int:
        """Load ``root/{machine,filament,process}/**.json`` as presets of ``vendor``."""
        root = Path(root)
        count = 0
        for kind in KINDS:
            for path in sorted((root / kind).rglob("*.json")):
                count += self._add_file(path, vendor)
        return count

    def add_profiles_folder(self, root: str | Path, vendors: Iterable[str] | None = None) -> int:
        """Load a slicer's ``profiles`` (or ``system``) folder: one sub-folder per vendor."""
        root = Path(root)
        names = vendors if vendors is not None else _vendors(root)
        return sum(self.add_vendor_folder(root / name, name) for name in names)

    def add_user_folder(self, root: str | Path) -> int:
        """Load the user's presets: ``root`` holds machine/filament/process folders,
        directly or in one folder per account."""
        root = Path(root)
        folders = [root] if any((root / k).is_dir() for k in KINDS) else sorted(root.iterdir())
        return sum(self.add_vendor_folder(folder, USER) for folder in folders if folder.is_dir())

    def _add_file(self, path: Path, vendor: str) -> int:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            self.warnings.append(f"{path.name}: cannot read ({error})")
            return 0
        if not isinstance(data, dict) or "name" not in data:
            return 0
        kind = _kind_of(path, data)
        if kind is None:
            return 0
        profile = Profile(kind, str(data["name"]), vendor, data, path)
        same = self.profiles.setdefault((kind, profile.name), [])
        # A later folder with the same vendor replaces (e.g. a newer copy of the system).
        same[:] = [p for p in same if p.vendor != vendor]
        same.append(profile)
        return 1

    # ----- looking up -----

    def names(self, kind: str, user: bool | None = None, instantiable: bool = True) -> list[str]:
        """Names of the presets of ``kind`` (only user ones, only system ones, or all)."""
        found = set()
        for (k, name), profiles in self.profiles.items():
            if k != kind:
                continue
            for p in profiles:
                if (user is None or p.is_user == user) and (p.instantiable or not instantiable):
                    found.add(name)
        return sorted(found)

    def find(self, kind: str, name: str, vendor: str | None = None) -> Profile:
        candidates = self.profiles.get((kind, name))
        if not candidates:
            raise ProfileError(f"no {kind} preset named {name!r}")
        for wanted in (vendor, USER, *LIBRARY_VENDORS):
            for p in candidates:
                if p.vendor == wanted:
                    return p
        return candidates[0]

    def resolve(self, kind: str, name: str, vendor: str | None = None) -> Resolved:
        """The preset with its parents and templates applied, root first."""
        chain: list[Profile] = []
        seen: set[str] = set()
        profile = self.find(kind, name, vendor)
        while True:
            if profile.name in seen:
                raise ProfileError(
                    f"{kind} preset {name!r} inherits from itself via {profile.name!r}"
                )
            seen.add(profile.name)
            chain.append(profile)
            if profile.parent is None:
                break
            parent_vendor = None if profile.is_user else profile.vendor
            try:
                profile = self.find(kind, profile.parent, parent_vendor)
            except ProfileError:
                raise ProfileError(
                    f"{kind} preset {profile.name!r} inherits {profile.parent!r}, "
                    "which is not installed"
                ) from None
        values: dict[str, Any] = {}
        for p in reversed(chain):
            for include in p.includes:
                values.update(self.find(kind, include, None if p.is_user else p.vendor).settings())
            values.update(p.settings())
        values[ID_KEYS[kind]] = name
        return Resolved(kind, name, values, tuple(p.name for p in reversed(chain)))

    def project_settings(
        self, machine: str, process: str, filaments: Sequence[str]
    ) -> dict[str, Any]:
        """A printer, a process and filament slots together, as a project holds them.

        Filament settings become one list over the slots (each slot's own values one
        after the other, so per-variant values stay in order); ``filament_settings_id``
        lists the slot names. A filament setting that some slots leave to the slicer's
        built-in default is left out (and noted in ``warnings``), as are all the settings
        no preset sets: those defaults live in the slicer's code.
        """
        if not filaments:
            raise ProfileError("at least one filament is needed")
        values: dict[str, Any] = {}
        values.update(self.resolve("machine", machine).values)
        values.update(self.resolve("process", process).values)
        slots = [self.resolve("filament", name).values for name in filaments]
        keys = dict.fromkeys(k for slot in slots for k in slot)
        for key in keys:
            if not all(key in slot for slot in slots):
                # The value lives in the slicer's code for the slots that do not set it;
                # better left out than taken from another filament.
                self.warnings.append(f"{key} is not set by every filament; left out")
                values.pop(key, None)
                continue
            joined: list[Any] = []
            for slot in slots:
                value = slot[key]
                joined.extend(value if isinstance(value, list) else [value])
            values[key] = joined
        values["filament_settings_id"] = list(filaments)
        return values


def _vendors(root: Path) -> list[str]:
    """Vendor folders of a profiles folder: those with an index file next to them."""
    return sorted(p.stem for p in root.glob("*.json") if (root / p.stem).is_dir())


def vendor_version(root: Path, vendor: str) -> tuple[int, ...]:
    try:
        index = json.loads((root / f"{vendor}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return (0,)
    return _version(index.get("version", "0"))


def load_slicer(
    bundled: Path | None, downloaded: Path | None = None, user: Path | None = None
) -> ProfileLibrary:
    """The presets of one slicer: the app's, the newer downloaded copy of each vendor,
    then the user's."""
    library = ProfileLibrary()
    sources: dict[str, Path] = {}
    for root in (bundled, downloaded):
        if root is None or not root.is_dir():
            continue
        for vendor in _vendors(root):
            current = sources.get(vendor)
            if current is None or vendor_version(root, vendor) > vendor_version(current, vendor):
                sources[vendor] = root
    for vendor, root in sorted(sources.items()):
        library.add_vendor_folder(root / vendor, vendor)
        library.vendor_versions[vendor] = vendor_version(root, vendor)
    if user is not None and user.is_dir():
        library.add_user_folder(user)
    return library


def installed_libraries(
    applications: Path = Path("/Applications"), support: Path | None = None
) -> dict[str, ProfileLibrary]:
    """The presets of each slicer installed here ("bambu", "orca"), by slicer."""
    support = support or Path.home() / "Library" / "Application Support"
    found = {}
    for key, (app, folder) in SLICERS.items():
        bundled = applications / app / "Contents" / "Resources" / "profiles"
        downloaded = support / folder / "system"
        user = support / folder / "user"
        if bundled.is_dir() or downloaded.is_dir():
            found[key] = load_slicer(
                bundled if bundled.is_dir() else None,
                downloaded if downloaded.is_dir() else None,
                user,
            )
    return found


# ----- command line -----


def _show(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False) if isinstance(value, list) else str(value)
    return text if len(text) <= 100 else text[:97] + "..."


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="fea3d-profiles",
        description="List or resolve the printer, filament and process presets of the "
        "slicers installed on this Mac.",
    )
    parser.add_argument("name", nargs="?", help="a preset to resolve (default: list them)")
    parser.add_argument("--slicer", choices=sorted(SLICERS), default="bambu")
    parser.add_argument("--kind", choices=KINDS, default="filament")
    parser.add_argument("--user", action="store_true", help="list only the user's presets")
    parser.add_argument("--key", action="append", help="show only these settings")
    args = parser.parse_args(argv)
    libraries = installed_libraries()
    if args.slicer not in libraries:
        print(f"fea3d-profiles: {args.slicer} is not installed", file=sys.stderr)
        return 1
    library = libraries[args.slicer]
    if args.name is None:
        for name in library.names(args.kind, user=True if args.user else None):
            print(name)
        return 0
    try:
        resolved = library.resolve(args.kind, args.name)
    except ProfileError as error:
        print(f"fea3d-profiles: {error}", file=sys.stderr)
        return 1
    print(" -> ".join(resolved.chain))
    for key in args.key or sorted(resolved.values):
        print(f"  {key} = {_show(resolved.get(key, '(not set)'))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
