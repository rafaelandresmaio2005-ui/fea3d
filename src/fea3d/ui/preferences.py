"""User preferences: language, theme, decimal separator, display units and the 3D view.

Stored with QSettings (the macOS defaults system, or an .ini file in tests). Language and
decimal separator are separate on purpose: someone may want the interface in English and
numbers with a decimal comma.

Display units only change what is shown and typed; inside, every value stays in the
internal system (mm, N, MPa, °C; see :mod:`fea3d.core.units`).
"""

from dataclasses import dataclass, field, replace

from PySide6.QtCore import QLocale, QSettings

from fea3d.core.units import ureg

LANGUAGES = {"system": "System", "en": "English", "pt": "Português"}
THEMES = ("dark", "light")
DECIMALS = {"system": "System", "point": "1.5", "comma": "1,5"}

#: Units offered for each kind of quantity, the internal one first.
UNIT_CHOICES: dict[str, tuple[str, ...]] = {
    "length": ("mm", "cm", "m", "in"),
    "force": ("N", "kN", "lbf"),
    "stress": ("MPa", "kPa", "GPa", "psi", "ksi"),
    "temperature": ("°C", "°F", "K"),
}
INTERNAL_UNITS = {kind: units[0] for kind, units in UNIT_CHOICES.items()}
_PINT_NAMES = {"°C": "degC", "°F": "degF", "K": "kelvin"}


@dataclass(frozen=True)
class Preferences:
    language: str = "system"
    theme: str = "dark"
    decimal: str = "system"
    units: dict[str, str] = field(default_factory=lambda: dict(INTERNAL_UNITS))
    #: 3D view: the navigation gizmo in the corner (off: the plate already shows the
    #: axes, and two sets of them looked mechanical), and a camera without perspective.
    navigator: bool = False
    orthographic: bool = False

    def with_unit(self, kind: str, unit: str) -> "Preferences":
        if unit not in UNIT_CHOICES[kind]:
            raise ValueError(f"{unit} is not a unit of {kind}")
        return replace(self, units={**self.units, kind: unit})

    def language_code(self) -> str:
        """The language to show: "en" or "pt" (the system's, when "system")."""
        if self.language in ("en", "pt"):
            return self.language
        return "pt" if QLocale.system().language() == QLocale.Language.Portuguese else "en"

    def decimal_point(self) -> str:
        if self.decimal == "point":
            return "."
        if self.decimal == "comma":
            return ","
        return QLocale().decimalPoint()

    def to_display(self, value: float, kind: str) -> float:
        """An internal value in the display unit of ``kind``."""
        unit = self.units.get(kind, INTERNAL_UNITS[kind])
        if unit == INTERNAL_UNITS[kind]:
            return float(value)
        source = _PINT_NAMES.get(INTERNAL_UNITS[kind], INTERNAL_UNITS[kind])
        target = _PINT_NAMES.get(unit, unit)
        return float(ureg.Quantity(value, source).to(target).magnitude)

    def from_display(self, value: float, kind: str) -> float:
        """A value typed in the display unit of ``kind``, in internal units."""
        unit = self.units.get(kind, INTERNAL_UNITS[kind])
        if unit == INTERNAL_UNITS[kind]:
            return float(value)
        source = _PINT_NAMES.get(unit, unit)
        target = _PINT_NAMES.get(INTERNAL_UNITS[kind], INTERNAL_UNITS[kind])
        return float(ureg.Quantity(value, source).to(target).magnitude)

    def format(self, value: float, kind: str, digits: int = 4) -> str:
        """``value`` (internal units) as text in the display unit, e.g. "12,5 MPa"."""
        number = f"{self.to_display(value, kind):.{digits}g}"
        if self.decimal_point() != ".":
            number = number.replace(".", self.decimal_point())
        return f"{number} {self.units.get(kind, INTERNAL_UNITS[kind])}"


def load_preferences(settings: QSettings | None = None) -> Preferences:
    settings = settings or QSettings()
    defaults = Preferences()
    units = dict(INTERNAL_UNITS)
    for kind, choices in UNIT_CHOICES.items():
        stored = str(settings.value(f"units/{kind}", units[kind]))
        units[kind] = stored if stored in choices else units[kind]
    language = str(settings.value("language", defaults.language))
    theme = str(settings.value("theme", defaults.theme))
    decimal = str(settings.value("decimal", defaults.decimal))
    return Preferences(
        language=language if language in LANGUAGES else defaults.language,
        theme=theme if theme in THEMES else defaults.theme,
        decimal=decimal if decimal in DECIMALS else defaults.decimal,
        units=units,
        navigator=settings.value("view/axes_gizmo", defaults.navigator, type=bool),
        orthographic=settings.value("view/orthographic", defaults.orthographic, type=bool),
    )


def save_preferences(preferences: Preferences, settings: QSettings | None = None) -> None:
    settings = settings or QSettings()
    settings.setValue("language", preferences.language)
    settings.setValue("theme", preferences.theme)
    settings.setValue("decimal", preferences.decimal)
    for kind, unit in preferences.units.items():
        settings.setValue(f"units/{kind}", unit)
    settings.setValue("view/axes_gizmo", preferences.navigator)
    settings.setValue("view/orthographic", preferences.orthographic)
    settings.sync()
