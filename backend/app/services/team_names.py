"""Map every spelling of a Premier League club to one canonical name.

Sources spell clubs differently (football-data.co.uk: "Man United", football-data.org:
"Manchester United FC"). Lookups ignore case, punctuation and a trailing "FC".
"""

import re

# canonical name -> (short name, extra spellings seen in the wild)
_TEAMS: dict[str, tuple[str, tuple[str, ...]]] = {
    "Arsenal": ("ARS", ()),
    "Aston Villa": ("AVL", ()),
    "AFC Bournemouth": ("BOU", ("Bournemouth",)),
    "Birmingham City": ("BIR", ("Birmingham",)),
    "Blackburn Rovers": ("BLB", ("Blackburn",)),
    "Blackpool": ("BLP", ()),
    "Bolton Wanderers": ("BOL", ("Bolton",)),
    "Brentford": ("BRE", ()),
    "Brighton & Hove Albion": ("BHA", ("Brighton", "Brighton and Hove Albion")),
    "Burnley": ("BUR", ()),
    "Cardiff City": ("CAR", ("Cardiff",)),
    "Charlton Athletic": ("CHA", ("Charlton",)),
    "Chelsea": ("CHE", ()),
    "Coventry City": ("COV", ("Coventry",)),
    "Crystal Palace": ("CRY", ()),
    "Derby County": ("DER", ("Derby",)),
    "Everton": ("EVE", ()),
    "Fulham": ("FUL", ()),
    "Huddersfield Town": ("HUD", ("Huddersfield",)),
    "Hull City": ("HUL", ("Hull",)),
    "Ipswich Town": ("IPS", ("Ipswich",)),
    "Leeds United": ("LEE", ("Leeds",)),
    "Leicester City": ("LEI", ("Leicester",)),
    "Liverpool": ("LIV", ()),
    "Luton Town": ("LUT", ("Luton",)),
    "Manchester City": ("MCI", ("Man City",)),
    "Manchester United": ("MUN", ("Man United", "Man Utd")),
    "Middlesbrough": ("MID", ("Middlesboro",)),
    "Newcastle United": ("NEW", ("Newcastle", "Newcastle Utd")),
    "Norwich City": ("NOR", ("Norwich",)),
    "Nottingham Forest": ("NFO", ("Nott'm Forest", "Nottm Forest", "Notts Forest")),
    "Portsmouth": ("POR", ()),
    "Queens Park Rangers": ("QPR", ("QPR",)),
    "Reading": ("REA", ()),
    "Sheffield United": ("SHU", ("Sheffield Utd",)),
    "Southampton": ("SOU", ()),
    "Stoke City": ("STK", ("Stoke",)),
    "Sunderland": ("SUN", ()),
    "Swansea City": ("SWA", ("Swansea",)),
    "Tottenham Hotspur": ("TOT", ("Tottenham", "Spurs")),
    "Watford": ("WAT", ()),
    "West Bromwich Albion": ("WBA", ("West Brom",)),
    "West Ham United": ("WHU", ("West Ham",)),
    "Wigan Athletic": ("WIG", ("Wigan",)),
    "Wolverhampton Wanderers": ("WOL", ("Wolves", "Wolverhampton")),
}


# Exact names used by football-data.org for the 2026/27 Premier League (recorded from the
# live API). The normalising lookup already handles most of these; listing them makes the
# mapping explicit and lets a test notice if a name ever changes.
API_NAMES_2026_27: dict[str, str] = {
    "AFC Bournemouth": "AFC Bournemouth",
    "Arsenal FC": "Arsenal",
    "Aston Villa FC": "Aston Villa",
    "Brentford FC": "Brentford",
    "Brighton & Hove Albion FC": "Brighton & Hove Albion",
    "Chelsea FC": "Chelsea",
    "Coventry City FC": "Coventry City",
    "Crystal Palace FC": "Crystal Palace",
    "Everton FC": "Everton",
    "Fulham FC": "Fulham",
    "Hull City AFC": "Hull City",
    "Ipswich Town FC": "Ipswich Town",
    "Leeds United FC": "Leeds United",
    "Liverpool FC": "Liverpool",
    "Manchester City FC": "Manchester City",
    "Manchester United FC": "Manchester United",
    "Newcastle United FC": "Newcastle United",
    "Nottingham Forest FC": "Nottingham Forest",
    "Sunderland AFC": "Sunderland",
    "Tottenham Hotspur FC": "Tottenham Hotspur",
}


class UnknownTeamError(ValueError):
    """Raised when a team name matches no known spelling."""


def _key(name: str) -> str:
    """Lowercase, '&' -> 'and', drop punctuation, collapse spaces, drop trailing 'fc'."""
    k = name.lower().replace("&", " and ")
    k = re.sub(r"[^a-z0-9 ]", "", k)
    k = re.sub(r"\s+", " ", k).strip()
    return re.sub(r" a?fc$", "", k)  # "Arsenal FC", "Sunderland AFC"


_LOOKUP: dict[str, str] = {}
for _canonical, (_short, _aliases) in _TEAMS.items():
    for _spelling in (_canonical, *_aliases):
        _LOOKUP[_key(_spelling)] = _canonical


for _api_name, _canonical in API_NAMES_2026_27.items():
    _LOOKUP[_key(_api_name)] = _canonical


def canonical_name(name: str) -> str:
    """Return the canonical team name for any known spelling, or raise UnknownTeamError."""
    try:
        return _LOOKUP[_key(name)]
    except KeyError:
        raise UnknownTeamError(f"unknown team name: {name!r}") from None


def short_name(canonical: str) -> str | None:
    """Three-letter code for a canonical team name, if known."""
    entry = _TEAMS.get(canonical)
    return entry[0] if entry else None


def aliases(canonical: str) -> list[str]:
    """Extra spellings recorded for a canonical team name."""
    entry = _TEAMS.get(canonical)
    return list(entry[1]) if entry else []
