"""Stadium coordinates for every club that played in the Premier League since 2014/15.

Latitude/longitude in degrees, to about 100 m. The weather reanalysis grid is far coarser
(0.1-0.25 degrees), so a club that moved ground inside the period (West Ham in 2016,
Tottenham in 2019, Everton in 2025) keeps a single point: the move is a few km at most.
"""

# canonical club name (services/team_names.py) -> (latitude, longitude)
STADIUMS: dict[str, tuple[float, float]] = {
    "AFC Bournemouth": (50.7352, -1.8384),  # Vitality Stadium
    "Arsenal": (51.5549, -0.1084),  # Emirates Stadium
    "Aston Villa": (52.5092, -1.8847),  # Villa Park
    "Brentford": (51.4907, -0.2887),  # Gtech Community Stadium (Griffin Park 2014-2020, 1 km away)
    "Brighton & Hove Albion": (50.8618, -0.0837),  # Amex Stadium
    "Burnley": (53.7890, -2.2302),  # Turf Moor
    "Cardiff City": (51.4728, -3.2030),  # Cardiff City Stadium
    "Chelsea": (51.4817, -0.1910),  # Stamford Bridge
    "Coventry City": (52.4481, -1.4958),  # Coventry Building Society Arena
    "Crystal Palace": (51.3983, -0.0856),  # Selhurst Park
    "Everton": (53.4388, -2.9664),  # Goodison Park (Hill Dickinson Stadium from 2025, 4 km away)
    "Fulham": (51.4749, -0.2217),  # Craven Cottage
    "Huddersfield Town": (53.6543, -1.7684),  # John Smith's Stadium
    "Hull City": (53.7460, -0.3680),  # MKM Stadium
    "Ipswich Town": (52.0545, 1.1449),  # Portman Road
    "Leeds United": (53.7778, -1.5722),  # Elland Road
    "Leicester City": (52.6204, -1.1422),  # King Power Stadium
    "Liverpool": (53.4308, -2.9608),  # Anfield
    "Luton Town": (51.8845, -0.4316),  # Kenilworth Road
    "Manchester City": (53.4831, -2.2004),  # Etihad Stadium
    "Manchester United": (53.4631, -2.2913),  # Old Trafford
    "Middlesbrough": (54.5783, -1.2170),  # Riverside Stadium
    "Newcastle United": (54.9756, -1.6217),  # St James' Park
    "Norwich City": (52.6222, 1.3092),  # Carrow Road
    "Nottingham Forest": (52.9400, -1.1327),  # City Ground
    "Queens Park Rangers": (51.5093, -0.2322),  # Loftus Road
    "Sheffield United": (53.3703, -1.4710),  # Bramall Lane
    "Southampton": (50.9058, -1.3910),  # St Mary's Stadium
    "Stoke City": (52.9884, -2.1755),  # bet365 Stadium
    "Sunderland": (54.9145, -1.3881),  # Stadium of Light
    "Swansea City": (51.6428, -3.9351),  # Swansea.com Stadium
    "Tottenham Hotspur": (51.6043, -0.0662),  # Tottenham Hotspur Stadium (White Hart Lane is next door)
    "Watford": (51.6498, -0.4015),  # Vicarage Road
    "West Bromwich Albion": (52.5090, -1.9639),  # The Hawthorns
    "West Ham United": (51.5387, -0.0166),  # London Stadium (Upton Park until 2016, 6 km away)
    "Wolverhampton Wanderers": (52.5903, -2.1306),  # Molineux
}


def stadium(team: str) -> tuple[float, float] | None:
    """(latitude, longitude) of a club's ground, or None if it is not in the table."""
    return STADIUMS.get(team)
