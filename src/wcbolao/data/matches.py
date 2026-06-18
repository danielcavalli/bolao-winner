"""
Real World Cup 2026 dataset for the 16-June-2026 fixtures.

Every odd is a real DECIMAL bookmaker quote collected 15 Jun 2026 (sources in the
comments). American lines converted dec = 1 + 100/|N| (fav) or 1 + N/100 (dog).
Rows the research agents flagged as off-market / mis-scraped are EXCLUDED with a note.
Nothing here is invented.
"""

# (home, draw, away) decimal 1X2  +  (over, under) decimal for the 2.5 goals line
# +  correct-score quotes {(h,a): decimal}  used for INDEPENDENT validation.

MATCHES = {
    "Iran vs New Zealand": {   # <<< EARLY VERIFIER — kicks off first (15 Jun, 9pm ET, SoFi, Group G)
        "verifier": True,
        "group": "G",
        "teams": ("Iran", "New Zealand"),
        "x12": [
            (1.769, 3.40, 5.00),  # FanDuel -130/+240/+400 (CBS/SportsLine)
            (1.75, 3.50, 4.75),   # bet365 (kickoff.co.uk)
            (1.769, 3.50, 5.00),  # Hard Rock -130/+250/+400
            (1.833, 3.90, 5.25),  # Dimers -120/+290/+425
            (1.76, 3.50, 5.10),   # SportsGambler
        ],
        "ou25": [
            (2.40, 1.769),  # DraftKings +140/-130 (ESPN)
            (2.46, 1.847),  # Dimers +146/-118
            (2.375, 1.571), # bet365 (kickoff)
            (2.32, 1.58),   # SportsGambler
        ],
        "cs": {  # home=Iran, away=New Zealand. bet365 (kickoff) + SportsGambler
            (1, 0): 5.55, (2, 0): 7.25, (0, 0): 7.0, (1, 1): 7.0, (0, 1): 10.75,
        },
    },

    "France vs Senegal": {
        "group": "I",
        "teams": ("France", "Senegal"),
        "x12": [
            (1.43, 4.35, 7.50),    # Grosvenor (toffeeweb)
            (1.51, 4.60, 8.00),    # Matchbook (toffeeweb)
            (1.50, 4.60, 8.00),    # Smarkets (toffeeweb)
            (1.44, 4.20, 6.50),    # William Hill (toffeeweb)
            (1.44, 4.20, 7.00),    # Betfred (toffeeweb)
            (1.43, 4.40, 7.50),    # BetMGM (toffeeweb)
            (1.45, 4.20, 7.50),    # BetVictor (toffeeweb)
            (1.48, 4.33, 7.00),    # bet365 (kickoff.co.uk)
            (1.44, 4.40, 8.00),    # Stake (sportsgambler)
            (1.4545, 4.40, 7.00),  # FanDuel -220/+340/+600 (oddsshark/cbssports)
            (1.4762, 4.40, 7.00),  # DraftKings -210/+340/+600 (clutchpoints)
            (1.4545, 4.35, 7.00),  # BET99 -220/+335/+600 (canadasportsbetting)
            (1.4926, 4.55, 8.33),  # Kalshi -203/+355/+733 (covers)
        ],  # EXCLUDED off-market: LiveScore/Virgin/Coral/Ladbrokes (France 1.77-1.95)
        "ou25": [
            (1.91, 1.91),   # bet365 (kickoff)
            (1.81, 1.95),   # Stake (sportsgambler)
            (1.885, 1.885), # FanDuel -113/-113 (oddsshark)
            (1.952, 1.833), # DraftKings -105/-120 (clutchpoints)
            (1.909, 1.909), # Kalshi -110/-110 (covers)
            (2.02, 1.847),  # BetOnline +102/-118 (gamblingnews)
        ],
        "cs": {  # correct score (home=France, away=Senegal). bet365 (kickoff) + Stake (sportsgambler)
            (1, 0): 6.50, (2, 0): 6.625, (3, 0): 9.5, (2, 1): 8.5, (1, 1): 8.0,
            (0, 0): 12.0, (0, 1): 16.0, (1, 2): 18.0,
        },
    },

    "Iraq vs Norway": {
        "group": "I",
        "teams": ("Iraq", "Norway"),
        "x12": [
            (17.00, 7.50, 1.17),   # Stake (toffeeweb)
            (15.00, 7.00, 1.16),   # LiveScore Bet (toffeeweb)
            (15.00, 7.00, 1.17),   # Grosvenor (toffeeweb)
            (18.00, 7.80, 1.21),   # Matchbook (toffeeweb)
            (17.51, 7.80, 1.21),   # Smarkets (toffeeweb)
            (15.00, 6.50, 1.18),   # William Hill (toffeeweb)
            (13.00, 6.50, 1.20),   # Betfred (toffeeweb)
            (16.00, 7.50, 1.18),   # BetMGM (toffeeweb)
            (15.00, 7.00, 1.17),   # BetVictor (toffeeweb)
            (15.00, 7.00, 1.1905), # DraftKings +1400/-525 (ESPN)
            (14.00, 7.00, 1.2105), # Sports Interaction +1300/+600/-475
            (16.00, 7.50, 1.2174), # BetOnline +1500/+650/-460 (onefootball/yahoo)
        ],  # EXCLUDED off-market: Virgin(1.40)/Coral(1.55)/Ladbrokes(1.55)
        "ou25": [
            (1.5714, 2.40),  # DraftKings -175/+140 @2.5 (ESPN)
            (1.52, 2.50),    # Stake @2.5 (toffeeweb)
        ],
        "cs": {  # sparse + noisy for this game; only the cleanest quote kept
            (0, 3): 6.50,  # Norway 3-0, William Hill 11/2 (HIGH confidence)
        },
    },

    "Argentina vs Algeria": {
        "group": "J",
        "teams": ("Argentina", "Algeria"),
        "x12": [
            (1.40, 4.50, 8.00),   # bet365 2/5,7/2,7/1 (kickoff)
            (1.36, 4.70, 10.00),  # Stake (sportsgambler)
            (1.370, 4.60, 9.00),  # FanDuel -270/+360/+800 (bleacherreport)
            (1.418, 4.50, 7.00),  # bet365 -239/+350/+600 (bet365 news)
            (1.40, 4.75, 7.75),   # BetMGM -250/+375/+675 (oddsshark)
            (1.408, 4.76, 9.09),  # Kalshi -245/+376/+809 (covers)
            (1.385, 4.65, 8.25),  # BET99 -260/+365/+725 (canadasportsbetting)
            (1.36, 4.50, 8.50),   # racingpost generic
        ],
        "ou25": [
            (1.98, 1.870),  # BetMGM -102/-115 (oddsshark)
            (2.04, 1.926),  # Kalshi +104/-108 (covers)
            (1.88, 1.88),   # Stake (sportsgambler)
            (1.91, 1.91),   # bet365 10/11 (kickoff)
        ],
        "cs": {  # home=Argentina, away=Algeria. bet365 (kickoff) + Stake (sportsgambler)
            (1, 0): 6.15, (2, 0): 6.05, (2, 1): 9.0, (3, 0): 8.5, (3, 1): 13.0,
            (1, 1): 8.75, (0, 0): 10.75, (0, 1): 17.0,
        },
    },

    "Austria vs Jordan": {
        "group": "J",
        "teams": ("Austria", "Jordan"),
        "x12": [
            (1.33, 5.50, 7.50),   # bet365 (kickoff)
            (1.30, 5.60, 9.50),   # Stake (sportsgambler)
            (1.3226, 5.40, 9.00), # FanDuel -310/+440/+800 (sportsline)
            (1.357, 5.50, 8.50),  # DraftKings -280/+750 (ESPN)
            (1.357, 5.50, 9.50),  # Dimers consensus -280/+450/+850
            (1.345, 5.25, 9.00),  # VSiN/DraftKings -290/+425/+800
            (1.333, 5.50, 8.00),  # bet365 -300/+450/+700 (sportsline)
        ],
        "ou25": [
            (1.67, 2.20),   # bet365 (kickoff)
            (1.60, 2.28),   # Stake (sportsgambler)
            (1.667, 2.20),  # DraftKings -150/+120 (ESPN)
            (1.694, 2.25),  # Dimers -144/+125
            (1.690, 2.20),  # VSiN/DraftKings -145/+120
        ],
        "cs": {  # home=Austria, away=Jordan. bet365 (kickoff) + Stake (sportsgambler)
            (1, 0): 7.50, (2, 0): 6.625, (2, 1): 8.5, (3, 0): 8.25, (1, 1): 10.25,
            (0, 1): 19.0,
        },
        # extra over/under ladder (bet365) for total-goals validation
        "ou_ladder": {1.5: (1.22, 4.33), 2.5: (1.67, 2.20), 3.5: (2.75, 1.44),
                      4.5: (5.00, 1.17)},
    },
}

# Real Elo (eloratings.net / mirrors / wiki) + recent goal form (last 6-10 games).
# 'stale' Elo => cross-check ONLY, never feeds headline numbers.
TEAM = {
    "Iran":        dict(elo=1772, fifa=20, stale=False, gf=16, ga=8,  gp=10),
    "New Zealand": dict(elo=1562, fifa=85, stale=False, gf=7,  ga=18, gp=10),
    "France":    dict(elo=2063, fifa=3,  stale=False, gf=25, ga=9,  gp=10),
    "Senegal":   dict(elo=1860, fifa=15, stale=False, gf=12, ga=5,  gp=7),
    "Iraq":      dict(elo=1607, fifa=57, stale=False, gf=6,  ga=6,  gp=5),
    "Norway":    dict(elo=1922, fifa=31, stale=True,  gf=30, ga=9,  gp=10),
    "Argentina": dict(elo=2115, fifa=1,  stale=False, gf=24, ga=3,  gp=10),
    "Algeria":   dict(elo=1760, fifa=28, stale=True,  gf=20, ga=4,  gp=8),
    "Austria":   dict(elo=1830, fifa=24, stale=False, gf=23, ga=4,  gp=9),
    "Jordan":    dict(elo=1690, fifa=63, stale=True,  gf=17, ga=15, gp=10),
}

# Qualitative signal flags from the research agents (affect CONFIDENCE, not the fit).
NOTES = {
    "Iran vs New Zealand": "EARLY VERIFIER (15 Jun, 9pm ET, SoFi Stadium, Group G). Both sides "
                          "full strength, no confirmed absences. TIGHTEST game of the set: Iran only "
                          "~54% (draw ~27%), low-scoring profile (P(o2.5)~0.40). NZ lowest-ranked team "
                          "in the tournament, scored in only 1 of last 5. Elo current (14 Jun).",
    "France vs Senegal": "France missing Ekitike (Achilles). Senegal: C.Ndiaye doubtful. "
                         "13 books, tight 1X2 consensus -> HIGH market confidence.",
    "Iraq vs Norway": "Norway full strength (Haaland+Odegaard). Iraq 1st WC since '86. "
                      "Only 2 clean O/U quotes + thin/again correct-score -> LOWER confidence on total.",
    "Argentina vs Algeria": "Messi returning from hamstring (minutes uncertain); Balerdi out. "
                            "Algeria thumped Bolivia 4-0 (11 Jun) & beat NED -> live underdog. "
                            "Elo stale & understates Algeria.",
    "Austria vs Jordan": "Austria missing Baumgartner; Laimer red in last friendly (carry-over unclear). "
                         "Jordan WC debutant. Full bet365 O/U ladder available -> good total calibration.",
}
