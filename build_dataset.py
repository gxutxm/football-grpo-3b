"""
Build one clean multi-season player table from the two Kaggle downloads.

Usage:
  python build_dataset.py > build_report.txt

Reads
  data/last5/<League>/(<start>, <end>)/<Club>.csv   2018-19 to 2022-23, one file per club
  data/2024_25/players_data-2024_2025.csv          2024-25, one row per player per club
  Not used: data/last5/whole.csv and each season's whole-YYYY,YYYY.csv (exact copies of the
  club files with no club column), and data/last5/Serie-A/seriea/ (a duplicate of Serie-A/).

Known properties of the old files (from diagnose_old.py):
  - Club files cover ALL competitions (league, cups, Europe): big clubs show 120-170% of a
    league season's minutes. 2024-25 is league only. So old and new seasons are NOT
    comparable; the column `competitions` marks this ('all' vs 'league').
  - File names were cut to the first word, so clubs overwrote each other:
    'Manchester' (City/United), 'Real' (Madrid/Sociedad/Betis/...), 'West' (Ham/Brom).
    Those files hold one unknown club each and are excluded.

Writes
  data/players_clean.csv   one row per player, club and season, with the shared columns
  build_report.txt         (via >) every check below, to paste back into the chat

Checks printed
  - files per league and season, with the club file names (to spot missing clubs)
  - column layouts found and which source column filled each field
  - rows dropped (squad/opponent totals, empty names, zero minutes)
  - duplicate player-club-season rows
  - per-season totals (players, minutes, goals) to spot a broken season
  - 5 random rows to spot-check against FBref
"""

import glob
import os
import re

import numpy as np
import pandas as pd

OUT = "data/players_clean.csv"

LEAGUE_NAMES = {
    "Premier-League": "Premier League", "La-Liga": "La Liga", "Serie-A": "Serie A",
    "Bundesliga": "Bundesliga", "Ligue-1": "Ligue 1",
}
COMP_2425 = {
    "eng Premier League": "Premier League", "es La Liga": "La Liga", "it Serie A": "Serie A",
    "de Bundesliga": "Bundesliga", "fr Ligue 1": "Ligue 1",
}

# Each clean field -> candidate source column names, in order of preference.
# The old files use two header layouts (e.g. 'Playing Time.2_Min' vs 'Playing Time.1_Min'),
# so a field takes the first non-missing value across its candidates.
FIELDS = {
    "player": ["Player"],
    "nation": ["Nation"],
    "pos": ["Pos"],
    "age": ["Age"],
    "mp": ["Playing Time_MP", "MP"],
    "starts": ["Playing Time.1_Starts", "Playing Time_Starts", "Starts"],
    "minutes": ["Playing Time.2_Min", "Playing Time.1_Min", "Min"],
    "goals": ["Performance_Gls", "Gls"],
    "assists": ["Performance.1_Ast", "Ast"],
    "pk_goals": ["Performance.4_PK", "PK"],
    "pk_att": ["Performance.5_PKatt", "PKatt"],
    "yellow": ["Performance.6_CrdY", "CrdY"],
    "red": ["Performance.7_CrdR", "CrdR"],
    "xg": ["Expected_xG", "xG"],
    "npxg": ["Expected.1_npxG", "npxG"],
    "xag": ["Expected.2_xAG", "xAG"],
    "prog_carries": ["Progression_PrgC", "PrgC"],
    "prog_passes": ["Progression.1_PrgP", "PrgP"],
    "prog_received": ["Progression.2_PrgR", "PrgR"],
}
NUMERIC = [f for f in FIELDS if f not in ("player", "nation", "pos")]
COLLIDED = {"Manchester", "Real", "West"}  # one file stands for several clubs: excluded
FULL_NAME = {  # first-word file names -> readable club names (unambiguous ones only)
    "Aston": "Aston Villa", "Crystal": "Crystal Palace", "Wolverhampton": "Wolves",
    "Sheffield": "Sheffield Utd", "Nottingham": "Nott'ham Forest", "Leicester": "Leicester City",
    "Leeds": "Leeds United", "Norwich": "Norwich City", "Newcastle": "Newcastle Utd",
    "Athletic": "Athletic Club", "Atletico": "Atletico Madrid", "Celta": "Celta Vigo",
    "Rayo": "Rayo Vallecano", "Bayer": "Bayer Leverkusen", "Bayern": "Bayern Munich",
    "RB": "RB Leipzig", "Eintracht": "Eintracht Frankfurt", "Monchengladbach": "Gladbach",
    "Werder": "Werder Bremen", "Union": "Union Berlin", "Greuther": "Greuther Furth",
    "Arminia": "Arminia Bielefeld", "Hertha": "Hertha BSC", "Hellas": "Hellas Verona",
    "Internazionale": "Inter", "Paris": "Paris S-G", "Saint": "Saint-Etienne",
}
TOTAL_ROWS = re.compile(r"^(squad total|opponent total)$", re.IGNORECASE)


def read_csv(path):
    try:
        return pd.read_csv(path, low_memory=False)
    except UnicodeDecodeError:
        return pd.read_csv(path, low_memory=False, encoding="latin-1")


def to_number(s, is_age=False):
    # handles '1,234', blanks, and for age the FBref '26-123' (years-days) format
    s = s.astype(str).str.replace(",", "", regex=False).str.strip()
    if is_age:
        s = s.str.split("-").str[0]
    return pd.to_numeric(s.replace({"": np.nan, "nan": np.nan}), errors="coerce")


def coalesce(df, field, used):
    cands = [c for c in FIELDS[field] if c in df.columns]
    if not cands:
        return pd.Series(np.nan, index=df.index)
    out = df[cands[0]].copy()
    for c in cands[1:]:
        out = out.where(out.notna(), df[c])
    used.setdefault(field, set()).update(cands)
    return out


def standardize(df, used):
    out = pd.DataFrame({f: coalesce(df, f, used) for f in FIELDS})
    for f in NUMERIC:
        out[f] = to_number(out[f], is_age=(f == "age"))
    out["player"] = out["player"].astype(str).str.strip()
    return out


def load_old():
    frames, layouts, used = [], {}, {}
    print("FILES PER LEAGUE AND SEASON (old dataset)")
    for league_dir, league in LEAGUE_NAMES.items():
        for season_dir in sorted(glob.glob(f"data/last5/{league_dir}/(*)")):
            m = re.search(r"\((\d{4}),\s*(\d{4})\)", season_dir)
            season = f"{m.group(1)}-{m.group(2)[2:]}"
            files = sorted(f for f in glob.glob(os.path.join(season_dir, "*.csv"))
                           if not os.path.basename(f).startswith("whole"))
            clubs = [os.path.splitext(os.path.basename(f))[0] for f in files]
            skip = [c for c in clubs if c in COLLIDED]
            print(f"  {league:<15} {season}: {len(files):>2} club files, excluded {skip}")
            for f in files:
                if os.path.splitext(os.path.basename(f))[0] in COLLIDED:
                    continue
                raw = read_csv(f)
                layouts.setdefault(tuple(raw.columns), []).append(f)
                d = standardize(raw, used)
                short = os.path.splitext(os.path.basename(f))[0]
                d["club"] = FULL_NAME.get(short, short)
                d["league"], d["season"], d["competitions"] = league, season, "all"
                frames.append(d)
    print(f"\nCOLUMN LAYOUTS in old club files: {len(layouts)}")
    for cols, fs in layouts.items():
        print(f"  {len(fs)} files, {len(cols)} columns, e.g. {fs[0]}")
    return pd.concat(frames, ignore_index=True), used


def load_2425():
    used = {}
    raw = read_csv("data/2024_25/players_data-2024_2025.csv")
    d = standardize(raw, used)
    d["club"] = raw["Squad"].astype(str).str.strip()
    d["league"] = raw["Comp"].map(COMP_2425)
    d["season"], d["competitions"] = "2024-25", "league"
    return d, used


def main():
    old, used_old = load_old()
    new, used_new = load_2425()
    print("\nSOURCE COLUMNS USED PER FIELD")
    for f in FIELDS:
        print(f"  {f:<15} old: {sorted(used_old.get(f, []))}  2024-25: {sorted(used_new.get(f, []))}")

    df = pd.concat([old, new], ignore_index=True)
    n0 = len(df)
    is_total = df["player"].str.match(TOTAL_ROWS)
    no_name = df["player"].isin(["", "nan", "None"])
    no_min = df["minutes"].fillna(0) <= 0
    print(f"\nROWS: {n0} loaded; dropping {int(is_total.sum())} total rows, "
          f"{int(no_name.sum())} without a name, {int((no_min & ~is_total & ~no_name).sum())} with 0 minutes")
    df = df[~is_total & ~no_name & ~no_min].copy()

    key = ["season", "league", "club", "player"]
    dups = df[df.duplicated(key, keep=False)].sort_values(key)
    print(f"DUPLICATE player-club-season rows: {len(dups)}")
    if len(dups):
        print(dups[key + ["minutes", "goals"]].head(20).to_string(index=False))
    df = df.drop_duplicates(key, keep="first")

    print("\nMISSING VALUES BY SEASON (% of rows)")
    miss = df.groupby("season")[["minutes", "goals", "assists", "xg", "xag", "prog_passes", "age"]] \
             .apply(lambda g: g.isna().mean().mul(100).round(1))
    print(miss.to_string())

    print("\nPER-SEASON TOTALS (a broken or partial season stands out here)")
    tot = df.groupby(["season", "league"]).agg(
        clubs=("club", "nunique"), players=("player", "nunique"),
        minutes=("minutes", "sum"), goals=("goals", "sum")).reset_index()
    print(tot.to_string(index=False))

    cols = ["season", "competitions", "league", "club", "player", "nation", "pos", "age"] + \
           [c for c in NUMERIC if c != "age"]
    df = df[cols].sort_values(["season", "league", "club", "player"])
    df.to_csv(OUT, index=False)
    print(f"\nWROTE {OUT}: {len(df)} rows, seasons {sorted(df['season'].unique())}")

    print("\nSPOT-CHECK THESE 5 ROWS AGAINST FBREF")
    print(df.sample(min(5, len(df)), random_state=7)[["season", "league", "club", "player", "minutes",
                                        "goals", "assists", "xg"]].to_string(index=False))


if __name__ == "__main__":
    main()