"""
Diagnose the old (2018-19 to 2022-23) files before we trust them.

Usage:
  python diagnose_old.py > diagnose_report.txt

For every league and season it compares the league file (whole-YYYY,YYYY.csv) with the
club files, and prints per-club minute totals. A full season gives each club about
games x 990 minutes (11 players x 90), e.g. 38 x 990 = 37,620 in a 20-club league.
"""

import glob
import os
import re

import pandas as pd

MIN_COLS = ["Playing Time.2_Min", "Playing Time.1_Min", "Min"]
LEAGUES = {"Premier-League": 38, "La-Liga": 38, "Serie-A": 38, "Bundesliga": 34, "Ligue-1": 38}


def minutes(df):
    out = pd.Series(float("nan"), index=df.index)
    for c in MIN_COLS:
        if c in df.columns:
            v = pd.to_numeric(df[c].astype(str).str.replace(",", "", regex=False), errors="coerce")
            out = out.where(out.notna(), v)
    return out


def main():
    for league, games in LEAGUES.items():
        for sdir in sorted(glob.glob(f"data/last5/{league}/(*)")):
            season = re.search(r"\((\d{4}),\s*(\d{4})\)", sdir).group(0)
            files = sorted(glob.glob(os.path.join(sdir, "*.csv")))
            whole = [f for f in files if os.path.basename(f).startswith("whole")]
            clubs = [f for f in files if f not in whole]
            print("=" * 90)
            print(f"{league} {season}: {len(clubs)} club files, league file: {[os.path.basename(w) for w in whole]}")

            club_rows, per_club, names_club = 0, [], set()
            for f in clubs:
                d = pd.read_csv(f, low_memory=False)
                m = minutes(d)
                odd = d[~d["Player"].astype(str).str.contains(r"[a-zA-Z]", regex=True)
                        | d["Player"].astype(str).str.contains("Total", case=False)]
                per_club.append((os.path.basename(f)[:-4], len(d), int(m.sum())))
                club_rows += len(d)
                names_club |= set(d["Player"].astype(str))
                if len(odd):
                    print(f"   odd Player values in {os.path.basename(f)}: {odd['Player'].tolist()[:5]}")
            expect = games * 990
            print(f"   expected minutes per club for a full season: about {expect:,}")
            for name, n, mins in per_club:
                flag = "" if 0.85 * expect <= mins <= 1.15 * expect else "   <-- OUTSIDE 85-115%"
                print(f"   {name:<18} rows {n:>3}  minutes {mins:>7,}{flag}")
            print(f"   club files total: rows {club_rows}, minutes {sum(m for _, _, m in per_club):,}")

            for w in whole:
                d = pd.read_csv(w, low_memory=False)
                names_whole = set(d["Player"].astype(str))
                only_whole = sorted(names_whole - names_club)
                print(f"   league file: rows {len(d)}, minutes {int(minutes(d).sum()):,}, "
                      f"columns {len(d.columns)}, has club column: {any(c in d.columns for c in ['Squad', 'Club', 'Team'])}")
                print(f"   players in league file but in NO club file: {len(only_whole)} e.g. {only_whole[:8]}")
                print(f"   players in club files but not in league file: {len(names_club - names_whole)}")


if __name__ == "__main__":
    main()
