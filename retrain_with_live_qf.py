"""
retrain_with_live_qf.py
━━━━━━━━━━━━━━━━━━━━━━
Ingests LIVE quarter-final results from FIFA World Cup 2026,
appends them to the training corpus, retrains the model,
and predicts the Semi-Finals, 3rd-Place Match, and Final.

Live QF Results (July 9-12 2026):
  France 2-0 Morocco       (Jul 9)
  Spain  2-1 Belgium       (Jul 10)
  England 2-1 Norway       (Jul 11)
  Argentina 3-1 Switzerland (Jul 12)
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 1. LIVE QUARTER-FINAL RESULTS (scraped Jul 12)
# ─────────────────────────────────────────────
LIVE_QF_RESULTS = [
    # (Home Team, Away Team, Home Goals, Away Goals, Date, Tournament)
    ('France',    'Morocco',     2, 0, '2026-07-09', 'FIFA World Cup'),
    ('Spain',     'Belgium',     2, 1, '2026-07-10', 'FIFA World Cup'),
    ('England',   'Norway',      2, 1, '2026-07-11', 'FIFA World Cup'),
    ('Argentina', 'Switzerland', 3, 1, '2026-07-12', 'FIFA World Cup'),
]

# Actual QF winners -> Semi-final pairs
# SF1: France vs Spain  (Jul 14)
# SF2: Argentina vs England  (Jul 15)

# ─────────────────────────────────────────────
# 2. LOAD BASE DATA
# ─────────────────────────────────────────────
print("📂 Loading base data...")
rankings = pd.read_csv('fifa ranking.csv')
rankings['rank_date'] = pd.to_datetime(rankings['rank_date'])

intl = pd.read_csv('data/international_matches1.csv')
intl['Date'] = pd.to_datetime(intl['Date'], errors='coerce')

wc_hist    = pd.read_csv('data/world_cup_matches1.csv')
fixtures   = pd.read_csv('data/wc_2026_fixtures.csv')

# ─────────────────────────────────────────────
# 3. APPEND LIVE QF RESULTS TO TRAINING DATA
# ─────────────────────────────────────────────
print("⚽ Appending live QF results to training data...")
last_id = intl['ID'].max()
new_rows = []
for i, (ht, at, hg, ag, dt, tourn) in enumerate(LIVE_QF_RESULTS):
    new_rows.append({
        'ID': last_id + i + 1,
        'Tournament': tourn,
        'Date': dt,
        'Home Team': ht,
        'Away Team': at,
        'Home Goals': hg,
        'Away Goals': ag,
        'Home Stadium or Not': 0,
    })
live_df = pd.DataFrame(new_rows)
live_df['Date'] = pd.to_datetime(live_df['Date'])

intl_augmented = pd.concat([intl, live_df], ignore_index=True)
intl_augmented = intl_augmented.sort_values('Date').reset_index(drop=True)

print(f"   ✅ Training set: {len(intl):,} → {len(intl_augmented):,} rows (+{len(live_df)} live QF matches)")

# ─────────────────────────────────────────────
# 4. NAME MAPPING
# ─────────────────────────────────────────────
NAME_MAP = {
    'West Germany': 'Germany', 'Soviet Union': 'Russia',
    'Czechoslovakia': 'Czechia', 'Yugoslavia': 'Serbia',
    "Ivory Coast": "Côte d'Ivoire", 'Republic of Ireland': 'Republic of Ireland',
    'United States': 'USA', 'South Korea': 'Korea Republic',
    'North Korea': 'Korea DPR', 'Iran': 'IR Iran',
    'China': 'China PR', 'Turkey': 'Türkiye',
    'Cape Verde': 'Cabo Verde', 'Czech Republic': 'Czechia',
    'DR Congo': 'DR Congo',
}

# ─────────────────────────────────────────────
# 5. RANKING PIVOT TABLES
# ─────────────────────────────────────────────
rank_pivot = rankings.pivot_table(index='rank_date', columns='country_full',
                                  values='rank', aggfunc='first').sort_index().ffill()
pts_pivot  = rankings.pivot_table(index='rank_date', columns='country_full',
                                  values='total_points', aggfunc='first').sort_index().ffill()

MEDIAN_RANK = 100.0
MEDIAN_PTS  = float(rankings['total_points'].median())

def get_rank(team, date, fallback=MEDIAN_RANK):
    team = NAME_MAP.get(team, team)
    try:
        idx = rank_pivot.index.searchsorted(date, side='right') - 1
        if idx < 0 or team not in rank_pivot.columns:
            return fallback
        val = rank_pivot[team].iloc[idx]
        return float(val) if pd.notna(val) else fallback
    except:
        return fallback

def get_pts(team, date, fallback=MEDIAN_PTS):
    team = NAME_MAP.get(team, team)
    try:
        idx = pts_pivot.index.searchsorted(date, side='right') - 1
        if idx < 0 or team not in pts_pivot.columns:
            return fallback
        val = pts_pivot[team].iloc[idx]
        return float(val) if pd.notna(val) else fallback
    except:
        return fallback

# ─────────────────────────────────────────────
# 6. ADVANCED FEATURES (on augmented data)
# ─────────────────────────────────────────────

# A. World Cup Experience
wc_matches_count = defaultdict(lambda: defaultdict(int))
for _, row in wc_hist.iterrows():
    year = int(row['Year'])
    t1 = NAME_MAP.get(row['Home Team'], row['Home Team'])
    t2 = NAME_MAP.get(row['Away Team'], row['Away Team'])
    for y in range(year + 1, 2027):
        wc_matches_count[t1][y] += 1
        wc_matches_count[t2][y] += 1

# B. Head-to-Head History (built on AUGMENTED data)
h2h_history = defaultdict(list)
for _, row in intl_augmented.dropna(subset=['Date','Home Team','Away Team','Home Goals','Away Goals']).sort_values('Date').iterrows():
    d  = row['Date']
    t1 = NAME_MAP.get(row['Home Team'], row['Home Team'])
    t2 = NAME_MAP.get(row['Away Team'], row['Away Team'])
    hg, ag = row['Home Goals'], row['Away Goals']
    res = 1.0 if hg > ag else (0.0 if hg < ag else 0.5)
    if t1 < t2:
        h2h_history[(t1, t2)].append((d, res))
    else:
        h2h_history[(t2, t1)].append((d, 1.0 - res))

def get_h2h_win_rate(t1, t2, date):
    t1 = NAME_MAP.get(t1, t1)
    t2 = NAME_MAP.get(t2, t2)
    flip = False
    if t1 < t2:
        key = (t1, t2)
    else:
        key = (t2, t1)
        flip = True
    history = h2h_history.get(key, [])
    wins, count = 0, 0
    for d, res in history:
        if d >= date:
            break
        wins  += res if not flip else (1.0 - res)
        count += 1
    return wins / count if count > 0 else 0.5

# C. Recent Form (built on AUGMENTED data)
team_form_history = defaultdict(list)
for _, row in intl_augmented.dropna(subset=['Date','Home Team','Away Team','Home Goals','Away Goals']).sort_values('Date').iterrows():
    d  = row['Date']
    t1 = NAME_MAP.get(row['Home Team'], row['Home Team'])
    t2 = NAME_MAP.get(row['Away Team'], row['Away Team'])
    hg, ag = row['Home Goals'], row['Away Goals']
    if hg > ag:  r1, r2 = 1.0, 0.0
    elif hg < ag: r1, r2 = 0.0, 1.0
    else:         r1, r2 = 0.5, 0.5
    team_form_history[t1].append((d, r1))
    team_form_history[t2].append((d, r2))

def get_recent_form(team, date, n=5):
    team = NAME_MAP.get(team, team)
    history = team_form_history.get(team, [])
    outcomes = []
    for d, res in reversed(history):
        if d < date:
            outcomes.append(res)
            if len(outcomes) == n:
                break
    return np.mean(outcomes) if outcomes else 0.5

# D. Confederation
country_confed = {}
for _, row in rankings.dropna(subset=['country_full','confederation']).iterrows():
    c = NAME_MAP.get(row['country_full'], row['country_full'])
    country_confed[c] = row['confederation']

def is_same_confed(t1, t2):
    t1 = NAME_MAP.get(t1, t1)
    t2 = NAME_MAP.get(t2, t2)
    c1 = country_confed.get(t1)
    c2 = country_confed.get(t2)
    return 1 if (c1 and c2 and c1 == c2) else 0

# ─────────────────────────────────────────────
# 7. BUILD TRAINING SET & RETRAIN MODEL
# ─────────────────────────────────────────────
print("\n🧠 Building feature matrix from augmented dataset (1993–Jul 2026)...")
df_train = intl_augmented[intl_augmented['Date'] >= '1993-01-01'].copy()
df_train['result'] = np.where(
    df_train['Home Goals'] > df_train['Away Goals'], 'home_win',
    np.where(df_train['Home Goals'] < df_train['Away Goals'], 'away_win', 'draw')
)
df_train['is_wc']          = df_train['Tournament'].str.contains('World Cup', case=False, na=False).astype(int)
df_train['home_advantage'] = df_train['Home Stadium or Not'].astype(int)
df_train['year']           = df_train['Date'].dt.year

print("   Engineering features (this may take ~60 seconds)...")
hr, ar, hp, ap = [], [], [], []
for _, row in df_train.iterrows():
    d = row['Date']
    hr.append(get_rank(row['Home Team'], d))
    ar.append(get_rank(row['Away Team'], d))
    hp.append(get_pts(row['Home Team'], d))
    ap.append(get_pts(row['Away Team'], d))

df_train['home_rank'] = hr
df_train['away_rank'] = ar
df_train['home_pts']  = hp
df_train['away_pts']  = ap
df_train['rank_diff'] = df_train['home_rank'] - df_train['away_rank']
df_train['pts_diff']  = df_train['home_pts']  - df_train['away_pts']

df_train['home_wc_matches']  = df_train.apply(lambda r: wc_matches_count[NAME_MAP.get(r['Home Team'], r['Home Team'])][r['year']], axis=1)
df_train['away_wc_matches']  = df_train.apply(lambda r: wc_matches_count[NAME_MAP.get(r['Away Team'], r['Away Team'])][r['year']], axis=1)
df_train['wc_experience_diff'] = df_train['home_wc_matches'] - df_train['away_wc_matches']

df_train['h2h_win_rate']     = df_train.apply(lambda r: get_h2h_win_rate(r['Home Team'], r['Away Team'], r['Date']), axis=1)
df_train['home_recent_form'] = df_train.apply(lambda r: get_recent_form(r['Home Team'], r['Date']), axis=1)
df_train['away_recent_form'] = df_train.apply(lambda r: get_recent_form(r['Away Team'], r['Date']), axis=1)
df_train['recent_form_diff'] = df_train['home_recent_form'] - df_train['away_recent_form']
df_train['same_confed']      = df_train.apply(lambda r: is_same_confed(r['Home Team'], r['Away Team']), axis=1)

df_train = df_train.dropna(subset=['result'])

FEATURES = ['rank_diff', 'pts_diff', 'home_advantage', 'is_wc', 'year',
            'home_rank', 'away_rank', 'home_pts', 'away_pts',
            'wc_experience_diff', 'h2h_win_rate', 'recent_form_diff', 'same_confed']
TARGET = 'result'

X   = df_train[FEATURES].copy()
y   = df_train[TARGET]
le  = LabelEncoder()
y_enc = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)

model = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler',  StandardScaler()),
    ('clf',     LogisticRegression(max_iter=1000, random_state=42, C=0.01))
])

print("\n🔁 Retraining model on augmented data (including live QF results)...")
model.fit(X_train, y_train)

test_acc = model.score(X_test, y_test)
cv_scores = cross_val_score(model, X, y_enc, cv=5, scoring='accuracy')
print(f"   ✅ Test Accuracy : {test_acc*100:.2f}%")
print(f"   ✅ CV  Accuracy  : {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")

# ─────────────────────────────────────────────
# 8. FIFA RANK OVERRIDES (from 2026 fixtures)
# ─────────────────────────────────────────────
group_fixtures = fixtures[fixtures['stage'] == 'Group Stage'].copy()
rank_override  = {}
for _, r in group_fixtures.iterrows():
    rank_override[r['team1']] = float(r['team1_fifa_rank']) if pd.notna(r.get('team1_fifa_rank')) else 80.0
    rank_override[r['team2']] = float(r['team2_fifa_rank']) if pd.notna(r.get('team2_fifa_rank')) else 80.0

# Manual overrides for teams that were in fixtures as placeholders
RANK_MANUAL = {
    'Norway':      44,
    'Switzerland': 19,
    'Belgium':     9,
    'Morocco':     8,
}
for k, v in RANK_MANUAL.items():
    rank_override.setdefault(k, float(v))

REF_DATE = pd.Timestamp('2026-07-12')   # use today as reference for latest form/rankings

# ─────────────────────────────────────────────
# 9. KNOCKOUT PREDICTION HELPER
# ─────────────────────────────────────────────
def predict_knockout_match(t1, t2, match_date_str):
    match_date = pd.Timestamp(match_date_str)
    r1 = rank_override.get(t1, 80.0)
    r2 = rank_override.get(t2, 80.0)
    p1 = get_pts(t1, REF_DATE)
    p2 = get_pts(t2, REF_DATE)

    home_wc   = wc_matches_count[NAME_MAP.get(t1, t1)][2026]
    away_wc   = wc_matches_count[NAME_MAP.get(t2, t2)][2026]
    wc_diff   = home_wc - away_wc
    h2h       = get_h2h_win_rate(t1, t2, match_date)
    h_form    = get_recent_form(t1, match_date)
    a_form    = get_recent_form(t2, match_date)
    form_diff = h_form - a_form
    confed    = is_same_confed(t1, t2)

    feats = pd.DataFrame([{
        'rank_diff':          r1 - r2,
        'pts_diff':           p1 - p2,
        'home_advantage':     0,
        'is_wc':              1,
        'year':               2026,
        'home_rank':          r1,
        'away_rank':          r2,
        'home_pts':           p1,
        'away_pts':           p2,
        'wc_experience_diff': wc_diff,
        'h2h_win_rate':       h2h,
        'recent_form_diff':   form_diff,
        'same_confed':        confed,
    }])

    proba  = model.predict_proba(feats)[0]
    prob_d = {cls: p for cls, p in zip(le.classes_, proba)}

    p_t1 = prob_d.get('home_win', 0)
    p_t2 = prob_d.get('away_win', 0)
    p_dr = prob_d.get('draw', 0)

    # In knockout we normalise between win/loss only
    total  = p_t1 + p_t2 if (p_t1 + p_t2) > 0 else 1
    if p_t1 >= p_t2:
        winner     = t1
        confidence = p_t1 / total
    else:
        winner     = t2
        confidence = p_t2 / total

    return winner, confidence, p_t1, p_dr, p_t2

# ─────────────────────────────────────────────
# 10. PREDICT SEMI-FINALS
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("🏟️  SEMI-FINAL PREDICTIONS  (based on live QF results)")
print("="*60)

# Actual QF outcomes determine SF pairings
# Based on live data: France, Spain, England, Argentina advanced
# SF1: France vs Spain   (Jul 14 – AT&T Stadium)
# SF2: Argentina vs England  (Jul 15 – MetLife Stadium)
SF_FIXTURES = [
    ('France',    'Spain',    '2026-07-14', 'AT&T Stadium, Arlington',    'SF1'),
    ('Argentina', 'England',  '2026-07-15', 'MetLife Stadium, New Jersey', 'SF2'),
]

sf_winners = []
sf_losers  = []
sf_results = []

for t1, t2, date, venue, label in SF_FIXTURES:
    winner, conf, p1, pd_, p2 = predict_knockout_match(t1, t2, date)
    loser = t2 if winner == t1 else t1
    sf_winners.append(winner)
    sf_losers.append(loser)

    # Raw probabilities for display
    r1 = rank_override.get(t1, 80.0)
    r2 = rank_override.get(t2, 80.0)

    print(f"\n  {label} | {date} | {venue}")
    print(f"  {'─'*50}")
    print(f"  🆚  {t1} (Rank #{int(r1)})  vs  {t2} (Rank #{int(r2)})")
    print(f"  📊  Win probabilities  →  {t1}: {p1*100:.1f}%  |  Draw: {pd_*100:.1f}%  |  {t2}: {p2*100:.1f}%")
    print(f"  🏆  Predicted Winner   →  {winner}  ({conf*100:.1f}% knockout confidence)")

    sf_results.append({
        'Match': label,
        'Date': date,
        'Venue': venue,
        'Team 1': t1,
        'Rank 1': int(r1),
        'Team 2': t2,
        'Rank 2': int(r2),
        f'P({t1} Win)': f'{p1*100:.1f}%',
        'P(Draw)': f'{pd_*100:.1f}%',
        f'P({t2} Win)': f'{p2*100:.1f}%',
        'Predicted Winner': winner,
        'Knockout Confidence': f'{conf*100:.1f}%',
    })

# ─────────────────────────────────────────────
# 11. PREDICT 3RD PLACE MATCH
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("🥉  3RD PLACE MATCH PREDICTION")
print("="*60)

t3a, t3b = sf_losers[0], sf_losers[1]
w3, c3, p3a, p3d, p3b = predict_knockout_match(t3a, t3b, '2026-07-18')
r3a = rank_override.get(t3a, 80.0)
r3b = rank_override.get(t3b, 80.0)

print(f"\n  Jul 18 | Hard Rock Stadium, Miami")
print(f"  {'─'*50}")
print(f"  🆚  {t3a} (Rank #{int(r3a)})  vs  {t3b} (Rank #{int(r3b)})")
print(f"  📊  Win probabilities  →  {t3a}: {p3a*100:.1f}%  |  Draw: {p3d*100:.1f}%  |  {t3b}: {p3b*100:.1f}%")
print(f"  🏆  Predicted Winner   →  {w3}  ({c3*100:.1f}% knockout confidence)")

# ─────────────────────────────────────────────
# 12. PREDICT THE FINAL
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("🏆  WORLD CUP FINAL PREDICTION")
print("="*60)

tf1, tf2 = sf_winners[0], sf_winners[1]
wf, cf, pf1, pfd, pf2 = predict_knockout_match(tf1, tf2, '2026-07-19')
rf1 = rank_override.get(tf1, 80.0)
rf2 = rank_override.get(tf2, 80.0)

print(f"\n  Jul 19 | MetLife Stadium, East Rutherford NJ")
print(f"  {'─'*50}")
print(f"  🆚  {tf1} (Rank #{int(rf1)})  vs  {tf2} (Rank #{int(rf2)})")
print(f"  📊  Win probabilities  →  {tf1}: {pf1*100:.1f}%  |  Draw: {pfd*100:.1f}%  |  {tf2}: {pf2*100:.1f}%")
print(f"  🏆  PREDICTED CHAMPION →  🏆 {wf} 🏆  ({cf*100:.1f}% knockout confidence)")

# ─────────────────────────────────────────────
# 13. FINAL SUMMARY TABLE
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("📋  FULL PREDICTION SUMMARY")
print("="*60)
print(f"""
  ┌──────────────────────────────────────────────┐
  │  LIVE QF RESULTS (actual)                    │
  │  France 2-0 Morocco    (Jul 9)               │
  │  Spain  2-1 Belgium    (Jul 10)              │
  │  England 2-1 Norway    (Jul 11)              │
  │  Argentina 3-1 Switzerland (Jul 12)          │
  ├──────────────────────────────────────────────┤
  │  SEMI-FINALS (predicted)                     │
  │  SF1: {sf_winners[0]:<20} beats {sf_losers[0]}  │
  │  SF2: {sf_winners[1]:<20} beats {sf_losers[1]}  │
  ├──────────────────────────────────────────────┤
  │  3RD PLACE:  {w3}                            │
  │  🏆 CHAMPION: {wf}                           │
  └──────────────────────────────────────────────┘
""")

# ─────────────────────────────────────────────
# 14. SAVE RESULTS TO CSV
# ─────────────────────────────────────────────
results_df = pd.DataFrame([
    {'Stage': 'Semi-final',      'Match': 'SF1', 'Date': '2026-07-14',
     'Team 1': SF_FIXTURES[0][0], 'Team 2': SF_FIXTURES[0][1],
     'P(T1 Win)': f'{predict_knockout_match(SF_FIXTURES[0][0], SF_FIXTURES[0][1], "2026-07-14")[2]*100:.1f}%',
     'P(T2 Win)': f'{predict_knockout_match(SF_FIXTURES[0][0], SF_FIXTURES[0][1], "2026-07-14")[4]*100:.1f}%',
     'Predicted Winner': sf_winners[0]},

    {'Stage': 'Semi-final',      'Match': 'SF2', 'Date': '2026-07-15',
     'Team 1': SF_FIXTURES[1][0], 'Team 2': SF_FIXTURES[1][1],
     'P(T1 Win)': f'{predict_knockout_match(SF_FIXTURES[1][0], SF_FIXTURES[1][1], "2026-07-15")[2]*100:.1f}%',
     'P(T2 Win)': f'{predict_knockout_match(SF_FIXTURES[1][0], SF_FIXTURES[1][1], "2026-07-15")[4]*100:.1f}%',
     'Predicted Winner': sf_winners[1]},

    {'Stage': '3rd Place Match', 'Match': '3rd Place', 'Date': '2026-07-18',
     'Team 1': t3a, 'Team 2': t3b,
     'P(T1 Win)': f'{p3a*100:.1f}%', 'P(T2 Win)': f'{p3b*100:.1f}%',
     'Predicted Winner': w3},

    {'Stage': 'Final',           'Match': 'Final', 'Date': '2026-07-19',
     'Team 1': tf1, 'Team 2': tf2,
     'P(T1 Win)': f'{pf1*100:.1f}%', 'P(T2 Win)': f'{pf2*100:.1f}%',
     'Predicted Winner': wf},
])

out_path = 'wc_2026_live_retrained_predictions.csv'
results_df.to_csv(out_path, index=False)
print(f"✅ Saved predictions to {out_path}")
print(f"\n🤖 Model retrained on {len(intl_augmented):,} matches (including {len(live_df)} live QF results)")
print(f"📈 CV Accuracy: {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")
