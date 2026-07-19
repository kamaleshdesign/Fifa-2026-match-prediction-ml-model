import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# 1. Load Data
rankings   = pd.read_csv('fifa ranking.csv')
rankings['rank_date'] = pd.to_datetime(rankings['rank_date'])

intl = pd.read_csv('data/international_matches1.csv')
intl['Date'] = pd.to_datetime(intl['Date'], errors='coerce')

wc_hist    = pd.read_csv('data/world_cup_matches1.csv')
fixtures   = pd.read_csv('data/wc_2026_fixtures.csv')
teams_2026 = pd.read_csv('data/wc_2026_teams.csv')

# 2. Name mapping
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

# 3. Pivot tables for rankings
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

# A. World Cup Experience
wc_matches_count = defaultdict(lambda: defaultdict(int))
for _, row in wc_hist.iterrows():
    year = int(row['Year'])
    t1, t2 = row['Home Team'], row['Away Team']
    t1 = NAME_MAP.get(t1, t1)
    t2 = NAME_MAP.get(t2, t2)
    for y in range(year + 1, 2027):
        wc_matches_count[t1][y] += 1
        wc_matches_count[t2][y] += 1

# B. Head-to-Head History
h2h_history = defaultdict(list)
for _, row in intl.dropna(subset=['Date', 'Home Team', 'Away Team', 'Home Goals', 'Away Goals']).sort_values('Date').iterrows():
    d = row['Date']
    t1 = NAME_MAP.get(row['Home Team'], row['Home Team'])
    t2 = NAME_MAP.get(row['Away Team'], row['Away Team'])
    hg, ag = row['Home Goals'], row['Away Goals']
    if hg > ag:
        res = 1.0
    elif hg < ag:
        res = 0.0
    else:
        res = 0.5
        
    if t1 < t2:
        h2h_history[(t1, t2)].append((d, res))
    else:
        h2h_history[(t2, t1)].append((d, 1.0 - res))

def get_h2h_win_rate(t1, t2, date):
    t1 = NAME_MAP.get(t1, t1)
    t2 = NAME_MAP.get(t2, t2)
    if t1 < t2:
        key = (t1, t2)
        flip = False
    else:
        key = (t2, t1)
        flip = True
        
    history = h2h_history.get(key, [])
    wins = 0
    count = 0
    for d, res in history:
        if d >= date:
            break
        val = res if not flip else (1.0 - res)
        wins += val
        count += 1
    return wins / count if count > 0 else 0.5

# C. Recent Form
team_form_history = defaultdict(list)
for _, row in intl.dropna(subset=['Date', 'Home Team', 'Away Team', 'Home Goals', 'Away Goals']).sort_values('Date').iterrows():
    d = row['Date']
    t1 = NAME_MAP.get(row['Home Team'], row['Home Team'])
    t2 = NAME_MAP.get(row['Away Team'], row['Away Team'])
    hg, ag = row['Home Goals'], row['Away Goals']
    if hg > ag:
        r1, r2 = 1.0, 0.0
    elif hg < ag:
        r1, r2 = 0.0, 1.0
    else:
        r1, r2 = 0.5, 0.5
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
    return np.mean(outcomes) if len(outcomes) > 0 else 0.5

# D. Confederation
country_confed = {}
for _, row in rankings.dropna(subset=['country_full', 'confederation']).iterrows():
    c = NAME_MAP.get(row['country_full'], row['country_full'])
    country_confed[c] = row['confederation']

def is_same_confed(t1, t2):
    t1 = NAME_MAP.get(t1, t1)
    t2 = NAME_MAP.get(t2, t2)
    c1 = country_confed.get(t1)
    c2 = country_confed.get(t2)
    return 1 if (c1 and c2 and c1 == c2) else 0

# 4. Feature Extraction & Train best model
df_train = intl[intl['Date'] >= '1993-01-01'].copy()
df_train['result'] = np.where(
    df_train['Home Goals'] > df_train['Away Goals'], 'home_win',
    np.where(df_train['Home Goals'] < df_train['Away Goals'], 'away_win', 'draw')
)
df_train['is_wc'] = df_train['Tournament'].str.contains('World Cup', case=False, na=False).astype(int)
df_train['home_advantage'] = df_train['Home Stadium or Not'].astype(int)
df_train['year'] = df_train['Date'].dt.year

print("Engineering features...")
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

# Advanced features
df_train['home_wc_matches'] = df_train.apply(lambda r: wc_matches_count[NAME_MAP.get(r['Home Team'], r['Home Team'])][r['year']], axis=1)
df_train['away_wc_matches'] = df_train.apply(lambda r: wc_matches_count[NAME_MAP.get(r['Away Team'], r['Away Team'])][r['year']], axis=1)
df_train['wc_experience_diff'] = df_train['home_wc_matches'] - df_train['away_wc_matches']

df_train['h2h_win_rate'] = df_train.apply(lambda r: get_h2h_win_rate(r['Home Team'], r['Away Team'], r['Date']), axis=1)

df_train['home_recent_form'] = df_train.apply(lambda r: get_recent_form(r['Home Team'], r['Date']), axis=1)
df_train['away_recent_form'] = df_train.apply(lambda r: get_recent_form(r['Away Team'], r['Date']), axis=1)
df_train['recent_form_diff'] = df_train['home_recent_form'] - df_train['away_recent_form']

df_train['same_confed'] = df_train.apply(lambda r: is_same_confed(r['Home Team'], r['Away Team']), axis=1)

df_train = df_train.dropna(subset=['result'])

FEATURES = ['rank_diff', 'pts_diff', 'home_advantage', 'is_wc', 'year',
            'home_rank', 'away_rank', 'home_pts', 'away_pts',
            'wc_experience_diff', 'h2h_win_rate', 'recent_form_diff', 'same_confed']
TARGET = 'result'

X = df_train[FEATURES].copy()
y = df_train[TARGET]
le = LabelEncoder()
y_enc = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)

imputer = ('imputer', SimpleImputer(strategy='median'))
best_model = Pipeline([
    imputer,
    ('scaler', StandardScaler()),
    ('clf', LogisticRegression(max_iter=1000, random_state=42, C=0.01))
])
best_model.fit(X_train, y_train)

# 5. Predict Group Stage
group_fixtures = fixtures[fixtures['stage'] == 'Group Stage'].copy()
rank_override = {}
for _, r in group_fixtures.iterrows():
    rank_override[r['team1']] = float(r['team1_fifa_rank']) if pd.notna(r.get('team1_fifa_rank')) else 80.0
    rank_override[r['team2']] = float(r['team2_fifa_rank']) if pd.notna(r.get('team2_fifa_rank')) else 80.0

REF_DATE = pd.Timestamp('2024-10-01')

# Predict Group Stage
full_schedule_rows = []
group_points = defaultdict(lambda: defaultdict(int))

print("Simulating Group Stage...")
for idx, row in group_fixtures.iterrows():
    t1, t2 = row['team1'], row['team2']
    r1 = rank_override.get(t1, 80.0)
    r2 = rank_override.get(t2, 80.0)
    p1 = get_pts(t1, REF_DATE)
    p2 = get_pts(t2, REF_DATE)

    match_date = pd.to_datetime(row['date'])
    
    # Advanced features
    home_wc = wc_matches_count[NAME_MAP.get(t1, t1)][2026]
    away_wc = wc_matches_count[NAME_MAP.get(t2, t2)][2026]
    wc_exp_diff = home_wc - away_wc
    
    h2h = get_h2h_win_rate(t1, t2, match_date)
    
    h_form = get_recent_form(t1, match_date)
    a_form = get_recent_form(t2, match_date)
    form_diff = h_form - a_form
    
    confed_match = is_same_confed(t1, t2)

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
        'wc_experience_diff': wc_exp_diff,
        'h2h_win_rate':       h2h,
        'recent_form_diff':   form_diff,
        'same_confed':        confed_match,
    }])

    proba  = best_model.predict_proba(feats)[0]
    pred   = le.inverse_transform(best_model.predict(feats))[0]
    prob_d = {cls: p for cls, p in zip(le.classes_, proba)}
    winner = t1 if pred == 'home_win' else (t2 if pred == 'away_win' else 'Draw')
    conf   = max(proba) * 100

    # Add points
    g = row['group']
    group_points[g][t1] += 0
    group_points[g][t2] += 0
    if pred == 'home_win':   group_points[g][t1] += 3
    elif pred == 'away_win': group_points[g][t2] += 3
    else:                    group_points[g][t1] += 1; group_points[g][t2] += 1

    full_schedule_rows.append({
        'Match ID':       idx + 1,
        'Stage':          row['stage'],
        'Group':          row['group'],
        'Date':           row['date'],
        'Venue':          row['venue'],
        'City':           row['city'],
        'Country':        row['country'],
        'Team 1':         t1,
        'Rank 1':         int(r1),
        'Team 2':         t2,
        'Rank 2':         int(r2),
        'Predicted':      pred,
        'Winner':         winner,
        'Confidence':     f'{conf:.1f}%',
        'P(T1 Win)':      f"{prob_d.get('home_win',0)*100:.1f}%",
        'P(Draw)':        f"{prob_d.get('draw',0)*100:.1f}%",
        'P(T2 Win)':      f"{prob_d.get('away_win',0)*100:.1f}%",
    })

# Compute Group Standings
group_winners = {}
group_runners = {}
all_third = []

for grp in sorted(group_points.keys()):
    standings = sorted(group_points[grp].items(), key=lambda x: (x[1], -rank_override.get(x[0], 80.0)), reverse=True)
    group_winners[grp]  = standings[0][0]
    group_runners[grp]  = standings[1][0]
    all_third.append((standings[2][0], standings[2][1], grp))

sorted_third = sorted(all_third, key=lambda x: (x[1], -rank_override.get(x[0], 80.0)), reverse=True)
best_third = [x[0] for x in sorted_third[:8]]

# Helper to predict single knockout match (no draws!)
def predict_knockout_match(t1, t2, match_date):
    r1 = rank_override.get(t1, 80.0)
    r2 = rank_override.get(t2, 80.0)
    p1 = get_pts(t1, REF_DATE)
    p2 = get_pts(t2, REF_DATE)

    # Advanced features
    home_wc = wc_matches_count[NAME_MAP.get(t1, t1)][2026]
    away_wc = wc_matches_count[NAME_MAP.get(t2, t2)][2026]
    wc_exp_diff = home_wc - away_wc

    h2h = get_h2h_win_rate(t1, t2, match_date)

    h_form = get_recent_form(t1, match_date)
    a_form = get_recent_form(t2, match_date)
    form_diff = h_form - a_form

    confed_match = is_same_confed(t1, t2)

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
        'wc_experience_diff': wc_exp_diff,
        'h2h_win_rate':       h2h,
        'recent_form_diff':   form_diff,
        'same_confed':        confed_match,
    }])

    proba = best_model.predict_proba(feats)[0]
    prob_d = {cls: p for cls, p in zip(le.classes_, proba)}
    
    p_t1 = prob_d.get('home_win', 0)
    p_t2 = prob_d.get('away_win', 0)
    
    if p_t1 >= p_t2:
        winner = t1
        confidence = p_t1 / (p_t1 + p_t2)
    else:
        winner = t2
        confidence = p_t2 / (p_t1 + p_t2)
        
    return winner, confidence, p_t1, p_t2

# Placeholder resolver for Round of 32
def get_team_from_placeholder(ph):
    if ph == '1A': return group_winners['A']
    if ph == '2A': return group_runners['A']
    if ph == '1B': return group_winners['B']
    if ph == '2B': return group_runners['B']
    if ph == '1C': return group_winners['C']
    if ph == '2C': return group_runners['C']
    if ph == '1D': return group_winners['D']
    if ph == '2D': return group_runners['D']
    if ph == '1E': return group_winners['E']
    if ph == '2E': return group_runners['E']
    if ph == '1F': return group_winners['F']
    if ph == '2F': return group_runners['F']
    if ph == '1G': return group_winners['G']
    if ph == '2G': return group_runners['G']
    if ph == '1H': return group_winners['H']
    if ph == '2H': return group_runners['H']
    if ph == '1I': return group_winners['I']
    if ph == '2I': return group_runners['I']
    if ph == '1J': return group_winners['J']
    if ph == '2J': return group_runners['J']
    if ph == '1K': return group_winners['K']
    if ph == '2K': return group_runners['K']
    if ph == '1L': return group_winners['L']
    if ph == '2L': return group_runners['L']
    if ph == 'Best 3rd #1': return best_third[0]
    if ph == 'Best 3rd #2': return best_third[1]
    if ph == 'Best 3rd #3': return best_third[2]
    if ph == 'Best 3rd #4': return best_third[3]
    if ph == 'Best 3rd #5': return best_third[4]
    if ph == 'Best 3rd #6': return best_third[5]
    if ph == 'Best 3rd #7': return best_third[6]
    if ph == 'Best 3rd #8': return best_third[7]
    return ph

# Round of 32
r32_matches = fixtures[fixtures['stage'] == 'Round of 32'].copy()
r32_winners = []
print("Simulating Round of 32...")
for idx, row in r32_matches.iterrows():
    ph1, ph2 = row['team1'], row['team2']
    t1 = get_team_from_placeholder(ph1)
    t2 = get_team_from_placeholder(ph2)
    m_date = pd.to_datetime(row['date'])
    
    winner, confidence, p1, p2 = predict_knockout_match(t1, t2, m_date)
    r32_winners.append(winner)
    
    r1 = rank_override.get(t1, 80.0)
    r2 = rank_override.get(t2, 80.0)
    
    full_schedule_rows.append({
        'Match ID':       idx + 1,
        'Stage':          row['stage'],
        'Group':          'Knockout',
        'Date':           row['date'],
        'Venue':          row['venue'],
        'City':           row['city'],
        'Country':        row['country'],
        'Team 1':         t1,
        'Rank 1':         int(r1),
        'Team 2':         t2,
        'Rank 2':         int(r2),
        'Predicted':      'home_win' if winner == t1 else 'away_win',
        'Winner':         winner,
        'Confidence':     f'{confidence*100:.1f}%',
        'P(T1 Win)':      f'{p1*100:.1f}%',
        'P(Draw)':        '0.0%',
        'P(T2 Win)':      f'{p2*100:.1f}%',
    })

def get_r16_team_from_placeholder(ph):
    if ph.startswith('R32 W'):
        match_idx = int(ph.replace('R32 W', '')) - 1
        return r32_winners[match_idx]
    return ph

# Round of 16
r16_matches = fixtures[fixtures['stage'] == 'Round of 16'].copy()
r16_winners = []
print("Simulating Round of 16...")
for idx, row in r16_matches.iterrows():
    ph1, ph2 = row['team1'], row['team2']
    t1 = get_r16_team_from_placeholder(ph1)
    t2 = get_r16_team_from_placeholder(ph2)
    m_date = pd.to_datetime(row['date'])
    
    winner, confidence, p1, p2 = predict_knockout_match(t1, t2, m_date)
    r16_winners.append(winner)
    
    r1 = rank_override.get(t1, 80.0)
    r2 = rank_override.get(t2, 80.0)
    
    full_schedule_rows.append({
        'Match ID':       idx + 1,
        'Stage':          row['stage'],
        'Group':          'Knockout',
        'Date':           row['date'],
        'Venue':          row['venue'],
        'City':           row['city'],
        'Country':        row['country'],
        'Team 1':         t1,
        'Rank 1':         int(r1),
        'Team 2':         t2,
        'Rank 2':         int(r2),
        'Predicted':      'home_win' if winner == t1 else 'away_win',
        'Winner':         winner,
        'Confidence':     f'{confidence*100:.1f}%',
        'P(T1 Win)':      f'{p1*100:.1f}%',
        'P(Draw)':        '0.0%',
        'P(T2 Win)':      f'{p2*100:.1f}%',
    })

def get_qf_team_from_placeholder(ph):
    if ph.startswith('QF'):
        qf_idx = int(ph.replace('QF', '')) - 1
        return r16_winners[qf_idx]
    return ph

# Quarter-finals
qf_matches = fixtures[fixtures['stage'] == 'Quarter-final'].copy()
qf_winners = []
print("Simulating Quarter-finals...")
for idx, row in qf_matches.iterrows():
    ph1, ph2 = row['team1'], row['team2']
    t1 = get_qf_team_from_placeholder(ph1)
    t2 = get_qf_team_from_placeholder(ph2)
    m_date = pd.to_datetime(row['date'])
    
    winner, confidence, p1, p2 = predict_knockout_match(t1, t2, m_date)
    qf_winners.append(winner)
    
    r1 = rank_override.get(t1, 80.0)
    r2 = rank_override.get(t2, 80.0)
    
    full_schedule_rows.append({
        'Match ID':       idx + 1,
        'Stage':          row['stage'],
        'Group':          'Knockout',
        'Date':           row['date'],
        'Venue':          row['venue'],
        'City':           row['city'],
        'Country':        row['country'],
        'Team 1':         t1,
        'Rank 1':         int(r1),
        'Team 2':         t2,
        'Rank 2':         int(r2),
        'Predicted':      'home_win' if winner == t1 else 'away_win',
        'Winner':         winner,
        'Confidence':     f'{confidence*100:.1f}%',
        'P(T1 Win)':      f'{p1*100:.1f}%',
        'P(Draw)':        '0.0%',
        'P(T2 Win)':      f'{p2*100:.1f}%',
    })

def get_sf_team_from_placeholder(ph):
    if ph.startswith('SF'):
        sf_idx = int(ph.replace('SF', '')) - 1
        return qf_winners[sf_idx]
    return ph

# Semi-finals
sf_matches = fixtures[fixtures['stage'] == 'Semi-final'].copy()
sf_winners = []
sf_losers = []
print("Simulating Semi-finals...")
for idx, row in sf_matches.iterrows():
    ph1, ph2 = row['team1'], row['team2']
    t1 = get_sf_team_from_placeholder(ph1)
    t2 = get_sf_team_from_placeholder(ph2)
    m_date = pd.to_datetime(row['date'])
    
    winner, confidence, p1, p2 = predict_knockout_match(t1, t2, m_date)
    sf_winners.append(winner)
    loser = t2 if winner == t1 else t1
    sf_losers.append(loser)
    
    r1 = rank_override.get(t1, 80.0)
    r2 = rank_override.get(t2, 80.0)
    
    full_schedule_rows.append({
        'Match ID':       idx + 1,
        'Stage':          row['stage'],
        'Group':          'Knockout',
        'Date':           row['date'],
        'Venue':          row['venue'],
        'City':           row['city'],
        'Country':        row['country'],
        'Team 1':         t1,
        'Rank 1':         int(r1),
        'Team 2':         t2,
        'Rank 2':         int(r2),
        'Predicted':      'home_win' if winner == t1 else 'away_win',
        'Winner':         winner,
        'Confidence':     f'{confidence*100:.1f}%',
        'P(T1 Win)':      f'{p1*100:.1f}%',
        'P(Draw)':        '0.0%',
        'P(T2 Win)':      f'{p2*100:.1f}%',
    })

# 3rd Place Match
third_match_row = fixtures[fixtures['stage'] == '3rd Place Match'].iloc[0]
idx_third = fixtures[fixtures['stage'] == '3rd Place Match'].index[0]
t1, t2 = sf_losers[0], sf_losers[1]
m_date = pd.to_datetime(third_match_row['date'])
third_winner, confidence, p1, p2 = predict_knockout_match(t1, t2, m_date)
r1 = rank_override.get(t1, 80.0)
r2 = rank_override.get(t2, 80.0)
print("Simulating 3rd Place Match...")
full_schedule_rows.append({
    'Match ID':       idx_third + 1,
    'Stage':          third_match_row['stage'],
    'Group':          'Knockout',
    'Date':           third_match_row['date'],
    'Venue':          third_match_row['venue'],
    'City':           third_match_row['city'],
    'Country':        third_match_row['country'],
    'Team 1':         t1,
    'Rank 1':         int(r1),
    'Team 2':         t2,
    'Rank 2':         int(r2),
    'Predicted':      'home_win' if third_winner == t1 else 'away_win',
    'Winner':         third_winner,
    'Confidence':     f'{confidence*100:.1f}%',
    'P(T1 Win)':      f'{p1*100:.1f}%',
    'P(Draw)':        '0.0%',
    'P(T2 Win)':      f'{p2*100:.1f}%',
})

# Final
final_match_row = fixtures[fixtures['stage'] == 'Final'].iloc[0]
idx_final = fixtures[fixtures['stage'] == 'Final'].index[0]
t1, t2 = sf_winners[0], sf_winners[1]
m_date = pd.to_datetime(final_match_row['date'])
champion, confidence, p1, p2 = predict_knockout_match(t1, t2, m_date)
r1 = rank_override.get(t1, 80.0)
r2 = rank_override.get(t2, 80.0)
print("Simulating Final Match...")
full_schedule_rows.append({
    'Match ID':       idx_final + 1,
    'Stage':          final_match_row['stage'],
    'Group':          'Knockout',
    'Date':           final_match_row['date'],
    'Venue':          final_match_row['venue'],
    'City':           final_match_row['city'],
    'Country':        final_match_row['country'],
    'Team 1':         t1,
    'Rank 1':         int(r1),
    'Team 2':         t2,
    'Rank 2':         int(r2),
    'Predicted':      'home_win' if champion == t1 else 'away_win',
    'Winner':         champion,
    'Confidence':     f'{confidence*100:.1f}%',
    'P(T1 Win)':      f'{p1*100:.1f}%',
    'P(Draw)':        '0.0%',
    'P(T2 Win)':      f'{p2*100:.1f}%',
})

# Save to CSV
full_schedule_df = pd.DataFrame(full_schedule_rows)
full_schedule_df.to_csv('wc_2026_full_tournament_predicted_schedule.csv', index=False)
print("\n✅ Successfully saved 104 matches to wc_2026_full_tournament_predicted_schedule.csv")
