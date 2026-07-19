"""
visualize_predictions.py  — v6 (Predictions vs Actual Live Results)
FIFA World Cup 2026  ·  Semi-Final & Final Prediction Dashboard
Updated with real match outcomes from the tournament.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import matplotlib.gridspec as gridspec
import numpy as np

# ── Palette ──────────────────────────────────────────────────────────────────
BG    = '#0d1117'
CARD  = '#161b22'
BDR   = '#30363d'
GOLD  = '#e3a008'
BLUE  = '#58a6ff'
GRN   = '#3fb950'
RED   = '#f85149'
MUTED = '#8b949e'
WHITE = '#e6edf3'
SILV  = '#c9d1d9'
ORANGE = '#d29922'

TCLR  = {'France':'#0055A4','Spain':'#AA151B','Argentina':'#43A1D5','England':'#C8102E'}
ABBR  = {'France':'FRA','Spain':'ESP','Argentina':'ARG','England':'ENG'}
RANK  = {'France':2,'Spain':3,'Argentina':1,'England':5}

# ── Figure ───────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(32, 52), facecolor=BG, dpi=140)

gs = gridspec.GridSpec(
    5, 1, figure=fig,
    height_ratios=[0.55, 3.5, 5.4, 3.6, 2.8],
    hspace=0.10,
    top=0.965, bottom=0.025, left=0.07, right=0.93,
)

# ═══════════════════════════════════════════════════════════════════════════
#  HEADER
# ═══════════════════════════════════════════════════════════════════════════
ax_h = fig.add_subplot(gs[0])
ax_h.set_facecolor(BG); ax_h.axis('off')

grad = np.linspace(0, 1, 512).reshape(1, -1)
ax_h.imshow(grad, aspect='auto', extent=[0, 1, 0.88, 1.0],
            cmap='YlOrRd', alpha=0.22, transform=ax_h.transAxes)

ax_h.text(0.5, 0.65, 'FIFA WORLD CUP 2026',
          ha='center', va='center', fontsize=40, fontweight='bold',
          color=GOLD, transform=ax_h.transAxes)
ax_h.text(0.5, 0.18,
          'Predictions vs Actual Results  —  Model retrained on live Quarter-Final results',
          ha='center', va='center', fontsize=14, color=SILV,
          transform=ax_h.transAxes)
for bx, txt, col in [(0.04, 'CV Accuracy\n58.47 %', GRN),
                      (0.96, '17,773 matches\n+4 live QF results', BLUE)]:
    ax_h.text(bx, 0.55, txt, ha='center', va='center', fontsize=10.5, color=col,
              fontweight='bold', transform=ax_h.transAxes,
              bbox=dict(boxstyle='round,pad=0.5', fc=CARD, ec=col, lw=1.4))

# ═══════════════════════════════════════════════════════════════════════════
#  BRACKET  (now with actual results overlaid)
# ═══════════════════════════════════════════════════════════════════════════
ax_b = fig.add_subplot(gs[1])
ax_b.set_facecolor(BG)
ax_b.set_xlim(0, 30)
ax_b.set_ylim(0, 14)
ax_b.axis('off')

ax_b.add_patch(FancyBboxPatch((0.3, 0.3), 29.4, 13.4,
    boxstyle='round,pad=0.3', fc='#0f1318', ec=BDR, lw=1.5, alpha=0.75))
ax_b.text(15, 13.48, 'TOURNAMENT BRACKET  —  PREDICTIONS vs ACTUALS',
          ha='center', va='center', fontsize=15, fontweight='bold', color=WHITE)

CW, CH = 7.2, 4.6

def draw_card(ax, cx, cy, mid, t1, t2, pred_winner, p1, p2, date, venue,
              actual_winner=None, score=None, is_final=False, is_pending=False):
    """Draw a match card with prediction + actual result overlay."""
    x0, y0 = cx - CW/2, cy - CH/2
    x1      = x0 + CW
    
    # Border colour based on actual result
    if is_pending:
        bc = ORANGE
    elif actual_winner and actual_winner == pred_winner:
        bc = GRN  # correct prediction
    elif actual_winner and actual_winner != pred_winner:
        bc = RED  # wrong prediction
    elif is_final:
        bc = GOLD
    else:
        bc = BLUE
    lw = 2.8 if is_final else 1.8

    ax.add_patch(FancyBboxPatch((x0+0.12, y0-0.12), CW, CH,
        boxstyle='round,pad=0.2', fc='#00000066', ec='none'))
    ax.add_patch(FancyBboxPatch((x0, y0), CW, CH,
        boxstyle='round,pad=0.2', fc=CARD, ec=bc, lw=lw))

    hdr_h = CH * 0.20
    hdr_y = y0 + CH - hdr_h
    ax.add_patch(FancyBboxPatch((x0, hdr_y), CW, hdr_h,
        boxstyle='round,pad=0.15', fc='#0f1318', ec='none', alpha=0.6))

    chip_w = 1.55 if is_final else 1.1
    chip_h = hdr_h * 0.64
    ax.add_patch(FancyBboxPatch((x0+0.22, hdr_y + hdr_h*0.18), chip_w, chip_h,
        boxstyle='round,pad=0.06', fc=bc, ec='none'))
    ax.text(x0+0.22 + chip_w/2, hdr_y + hdr_h*0.50, mid,
            ha='center', va='center', fontsize=9, fontweight='bold', color=BG)

    ax.text(x1 - 0.22, hdr_y + hdr_h*0.50, f'{date}  ·  {venue}',
            ha='right', va='center', fontsize=8, color=MUTED)

    mid_y = y0 + CH * 0.46
    ax.plot([x0+0.25, x1-0.25], [mid_y, mid_y], color=BDR, lw=1.2)

    for team, prob, is_top in [(t1, p1, True), (t2, p2, False)]:
        if is_top:
            band_cy = y0 + CH*0.70 - hdr_h/2
        else:
            band_cy = y0 + CH*0.22

        tc   = TCLR[team]
        is_pred_w = (team == pred_winner)
        is_act_w  = (actual_winner and team == actual_winner)

        ax.add_patch(FancyBboxPatch((x0+0.22, band_cy-0.44), 0.12, 0.88,
            boxstyle='round,pad=0.03', fc=tc, ec='none'))

        if is_act_w:
            ax.add_patch(FancyBboxPatch((x0+0.22, band_cy-0.44), CW-0.44, 0.88,
                boxstyle='round,pad=0.08', fc=tc, ec='none', alpha=0.12))

        abb = ABBR[team]
        ax.add_patch(FancyBboxPatch((x0+0.44, band_cy-0.26), 0.66, 0.52,
            boxstyle='round,pad=0.05', fc=tc, ec='none', alpha=0.22))
        ax.text(x0+0.77, band_cy, abb,
                ha='center', va='center', fontsize=9, fontweight='bold', color=tc)

        nc = WHITE if (is_act_w or (is_pending and is_pred_w)) else SILV
        fw = 'bold' if (is_act_w or (is_pending and is_pred_w)) else 'normal'
        ax.text(x0+1.28, band_cy, team,
                ha='left', va='center', fontsize=13, color=nc, fontweight=fw)

        ax.text(x1-0.22, band_cy+0.28, f'Rank #{RANK[team]}',
                ha='right', va='center', fontsize=7.5, color=MUTED)

        pc = GRN if is_pred_w else MUTED
        ax.text(x1-0.22, band_cy-0.22, f'{prob:.1f} %',
                ha='right', va='center', fontsize=12, color=pc,
                fontweight='bold' if is_pred_w else 'normal')

    # Actual result banner at bottom of card
    result_y = y0 + 0.15
    if actual_winner and not is_pending:
        correct = (actual_winner == pred_winner)
        badge_col = GRN if correct else RED
        badge_icon = '[OK]' if correct else '[X]'
        result_text = f'{badge_icon}  ACTUAL: {score}'
        ax.text(cx, result_y, result_text,
                ha='center', va='center', fontsize=10, fontweight='bold',
                color=badge_col,
                bbox=dict(boxstyle='round,pad=0.35', fc=BG, ec=badge_col, lw=1.4))
    elif is_pending:
        ax.text(cx, result_y, 'LIVE  --  Today Jul 19, 3 PM ET',
                ha='center', va='center', fontsize=10, fontweight='bold',
                color=ORANGE,
                bbox=dict(boxstyle='round,pad=0.35', fc=BG, ec=ORANGE, lw=1.4))


SF1  = (5.0,  9.2)
SF2  = (25.0, 9.2)
FIN  = (15.0, 10.8)
TRD  = (15.0, 4.2)

draw_card(ax_b, *SF1,  'SF1',   'France',    'Spain',     'Spain',     29.1, 33.8,
          'Jul 14', 'AT&T Stadium',
          actual_winner='Spain', score='Spain 2–0 France')
draw_card(ax_b, *SF2,  'SF2',   'Argentina', 'England',   'Argentina', 44.4, 21.2,
          'Jul 15', 'MetLife Stadium',
          actual_winner='Argentina', score='Argentina 2–1 England')
draw_card(ax_b, *FIN,  'FINAL', 'Spain',     'Argentina', 'Argentina', 30.1, 36.2,
          'Jul 19', 'MetLife Stadium',
          is_final=True, is_pending=True)
draw_card(ax_b, *TRD,  '3RD',   'France',    'England',   'France',    32.4, 31.1,
          'Jul 18', 'Miami Stadium',
          actual_winner='England', score='England 6–4 France')

def arrow(ax, x1, y1, x2, y2, col, rad=0, lw=2.0):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=col, lw=lw,
                                connectionstyle=f'arc3,rad={rad}'))

arrow(ax_b, SF1[0]+CW/2, SF1[1]+0.3,       FIN[0]-CW/2, FIN[1]+0.4,  GOLD,  -0.15, 2.4)
arrow(ax_b, SF2[0]-CW/2, SF2[1]+0.3,       FIN[0]+CW/2, FIN[1]+0.4,  GOLD,   0.15, 2.4)
arrow(ax_b, SF1[0]+CW/2, SF1[1]-CH/2-0.1,  TRD[0]-CW/2, TRD[1]+0.4, MUTED,  0.25, 1.5)
arrow(ax_b, SF2[0]-CW/2, SF2[1]-CH/2-0.1,  TRD[0]+CW/2, TRD[1]+0.4, MUTED, -0.25, 1.5)

# Champion banner
ax_b.text(15, 1.15, 'PREDICTED:  ARGENTINA   |   ACTUAL:  PENDING (TODAY)',
          ha='center', va='center', fontsize=16, fontweight='bold', color=GOLD,
          bbox=dict(boxstyle='round,pad=0.65', fc='#1a1200', ec=GOLD, lw=2.4))

# ═══════════════════════════════════════════════════════════════════════════
#  PROBABILITY BAR CHARTS  (2 × 2) — with actual result annotations
# ═══════════════════════════════════════════════════════════════════════════
inner = gridspec.GridSpecFromSubplotSpec(
    2, 2, subplot_spec=gs[2],
    hspace=0.85, wspace=0.50
)

BAR_DATA = [
    # (title, t1, t2, p1, draw, p2, pred_winner, actual_winner, score, correct)
    ('Semi-Final 1  ·  Jul 14', 'France',    'Spain',     29.1, 37.1, 33.8, 'Spain',     'Spain',     'Spain 2–0 France',     True),
    ('Semi-Final 2  ·  Jul 15', 'Argentina', 'England',   44.4, 34.3, 21.2, 'Argentina', 'Argentina', 'Argentina 2–1 England', True),
    ('3rd Place  ·  Jul 18',    'France',    'England',   32.4, 36.6, 31.1, 'France',    'England',   'England 6–4 France',    False),
    ('FINAL  ·  Jul 19',        'Spain',     'Argentina', 30.1, 33.8, 36.2, 'Argentina', None,        'Today -- 3 PM ET',      None),
]

for idx, (title, t1, t2, p1, draw, p2, pred_winner, actual_winner, score, correct) in enumerate(BAR_DATA):
    r, c = divmod(idx, 2)
    ax = fig.add_subplot(inner[r, c])
    ax.set_facecolor(CARD)

    teams  = [t1, 'Draw', t2]
    vals   = [p1, draw, p2]
    colors = [TCLR[t1], '#2d333b', TCLR[t2]]

    bars = ax.barh(teams, vals, color=colors, height=0.42, zorder=3, edgecolor='none')

    for bar, team in zip(bars, teams):
        if team == pred_winner:
            bar.set_edgecolor(WHITE); bar.set_linewidth(1.8)

    for bar, val, team in zip(bars, vals, teams):
        is_w = (team == pred_winner)
        ax.text(val + 1.2, bar.get_y() + bar.get_height()/2,
                f'{val:.1f}%', va='center', fontsize=11.5,
                color=WHITE if is_w else MUTED,
                fontweight='bold' if is_w else 'normal')

    # Prediction label
    ax.text(0.98, -0.18, f'Predicted:  {pred_winner}',
            transform=ax.transAxes, ha='right', va='top',
            fontsize=10.5, color=GRN, fontweight='bold',
            clip_on=False)
    
    # Actual result label
    if actual_winner is not None:
        result_col = GRN if correct else RED
        result_icon = 'OK' if correct else 'X'
        ax.text(0.98, -0.30, f'[{result_icon}]  Actual:  {score}',
                transform=ax.transAxes, ha='right', va='top',
                fontsize=10.5, color=result_col, fontweight='bold',
                clip_on=False)
    else:
        ax.text(0.98, -0.30, 'LIVE  --  Final Today Jul 19',
                transform=ax.transAxes, ha='right', va='top',
                fontsize=10.5, color=ORANGE, fontweight='bold',
                clip_on=False)

    ax.set_xlim(0, 82)
    ax.xaxis.grid(True, color='#21262d', lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis='x', colors=MUTED, labelsize=9.5)
    ax.set_xlabel('Win Probability  (%)', color=MUTED, fontsize=9.5, labelpad=8)

    # Title colour: green=correct, red=wrong, orange=pending, gold=final
    if correct is True:
        title_col = GRN
    elif correct is False:
        title_col = RED
    else:
        title_col = GOLD
    ax.set_title(title, color=title_col,
                 fontsize=13.5, fontweight='bold', pad=14)

    ax.set_yticks(range(len(teams)))
    labels = [f'{ABBR.get(t, "---")}  {t}' if t != 'Draw' else 'Draw' for t in teams]
    ax.set_yticklabels(labels, fontsize=11.5)

    tick_colors = [TCLR[t1], MUTED, TCLR[t2]]
    for lbl, clr, team in zip(ax.get_yticklabels(), tick_colors, teams):
        lbl.set_color(clr)
        lbl.set_fontweight('bold' if team == pred_winner else 'normal')

    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.spines['left'].set_visible(True)
    ax.spines['left'].set_color(BDR)
    ax.tick_params(axis='y', pad=14)
    ax.set_ymargin(0.25)


# ═══════════════════════════════════════════════════════════════════════════
#  DONUT CONFIDENCE GAUGES  (1 × 4)
# ═══════════════════════════════════════════════════════════════════════════

GAUGES = [
    ('SF1',   'Spain',     53.7, TCLR['Spain'],     True),
    ('SF2',   'Argentina', 67.7, TCLR['Argentina'], True),
    ('3rd',   'England',   51.0, TCLR['England'],   False),   # actual winner was England
    ('FINAL', 'TBD',       54.6, GOLD,              None),    # pending
]

_sp     = gs[3].get_position(fig)
row_l   = _sp.x0
row_r   = _sp.x1
row_b   = _sp.y0
row_t   = _sp.y1
row_w   = row_r - row_l
row_h   = row_t - row_b

SIDE_PAD   = 0.020
INNER_GAP  = 0.016
VERT_PAD   = 0.012

n_cards   = 4
card_w    = (row_w - 2 * SIDE_PAD - (n_cards - 1) * INNER_GAP) / n_cards
card_h    = row_h - 2 * VERT_PAD
card_b    = row_b + VERT_PAD

for gi, (lbl, team, conf, tc, correct) in enumerate(GAUGES):
    card_l = row_l + SIDE_PAD + gi * (card_w + INNER_GAP)

    ax_g = fig.add_axes([card_l, card_b, card_w, card_h])
    ax_g.set_facecolor(BG)

    M   = 1.30
    ax_g.set_xlim(-M, M)
    ax_g.set_ylim(-1.25, 1.95)
    ax_g.axis('off')

    is_final = (lbl == 'FINAL')
    
    # Border colour based on correctness
    if correct is True:
        border_c = GRN
    elif correct is False:
        border_c = RED
    elif is_final:
        border_c = GOLD
    else:
        border_c = BDR
    
    CW_g = 1.20
    ax_g.add_patch(FancyBboxPatch(
        (-CW_g, -1.15), CW_g * 2, 2.95,
        boxstyle='round,pad=0.10',
        fc=CARD,
        ec=border_c,
        lw=2.4 if (is_final or correct is not None) else 1.4,
        clip_on=False, zorder=0
    ))

    ax_g.text(0, 1.68, lbl,
              ha='center', va='center', fontsize=15, fontweight='bold',
              color=GOLD if is_final else BLUE)

    R   = 0.72
    cy0 = 0.28

    th_bg  = np.linspace(0, np.pi, 400)
    th_val = np.linspace(0, np.pi * conf / 100, 400)

    ax_g.plot(
        R * np.cos(np.pi - th_bg),
        R * np.sin(th_bg) + cy0,
        color='#21262d', lw=22, solid_capstyle='round',
        clip_on=False, zorder=1
    )

    if len(th_val) > 1:
        ax_g.plot(
            R * np.cos(np.pi - th_val),
            R * np.sin(th_val) + cy0,
            color=tc, lw=22, solid_capstyle='round',
            clip_on=False, zorder=2
        )

    ax_g.add_patch(plt.Circle((0, cy0), 0.44, color=CARD, zorder=3))

    ax_g.text(0, cy0 + 0.17, f'{conf:.1f}%',
              ha='center', va='center',
              fontsize=26, fontweight='bold', color=WHITE, zorder=4)
    ax_g.text(0, cy0 - 0.19, team,
              ha='center', va='center',
              fontsize=12, color=tc, fontweight='bold', zorder=4)

    if len(th_val) > 0:
        ax_g.plot(
            R * np.cos(np.pi - th_val[-1]),
            R * np.sin(th_val[-1]) + cy0,
            'o', color=WHITE, markersize=11, zorder=5
        )
    ax_g.plot(-R, cy0, 'o', color=WHITE, markersize=8, alpha=0.45, zorder=5)

    # Bottom caption with result status
    if correct is True:
        cap_text = 'CORRECT'
        cap_col  = GRN
    elif correct is False:
        cap_text = 'WRONG'
        cap_col  = RED
    else:
        cap_text = 'AWAITING RESULT'
        cap_col  = ORANGE
    ax_g.text(0, -0.80, cap_text,
              ha='center', va='center',
              fontsize=9.5, color=cap_col, fontweight='bold', zorder=4)


# ═══════════════════════════════════════════════════════════════════════════
#  MODEL ACCURACY SCORECARD
# ═══════════════════════════════════════════════════════════════════════════
ax_sc = fig.add_subplot(gs[4])
ax_sc.set_facecolor(BG)
ax_sc.axis('off')
ax_sc.set_xlim(0, 10)
ax_sc.set_ylim(0, 6)

# Background card
ax_sc.add_patch(FancyBboxPatch((0.5, 0.3), 9.0, 5.4,
    boxstyle='round,pad=0.3', fc=CARD, ec=BDR, lw=1.5))

ax_sc.text(5, 5.15, 'MODEL ACCURACY SCORECARD  —  KNOCKOUT STAGE',
           ha='center', va='center', fontsize=16, fontweight='bold', color=GOLD)

# Accuracy overview
results_data = [
    ('Semi-Final 1', 'Spain  >>  Spain 2-0 France',          'CORRECT', GRN),
    ('Semi-Final 2', 'Argentina  >>  Argentina 2-1 England', 'CORRECT', GRN),
    ('3rd Place',    'France  >>  England 6-4 France',       'WRONG',   RED),
    ('Final',        'Argentina  >>  Today',                 'PENDING', ORANGE),
]

for i, (stage, detail, status, col) in enumerate(results_data):
    y = 4.1 - i * 0.85
    ax_sc.text(1.2, y, stage, ha='left', va='center', fontsize=13, color=WHITE, fontweight='bold')
    ax_sc.text(4.8, y, detail, ha='left', va='center', fontsize=12, color=SILV)
    ax_sc.text(8.8, y, status, ha='right', va='center', fontsize=13, color=col, fontweight='bold')

# Divider
ax_sc.plot([1.2, 8.8], [0.95, 0.95], color=BDR, lw=1.5)

# Accuracy summary
ax_sc.text(5, 0.55, 'Knockout Accuracy:  2 / 3 = 66.7%  (1 result pending)',
           ha='center', va='center', fontsize=14, fontweight='bold', color=GOLD,
           bbox=dict(boxstyle='round,pad=0.5', fc=BG, ec=GOLD, lw=1.8))


# ── Footer ────────────────────────────────────────────────────────────────────
fig.text(0.5, 0.007,
         'Model: Logistic Regression (C=0.01)  |  '
         'Features: FIFA Rank, Points, H2H Win Rate, Recent Form (last 5), WC Experience, Confederation  |  '
         'Live data ingested: Jul 9–12 2026  |  '
         'Actual results as of Jul 19 2026',
         ha='center', fontsize=9.5, color=MUTED)

out = 'wc_2026_semifinal_final_predictions.png'
plt.savefig(out, dpi=150, bbox_inches='tight', pad_inches=0.5,
            facecolor=BG, edgecolor='none')
print(f'Saved -> {out}')
plt.close()
