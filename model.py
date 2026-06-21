import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import OrdinalEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import  accuracy_score
from sklearn.calibration import CalibratedClassifierCV
import pickle

#-----------------------------------------------------------------------
#                             Getting ready
#-----------------------------------------------------------------------
pd.set_option('display.max_columns',None)
pd.set_option('display.width', None)

##---------------- Data ready ----------------
file_path = r'E:\AIML model\ipl2.csv'
data = pd.read_csv(file_path)
data.dropna(subset=['match_winner_team_innings'], inplace=True)


#-----------------------------------------------------------------------
#                             Feature Engineering
#-----------------------------------------------------------------------
data['score_diff'] = data['match_venue_2nd_inning_avg']-data['match_venue_1st_inning_avg']
data['runs_per_wicket_needed'] = np.where(
    data['innings_wickets_left'] ==0,
    999.0,
    (data['target']-data['innings_curr_runs'])/data['innings_wickets_left']
)
data['elo_gap'] = data['batting_first_team_elo']-data['batting_second_team_elo']

## Making 2 models for each innings
first_inning_data = data[data['target'].isnull()].copy()
second_inning_data = data[data['target'].notnull()].copy()




second_inning_data['rr_diff'] =  second_inning_data['crr']-second_inning_data['rrr']
features_first_innings = [
    # Match info
    'toss_winner_choose',
    # 'match_venue_avg',
    # 'match_venue_1st_inning_avg',
    # 'match_venue_2nd_inning_avg',
    'toss_winner_team',

    # curr stats
    'curr_batter_runs',
    'curr_batter_balls',
    'curr_batter_strike_rate',
    'curr_non_striker_runs',
    'curr_non_striker_balls',
    'non_striker_strike_rate',
    'curr_batter_boundary_percentage',
    'non_striker_boundary_percentage',
    'bowler_run_conceded',
    'bowler_wicket',
    'curr_bowler_economy',
    # 'curr_batter_dot_percentage',
    # 'non_striker_dot_percentage',
    # 'curr_partnership_runs',
    # 'curr_partnership_balls',
    # 'curr_partnership_strike_rate',

    # career stats
    # 'career_bowler_runs_conceded',
    # 'career_bowler_wickets',
    # 'career_batter_avg',
    # 'career_batter_strike_rate',
    # 'career_non_striker_avg',
    # 'career_non_striker_sr',
    # 'career_bowler_economy',
    # 'curr_batter_career_boundary_percentage',
    # 'non_striker_career_boundary_percentage',
    # 'curr_batter_career_dot_percentage',
    # 'non_striker_career_dot_percentage',
    # 'curr_batter_weighted_avg_five_match',
    # 'non_striker_weighted_avg_five_match',

    # inning info
    'inning_balls_left',
    'innings_curr_runs',
    'innings_curr_extra',
    'innings_wickets_left',


    # elo and run rate
    'crr',
    # 'batting_first_team_elo',
    # 'batting_second_team_elo',
    # 'elo_gap',

]

features_second_innings = [
    # Match info
    'toss_winner_choose',
    'match_venue_avg',
    'match_venue_1st_inning_avg',
    'match_venue_2nd_inning_avg',
    'toss_winner_team',

    # curr stats
    'curr_batter_runs',
    'curr_batter_balls',
    'curr_batter_strike_rate',
    'curr_non_striker_runs',
    'curr_non_striker_balls',
    'non_striker_strike_rate',
    'curr_batter_boundary_percentage',
    'non_striker_boundary_percentage',
    'curr_bowler_economy',
    'bowler_run_conceded',
    'bowler_wicket',
    'curr_batter_dot_percentage',
    'non_striker_dot_percentage',
    'curr_partnership_runs',
    'curr_partnership_balls',
    'curr_partnership_strike_rate',

    # career stats
    'career_bowler_runs_conceded',
    'career_bowler_wickets',
    'career_batter_avg',
    'career_batter_strike_rate',
    'career_non_striker_avg',
    'career_non_striker_sr',
    'career_bowler_economy',
    'curr_batter_career_boundary_percentage',
    'non_striker_career_boundary_percentage',
    'curr_batter_career_dot_percentage',
    'non_striker_career_dot_percentage',
    'curr_batter_weighted_avg_five_match',
    'non_striker_weighted_avg_five_match',

    # inning info
    'inning_balls_left',
    'innings_curr_runs',
    'innings_curr_extra',
    'innings_wickets_left',


    # elo and run rate
    'crr',
    'batting_first_team_elo',
    'batting_second_team_elo',
    'elo_gap',
    'rrr',
    'rr_diff',
    'target',

     ]
match_summary = data.groupby('match_id').last()

splitter = GroupShuffleSplit(n_splits=1, test_size=0.2,random_state=0)
for train_idx,test_idx in splitter.split(first_inning_data,groups=first_inning_data['match_id']):
    first_inning_train_data = first_inning_data.iloc[train_idx].copy()
    first_inning_test_data = first_inning_data.iloc[test_idx].copy()

    x_train_1st = first_inning_train_data[features_first_innings].copy()
    y_train_1st = first_inning_train_data['match_winner_team_innings'].copy()

    x_test_1st = first_inning_test_data[features_first_innings].copy()
    y_test_1st = first_inning_test_data['match_winner_team_innings'].copy()

for train_idx,test_idx in splitter.split(second_inning_data,groups=second_inning_data['match_id']):
    second_innings_train_data = second_inning_data.iloc[train_idx].copy()
    second_innings_test_data = second_inning_data.iloc[test_idx].copy()

    x_train_2nd = second_innings_train_data[features_second_innings].copy()
    y_train_2nd = second_innings_train_data['match_winner_team_innings'].copy()

    x_test_2nd = second_innings_test_data[features_second_innings].copy()
    y_test_2nd = second_innings_test_data['match_winner_team_innings'].copy()



categorical_data = ['toss_winner_choose']



ordinal_encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
label_encoder = LabelEncoder()

# y_train_1st_encoded = label_encoder.fit_transform(y_train_1st)
# y_test_1st_encoded = label_encoder.transform(y_test_1st)
x_train_1st[categorical_data] = ordinal_encoder.fit_transform(x_train_1st[categorical_data])
x_test_1st[categorical_data] = ordinal_encoder.transform(x_test_1st[categorical_data])

# y_train_2nd_encoded = label_encoder.fit_transform(y_train_2nd)
# y_test_2nd_encoded = label_encoder.transform(y_test_2nd)
x_train_2nd[categorical_data] = ordinal_encoder.fit_transform(x_train_2nd[categorical_data])
x_test_2nd[categorical_data] = ordinal_encoder.transform(x_test_2nd[categorical_data])


model = CalibratedClassifierCV(
    RandomForestClassifier(n_estimators=100),
    method='isotonic',   # or 'sigmoid' (Platt scaling)
    cv=5
)
model.fit(x_train_1st,y_train_1st)
preds = model.predict(x_test_1st)
first_inning_score = accuracy_score(preds,y_test_1st)
print(f'First innings predictions --{first_inning_score}')

model_2nd = RandomForestClassifier(n_estimators=100,)
model_2nd.fit(x_train_2nd,y_train_2nd)
preds_2nd = model_2nd.predict(x_test_2nd)
second_inning_pred = accuracy_score(preds_2nd,y_test_2nd)
print(f'Second innings predictions --{second_inning_pred}')


# # ============================================================
# #        PROBABILITY-BASED ANALYSIS BLOCK
# # ============================================================
# import matplotlib.pyplot as plt
# import matplotlib.gridspec as gridspec
# from sklearn.metrics import (
#     confusion_matrix, ConfusionMatrixDisplay,
#     classification_report, brier_score_loss, log_loss
# )
# from sklearn.calibration import calibration_curve
# import warnings
# warnings.filterwarnings('ignore')
#
# print("\n" + "="*70)
# print("       PROBABILITY-BASED MODEL PERFORMANCE ANALYSIS")
# print("="*70)
#
# # ----------------------------------------------------------------
# # HELPER: attach predictions + probabilities back to test frames
# # ----------------------------------------------------------------
# first_inning_test_data   = first_inning_test_data.copy()
# second_innings_test_data = second_innings_test_data.copy()
#
# # --- Get class order so we know which column = "batting first wins" ---
# classes_1st = model.classes_        # e.g. ['batting_first', 'batting_second']
# classes_2nd = model_2nd.classes_
#
# # predict_proba returns columns in model.classes_ order
# proba_1st = model.predict_proba(x_test_1st)
# proba_2nd = model_2nd.predict_proba(x_test_2nd)
#
# # Binary label: 1 = batting first team wins, 0 = batting second team wins
# # We need to know which index corresponds to batting_first winning
# # The target column 'match_winner_team_innings' contains team names or 'batting_first'/'batting_second'
# # Identify the two unique class values
# unique_1st = list(classes_1st)
# unique_2nd = list(classes_2nd)
#
# # We'll encode: positive class = the first class alphabetically (index 0)
# # and store probability for BOTH teams clearly
#
# def attach_proba(test_df, proba_array, classes):
#     df = test_df.copy()
#     for i, cls in enumerate(classes):
#         df[f'prob_{cls}'] = proba_array[:, i]
#     df['predicted_winner']  = classes[proba_array.argmax(axis=1)]
#     df['win_prob_predicted'] = proba_array.max(axis=1)          # confidence of predicted winner
#     df['correct']            = df['predicted_winner'] == df['match_winner_team_innings']
#
#     # For Brier score: binary label where class[0] = positive
#     df['actual_binary']  = (df['match_winner_team_innings'] == classes[0]).astype(int)
#     df['prob_class0']    = proba_array[:, 0]   # prob of class[0] winning
#     return df
#
# first_inning_test_data   = attach_proba(first_inning_test_data,   proba_1st, classes_1st)
# second_innings_test_data = attach_proba(second_innings_test_data, proba_2nd, classes_2nd)
#
# # ----------------------------------------------------------------
# # Dead ball filter for 2nd innings
# # ----------------------------------------------------------------
# def remove_dead_balls(df):
#     runs_needed  = df['target'] - df['innings_curr_runs']
#     dead_rrr     = df['rrr'] > 36
#     dead_wickets = (df['innings_wickets_left'] <= 1) & (runs_needed >= 70)
#     return df[~(dead_rrr | dead_wickets)].copy()
#
# second_innings_live = remove_dead_balls(second_innings_test_data)
#
# print(f"\n2nd Innings test rows    : {len(second_innings_test_data)}")
# print(f"After removing dead balls: {len(second_innings_live)}"
#       f"  ({len(second_innings_test_data) - len(second_innings_live)} removed)")
#
# # ================================================================
# #  SECTION 1 – OVERALL PROBABILITY METRICS
# # ================================================================
# print("\n" + "-"*70)
# print(" SECTION 1: PROBABILITY METRICS (Brier Score, Log Loss, ECE)")
# print("-"*70)
#
# def expected_calibration_error(y_true, y_prob, n_bins=10):
#     """ECE: weighted avg |predicted_prob - actual_freq| across bins."""
#     bins      = np.linspace(0, 1, n_bins + 1)
#     bin_lowers = bins[:-1]
#     bin_uppers = bins[1:]
#     ece = 0.0
#     for lo, hi in zip(bin_lowers, bin_uppers):
#         mask = (y_prob >= lo) & (y_prob < hi)
#         if mask.sum() == 0:
#             continue
#         avg_conf  = y_prob[mask].mean()
#         avg_acc   = y_true[mask].mean()
#         ece      += mask.mean() * abs(avg_conf - avg_acc)
#     return ece
#
# def probability_metrics(df, label):
#     y_true = df['actual_binary'].values
#     y_prob = df['prob_class0'].values
#     bs     = brier_score_loss(y_true, y_prob)
#     ll     = log_loss(y_true, np.clip(y_prob, 1e-7, 1 - 1e-7))
#     ece    = expected_calibration_error(y_true, y_prob)
#     acc    = df['correct'].mean()
#     print(f"\n  ── {label} ──")
#     print(f"    Binary Accuracy  : {acc:.3f}  (raw correct/total — misleading for 52% predictions)")
#     print(f"    Brier Score      : {bs:.4f}  (lower=better; 0=perfect, 0.25=random)")
#     print(f"    Log Loss         : {ll:.4f}  (lower=better)")
#     print(f"    ECE              : {ece:.4f}  (lower=better; 0=perfectly calibrated)")
#     print(f"    Avg Confidence   : {df['win_prob_predicted'].mean():.1%}")
#     return bs, ll, ece
#
# bs_1st,  ll_1st,  ece_1st  = probability_metrics(first_inning_test_data,   "1st Innings – all balls")
# bs_2nd,  ll_2nd,  ece_2nd  = probability_metrics(second_innings_test_data, "2nd Innings – all balls")
# bs_live, ll_live, ece_live = probability_metrics(second_innings_live,      "2nd Innings – live only")
#
# # ================================================================
# #  SECTION 2 – PROBABILITY BUCKETS (key insight: 52% ≠ a miss)
# # ================================================================
# print("\n" + "-"*70)
# print(" SECTION 2: WIN PROBABILITY BUCKETS")
# print(" (If model says 55%, the team should win ~55% of those balls)")
# print("-"*70)
#
# def probability_bucket_analysis(df, label):
#     tmp   = df.copy()
#     # We bucket the PROBABILITY OF THE PREDICTED WINNER
#     bins  = [0.50, 0.55, 0.60, 0.65, 0.70, 0.80, 0.90, 1.01]
#     lbls  = ['50-55%','55-60%','60-65%','65-70%','70-80%','80-90%','90-100%']
#     tmp['prob_bucket'] = pd.cut(tmp['win_prob_predicted'], bins=bins, labels=lbls, right=False)
#     summary = tmp.groupby('prob_bucket', observed=True).agg(
#         actual_win_rate=('correct', 'mean'),
#         n_balls=('correct', 'count'),
#         avg_prob=('win_prob_predicted', 'mean')
#     )
#     print(f"\n  ── {label} ──")
#     print(f"  {'Predicted Prob':>14} | {'Avg Prob':>9} | {'Actual Win%':>11} | {'# Balls':>8} | {'Gap':>6}")
#     print(f"  {'-'*60}")
#     for bkt, row in summary.iterrows():
#         gap = row['actual_win_rate'] - row['avg_prob']
#         gap_str = f"+{gap:.1%}" if gap >= 0 else f"{gap:.1%}"
#         print(f"  {str(bkt):>14} | {row['avg_prob']:>8.1%} | {row['actual_win_rate']:>10.1%} "
#               f"| {int(row['n_balls']):>8} | {gap_str:>6}")
#     return summary
#
# bucket_1st  = probability_bucket_analysis(first_inning_test_data,   "1st Innings")
# bucket_2nd  = probability_bucket_analysis(second_innings_test_data, "2nd Innings (all)")
# bucket_live = probability_bucket_analysis(second_innings_live,      "2nd Innings (live only)")
#
# # ================================================================
# #  SECTION 3 – MATCH-LEVEL FINAL PROBABILITY
# # ================================================================
# print("\n" + "-"*70)
# print(" SECTION 3: MATCH-LEVEL FINAL BALL PROBABILITY")
# print(" (The model's last prediction per match — true match verdict)")
# print("-"*70)
#
# def match_level_proba(df, label):
#     last = df.groupby('match_id').last().reset_index()
#     # Count by probability range
#     bins  = [0.50, 0.60, 0.70, 0.80, 0.90, 1.01]
#     lbls  = ['50-60%','60-70%','70-80%','80-90%','90-100%']
#     last['bucket'] = pd.cut(last['win_prob_predicted'], bins=bins, labels=lbls, right=False)
#     summary = last.groupby('bucket', observed=True).agg(
#         win_rate=('correct', 'mean'),
#         n=('correct', 'count')
#     )
#     print(f"\n  ── {label} ──")
#     print(f"  Overall match accuracy : {last['correct'].mean():.1%}  ({len(last)} matches)")
#     print(f"  Avg final confidence   : {last['win_prob_predicted'].mean():.1%}")
#     print(f"  Brier (match level)    : {brier_score_loss(last['actual_binary'], last['prob_class0']):.4f}")
#     print(f"\n  Final-ball confidence vs actual win rate:")
#     print(f"  {'Confidence':>12} | {'Win Rate':>9} | {'Matches':>8}")
#     for bkt, row in summary.iterrows():
#         print(f"  {str(bkt):>12} | {row['win_rate']:>8.1%} | {int(row['n']):>8}")
#     return last
#
# ml_1st  = match_level_proba(first_inning_test_data,   "1st Innings")
# ml_2nd  = match_level_proba(second_innings_test_data, "2nd Innings (all)")
# ml_live = match_level_proba(second_innings_live,      "2nd Innings (live only)")
#
# # ================================================================
# #  SECTION 4 – CALIBRATION AT KEY MATCH MOMENTS
# # ================================================================
# print("\n" + "-"*70)
# print(" SECTION 4: PROBABILITY AT KEY MATCH MOMENTS")
# print("-"*70)
#
# def snapshot_proba(df, label, target_over=0, target_ball=1):
#     snap = df[(df['over_number'] == target_over) & (df['over_ball_number'] == target_ball)]
#     if snap.empty:
#         snap = df[df['over_number'] == target_over].groupby('match_id').first().reset_index()
#     if snap.empty:
#         return
#     avg_conf = snap['win_prob_predicted'].mean()
#     acc      = snap['correct'].mean()
#     n        = snap['match_id'].nunique()
#     print(f"  {label:50s} | AvgConf: {avg_conf:.1%}  ActualWin%: {acc:.1%}  ({n} matches)")
#
# print("\n── 1st INNINGS ──")
# snapshot_proba(first_inning_test_data, "Start (Over 1 Ball 1)", 0, 1)
# snapshot_proba(first_inning_test_data, "Over 10",               9, 1)
# snapshot_proba(first_inning_test_data, "Over 15",              14, 1)
#
# print("\n── 2nd INNINGS (live only) ──")
# snapshot_proba(second_innings_live, "Start (Over 1 Ball 1)", 0, 1)
# snapshot_proba(second_innings_live, "Over 10",               9, 1)
# snapshot_proba(second_innings_live, "Over 15",              14, 1)
#
# # ================================================================
# #  SECTION 5 – VISUAL DASHBOARD
# # ================================================================
# fig = plt.figure(figsize=(20, 16))
# fig.suptitle("Cricket Win Prediction — Probability Calibration Dashboard",
#              fontsize=16, fontweight='bold')
# gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.50, wspace=0.38)
#
# # ── Plot 1: Calibration Curve – 1st innings ──
# ax1 = fig.add_subplot(gs[0, 0])
# for df, lbl, col in [
#     (first_inning_test_data, '1st Innings', 'steelblue'),
# ]:
#     frac_pos, mean_pred = calibration_curve(
#         df['actual_binary'], df['prob_class0'], n_bins=8, strategy='quantile')
#     ax1.plot(mean_pred, frac_pos, marker='o', label=lbl, color=col)
# ax1.plot([0, 1], [0, 1], 'k--', linewidth=0.8, label='Perfect')
# ax1.set_title("Calibration Curve – 1st Innings\n(dots near diagonal = well calibrated)")
# ax1.set_xlabel("Predicted Probability"); ax1.set_ylabel("Actual Win Rate")
# ax1.legend(fontsize=8); ax1.set_xlim(0, 1); ax1.set_ylim(0, 1)
#
# # ── Plot 2: Calibration Curve – 2nd innings ──
# ax2 = fig.add_subplot(gs[0, 1])
# for df, lbl, col in [
#     (second_innings_test_data, '2nd (all)',        'coral'),
#     (second_innings_live,      '2nd (live only)',  'seagreen'),
# ]:
#     frac_pos, mean_pred = calibration_curve(
#         df['actual_binary'], df['prob_class0'], n_bins=8, strategy='quantile')
#     ax2.plot(mean_pred, frac_pos, marker='o', label=lbl, color=col)
# ax2.plot([0, 1], [0, 1], 'k--', linewidth=0.8, label='Perfect')
# ax2.set_title("Calibration Curve – 2nd Innings")
# ax2.set_xlabel("Predicted Probability"); ax2.set_ylabel("Actual Win Rate")
# ax2.legend(fontsize=8); ax2.set_xlim(0, 1); ax2.set_ylim(0, 1)
#
# # ── Plot 3: Brier / ECE / LogLoss summary bars ──
# ax3 = fig.add_subplot(gs[0, 2])
# metrics_labels = ['1st\nInnings', '2nd\n(all)', '2nd\n(live)']
# brier_vals = [bs_1st, bs_2nd, bs_live]
# ece_vals   = [ece_1st, ece_2nd, ece_live]
# x = np.arange(len(metrics_labels))
# w = 0.35
# ax3.bar(x - w/2, brier_vals, w, label='Brier Score', color='steelblue', edgecolor='black', lw=0.5)
# ax3.bar(x + w/2, ece_vals,   w, label='ECE',         color='mediumpurple', edgecolor='black', lw=0.5)
# ax3.axhline(0.25, color='red', linestyle='--', lw=0.8, label='Random Brier=0.25')
# ax3.set_xticks(x); ax3.set_xticklabels(metrics_labels)
# ax3.set_title("Brier Score & ECE\n(lower = better)")
# ax3.set_ylabel("Score"); ax3.legend(fontsize=8)
# for i, (b, e) in enumerate(zip(brier_vals, ece_vals)):
#     ax3.text(i - w/2, b + 0.003, f'{b:.3f}', ha='center', fontsize=8)
#     ax3.text(i + w/2, e + 0.003, f'{e:.3f}', ha='center', fontsize=8)
#
# # ── Plot 4: Probability bucket accuracy – 1st innings ──
# ax4 = fig.add_subplot(gs[1, 0])
# if not bucket_1st.empty:
#     midpoints = bucket_1st['avg_prob'].values
#     actual    = bucket_1st['actual_win_rate'].values
#     bkt_lbls  = bucket_1st.index.astype(str)
#     ax4.bar(bkt_lbls, actual, color='steelblue', edgecolor='black', lw=0.5, label='Actual win%')
#     ax4.plot(bkt_lbls, midpoints, 'r--o', label='Predicted prob', markersize=5)
#     ax4.axhline(0.5, color='gray', linestyle=':', lw=0.8)
#     ax4.set_title("1st Innings – Predicted vs Actual\nWin% per Probability Bucket")
#     ax4.set_xlabel("Model's Predicted Probability")
#     ax4.set_ylabel("Actual Win Rate")
#     ax4.set_ylim(0, 1.1); ax4.legend(fontsize=8)
#     plt.setp(ax4.get_xticklabels(), rotation=30, ha='right', fontsize=8)
#
# # ── Plot 5: Probability bucket accuracy – 2nd live ──
# ax5 = fig.add_subplot(gs[1, 1])
# if not bucket_live.empty:
#     midpoints = bucket_live['avg_prob'].values
#     actual    = bucket_live['actual_win_rate'].values
#     bkt_lbls  = bucket_live.index.astype(str)
#     ax5.bar(bkt_lbls, actual, color='seagreen', edgecolor='black', lw=0.5, label='Actual win%')
#     ax5.plot(bkt_lbls, midpoints, 'r--o', label='Predicted prob', markersize=5)
#     ax5.axhline(0.5, color='gray', linestyle=':', lw=0.8)
#     ax5.set_title("2nd Innings (live) – Predicted vs Actual\nWin% per Probability Bucket")
#     ax5.set_xlabel("Model's Predicted Probability")
#     ax5.set_ylabel("Actual Win Rate")
#     ax5.set_ylim(0, 1.1); ax5.legend(fontsize=8)
#     plt.setp(ax5.get_xticklabels(), rotation=30, ha='right', fontsize=8)
#
# # ── Plot 6: Confidence distribution histogram ──
# ax6 = fig.add_subplot(gs[1, 2])
# ax6.hist(first_inning_test_data['win_prob_predicted'],   bins=20, alpha=0.6,
#          color='steelblue', label='1st Innings', edgecolor='black', lw=0.3)
# ax6.hist(second_innings_live['win_prob_predicted'],      bins=20, alpha=0.6,
#          color='seagreen',  label='2nd (live)',  edgecolor='black', lw=0.3)
# ax6.axvline(0.55, color='red', linestyle='--', lw=0.8, label='55% threshold')
# ax6.set_title("Distribution of Model Confidence\n(how often is it near 50% vs decisive?)")
# ax6.set_xlabel("Predicted Win Probability"); ax6.set_ylabel("# Balls")
# ax6.legend(fontsize=8)
#
# # ── Plot 7: Rolling avg probability + actual win rate by over (1st innings) ──
# ax7 = fig.add_subplot(gs[2, 0])
# first_per_over = (first_inning_test_data[first_inning_test_data['over_ball_number'] == 1]
#                   .groupby('over_number')[['win_prob_predicted', 'correct']].mean())
# ax7.plot(first_per_over.index + 1, first_per_over['win_prob_predicted'],
#          marker='o', label='Avg Predicted Confidence', color='steelblue')
# ax7.plot(first_per_over.index + 1, first_per_over['correct'],
#          marker='s', label='Actual Win Rate',          color='coral')
# ax7.axhline(0.5, color='gray', linestyle='--', lw=0.8)
# ax7.set_title("1st Innings – Confidence vs Actual Win%\n(by over)")
# ax7.set_xlabel("Over"); ax7.set_ylabel("Rate")
# ax7.set_ylim(0.4, 1.0); ax7.legend(fontsize=8)
#
# # ── Plot 8: Rolling avg probability + actual win rate by over (2nd live) ──
# ax8 = fig.add_subplot(gs[2, 1])
# second_per_over = (second_innings_live[second_innings_live['over_ball_number'] == 1]
#                    .groupby('over_number')[['win_prob_predicted', 'correct']].mean())
# ax8.plot(second_per_over.index + 1, second_per_over['win_prob_predicted'],
#          marker='o', label='Avg Predicted Confidence', color='seagreen')
# ax8.plot(second_per_over.index + 1, second_per_over['correct'],
#          marker='s', label='Actual Win Rate',          color='coral')
# ax8.axhline(0.5, color='gray', linestyle='--', lw=0.8)
# ax8.set_title("2nd Innings (live) – Confidence vs Actual Win%\n(by over)")
# ax8.set_xlabel("Over"); ax8.set_ylabel("Rate")
# ax8.set_ylim(0.4, 1.0); ax8.legend(fontsize=8)
#
# # ── Plot 9: Match-level confidence vs win rate (scatter) ──
# ax9 = fig.add_subplot(gs[2, 2])
# for df, lbl, col in [(ml_1st, '1st Innings', 'steelblue'), (ml_live, '2nd (live)', 'seagreen')]:
#     jitter = np.random.uniform(-0.005, 0.005, len(df))
#     ax9.scatter(df['win_prob_predicted'], df['correct'].astype(float) + jitter,
#                 alpha=0.3, s=15, label=lbl, color=col)
# ax9.axvline(0.5, color='gray', linestyle='--', lw=0.8)
# ax9.set_title("Match-level: Confidence vs Outcome\n(1=correct, 0=wrong)")
# ax9.set_xlabel("Final-ball Win Probability"); ax9.set_ylabel("Correct (1) / Wrong (0)")
# ax9.set_ylim(-0.2, 1.2); ax9.legend(fontsize=8)
#
# plt.savefig("probability_calibration_dashboard.png", dpi=150, bbox_inches='tight')
# print("\n  Dashboard saved → probability_calibration_dashboard.png")
# plt.show()
#
# print("\n" + "="*70)
# print("  PROBABILITY ANALYSIS COMPLETE")
# print("="*70)


filename = 'finalized_regression_model.pkl'
with open('model.pkl', 'wb') as file:
    pickle.dump(model, file)
with open('model_2nd.pkl', 'wb') as file:
    pickle.dump(model_2nd, file)
