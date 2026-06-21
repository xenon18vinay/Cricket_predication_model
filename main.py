import json
from pathlib import Path
import pandas as pd
import random
folder = Path(r'E:\AIML model\ipl_json')
output_csv_name = 'final_ipl_demo.csv'
pd.set_option('display.max_columns',None)
pd.set_option('display.width', None)


def get_match_date(file_path):
    with open(file_path, 'r') as f:
        d = json.load(f)
    dates = d['info'].get('dates', ['9999-99-99'])
    return dates[0]
#-----------------------------------------------------------------------
#                             Pre-Processing
#-----------------------------------------------------------------------
## Sorting the match's with respect to file name(to get sequence of match's right)
file_names = []
for file in folder.glob('*.json'):
    match_date = get_match_date(file)
    if match_date >= '2012-01-01':
        file_names.append( file)
file_names.sort(key=get_match_date)



#-----------------------------------------------------------------------
#                             GLOBAL Declaration
#-----------------------------------------------------------------------
team_elo = {'team_name':200}

all_balls_data= []
api_exact_name_map = {
    "MA Chidambaram Stadium": "MA Chidambaram Stadium",
    "MA Chidambaram Stadium, Chepauk": "MA Chidambaram Stadium",
    "MA Chidambaram Stadium, Chepauk, Chennai": "MA Chidambaram Stadium",
    "M Chinnaswamy Stadium": "M.Chinnaswamy Stadium",
    "M.Chinnaswamy Stadium": "M.Chinnaswamy Stadium",
    "M Chinnaswamy Stadium, Bengaluru": "M.Chinnaswamy Stadium",
    "Wankhede Stadium": "Wankhede Stadium",
    "Wankhede Stadium, Mumbai": "Wankhede Stadium",
    "Brabourne Stadium": "Brabourne Stadium",
    "Brabourne Stadium, Mumbai": "Brabourne Stadium",
    "Dr DY Patil Sports Academy, Mumbai": "Dr DY Patil Sports Academy",
    "Feroz Shah Kotla": "Arun Jaitley Stadium",
    "Arun Jaitley Stadium": "Arun Jaitley Stadium",
    "Arun Jaitley Stadium, Delhi": "Arun Jaitley Stadium",
    "Sardar Patel Stadium, Motera": "Narendra Modi Stadium",
    "Narendra Modi Stadium, Ahmedabad": "Narendra Modi Stadium",
    "Subrata Roy Sahara Stadium": "Maharashtra Cricket Association Stadium",
    "Maharashtra Cricket Association Stadium": "Maharashtra Cricket Association Stadium",
    "Maharashtra Cricket Association Stadium, Pune": "Maharashtra Cricket Association Stadium",
    "Punjab Cricket Association Stadium, Mohali": "Punjab Cricket Association IS Bindra Stadium",
    "Punjab Cricket Association IS Bindra Stadium": "Punjab Cricket Association IS Bindra Stadium",
    "Punjab Cricket Association IS Bindra Stadium, Mohali": "Punjab Cricket Association IS Bindra Stadium",
    "Punjab Cricket Association IS Bindra Stadium, Mohali, Chandigarh": "Punjab Cricket Association IS Bindra Stadium",
    "Rajiv Gandhi International Stadium": "Rajiv Gandhi International Stadium",
    "Rajiv Gandhi International Stadium, Uppal": "Rajiv Gandhi International Stadium",
    "Rajiv Gandhi International Stadium, Uppal, Hyderabad": "Rajiv Gandhi International Stadium",
    "Sawai Mansingh Stadium": "Sawai Mansingh Stadium",
    "Sawai Mansingh Stadium, Jaipur": "Sawai Mansingh Stadium",
    "Eden Gardens": "Eden Gardens",
    "Eden Gardens, Kolkata": "Eden Gardens",
    "Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium": "Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium",
    "Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium, Visakhapatnam": "Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium",
    "Himachal Pradesh Cricket Association Stadium": "Himachal Pradesh Cricket Association Stadium",
    "Himachal Pradesh Cricket Association Stadium, Dharamsala": "Himachal Pradesh Cricket Association Stadium",
    "Sheikh Zayed Stadium": "Sheikh Zayed Stadium",
    "Zayed Cricket Stadium, Abu Dhabi": "Sheikh Zayed Stadium",
    "Maharaja Yadavindra Singh International Cricket Stadium, Mullanpur": "Maharaja Yadavindra Singh International Cricket Stadium, Mullanpur",
    "Maharaja Yadavindra Singh International Cricket Stadium, New Chandigarh": "Maharaja Yadavindra Singh International Cricket Stadium, Mullanpur",
    "Barsapara Cricket Stadium, Guwahati": "Barsapara Cricket Stadium",
    "Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium, Lucknow": "Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium",

}
##---------------- Venue details ----------------
venue_list = {}
venue_sum = {}
venue_avg = {}
venue_1st_innings_list = {}
venue_1st_innings_avg = {}
venue_1st_innings_sum = {}
venue_2nd_innings_list = {}
venue_2nd_innings_avg = {}
venue_2nd_innings_sum = {}


##---------------- Player Details ------------------
batter_career_stats = {'name':{
    'career_runs':[],
    'total_career_runs':0,
    'out':0,
    'avg':0,
    'balls':0,
    'strike_rate_batter':0.0,
    'fours': 0,
    'sixes' : 0,
    'weighted_avg_five_match':0,
}}
bowler_career_stats = {'name':{
    'runs_conceded': 0,
    'wickets_taken':0,
    'balls_bowled':0,
    'economy':0.0,
    'strike_rate_bowling': 0,

}}

#-----------------------------------------------------------------------
#                             Functions
#-----------------------------------------------------------------------
def batter_stat_updation(batter_name_func,out=None):
    if out:
        batter_career_stats[batter_name_func]['out']+=1
    batter = match_batter_stats[batter_name_func]
    batter_career_stats[batter_name_func]['career_runs'].append(batter['runs'])
    batter_career_stats[batter_name_func]['balls'] += batter['balls']
    batter_career_stats[batter_name_func]['total_career_runs'] += batter['runs']
    batter_career_stats[batter_name_func]['avg'] = round(batter_career_stats[batter_name_func]['total_career_runs'] / max(batter_career_stats[batter_name_func]['out'], 1), 2)
    batter_career_stats[batter_name_func]['strike_rate_batter'] = round((batter_career_stats[batter_name_func]['total_career_runs'] / max(
    batter_career_stats[batter_name_func]['balls'], 1)) * 100, 2)
    batter_career_stats[batter_name_func]['fours'] += batter['fours']
    batter_career_stats[batter_name_func]['sixes'] += batter['sixes']
    batter_career_stats[batter_name_func]['dot'] += batter['dot']
    batter_career_stats[batter_name_func]['weighted_avg_five_match'] = sum(batter_career_stats[batter_name_func]['career_runs'][-5:])/5

def bowler_stat_updation(bowler_name_func):
    bowler = match_bowler_stats[bowler_name_func]
    bowler_career_stats[bowler_name_func]['runs_conceded'] += bowler['runs_conceded']
    bowler_career_stats[bowler_name_func]['wickets_taken'] += bowler['wickets_taken']
    bowler_career_stats[bowler_name_func]['balls_bowled'] += bowler['balls_bowled']
    bowler_career_stats[bowler_name_func]['economy'] = bowler_career_stats[bowler_name_func]['runs_conceded']/(max(bowler_career_stats[bowler_name_func]['balls_bowled'],1)/6)

def team_numbering(compare,team_name):
    if compare == team_name:
        return 0
    else:
        return 1

#-----------------------------------------------------------------------
#                           Data Extraction Loop
#-----------------------------------------------------------------------
for file_path in file_names:
    with open(file_path,'r') as file:
         data= json.load(file)
    if data['info']['gender'] != 'male':
        continue

    #==================== Valid match filter ==================== Checks if the match is valid
    if data['info']['outcome'].get('result') in ['no result','tie']:
        continue
    if len(data['innings'])<2:
        continue
    #==================== Team defined ====================
    batting_first_team = data['innings'][0]['team']
    batting_second_team = data['innings'][1]['team']

    if data['info']['teams'][0]==batting_first_team:
        team_zero = data['info']['teams'][0]
        team_one = data['info']['teams'][1]
    else :
        team_zero = data['info']['teams'][1]
        team_one = data['info']['teams'][0]

    players_team_zero = data['info']['players'][team_zero]
    players_team_one = data['info']['players'][team_one]


    ##==================== Match Info ====================
    batting_first_team_elo = team_elo.setdefault(batting_first_team,200)
    batting_second_team_elo = team_elo.setdefault(batting_second_team,200)
    balls_allowed = 120
    match_date = data['info']['dates']
    gender = data['info']['gender']
    match_id = file_path.stem
    city = data['info'].get('city',None)
    # Extract the raw string, then map it to the API string
    raw_venue = data['info']['venue']
    venue = api_exact_name_map.get(raw_venue, raw_venue)

    overs = data['info']['overs']
    first_inning_score = None
    second_inning_score = None
    batter_name = 'batter_name'
    bowler_name = 'bowler_name'
    non_striker_batter_name = 'batter_name'
    #...Tracking Stats...
    match_batter_stats={
        'batter_name':{
            'runs' : 0,
            'balls' : 0,
            'strike_rate_batting' : 0.0,
            'fours' : 0,
            'sixes' : 0,
            'dot': 0
        }

    }#--------------------------------------------------------------------------------------
    match_bowler_stats = {
        'bowler_name':{
            'runs_conceded': 0,
            'wickets_taken':0,
            'economy':0.0,
            'strike_rate_bowling': 0,
            'balls_bowled':0
        }
    }#--------------------------------------------------------------------------------------
    #==================== expected Probability ====================

    expected_probability_batting_first_team =1/(1+(10**((batting_second_team_elo-batting_first_team_elo)/400)))
    expected_probability_batting_second_team = 1 - expected_probability_batting_first_team

    #------------ Winner info ------
    #toss---------------------------
    toss_winner_team_name = data['info']['toss']['winner']
    toss_winner_team =   team_numbering(toss_winner_team_name,batting_first_team)
    toss_winner_choose = data['info']['toss']['decision']
    #match--------------------------
    match_winner_team_name = data['info']['outcome']['winner']
    match_win_by = data['info']['outcome'].get('by') # if there is a result (add a check if wickets or runs)
    if match_win_by:
        match_winner_team_innings = team_numbering(match_winner_team_name,batting_first_team)
    else:
        continue

    # =======================================================================
    #                           Innings loop
    # =======================================================================
    for inning in data['innings']:
        # ==================== Inning Variables ====================
        curr_batting_team = team_numbering(match_winner_team_name,inning['team']) ##check if it helps or not..............
        curr_inning_runs = 0
        curr_inning_extra=0
        target= inning.get('target',None)
        inning_ball_number = 0
        total_wicket_left = 10
        total_balls_remaining = balls_allowed - inning_ball_number
        crr=0
        rrr=None
        curr_partnership_runs = 0
        curr_partnership_balls = 0
        curr_partnership_strike_rate = 0

        if target:
            target = target['runs']
        # ==================== Each over in innings ====================
        for over in inning['overs']:
            over_number = over['over']
            ball_number_over=0
            for ball in over['deliveries']:
                # ==================== Check ball ====================
                is_ball_legal=True
                if ball.get('extras'):
                    if ball.get('extras').get('wides') or ball.get('extras').get('no_ball'):
                        is_ball_legal=False
                # ==================== Ball info ====================
                batter_name = ball['batter']
                batter_name = data.get('info',{}).get('registry',{}).get('people',{}).get(batter_name,'batter_name')
                bowler_name = ball['bowler']
                bowler_name = data.get('info',{}).get('registry',{}).get('people',{}).get(bowler_name, 'bowler_name')
                non_striker_batter_name = ball['non_striker']
                non_striker_batter_name = data.get('info',{}).get('registry',{}).get('people',{}).get(non_striker_batter_name, 'non_striker_batter_name')

                curr_ball_total_runs = ball['runs']['total']
                curr_ball_extra_runs = ball['runs']['extras']
                curr_ball_batter_runs = ball['runs']['batter']

                # ==================== Updating match Stats====================
                ball_number_over += 1

                curr_inning_runs += curr_ball_total_runs
                curr_inning_extra += curr_ball_extra_runs

                batter_career_stats.setdefault(batter_name, {
                    'career_runs': [],
                    'total_career_runs': 0,
                    'out': 0,
                    'avg': 0,
                    'balls': 0,
                    'strike_rate_batter': 0.00,
                    'fours': 0,
                    'sixes': 0,
                    'dot' : 0,
                    'weighted_avg_five_match': 0,
                })
                batter_career_stats.setdefault(non_striker_batter_name, {
                    'career_runs': [],
                    'total_career_runs': 0,
                    'out': 0,
                    'avg': 0,
                    'balls': 0,
                    'strike_rate_batter': 0.00,
                    'fours': 0,
                    'sixes': 0,
                    'dot':0,
                    'weighted_avg_five_match': 0,
                })
                bowler_career_stats.setdefault(bowler_name,{
                        'runs_conceded': 0,
                        'wickets_taken': 0,
                        'economy': 0.0,
                        'strike_rate_bowling': 0,
                        'balls_bowled': 0
                })
                curr_batter_stats = match_batter_stats.setdefault(batter_name,{
                                                           'runs':0,
                                                           'balls':0,
                                                           'strike_rate_batter':0.00,
                                                           'fours' : 0,
                                                           'sixes' : 0,
                                                           'dot' : 0,

                                                           })
                non_striker_stats = match_batter_stats.setdefault(non_striker_batter_name,{
                                                           'runs':0,
                                                           'balls':0,
                                                           'strike_rate_batter':0.00,
                                                           'fours' : 0,
                                                           'sixes' : 0,
                                                           'dot' : 0,
                                                           })
                curr_bowler_stats = match_bowler_stats.setdefault(bowler_name,{'runs_conceded': 0,
                                                                                  'balls_bowled':0,
                                                                                  'wickets_taken':0,
                                                                                  'economy':0.0,
                                                                                  'strike_rate_bowler': 0,
                                                                                 })
                curr_batter_stats['runs'] += curr_ball_batter_runs
                curr_bowler_stats['runs_conceded'] += curr_ball_total_runs
                if curr_ball_total_runs == 4:
                    curr_batter_stats['fours']+=1
                if curr_ball_total_runs == 6:
                    curr_batter_stats['sixes'] +=1
                if curr_ball_total_runs == 0:
                    curr_batter_stats['dot']+=1
                if is_ball_legal:
                    inning_ball_number+=1
                    curr_batter_stats['balls'] += 1
                    curr_bowler_stats['balls_bowled'] +=1
                curr_batter_stats['strike_rate_batter'] = round((curr_batter_stats['runs'] / max(curr_batter_stats['balls'],1)) * 100,2)
                non_striker_stats['strike_rate_batter'] = round((non_striker_stats['runs'] / max(non_striker_stats['balls'],1)) * 100,2)

                curr_bowler_stats['economy'] = curr_bowler_stats['runs_conceded']/(max(curr_bowler_stats['balls_bowled'],1)/6)
                curr_batter_boundary_percentage = ((curr_batter_stats['fours']+curr_batter_stats['sixes']) / max(curr_batter_stats['balls'],1))*100
                curr_batter_career_boundary_percentage = ((batter_career_stats[batter_name]['fours']+batter_career_stats[batter_name]['sixes'])/ max(batter_career_stats[batter_name]['balls'],1))*100
                curr_batter_dot_percentage = (curr_batter_stats['dot']/max(curr_batter_stats['balls'],1))*100
                curr_batter_career_dot_percentage = ((batter_career_stats[batter_name]['dot'])/ max(batter_career_stats[batter_name]['balls'],1))*100
                curr_batter_weighted_avg_five_match = batter_career_stats[batter_name]['weighted_avg_five_match']

                non_striker_boundary_percentage = ((non_striker_stats['fours']+non_striker_stats['sixes']) / max(non_striker_stats['balls'],1))*100
                non_striker_career_boundary_percentage = ((batter_career_stats[non_striker_batter_name]['fours']+batter_career_stats[non_striker_batter_name]['sixes'])/ max(batter_career_stats[non_striker_batter_name]['balls'],1))*100
                non_striker_dot_percentage = (non_striker_stats['dot']/max(non_striker_stats['balls'],1))*100
                non_striker_career_dot_percentage = ((batter_career_stats[non_striker_batter_name]['dot'])/ max(batter_career_stats[non_striker_batter_name]['balls'],1))*100
                non_striker_weighted_avg_five_match = batter_career_stats[non_striker_batter_name]['weighted_avg_five_match']

                curr_partnership_balls += 1
                curr_partnership_runs += curr_ball_total_runs
                curr_partnership_strike_rate = (curr_partnership_runs / curr_partnership_balls) * 100

                # ==================== Updating Wicket Stats ====================


                if ball.get('wickets'):
                    total_wicket_left -= 1
                    curr_partnership_balls=0
                    curr_partnership_runs=0
                    curr_partnership_strike_rate=0

                    wicket_info = ball['wickets'][0]
                    wicket_name = wicket_info['player_out']
                    wicket_name = data.get('info',{}).get('registry',{}).get('people',{}).get(wicket_name, 'batter_name')

                    # ==================== Career Stats Update====================

                    batter_stat_updation(wicket_name,True)

                    if wicket_info['kind'] not in ["run out", "retired hurt"]:
                       match_bowler_stats[bowler_name]['wickets_taken'] += 1

                # ==================== General Stats Update====================

                if inning_ball_number > 0:
                    crr = round(curr_inning_runs/inning_ball_number *6,2)
                balls_remaining = balls_allowed - inning_ball_number
                if target:

                    if balls_remaining > 0:
                        rrr = round((target - curr_inning_runs) / balls_remaining * 6,2)
                    else:
                        rrr = 0
                random_float = random.uniform(-1, 1)
                dict_ball={
                # ==================== Static Info ====================
                'match_id': match_id,
                'match_date' : match_date,
                'gender':gender,
                'city' : city,
                'match_winner_team_name' : match_winner_team_name,
                'match_winner_team_innings' : match_winner_team_innings,
                'toss_winner_team' : toss_winner_team,
                'toss_winner_choose' : toss_winner_choose,
                'match_overs' : overs,
                'team0_players' : players_team_zero,
                'team1_players' : players_team_one,
                'match_team0' : team_zero,
                'match_team1' : team_one,
                'match_venue_avg' : venue_avg.get(venue,0),
                'match_venue_1st_inning_avg' : venue_1st_innings_avg.get(venue,0),
                'match_venue_2nd_inning_avg' : venue_2nd_innings_avg.get(venue,0),
                'target' : target,
                'batting_first_team':batting_first_team,
                'batting_second_team':batting_second_team,
                'batting_first_team_elo':batting_first_team_elo,
                'batting_second_team_elo': batting_second_team_elo,
                'expected_probability_batting_first_team':expected_probability_batting_first_team,
                'expected_probability_batting_second_team':expected_probability_batting_second_team,
                # ==================== Player Info ====================

                'curr_batter': ball['batter'],
                'curr_bowler': ball['bowler'],
                'curr_non_striker': ball['non_striker'],

                #Match info
                'curr_batter_runs': curr_batter_stats['runs'],
                'curr_batter_balls': curr_batter_stats['balls'],
                'curr_batter_strike_rate': curr_batter_stats['strike_rate_batter'],
                'curr_non_striker_runs': non_striker_stats['runs'],
                'curr_non_striker_balls': non_striker_stats['balls'],
                'non_striker_strike_rate': non_striker_stats['strike_rate_batter'],
                'curr_bowler_economy': curr_bowler_stats['economy'],
                'bowler_run_conceded': curr_bowler_stats['runs_conceded'],
                'bowler_wicket': curr_bowler_stats['wickets_taken'],
                'curr_batter_boundary_percentage': curr_batter_boundary_percentage,
                'non_striker_boundary_percentage':non_striker_boundary_percentage,
                'curr_batter_career_boundary_percentage':curr_batter_career_boundary_percentage,
                'non_striker_career_boundary_percentage':non_striker_career_boundary_percentage,
                'curr_batter_dot_percentage' : curr_batter_dot_percentage,
                'non_striker_dot_percentage':non_striker_dot_percentage,
                'curr_partnership_balls':curr_partnership_balls,
                'curr_partnership_runs':curr_partnership_runs,
                'curr_partnership_strike_rate':curr_partnership_strike_rate,

                #Career info
                'career_batter_avg': batter_career_stats[batter_name]['avg'],
                'career_batter_strike_rate' : batter_career_stats[batter_name]['strike_rate_batter'],
                'career_non_striker_avg': batter_career_stats[non_striker_batter_name]['avg'],
                'career_non_striker_sr': batter_career_stats[non_striker_batter_name]['strike_rate_batter'],
                'career_bowler_runs_conceded': bowler_career_stats[bowler_name]['runs_conceded'],
                'career_bowler_wickets': bowler_career_stats[bowler_name]['wickets_taken'],
                'career_bowler_economy': bowler_career_stats[bowler_name]['economy'],
                'curr_batter_career_dot_percentage': curr_batter_career_dot_percentage,
                'non_striker_career_dot_percentage' : non_striker_career_dot_percentage,
                'curr_batter_weighted_avg_five_match' : curr_batter_weighted_avg_five_match,
                'non_striker_weighted_avg_five_match':non_striker_weighted_avg_five_match,


                #Over things
                'over_number':over_number,
                'over_ball_number': ball_number_over,
                'inning_balls_left' : balls_remaining,
                'curr_batting_team' : curr_batting_team,
                'innings_curr_runs': curr_inning_runs,
                'innings_curr_extra': curr_inning_extra,
                'innings_wickets_left': total_wicket_left,
                'crr':crr,
                'rrr':rrr,
                'random':random_float,

                }
                all_balls_data.append(dict_ball)

            ## bowler carreer stats updations
            bowler_stat_updation(bowler_name)
        if target:
            first_inning_score = target
            second_inning_score = curr_inning_runs

    ## Striker Batter Updating
    batter_stat_updation(batter_name)
    ## Non Striker
    batter_stat_updation(non_striker_batter_name)

    if batting_first_team == match_winner_team_name:
        team_elo[batting_first_team] = team_elo[batting_first_team] + 20*(1-expected_probability_batting_first_team)
        team_elo[batting_second_team] = team_elo[batting_second_team] + 20*(0-expected_probability_batting_second_team)
    else:
        team_elo[batting_first_team] = team_elo[batting_first_team] + 20 * (0 - expected_probability_batting_first_team)
        team_elo[batting_second_team] = team_elo[batting_second_team] + 20 * (1 - expected_probability_batting_second_team)
    if first_inning_score:
        total_score = first_inning_score + second_inning_score
        venue_list.setdefault(venue, []).append(total_score)
        venue_1st_innings_list.setdefault(venue,[]).append(first_inning_score)
        venue_1st_innings_sum[venue] = venue_1st_innings_sum.get(venue,0)+first_inning_score
        venue_1st_innings_avg[venue] = venue_1st_innings_sum[venue]//len(venue_1st_innings_list[venue])
        venue_2nd_innings_list.setdefault(venue, []).append(first_inning_score)
        venue_2nd_innings_sum[venue] = venue_2nd_innings_sum.get(venue, 0) + second_inning_score
        venue_2nd_innings_avg[venue] = venue_2nd_innings_sum[venue] // len(venue_1st_innings_list[venue])
        venue_sum[venue] = venue_sum.get(venue, 0) + total_score
        curr_avg = venue_sum[venue] // (len(venue_list[venue])*2)
        venue_avg[venue] = curr_avg
df = pd.DataFrame(all_balls_data)
df.to_csv(output_csv_name, index=False)




# =======================================================================
#              Backend related data scraping // IGNORE FOR AI MODEL
# =======================================================================
# print(team_elo)
# print(venue_avg)
# print(venue_1st_innings_avg)
# print(venue_2nd_innings_avg)
# print(batter_career_stats)
# print(bowler_career_stats)
# print(team_elo)

result = {
    'team_elo': team_elo,
    'venue_avg': venue_avg,
    'venue_1st_innings_avg': venue_1st_innings_avg,
    'venue_2nd_innings_avg': venue_2nd_innings_avg,
    'batter_career_stats': batter_career_stats,
    'bowler_career_stats': bowler_career_stats,
}

all_player_key = batter_career_stats.keys() | batter_career_stats.keys()
DEFAULT_BATTER = {
    'career_runs': [],
    'total_career_runs': 0,
    'out': 0,
    'avg': 0,
    'balls': 0,
    'strike_rate_batter': 0.0,
    'fours': 0,
    'sixes': 0,
    'dot': 0,
    'weighted_avg_five_match': 0,
}

DEFAULT_BOWLER = {
    'runs_conceded': 0,
    'wickets_taken': 0,
    'balls_bowled': 0,
    'economy': 0.0,
    'strike_rate_bowling': 0,
}

player_career_stats = {
    name: (batter_career_stats.get(name,DEFAULT_BATTER) | batter_career_stats.get(name,DEFAULT_BOWLER))
    for name in all_player_key
}


temp = pd.DataFrame.from_dict(player_career_stats,orient="index")
temp.index.name = 'cricsheet_id'
temp.reset_index(inplace=True)

temp.to_csv('player_stats',index=False)




batter_career_stats = {'name':{
    'career_runs':[],
    'total_career_runs':0,
    'out':0,
    'avg':0,          # 'career_batter_avg',
    'balls':0,
    'strike_rate_batter':0.0,   # 'career_batter_strike_rate',
    'fours': 0,
    'sixes' : 0,
    'dot':0,
    'weighted_avg_five_match':0,
}}
bowler_career_stats = {'name':{
    'runs_conceded': 0,    # 'career_bowler_runs_conceded',
    'wickets_taken':0,      # 'career_bowler_wickets',
    'balls_bowled':0,
    'economy':0.0,          # 'career_bowler_economy',
    'strike_rate_bowling': 0,

}}

