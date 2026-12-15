"""Per-round human cooperation by condition (mean over groups of the cooperation rate among present players).
usage: python human_traj.py <osf_dir> <out_json>"""
import json, sys, pandas as pd
root = sys.argv[1] if len(sys.argv) > 1 else 'osf'
C = pd.concat([pd.read_csv(f'{root}/{k}_cooperation_data.csv')[['Group', 'Condition', 'Round', 'Player', 'Cooperation']] for k in ['baseline', 'evaluation', 'validation']])
short = {'Static network': 'static', 'Random rec.': 'random', 'Coop. clustering': 'clustering', 'GraphNet planner': 'graphnet',
         'Encourag. planner': 'encouragement', 'Neutral planner': 'neutral', 'Max connectivity': 'maxconn', 'Max. connectivity': 'maxconn'}
C['cond'] = C.Condition.map(short)
gr = C.groupby(['cond', 'Group', 'Round']).Cooperation.mean().groupby(['cond', 'Round']).mean()
json.dump({c: gr[c].values.round(4).tolist() for c in gr.index.levels[0]}, open(sys.argv[2] if len(sys.argv) > 2 else 'human_traj.json', 'w'))
