"""Plot goal and no-goal Grad-CAM for the saved models; no retraining.

Uses Killian's rasterizer and the same event order as his dataset builder.
Downloads only the five example matches, then checks predictions against
Janya's saved CSVs before plotting. Run from the repository root with:
    python -m scripts.plot_gradcam_janya
Use the saved scikit-learn version (1.6.1) to load the preprocessor.
"""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import tensorflow as tf
from tensorflow import keras
import numpy as np,pandas as pd
from src.data import load_shots
from src.raster import rasterize
from src.features import tabular_frame,make_preprocessor
import os
os.chdir(ROOT)
cases=pd.read_csv('results/janya_gradcam_examples.csv')
models={k:keras.models.load_model('models/'+k+'_janya.keras') for k in ['cnn','hybrid']}
# Reconstruct just the selected test matches, in the dataset builder's event order.
shots_by_mid={}
for mid in sorted(cases.match_id.unique()):
 shots=[(s,f) for s,f in load_shots(int(mid)) if s['shot']['type']['name']!='Penalty' and s['period']!=5]
 shots_by_mid[int(mid)]=shots
 print('Downloaded',mid,len(shots),flush=True)
# Load the fitted preprocessor saved by the training notebook.
import pickle
with open('models/hybrid_janya_preprocessor.pkl','rb') as f: prep=pickle.load(f)

results=[];arrays={}
for _,case in cases.iterrows():
 kind=case.model;row=int(case.row);mid=int(case.match_id)
 df=pd.read_csv(f'results/preds_{kind}_janya.csv').sort_values('row')
 match=df[df.match_id==mid]
 shots=shots_by_mid[mid]
 assert len(match)==len(shots),(len(match),len(shots))
 idx=match.row.tolist().index(row)
 shot,frame=shots[idx]
 grid=rasterize(shot,frame)
 assert int(shot['shot']['outcome']['name']=='Goal')==case.goal
 m=dict(x=shot['location'][0],y=shot['location'][1],body_part=shot['shot']['body_part']['name'],technique=shot['shot']['technique']['name'],shot_type=shot['shot']['type']['name'],play_pattern=shot['play_pattern']['name'],under_pressure=shot.get('under_pressure',False),one_on_one=shot['shot'].get('one_on_one',False),first_time=shot['shot'].get('first_time',False),open_goal=shot['shot'].get('open_goal',False))
 inp={'pitch':grid[None]}
 if kind=='hybrid':inp['tabular']=prep.transform(tabular_frame([m])).astype(np.float32)
 model=models[kind]
 prob=float(model(inp,training=False).numpy()[0,0])
 assert abs(prob-case.p)<2e-5,(prob,case.p)
 probe=keras.Model(model.inputs,[model.get_layer('last_conv').output,model.get_layer('goal_logit').output])
 with tf.GradientTape() as tape:
  conv,logit=probe(inp,training=False);target=logit[:,0]
 grad=tape.gradient(target,conv)
 weights=tf.reduce_mean(grad,axis=(1,2),keepdims=True)
 raw=tf.reduce_sum(conv*weights,axis=-1)[0].numpy()
 print(kind,row,'p',prob,'grads',float(tf.reduce_max(tf.abs(grad))),'CAM range',raw.min(),raw.max(),flush=True)
 results.append(dict(model=kind,row=row,p=prob,cam_min=float(raw.min()),cam_max=float(raw.max()),max_abs_gradient=float(tf.reduce_max(tf.abs(grad)))))
 arrays[f'{kind}_{row}_grid']=grid
 arrays[f'{kind}_{row}_cam']=raw
np.savez_compressed('results/janya_gradcam_checked_arrays.npz',**arrays)
pd.DataFrame(results).to_csv('results/janya_gradcam_checks.csv',index=False)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def draw_pitch(ax, grid, heat):
    image = ax.imshow(heat, origin='lower', extent=(55,120,0,80), cmap='magma',
                      vmin=0, vmax=1, alpha=0.7, aspect='equal')
    ax.plot([55,120,120,55,55],[0,0,80,80,0],color='black',lw=1)
    ax.plot([120,102,102,120],[18,18,62,62],color='gray',lw=1)
    ax.plot([120,120],[36,44],color='limegreen',lw=4)
    styles=[('Shooter','#ff1493','*'),('Teammate','#18b8c1','o'),
            ('Opponent','#583eab','x'),('Goalkeeper','#f2b900','s')]
    for ch,(label,color,marker) in enumerate(styles):
        rr,cc=np.where(grid[...,ch]>0)
        ax.scatter(55+(cc+.5)*65/32,(rr+.5)*80/40,s=35*grid[rr,cc,ch],
                   c=color,marker=marker,label=label)
    ax.set(xlim=(54,122),ylim=(-1,81),xlabel='Pitch x',ylabel='Pitch y')
    return image

for kind in ['cnn','hybrid']:
    selected=cases[cases.model==kind]
    fig,axes=plt.subplots(2,3,figsize=(11,10),layout='constrained')
    for col,(_,case) in enumerate(selected.iterrows()):
        row=int(case.row)
        grid=arrays[f'{kind}_{row}_grid']
        raw=arrays[f'{kind}_{row}_cam']
        for line,sign in enumerate([1,-1]):
            heat=np.maximum(sign*raw,0)
            maximum=float(heat.max())
            if maximum>0:heat=heat/maximum
            heat=tf.image.resize(heat[None,...,None],(40,32))[0,...,0].numpy()
            ax=axes[line,col]
            image=draw_pitch(ax,grid,heat)
            target='Toward goal' if sign==1 else 'Toward no goal'
            ax.set_title(f'{target} | {case.example}\nrow {row}, xG={case.p:.3f}, goal={int(case.goal)}'
                         + ('\nNo positive signal' if maximum==0 else ''),fontsize=10)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=4,fontsize=9)
    fig.colorbar(image,ax=axes.ravel().tolist(),label='Within-map normalized positive Grad-CAM',shrink=.7)
    fig.suptitle(kind.upper()+': goal and no-goal Grad-CAM (same saved models)')
    fig.savefig(f'figures/janya_gradcam_{kind}_two_targets.png',dpi=170,facecolor='white')
    plt.close(fig)
print('Saved two-target Grad-CAM figures. No model weights or prediction CSVs were changed.')
