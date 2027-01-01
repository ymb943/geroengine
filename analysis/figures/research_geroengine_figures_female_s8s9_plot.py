"""Individual matplotlib panels and vector/raster composition; no new scores.

Every statistical chart is a separate figure. Composite plates preserve S8/S9
method colors and metric order, without turning repeated fits into replicates.
"""
from __future__ import annotations
import re
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from figures import research_geroengine_figures_female_s8s9 as data

NS='http://www.w3.org/2000/svg'
ET.register_namespace('',NS)
MARKERS=['o','s','^','D']
METRIC_SPEC=[('A','pearson_squared','Mean-state accuracy',r'Mean-expression $r^2$'),
    ('B','shift_pearson','Directional trajectory alignment',r'Mean-expression shift $r$'),
    ('C','output_variance','Gene-wise expression variance','Mean gene-wise variance'),
    ('D','shift_variance','Gene-wise shift variance','Mean gene-wise shift variance'),
    ('G','mmd_legacy','Distributional agreement','MMD to observed old target')]


def apply_style():
    # Values/palette traceable to the original figure source. Font files are NOT distributed.
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans'],
        'font.size':10,'axes.titlesize':10,'axes.labelsize':10,'xtick.labelsize':9,
        'ytick.labelsize':9,'legend.fontsize':8,'axes.spines.top':False,
        'axes.spines.right':False,'axes.linewidth':1.0,'svg.fonttype':'none',
        'savefig.transparent':False})


def save_single(fig,root,basename,dpi):
    from figures.research_geroengine_figures_lib_base import scale_fig_fonts
    scale_fig_fonts(fig)
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    fig.savefig(root/(basename+'.png'),dpi=dpi)
    fig.savefig(root/(basename+'.svg'))
    plt.close(fig)
    return {'png':root/(basename+'.png'),'svg':root/(basename+'.svg')}


def metric_limits(donors,metric):
    values=donors[donors.method.isin(data.METHODS+['identity'])][metric].to_numpy(float)
    values=values[np.isfinite(values)]
    if not len(values): raise ValueError('No finite values for '+metric)
    if metric=='pearson_squared': return max(0,float(values.min())-0.035),1.01
    if metric=='shift_pearson': return min(-0.1,float(values.min())-0.07),min(1.05,max(.85,float(values.max())+.08))
    return 0,max(float(values.max())*1.22,1e-8)


def plot_metric(donors,arm,metric,letter,title,ylabel,root,dpi,limits,old_refs=None):
    rows=donors[donors.arm.eq(arm)]
    methods=(['identity'] if metric in ('output_variance','mmd_legacy') else [])+data.METHODS
    if metric=='output_variance' and old_refs is not None and len(old_refs): methods=['identity','old_reference']+data.METHODS
    fig=plt.figure(figsize=(3.35,3.45));ax=fig.add_subplot(111)
    fig.subplots_adjust(left=.21,right=.97,bottom=.28,top=.76)
    cts=[x for x in ['microglia','hsc'] if x in set(rows.cohort)]
    width=.75/len(methods)
    targets=sorted(rows.Target_Old_Female.unique())
    for ci,c in enumerate(cts):
        for mi,m in enumerate(methods):
            if m=='old_reference':
                g=old_refs[old_refs.cohort.eq(c)].set_index('Target_Old_Female')['output_variance']
            else:g=rows[(rows.cohort==c)&(rows.method==m)].set_index('Target_Old_Female')[metric]
            if set(g.index)!=set(targets) or g.index.duplicated().any(): raise ValueError('Missing donor in metric panel.')
            vals=g.loc[targets].to_numpy(float)
            x=ci+(mi-(len(methods)-1)/2)*width
            ax.bar(x,float(np.mean(vals)),width=width*.84,color=data.PALETTE[m],alpha=.55,zorder=2,
                   edgecolor=data.PALETTE[m],linewidth=.7)
            for ti,val in enumerate(vals):
                ax.scatter([x],[val],marker=MARKERS[ti],s=17,facecolor=data.PALETTE[m],edgecolor='black',linewidth=.4,zorder=3)
    ax.set_xticks(range(len(cts)),[data.COHORTS[c] for c in cts]);ax.set_ylabel(ylabel)
    hi=limits[1]
    if metric=='output_variance' and old_refs is not None and len(old_refs):hi=max(hi,float(old_refs.output_variance.max())*1.22)
    ax.set_ylim(limits[0],hi)
    if metric=='shift_pearson': ax.axhline(0,linestyle=':',color='0.45',linewidth=.8,zorder=1)
    ax.set_title(title+'\nFemale 3→18 m',fontweight='bold',pad=12)
    handles=[Line2D([0],[0],color=data.PALETTE[m],lw=5,label=data.METHOD_LABELS[m]) for m in methods]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.54,.01),ncol=3,frameon=False,columnspacing=1.0)
    fig.text(.015,.965,letter,fontweight='bold',fontsize=18,ha='left',va='top')
    return save_single(fig,root,f'{arm}__{letter}__{metric}',dpi)


def compose(panels,texts,width,height,root,name,dpi):
    """Place individual panels into SVG (vector) and PNG (raster) plates.

    panels: [(paths,x,y,w,h)]; texts: [(text,x,y,size,weight)].
    """
    svg=ET.Element('{'+NS+'}svg',{'width':str(width),'height':str(height),
        'viewBox':f'0 0 {width} {height}'})
    ET.SubElement(svg,'{'+NS+'}rect',{'width':'100%','height':'100%','fill':'white'})
    canvas=Image.new('RGB',(width,height),'white')
    for index,(paths,x,y,w,h) in enumerate(panels):
        node=ET.fromstring(Path(paths['svg']).read_text())
        raw=ET.tostring(node,encoding='unicode')
        ids=re.findall(r'\bid="([^"]+)"',raw)
        for old in sorted(set(ids),key=len,reverse=True):
            new=f'p{index}_{old}'
            raw=raw.replace('id="'+old+'"','id="'+new+'"').replace('#'+old+')','#'+new+')').replace('href="#'+old+'"','href="#'+new+'"')
        node=ET.fromstring(raw)
        node.attrib.update({'x':str(x),'y':str(y),'width':str(w),'height':str(h),'preserveAspectRatio':'xMidYMid meet'})
        svg.append(node)
        image=Image.open(paths['png']).convert('RGB')
        scale=min(float(w)/image.width,float(h)/image.height)
        image=image.resize((max(1,round(image.width*scale)),max(1,round(image.height*scale))),Image.Resampling.LANCZOS)
        canvas.paste(image,(int(x+(w-image.width)/2),int(y+(h-image.height)/2)))
    # Text is drawn as a separate matplotlib strip, so labels stay consistent
    # in PNG and SVG without bundling any font files.
    for i,(text,x,y,size,weight) in enumerate(texts):
        t=ET.SubElement(svg,'{'+NS+'}text',{'x':str(x),'y':str(y),'font-family':'DejaVu Sans, sans-serif',
            'font-size':str(size),'font-weight':weight,'fill':'#111111'})
        t.text=text
    from PIL import ImageDraw,ImageFont
    from matplotlib.font_manager import findfont,FontProperties
    draw=ImageDraw.Draw(canvas)
    for text,x,y,size,weight in texts:
        fp=findfont(FontProperties(family='DejaVu Sans',weight=weight))
        font=ImageFont.truetype(fp,int(size))
        draw.text((x,y),text,font=font,fill='#111111',anchor='ls')
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    canvas.save(root/(name+'.png'),dpi=(dpi,dpi))
    ET.ElementTree(svg).write(root/(name+'.svg'),encoding='utf-8',xml_declaration=True)
    return [str(root/(name+'.png')),str(root/(name+'.svg'))]


def summary_plate(panels,arm,root,dpi):
    width=3600;height=965
    specs=[(panels[arm][letter],j*720,180,720,745) for j,(letter,*_) in enumerate(METRIC_SPEC)]
    texts=[(data.LABELS[arm]+' | Clamped female 3→18-month prediction',45,62,36,'bold'),
       (data.TASKS[arm],45,110,26,'normal'),
       ('Bars = two target-donor means; circles = 18_46_F; squares = 18_47_F. Repeated fits/seeds are averaged; no inferential p-values.',45,157,22,'normal'),
       ('S8/S9-style supported panels A–D and G. E/F and reconstructed-reference MMD were not calculated; see PANEL_COVERAGE.csv.',45,949,21,'normal')]
    return compose(specs,texts,width,height,root,arm+'__clamped_summary',dpi)


def scatter_panel(arrays,method,root,name,dpi):
    fig=plt.figure(figsize=(2.75,3.0));ax=fig.add_subplot(111)
    fig.subplots_adjust(left=.24,right=.97,top=.86,bottom=.23)
    means={k:v.mean(0) for k,v in arrays.items()}
    x=means['target'];y=means[method]
    lo=min(float(means[k].min()) for k in ['target']+data.METHODS)
    hi=max(float(means[k].max()) for k in ['target']+data.METHODS)
    pad=(hi-lo)*.045;lo-=pad;hi+=pad
    ax.scatter(x,y,s=3.5,color='#D95F02',alpha=.55,edgecolors='none')
    ax.plot([lo,hi],[lo,hi],linestyle='--',color='0.25',linewidth=1)
    r=data.corr(x,y);ax.text(.04,.97,f'$r^2$ = {r*r:.3f}\n$r$ = {r:.3f}',transform=ax.transAxes,va='top',fontsize=9)
    ax.set_xlim(lo,hi);ax.set_ylim(lo,hi);ax.set_aspect('equal',adjustable='box')
    ax.set_title(data.METHOD_LABELS[method],fontweight='bold');ax.set_xlabel('Observed old mean expression')
    ax.set_ylabel('Predicted old mean expression')
    return save_single(fig,root,name,dpi)


def manifold_panel(coordinates,groups,method,seen,root,name,dpi):
    fig=plt.figure(figsize=(2.75,3.0));ax=fig.add_subplot(111)
    fig.subplots_adjust(left=.14,right=.98,top=.86,bottom=.23)
    for g,col,alpha in [('source','#4DAF4A',.35),('target','#0954A0',.35),(method,'#D95F02',.6)]:
        xy=coordinates[groups==g];ax.scatter(xy[:,0],xy[:,1],s=3.5,color=col,alpha=alpha,edgecolors='none')
    ax.set_xticks([]);ax.set_yticks([]);ax.set_xlabel('PCA 1');ax.set_ylabel('PCA 2')
    lo=coordinates.min(0);hi=coordinates.max(0);pad=(hi-lo)*.03
    ax.set_xlim(lo[0]-pad[0],hi[0]+pad[0]);ax.set_ylim(lo[1]-pad[1],hi[1]+pad[1])
    ax.set_title(data.METHOD_LABELS[method],fontweight='bold')
    return save_single(fig,root,name,dpi)


def example_plate(metric_panels,example_panels,arm,target,rows,root,dpi):
    width=3600;height=2510
    specs=[(metric_panels[arm][letter],j*720,178,720,742) for j,(letter,*_) in enumerate(METRIC_SPEC)]
    texts=[(data.LABELS[arm]+' | Clamped female 3→18-month prediction',45,62,36,'bold'),
       (data.TASKS[arm],45,110,26,'normal'),
       ('Top: circles = 18_46_F, squares = 18_47_F. Bottom: fixed young donor/seed; each older target is shown separately.',45,153,21,'normal')]
    for ci,c in enumerate(['microglia','hsc']):
        q=rows[(rows.cohort==c)&(rows.arm==arm)&(rows.Target_Old_Female==target)]
        if q.empty:continue
        row=q.iloc[0];y=1005+ci*682
        desc=f'{data.COHORTS[c]} | {row.Input_Young_Female} → {target} | seed {row.seed} | training pair {row.pair_index}'
        texts += [('H  Mean gene-expression concordance',45,y-40,29,'bold'),
                  ('I  Joint 2D PCA projection (illustrative)',1830,y-40,29,'bold'),
                  (desc,45,y+4,23,'normal')]
        for mi,m in enumerate(data.METHODS):
            x=mi*600;key=(c,arm,target,m)
            specs.append((example_panels[key]['scatter'],x,y+40,600,610))
            specs.append((example_panels[key]['pca'],1800+x,y+40,600,610))
    texts.extend([
      ('PCA display colors: green = young female input; blue = observed older female; orange = simulated old. Young inputs were seen in the inclusive arm.',45,2400,21,'normal'),
      ('Original S9 E/F and G-right are not reproduced: gene–gene correlation, latent cosine and reconstructed-target MMD were not calculated.',45,2441,21,'normal'),
      ('No neural-network fitting, new predictions or score-selected examples. Display PCA uses observed and simulated cells for visualization only.',45,2482,21,'normal')])
    return compose(specs,texts,width,height,root,arm+'__'+target+'__clamped_S8S9_supported',dpi)


def control_panel(donors,cohort,metric,root,dpi):
    fig=plt.figure(figsize=(9.5,4.2));ax=fig.add_subplot(111)
    fig.subplots_adjust(left=.09,right=.99,bottom=.28,top=.82)
    targets=sorted(donors.Target_Old_Female.unique());methods=data.CONTROLS;width=.14
    for ai,arm in enumerate(data.ARMS):
        for mi,m in enumerate(methods):
            t=donors[(donors.cohort==cohort)&(donors.arm==arm)&(donors.method==m)].set_index('Target_Old_Female')
            if t.empty:continue
            vals=t.loc[targets,metric].to_numpy(float);x=ai+(mi-2)*width
            ax.bar(x,np.mean(vals),width=width*.85,color=data.PALETTE[m],alpha=.5)
            for ti,y in enumerate(vals):ax.scatter([x],[y],marker=MARKERS[ti],s=27,color=data.PALETTE[m],edgecolors='black',linewidth=.5)
    ax.set_xticks(range(3),['Male-only','Male + young females','Female-only'])
    ax.set_ylabel({'mean_rmse':'Mean-expression RMSE','mmd_legacy':'MMD to observed older female'}[metric])
    ax.set_ylim(bottom=0);ax.set_title(data.COHORTS[cohort]+' | Clamped prediction and controls\nBars average two target donors; markers show each donor',fontweight='bold')
    handles=[Line2D([0],[0],color=data.PALETTE[m],lw=6,label=data.METHOD_LABELS[m]) for m in methods]
    handles += [Line2D([0],[0],color='black',linestyle='none',marker=MARKERS[i],label=t) for i,t in enumerate(targets)]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.52,.01),ncol=4,frameon=False)
    return save_single(fig,root,cohort+'__clamped_controls__'+metric,dpi)
