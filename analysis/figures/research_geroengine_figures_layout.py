"""Panel layouts keyed to the manuscript captions. Coordinates use a top-left origin."""
from __future__ import annotations

from figures.research_geroengine_figures_labels import CONDITIONS, METRIC_TITLES, Y_LABELS
from figures.research_geroengine_figures_sheet import Sheet
from figures.research_geroengine_figures_svgplots import parse_plot

PERFORMANCE = ("F2","F3","F4","F5","S8","S9","S10")
COMPOSITES = PERFORMANCE + ("F8","S1","S6","S11")
EXPERIMENT = {"F2":"Main (24m)", "F3":"OOD Male (18m)", "F4":"Cross-Sex Female (18m)", "F5":"Main (3m)"}
FEMALE = {"S8":"A: Male-Only Training", "S9":"B: Young-Female-Inclusive Training", "S10":"C: Female-Only Training"}
KEYS = ("state_accuracy","trajectory_alignment","variance","lfc_variance","gene_gene_cor")
COLORS = ("#d9d9d9","#525252","#2b8e70","#477ca8","#df7f20")


def condition(code):
    record = dict(CONDITIONS[EXPERIMENT.get(code,"Cross-Sex Female (18m)")])
    record["title_line"] = FEMALE.get(code, record["title_line"] or "Male 3→24 Months")
    return record


def _tick_labels(sheet, rect, axis, style):
    x,y,w,h = rect
    size = 14.5 * style["font_scale"]
    for fraction, value in axis["yticks"]:
        position = y + h*fraction
        sheet.line(x-4.2,position,x,position,.88)
        sheet.label(x-7.5,position,value,size,align="end",max_width=min(45.0, (x%300)-46.5))
    for fraction, value in axis["xticks"]:
        position = x + w*fraction
        sheet.line(position,y+h,position,y+h+4,.88)
        sheet.label(position,y+h+15,value,size,max_width=w*.47)


def _draw_axis(sheet, rect, axis, style):
    x,y,w,h=rect
    sheet.set_clip(rect)
    for element in axis["primitives"]:
        kwargs = {k:element[k] for k in ("stroke","fill","alpha","clip")}
        kwargs["width"] = element["width"]*.81
        if element["type"]=="circle":
            u,v=element["center"]
            sheet.shape([(x+u*w,y+v*h)],radius=element["radius"],**kwargs)
        else:
            pts=[(x+u*w,y+v*h) for u,v in element["points"]]
            sheet.shape(pts, closed=element["closed"], **kwargs)
    _tick_labels(sheet,rect,axis,style)


def _ylabel(sheet, key, x, center, h, size):
    label=Y_LABELS[key].replace("$R^2$","R²").replace(r"$\mathrm{MMD}^2$","MMD²")
    lines=label.splitlines()
    for i,line in enumerate(lines):
        xx=x+(i-(len(lines)-1)*.5)*size*1.04
        if "$R_{" not in line:
            sheet.label(xx,center,line,size,vertical=True,max_width=h+4)
            continue
        # Keep the subscript a separate editable glyph run in PDF and SVG.
        from reportlab.pdfbase.pdfmetrics import stringWidth
        prefix,rest=line.split("$R_{")
        sub,tail=rest.split("}$")
        segments=[(prefix+"R",size,0),(sub,size*.74,.24*size),(tail,size,0)]
        lengths=[stringWidth(a,"LiberationSans-Regular",b) for a,b,_ in segments]
        pos=center+sum(lengths)/2
        for (tx,sz,delta),n in zip(segments,lengths):
            sheet.label(xx+delta,pos-n/2,tx,sz,vertical=True)
            pos-=n


def _record(s, key, rect, axes, source):
    s.frames.append(dict(metric=key,rect=list(rect),source=source,
                        ticks=[dict(x=a["xticks"],y=a["yticks"]) for a in axes],
                        primitives=sum(len(a.get("primitives",[])) for a in axes)))


def _chart(s, key, rect, axes, style, source):
    """Fit the complete plot frame, preserving each component of a broken y-axis."""
    x,y,w,h=rect
    _record(s,key,rect,axes,source)
    if len(axes)==1:
        _draw_axis(s,rect,axes[0],style)
    elif len(axes)==2 and not axes[0]["xticks"] and axes[1]["xticks"]:
        h1,h2=[ax["box"][3] for ax in axes]
        gap=style["break_gap"]
        top=(h-gap)*h1/(h1+h2)
        _draw_axis(s,(x,y,w,top),axes[0],style)
        _draw_axis(s,(x,y+top+gap,w,h-gap-top),axes[1],style)
    else:
        raise ValueError("Unrecognized split in "+source)


def _reviewed_axis(s, key, rect, source, path, style):
    """Retain source ink inside measured spines. Tick anchors are measured, never inferred from data."""
    x,y,w,h=rect
    axis=source["scale"]
    _record(s,key,rect,[axis],path.name)
    s.place(path,rect,crop=tuple(axis["crop"]),stretch=True)
    s.line(x,y,x,y+h,.9)
    s.line(x,y+h,x+w,y+h,.9)
    _tick_labels(s,rect,axis,style)


def _heading(s, code, style):
    rec=condition(code)
    fs=style["font_scale"]
    s.section("key")
    s.label(12,20,rec["title_line"],19*fs,True,"start",max_width=387)
    entries=[(rec["young"],COLORS[0])]
    if code not in FEMALE:
        entries.append((rec["old"],COLORS[1]))
    entries.extend(zip(("VAE","PCA","ALS"),COLORS[2:]))
    for i,(tx,color) in enumerate(reversed(entries)):
        if i<3:
            x=960+(2-i)*80
            length=49
        else:
            x=411+(4-i)*274
            length=244
        s.bar(x,14,20,12,color,.7)
        s.label(x+26,20,tx,14.8*fs,align="start",max_width=length)
    s.line(12,39,1188,39,1,"#9ca6a9")


def render_performance(code, source, fixed, spec, style, stem):
    h,w=style["axis_height"],style["axis_width"]
    gap=style["row_gap"]
    fs=style["font_scale"]
    row1=96
    row2=row1+h+gap+66
    lower=row2+h+gap+20
    height=lower+470
    s=Sheet(stem,height,style,condition(code)["title_line"])
    _heading(s,code,style)
    def letter(x,y,name):
        s.section(name)
        s.label(x+10,y,name,style["letter_size"],True,"start")
    def frame(x,y):
        return (x+186-w/2,y,w,h)
    def heading(x,y,key):
        lines=METRIC_TITLES[key].splitlines()
        for i,tx in enumerate(lines):
            s.label(x+162,y+(i-(len(lines)-1)/2)*18,tx,16.7*fs,True,max_width=258)
    def metric(x,y,tag,key):
        letter(x,y-31,tag)
        heading(x,y-29,key)
        rect=frame(x,y)
        _ylabel(s,key,x+19,y+h/2,h,15.1*fs)
        if key in source:
            svg=source[key]
            _chart(s,key,rect,parse_plot(svg),style,svg.name)
        else:
            filename=code+("/cosine.png" if key=="cosine" else "/state.png")
            _reviewed_axis(s,key,rect,spec["fixed"][filename],fixed/filename,style)
    for pos,key in enumerate(KEYS[:4]):
        metric(300*pos,row1,"abcd"[pos],key)
    metric(0,row2,"e","gene_gene_cor")
    if code=="F4":
        metric(300,row2,"f","cosine")
    # Keep the MMD pair adjacent. The two sides have different references and y scales.
    x=600 if code=="F4" else 300
    letter(x,row2-33,"g" if code=="F4" else "f")
    s.label(x+313,row2-53,METRIC_TITLES["mmd"],17*fs,True)
    mmd=parse_plot(source["mmd"])
    if len(mmd)!=3:
        raise ValueError("Expected broken observed MMD and a continuous reconstructed-reference axis")
    _ylabel(s,"mmd",x+18,row2+h/2,h,15.1*fs)
    for i,(desc,axes) in enumerate([("observed_target",mmd[:2]),("reconstructed_target",mmd[2:])]):
        rect=frame(x+300*i,row2)
        for j,tx in enumerate(condition(code)[desc].splitlines()):
            s.label(rect[0]+w/2,row2-34+17*j,tx,15.2*fs,True,max_width=241)
        _chart(s,"mmd_"+desc,rect,axes,style,source["mmd"].name)
    if code!="F4":
        # Only the input is an observed comparator in the MMD pair.
        s.section("mmd-key")
        tx=condition(code)["input"]
        for i,(name,col) in enumerate([(tx,COLORS[1 if code=="F5" else 0]),*zip(("VAE","PCA","ALS"),COLORS[2:])]):
            cy=row2+h/2-39+i*26
            s.bar(923,cy-6,24,12,col,.7)
            s.label(956,cy,name,14.8*fs,align="start",max_width=235)
    s.line(12,lower-1,1188,lower-1,1,"#c1c8cb")
    for col,kind in enumerate(["scatter","pca"]):
        offset=600*col
        tag=("hi" if code=="F4" else "gh")[col]
        s.section(tag)
        for index,cell in enumerate(["mic","hsc"]):
            path=fixed/code/f"{kind}_{cell}.png"
            s.place(path,(offset+15,lower+22+index*225,571,213),trim=True,name=path.name,top_align=True)
        s.label(offset+10,lower+18,tag,style["letter_size"],True,"start")
    return s.finish()


def render_other(code, sources, fixed, style, stem):
    """Layout complete panels. Identical slots within each row, with no plot-image warping."""
    height={"F8":579,"S6":752,"S11":673,"S1":480}[code]
    s=Sheet(stem,height,style,code+" | GeroEngine")
    def panel(name,path,x,y,w,h,label=None):
        s.section(name)
        if label is not None:
            s.label(x+4,y+19,label,style["letter_size"],True,"start")
        s.place(path,(x+26,y+8,w-34,h-16),trim=True)
    if code=="F8":
        for i,label in enumerate("ab"):
            panel(label,sources[i],i*600,0,600,260,label)
        for i,file in enumerate(("change","correlation_clamped","correlation_noclamp")):
            panel("cde"[i],fixed/"F8"/(file+".png"),i*400,264,400,310,"cde"[i])
    elif code=="S1":
        # Both locked 7398 x 3409 panels have a blank gutter at x=4665..4867.
        # Reflow the full legend below each plot. Preserve the B106 float height.
        for i,path in enumerate(sources):
            tag="AB"[i]
            s.section(tag)
            s.label(600*i+7,23,tag,style["letter_size"],True,"start")
            s.place(path,(600*i+30,10,555,371),crop=(0,0,4750,3409),trim=True)
            s.place(path,(600*i+130,391,355,80),crop=(4750,0,7398,3409),trim=True)
    elif code=="S6":
        for i,path in enumerate(sources):
            tag="AB"[i//2]
            panel(tag+str(1+i%2),path,(i%2)*600,(i//2)*376,600,376,tag if i%2==0 else None)
    else:
        step=height/2
        for i,path in enumerate(sources):
            tag="abcd"[i]
            panel(tag,path,(i%2)*600,(i//2)*step,600,step,tag)
    return s.finish()

