"""Compose publication figures from verified GeroEngine results, without rerunning inference."""
from __future__ import annotations

import csv
from itertools import combinations
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import time
import xml.etree.ElementTree as ET

from research_geroengine_base import ResearchGeroengineBaseCommand

ASSETS = Path(__file__).resolve().parent / "assembly_assets"
SPEC = ASSETS / "assembly_inputs.json"
EXPECTED_SPEC = "1c64e8789dff1c5cd436ae6436c05a1bc9a5988968e5d6726652a4442c6975ae"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save(path, data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)


def checked_spec():
    if digest(SPEC)!=EXPECTED_SPEC:
        raise ValueError("Assembly source manifest changed. Recheck the panel inventory.")
    return json.loads(SPEC.read_text(encoding="utf-8"))


def get_style(app):
    parameters = {
        "width_mm": (120,210,float), "dpi": (200,900,int),
        "axis_width": (176,203,int), "axis_height": (150,205,int),
        "row_gap": (26,55,int), "break_gap": (10,16,int),
        "font_scale": (.9,1.04,float), "letter_size": (21,27,int),
    }
    style={}
    for name,(lo,hi,convert) in parameters.items():
        value=convert(getattr(app,"assembly_"+name))
        if not math.isfinite(value) or not lo<=value<=hi:
            raise ValueError(f"assembly_{name} must be between {lo} and {hi}.")
        style[name]=value
    return style


def selected(app,spec):
    keys=list(spec["artwork"])
    if app.assembly_figures=="all":
        return keys
    choice=[k.strip() for k in app.assembly_figures.split(",")]
    if len(set(choice))!=len(choice) or any(k not in keys for k in choice):
        raise ValueError("Choose 'all' or unique, comma-separated IDs F1–F8 and S1–S12.")
    return choice


def validate_assembly(config):
    """Validate routing and isolation before the base command creates the output."""
    if (config.mode_main!=["figures","assemble"] or config.mode!="figures"
            or config.mode_main_joined!="figures__assemble" or config.mode_run!=[""]
            or config.mode_run_joined or config.app.code_name!="figures"):
        raise ValueError("Expected figures__assemble and an empty mode_run.")
    spec=checked_spec()
    if config.app.assembly_source_label!=spec["source_label"]:
        raise ValueError("The selected run is not the verified input for this layout.")
    if not re.fullmatch(r"\d{4}(?:_\d{2}){5}",config.time_label):
        raise ValueError("Expected the timestamp format YYYY_MM_DD_HH_MM_SS.")
    base=Path(config.app.assembly_root)
    output=Path(config.output_dir)
    if not base.is_absolute() or not output.is_absolute() or not base.is_dir():
        raise ValueError("Expected absolute paths and an existing result root.")
    if (output.resolve()!=base.resolve()/config.mode_main_joined/config.time_label
            or ASSETS.resolve().is_relative_to(output.resolve()) or output.resolve().is_relative_to(ASSETS.resolve())):
        raise ValueError("Require an isolated <root>/figures__assemble/<new time label>.")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("Refusing to overwrite an earlier result: "+str(output))
    get_style(config.app)
    selected(config.app,spec)


def verify_inputs(spec,run):
    checks={}
    for prefix,root,pairs in (
        ("run",run,spec["source_sha256"]),
        ("fixed",ASSETS/"fixed",{f:rec["sha256"] for f,rec in spec["fixed"].items()}),
        ("unchanged",ASSETS/"unchanged",{spec["artwork"][k]:v for k,v in spec["templates"].items()})):
        for rel,expected in pairs.items():
            path=root/rel
            if not path.is_file():
                raise FileNotFoundError(f"Required input missing: {path}")
            actual=digest(path)
            if actual!=expected:
                raise ValueError(f"SHA-256 mismatch for {path}: expected {expected}, got {actual}")
            checks[prefix+"/"+rel]=actual
    summary=json.loads((run/"identifiable_data/summary.json").read_text(encoding="utf-8"))
    if (summary["status"]!="PASS" or summary["failures"] or summary["verified_panels"]!=46
            or summary["time_label"]!=spec["source_label"] or len(summary["groups"])!=10
            or any(group["status"]!="PASS" for group in summary["groups"].values())):
        raise ValueError("The pinned input run has not passed all ten groups.")
    return checks


def verify_plate(stem,code,info,style):
    from PIL import Image
    from figures.research_geroengine_figures_layout import PERFORMANCE, condition
    pdf=stem.with_suffix(".pdf")
    with pdf.open("rb") as f:
        if f.read(5)!=b"%PDF-":
            raise ValueError(f"Bad PDF header: {pdf}")
        f.seek(-128,2)
        if b"%%EOF" not in f.read():
            raise ValueError(f"Incomplete PDF: {pdf}")
    with Image.open(stem.with_suffix(".png")) as im:
        if list(im.size)!=info["size_px"] or min(im.size)<240:
            raise ValueError("PNG dimensions differ from the drawn sheet")
        im.verify()
    svg=ET.parse(stem.with_suffix(".svg")).getroot()
    identifiers=[t.get("id") for t in svg.iter() if t.get("id")]
    if len(identifiers)!=len(set(identifiers)):
        raise ValueError("Duplicate SVG ID")
    for e in svg.iter():
        if e.tag.endswith("}image") and not e.get("{http://www.w3.org/1999/xlink}href","").startswith("data:image/png;base64,"):
            raise ValueError("External image dependency")
    for first,second in combinations(info["labels"],2):
        x,y,w,h=first["bounds"]
        u,v,r,t=second["bounds"]
        dx=min(x+w,u+r)-max(x,u)
        dy=min(y+h,v+t)-max(y,v)
        if dx>.4 and dy>.4:
            raise ValueError(f"Label collision in {code}: {first['text']} / {second['text']}")
    if code in PERFORMANCE:
        axes=info["axes"]
        expected=8 if code=="F4" else 7
        if len(axes)!=expected or any(frame["rect"][2:]!=[style["axis_width"],style["axis_height"]] for frame in axes):
            raise ValueError(f"Unequal plot frames: {code}")
        if len(info["rasters"])!=4+int(code.startswith("F"))+int(code=="F4"):
            raise ValueError("Missing reviewed panels")
        labels=[e["text"] for e in info["labels"]]
        required=list("abcdefghi" if code=="F4" else "abcdefgh")
        required.extend([condition(code)["young"],"VAE","PCA","ALS"])
        if code.startswith("F"):
            required.append(condition(code)["old"])
        if any(value not in labels for value in required):
            raise ValueError("Missing label in "+code)
        if code=="F5" and any(t in labels for t in ("Observed 3-month input","Observed 24-month target")):
            raise ValueError("Forward legend in reverse figure")
        for frame in axes:
            if not frame["ticks"] or [t[1] for t in frame["ticks"][-1]["x"]]!=["Microglia","HSC"]:
                raise ValueError("Incorrect cell order")
    elif len(info["rasters"])!={"S1":4,"S6":4,"S11":4,"F8":5}[code]:
        raise ValueError("Incomplete layout for "+code)


def verify_output(art,code,action,spec):
    if not art.is_file() or art.stat().st_size<1000:
        raise ValueError("Incomplete artwork: "+str(art))
    actual=digest(art)
    if action=="preserved" and actual!=spec["templates"][code]:
        raise ValueError("A preserved approved figure changed.")
    if action=="network" and actual!=spec["source_sha256"][spec["inputs"]["F7"]["pdf"]]:
        raise ValueError("Figure 7 changed during transfer.")
    return actual


class FigureAssemblyCommand(ResearchGeroengineBaseCommand):
    def execute(self):
        from figures.research_geroengine_figures_layout import PERFORMANCE, render_performance, render_other
        self.started=time.monotonic()
        self.spec=checked_spec()
        self.style=get_style(self.config.app)
        self.figures=selected(self.config.app,self.spec)
        self.source=Path(self.config.app.assembly_root)/"figures__revision_labels"/self.spec["source_label"]
        self.output=Path(self.config.output_dir)
        self.audit=self.output/"identifiable_data"
        self.audit.mkdir(exist_ok=True)
        self.stage=self.output/"_in_progress"
        self.drafts=self.stage/"plates"
        self.paper=self.stage/"manuscript"/"figures"
        self.drafts.mkdir(parents=True)
        self.paper.mkdir(parents=True)
        self.rows=[]
        self.layouts={}
        self.checkpoint("RUNNING")
        try:
            self.input_hashes=verify_inputs(self.spec,self.source)
            save(self.audit/"inputs.json",self.input_hashes)
            save(self.audit/"settings.json",{"source":str(self.source),"source_label":self.spec["source_label"],
                 "style":self.style,"figures":self.figures,"spec_sha256":EXPECTED_SPEC,
                 "code_sha256":{p.name:digest(p) for p in sorted(ASSETS.parent.glob("research_geroengine_figures_*.py"))
                    if p.stem.rsplit("_",1)[-1] in {"assembly","layout","sheet","svgplots","main","config","labels"}}})
            for code in self.figures:
                self.active=code
                stem=self.drafts/code
                artwork=self.paper/self.spec["artwork"][code]
                entry=self.spec["inputs"].get(code)
                if code in self.spec["templates"]:
                    action="preserved"
                    shutil.copyfile(ASSETS/"unchanged"/artwork.name, artwork)
                elif code=="F7":
                    action="network"
                    for ext,rel in entry.items():
                        shutil.copyfile(self.source/rel,stem.with_suffix("."+ext))
                    shutil.copyfile(stem.with_suffix(".pdf"),artwork)
                else:
                    if code in PERFORMANCE:
                        action="performance"
                        panel_paths={k:self.source/rel for k,rel in entry.items()}
                        layout=render_performance(code,panel_paths,ASSETS/"fixed",self.spec,self.style,stem)
                    else:
                        action="composite"
                        panel_paths=[self.source/rel for rel in entry]
                        layout=render_other(code,panel_paths,ASSETS/"fixed",self.style,stem)
                    verify_plate(stem,code,layout,self.style)
                    self.layouts[code]=layout
                    shutil.copyfile(stem.with_suffix(".pdf"),artwork)
                paper_hash=verify_output(artwork,code,action,self.spec)
                row={"figure":code,"action":action,"manuscript_file":artwork.name,
                     "sha256":paper_hash,"bytes":artwork.stat().st_size,
                     "axis_count":len(self.layouts.get(code,{}).get("axes",[]))}
                for ext in ("pdf","svg","png"):
                    path=stem.with_suffix("."+ext)
                    row[ext+"_sha256"]=digest(path) if path.is_file() else ""
                if action!="preserved" and (row["pdf_sha256"]!=paper_hash or not row["png_sha256"] or not row["svg_sha256"]):
                    raise ValueError("Missing derivative for "+code)
                self.rows.append(row)
                print(f"{code}: {action} | {artwork.name} | {paper_hash[:12]}",flush=True)
                self.checkpoint("RUNNING")
            if {x.name for x in self.paper.iterdir()}!={self.spec["artwork"][k] for k in self.figures}:
                raise ValueError("Unexpected paper figure inventory")
            save(self.audit/"layout.json",self.layouts)
            with (self.audit/"figures.csv").open("w",encoding="utf-8",newline="") as out:
                writer=csv.DictWriter(out,fieldnames=list(self.rows[0]))
                writer.writeheader()
                writer.writerows(self.rows)
            self.bundle=self.output/"assembled"
            self.stage.rename(self.bundle)
            self.paper=self.bundle/"manuscript"/"figures"
            self.drafts=self.bundle/"plates"
            self.active=None
            self.checkpoint("PASS")
            return {"status":"PASS","figures":len(self.rows),"manuscript_figures":str(self.paper),
                    "plates":str(self.drafts),"checks":str(self.audit)}
        except Exception as exc:
            self.checkpoint("FAIL",str(exc))
            raise

    def checkpoint(self,status,error=""):
        self.summary=dict(status=status,time_label=self.config.time_label,source_label=self.spec["source_label"],
                      completed=[row["figure"] for row in self.rows],requested=self.figures,
                      verified_inputs=len(getattr(self,"input_hashes",{})),training="False",new_predictions="False",
                      active=getattr(self,"active",None),error=error,elapsed_seconds=round(time.monotonic()-self.started,3))
        save(self.audit/"summary.json",self.summary)

