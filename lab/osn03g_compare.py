"""OSN03G1: compare aggregate logs and ephemeral native rows; no per-path output."""
import json
import math
import sys
from pathlib import Path

TOL=.1

def read_aggregate(filename):
    lines=[line.removeprefix("OSN03G_AGGREGATE ") for line in Path(filename).read_text().splitlines() if line.startswith("OSN03G_AGGREGATE ")]
    if len(lines)!=1:raise ValueError("AGGREGATE_CARDINALITY")
    return json.loads(lines[0])

def read_rows(filename):
    out={}
    for line in Path(filename).read_text().splitlines():
        p,i,d,a,t,l=line.split()
        key=(int(p),int(i))
        if key in out:raise ValueError("DUPLICATE_ROW")
        row=(int(d),int(a),int(t),float(l))
        if not math.isfinite(row[-1]) or row[-1]<=0:raise ValueError("ROW_LENGTH")
        out[key]=row
    if set(out)!={(p,i) for p in range(12) for i in range(80)}:raise ValueError("ROW_KEYS")
    return out

def assess(a,b,ar,br):
    control_n=control_topology=control_over=other_topology=0
    control_max=0.
    for k,x in ar.items():
        y=br[k]
        if x[0]!=y[0]:raise ValueError("DECLARED_WRAP_CHANGE")
        changed=(x[1:3]!=y[1:3])
        if x[0]<=1:
            control_n+=1
            control_topology+=int(changed)
            err=1000*abs(y[3]-x[3])
            control_max=max(control_max,err)
            control_over+=int(err>TOL)
        else:
            other_topology+=int(changed)
    baseline=(a["paths"]==960 and a["wrap_points"]==608 and a["wrap_over"]==28
              and abs(a["wrap_max_mm"]-8.42127737873162)<=.001
              and a["length_over"]==11 and abs(a["length_max_mm"]-8.74618489067769)<=.001
              and a["ordinary_over"]==a["raw_length_over"]==0 and a["q_error"]<=1e-9
              and abs(a["isolated_gap_mm"]-10)<=.001 and a["isolated_post_mm"]<=TOL
              and a["synthetic_multi_cases"]>=1)
    patched=(b["paths"]==960 and b["wrap_over"]==b["ordinary_over"]==b["length_over"]==b["raw_length_over"]==0
             and max(b["wrap_max_mm"],b["ordinary_max_mm"],b["length_max_mm"],b["raw_length_max_mm"])<=TOL
             and b["q_error"]<=1e-9 and b["isolated_gap_mm"]<=TOL and b["isolated_post_mm"]<=TOL
             and b["synthetic_multi_cases"]>=1 and b["synthetic_point_over"]==b["synthetic_length_over"]==0
             and max(b["synthetic_point_max_mm"],b["synthetic_length_max_mm"])<=TOL)
    control=control_n>0 and control_topology==control_over==0
    shared_synthetic_multi=any(x>=2 and y>=2 for x,y in zip(a["synthetic_pairs"],b["synthetic_pairs"]))
    qualified=baseline and patched and control and shared_synthetic_multi
    return dict(status="STATIC_CACHE_QUALIFIED" if qualified else "INCONCLUSIVE_OR_FAIL",
                baseline_replay=baseline,patched_geometry_pass=patched,control_pass=control,
                shared_synthetic_multi=shared_synthetic_multi,control_paths=control_n,
                control_topology_changes=control_topology,control_length_over=control_over,
                control_max_length_delta_mm=control_max,multiple_declared_topology_changes=other_topology,
                geometry_qualified=qualified,api_fd_qualified=False,dynamic_go=False)

if __name__=="__main__":
    try:
        a,b=map(read_aggregate,sys.argv[1:3])
        ar,br=map(read_rows,sys.argv[3:5])
        print("OSN03G_COMPARISON",json.dumps(assess(a,b,ar,br),allow_nan=False))
    except Exception as e:
        print("OSN03G_FINAL ERROR stage=comparison type="+type(e).__name__)
        raise SystemExit(1)
