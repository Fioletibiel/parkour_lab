"""OSN03G2 aggregate-only fixed gates."""
import json
import math
import sys
from pathlib import Path

ARM_TOL_MM=0.1
CONV_TOL_MM=0.001

def one_json(path,prefix):
    vals=[json.loads(line[len(prefix):]) for line in Path(path).read_text().splitlines() if line.startswith(prefix)]
    if len(vals)!=1:raise ValueError("JSON_CARDINALITY")
    return vals[0]

def read_rows(path):
    out=[]
    for line in Path(path).read_text().splitlines():
        p,m,a,t1,t2,wraps,fmax,api,fd1,fd2,vw1,vw2=line.split()
        row=(int(p),int(m),int(a),int(t1),int(t2),int(wraps),*(float(v) for v in (fmax,api,fd1,fd2,vw1,vw2)))
        if not all(math.isfinite(x) for x in row[6:]):raise ValueError("NONFINITE_ROW")
        if row[0]<0 or row[0]>=12 or row[1]<0 or row[1]>=80 or row[2]<0 or row[2]>=4 or row[5]<0 or row[6]<0:
            raise ValueError("ROW_DOMAIN")
        out.append(row)
    if len(out)!=3840 or len({r[:3] for r in out})!=3840:raise ValueError("ROW_CARDINALITY")
    return out

def stats(v,threshold):
    v=[1000*x for x in v]
    if not v or not all(math.isfinite(x) for x in v):raise ValueError("METRIC_DOMAIN")
    return dict(n=len(v),signed_min_mm=min(v),signed_max_mm=max(v),
                max_abs_mm=max(map(abs,v)),over_threshold=sum(abs(x)>threshold for x in v))

def variant(rows,cpp):
    api_fd=[[],[]];api_vw=[[],[]];fd_vw=[[],[]]
    conv_fd=[];conv_vw=[];topo=0
    for r in rows:
        pose,muscle,axis,t1,t2,wraps,fmax,a,f1,f2,w1,w2=r
        topo+=int(not(t1 and t2))
        for i,(f,w) in enumerate(((f1,w1),(f2,w2))):
            api_fd[i].append(a-f);api_vw[i].append(a-w);fd_vw[i].append(f-w)
        conv_fd.append(f1-f2);conv_vw.append(w1-w2)
    return dict(api_minus_fd_h=stats(api_fd[0],ARM_TOL_MM),
                api_minus_fd_h10=stats(api_fd[1],ARM_TOL_MM),
                api_minus_vw_h=stats(api_vw[0],ARM_TOL_MM),
                api_minus_vw_h10=stats(api_vw[1],ARM_TOL_MM),
                fd_minus_vw_h=stats(fd_vw[0],ARM_TOL_MM),
                fd_minus_vw_h10=stats(fd_vw[1],ARM_TOL_MM),
                fd_step_convergence=stats(conv_fd,CONV_TOL_MM),
                vw_step_convergence=stats(conv_vw,CONV_TOL_MM),
                topology_bad=topo,paths=len(rows),**{k:v for k,v in cpp.items() if k not in ("topology_bad","paths")})

def practical_impact(rows):
    groups={}
    for r in rows:
        pose,muscle,axis,t1,t2,wraps,fmax,api,fd1,fd2,vw1,vw2=r
        err=abs(api-fd1)
        key=(axis,pose,"wrap" if wraps else "no_wrap")
        g=groups.setdefault(key,{"n":0,"over_0_1mm":0,"max_abs_error_mm":0.0,
                                 "max_torque_100N_Nm":0.0,"max_torque_fmax_Nm":0.0,
                                 "sum_abs_torque_fmax_Nm":0.0})
        torque100=err*100.0
        torquemax=err*fmax
        g["n"]+=1
        g["over_0_1mm"]+=int(err*1000>0.1)
        g["max_abs_error_mm"]=max(g["max_abs_error_mm"],err*1000)
        g["max_torque_100N_Nm"]=max(g["max_torque_100N_Nm"],torque100)
        g["max_torque_fmax_Nm"]=max(g["max_torque_fmax_Nm"],torquemax)
        g["sum_abs_torque_fmax_Nm"]+=torquemax
    return [{"axis":k[0],"pose":k[1],"class":k[2],**v} for k,v in sorted(groups.items())]

def g1_baseline_ok(d):
    return (d.get("paths")==960 and d.get("wrap_points")==608 and d.get("wrap_over")==28
            and abs(d.get("wrap_max_mm",math.inf)-8.42127737873162)<=.001
            and d.get("length_over")==11
            and abs(d.get("length_max_mm",math.inf)-8.74618489067769)<=.001
            and d.get("ordinary_over")==0 and d.get("raw_length_over")==0
            and d.get("synthetic_multi_cases",0)>=1 and abs(d.get("q_error",math.inf))<=1e-9)

def g1_patched_ok(d):
    return (d.get("paths")==960 and d.get("wrap_points")==608
            and d.get("wrap_over")==d.get("ordinary_over")==d.get("length_over")==d.get("raw_length_over")==0
            and max(d.get("wrap_max_mm",math.inf),d.get("ordinary_max_mm",math.inf),
                    d.get("length_max_mm",math.inf),d.get("raw_length_max_mm",math.inf))<=.1
            and d.get("synthetic_multi_cases",0)>=1 and d.get("synthetic_point_over")==0
            and d.get("synthetic_length_over")==0 and abs(d.get("q_error",math.inf))<=1e-9)

def baseline_replay(v):
    x=v["api_minus_fd_h"]
    return abs(x["max_abs_mm"]-16.80973927183422)<=.001 and x["over_threshold"]==74

def patched_pass(v):
    all_arm=("api_minus_fd_h","api_minus_fd_h10","api_minus_vw_h","api_minus_vw_h10","fd_minus_vw_h","fd_minus_vw_h10")
    return (v["topology_bad"]==0 and
            all(v[k]["over_threshold"]==0 for k in all_arm) and
            v["fd_step_convergence"]["over_threshold"]<=0.01*v["fd_step_convergence"]["n"] and
            v["vw_step_convergence"]["over_threshold"]<=0.01*v["vw_step_convergence"]["n"] and
            v["fd_step_convergence"]["n"]==3840 and v["vw_step_convergence"]["n"]==3840 and
            v["paths"]==3840 and v.get("qdot_error",math.inf)<=1e-8 and v.get("u_error",math.inf)<=1e-8 and
            abs(v.get("fixed_spatial_mm",math.inf)-100)<=1e-4 and abs(v.get("fixed_mobility_mm",math.inf))<=1e-4 and
            abs(v.get("moving_spatial_mm",math.inf)-100)<=1e-4 and abs(v.get("moving_mobility_mm",math.inf)+30)<=1e-4 and
            v.get("dynamic_go") is False)

def assess(baseg1,patchg1,base_rows,patch_rows,base_cpp,patch_cpp):
    b=variant(base_rows,base_cpp);p=variant(patch_rows,patch_cpp)
    g1b=g1_baseline_ok(baseg1);g1p=g1_patched_ok(patchg1)
    replay=baseline_replay(b)
    structural=(base_cpp.get("paths")==3840 and patch_cpp.get("paths")==3840 and
                base_cpp.get("topology_bad")==0 and patch_cpp.get("topology_bad")==0 and
                base_cpp.get("qdot_error",math.inf)<=1e-8 and patch_cpp.get("qdot_error",math.inf)<=1e-8 and
                base_cpp.get("u_error",math.inf)<=1e-8 and patch_cpp.get("u_error",math.inf)<=1e-8)
    qualified=g1b and g1p and replay and structural and patched_pass(p)
    return dict(status="STATIC_VW_QUALIFIED" if qualified else "INCONCLUSIVE_OR_FAIL",
                baseline_g1_replay=g1b,patched_g1_geometry=g1p,baseline_osn02_api_fd_replay=replay,structural_contract=structural,
                patched_static_virtual_work_pass=patched_pass(p),baseline=b,patched=p,practical_impact=practical_impact(patch_rows),
                geometry_qualified=g1p,api_fd_qualified=qualified,dynamic_go=False)

if __name__=="__main__":
    try:
        g1b,g1p=map(lambda x:one_json(x,"OSN03G_AGGREGATE "),sys.argv[1:3])
        cb,cp=map(lambda x:one_json(x,"OSN03G2_CPP "),sys.argv[3:5])
        rb,rp=read_rows(sys.argv[5]),read_rows(sys.argv[6])
        out=assess(g1b,g1p,rb,rp,cb,cp)
        print("OSN03G2_COMPARISON",json.dumps(out,allow_nan=False))
        if out["status"]!="STATIC_VW_QUALIFIED":
            raise SystemExit(1)
    except Exception as e:
        print("OSN03G2_FINAL ERROR type="+type(e).__name__+" detail="+str(e))
        raise SystemExit(1)
