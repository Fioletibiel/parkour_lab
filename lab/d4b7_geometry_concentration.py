"""Anonymous concentration of static geometry errors; no raw model output."""
import json
import numpy as np
from lab import d4b6_torque_error_attribution as b6
from lab import d4b4_static_joint_moments as b4

def concentration(sf,nf,rs,rm):
    g=nf[:,:,:,None]*(rm-rs)[None,:,:,:]
    total=np.einsum("apm,pmj->apj",nf,rm)-np.einsum("apm,pmj->apj",sf,rs)
    result={}
    ranks={}
    for j,name in enumerate(b4.COORDINATES):
        if not name.startswith("knee"): continue
        scores=np.abs(g[3,:,:,j]).sum(axis=0)
        order=np.argsort(-scores,kind="stable")
        half=np.argsort(-np.abs(g[2,:,:,j]).sum(axis=0),kind="stable")
        ranks[name]=set(order[:5].tolist())
        denom=float(scores.sum())
        row={"absolute_geometry_sum_across_poses_Nm":denom,
             "top5_overlap_half_full":len(ranks[name]&set(half[:5].tolist()))}
        for k in (1,3,5,10):
            idx=order[:k]
            residual=total[3,:,j]-g[3,:,:,j][:,idx].sum(axis=1)
            row[str(k)]={"absolute_share":float(scores[idx].sum()/denom) if denom else None,
                         "counterfactual_net_rms_Nm":float(np.sqrt(np.mean(residual**2)))}
        result[name]=row
    return result,ranks

def run():
    original=b6.summarize_attribution
    ranks={}
    def summarize(sf,nf,rs,rm,rs10,rm10,cohort):
        result=original(sf,nf,rs,rm,rs10,rm10,cohort)
        result["concentration"],ranks[cohort]=concentration(sf,nf,rs,rm)
        return result
    b6.summarize_attribution=summarize
    try:
        r=b6.run()
    finally:
        b6.summarize_attribution=original
    core=r["core"]["concentration"]
    high=r["beyond_120deg"]["concentration"]
    return {"experiment":"D4B7","status":"VALID_MEASURED",
            "baseline_replayed":r["previous_D4B4_net_knee_moment_rms_reproduced"],
            "core":core,"highflex":high,
            "top5_core_highflex_overlap":{j:len(ranks["core"][j]&ranks["2023_only"][j]) for j in high},
            "concentration_hypothesis_supported":all(x["5"]["absolute_share"] is not None and x["5"]["absolute_share"]>=.8 for x in high.values()),
            "clinical_validation":False}

if __name__=="__main__":
    try:
        result=run()
    except Exception as exc:
        print("D4B7_FINAL",type(exc).__name__)
        raise SystemExit(1)
    print("D4B7_AGGREGATE",json.dumps(result,allow_nan=False))
    print("D4B7_FINAL VALID_MEASURED")
