"""Five matched implementations for the empirical-reference timing search."""
from time import perf_counter
import numpy as np
from scipy.linalg import svd,eigh,inv,cho_solve_banded
from scipy.special import expit
from .records import CRITERIA, METHODS
from .right_svd import right_svd
from .selected_inverse import BandedTrace, selected_inverse

D = 3
SIGMA2 = .25


def prepare(y,d,m,c):
    n=len(y);r=n-d;diff=np.diff(y,n=d);mu=float(diff.mean())
    # Only contiguous stencils touching i are excluded; O(n) prefix sums.
    delta=None
    if c=="cv":
        i=np.arange(n);lo=np.maximum(0,i-d);hi=np.minimum(r,i+1)
        prefix=np.r_[0.,np.cumsum(diff)]
        delta=mu-(prefix[-1]-(prefix[hi]-prefix[lo]))/(r-(hi-lo))
    if m=="Banded":
        b=BandedTrace(n,d);a=b.shift/r
        def solve(lam):
            L=b.factor(lam)
            # Stable RHS for correction, avoiding large polynomial shift.
            rhs=np.column_stack((lam*np.asarray(b.D.T@(diff-mu)).ravel(),lam*b.shift))
            e,k=cho_solve_banded((L,True),rhs,check_finite=False).T
            return L,e,k
        def score(lam):
            L,e,k=solve(lam);Z=selected_inverse(L)
            den=b.inverse_deficit_diagonal(lam,Z)
            if not np.all(np.isfinite(den)) or np.any(den<=0):raise ArithmeticError("invalid leverage deficit")
            removed=den.sum()-a@k
            if not np.isfinite(removed) or removed<=0:raise ArithmeticError("invalid trace deficit")
            val=np.mean(((e+delta*k)/den)**2) if c=="cv" else n*(e@e)/removed**2 if c=="gcv" else (e@e)/n+SIGMA2*(1-2*removed/n)
            return float(val),""
        return mu,score,lambda lam:y-solve(lam)[1]
    mat=np.diff(np.eye(n),n=d,axis=0);h=mat.sum(axis=0);a=h/r
    if m=="Naive":
        Q=mat.T@mat;eye=np.eye(n)
        def calc(lam):
            H=inv(eye+lam*Q,check_finite=False)
            k=lam*(H@h);e=y-H@y-mu*k
            return H,e,k
        def score(lam):
            H,e,k=calc(lam);den=1-H.diagonal();removed=den.sum()-a@k
            if not np.all(np.isfinite(den)) or np.any(den<=0) or not np.isfinite(removed) or removed<=0:raise ArithmeticError("invalid deficit")
            return float(np.mean(((e+delta*k)/den)**2) if c=="cv" else n*(e@e)/removed**2 if c=="gcv" else (e@e)/n+SIGMA2*(1-2*removed/n)),""
        return mu,score,lambda lam:y-calc(lam)[1]
    if m=="SVD":
        U,s,vt=svd(mat,full_matrices=False,lapack_driver="gesvd");rho=s*s;V=vt.T;g=U.sum(axis=0)/s
    elif m=="Right":
        s,vt=right_svd(mat);rho=s*s;V=vt.T;g=(V.T@h)/rho
    else:
        rho,V=eigh(mat.T@mat,subset_by_index=(d,n-1));g=(V.T@h)/rho
    if not np.all(np.isfinite(rho)) or np.any(rho<=0):raise ArithmeticError("invalid spectrum")
    V=np.ascontiguousarray(V);z=V.T@y-mu*g;gamma=(a@V)*g;lr=np.log(rho)
    B=V**2 if c=="cv" else None
    def weights(lam):return expit(np.log(lam)+lr)
    def score(lam):
        w=weights(lam);wz=w*z
        if c=="cv":
            value=np.mean(((V@wz+delta*(V@(w*g)))/(B@w))**2)
        else:
            removed=(1-gamma)@w
            if not np.isfinite(removed) or removed<=0:raise ArithmeticError("invalid trace deficit")
            rss=wz@wz
            value=n*rss/removed**2 if c=="gcv" else rss/n+SIGMA2*(1-2*removed/n)
        return float(value),""
    return mu,score,lambda lam:y-V@(weights(lam)*z)

def search(n,M,seed,c,m,lams,y):
    row=dict(n=n,M=M,d=D,seed=seed,criterion=c,method=m,mu="",status="failed",
        planned=M,attempted=0,completed=0,setup_ms="",first_ms="",scoring_ms="",
        fit_ms="",total_ms="",elapsed_until_failure_ms="",best_index="",best_score="",
        best_lambda="",best_s="",profile_error="",selected_score_error="",fit_error="",
        fit_rmse_vs_svd="",smoothness_error="",regret="",same_minimum="",signal_rmse="",error="")
    vals=[];fit=None;t=perf_counter()
    try:
        mu,score,reconstruct=prepare(y,D,m,c);t1=perf_counter()
        row.update(mu=mu,setup_ms=1000*(t1-t))
        for j,lam in enumerate(lams,1):
            row["attempted"]=j
            v,_=score(lam)
            if not np.isfinite(v):raise ArithmeticError("nonfinite score")
            vals.append(v);row["completed"]=j
            if j==1:row["first_ms"]=1000*(perf_counter()-t)
        t2=perf_counter();i=int(np.argmin(vals));fit=reconstruct(lams[i])
        if not np.all(np.isfinite(fit)):raise ArithmeticError("nonfinite fit")
        t3=perf_counter()
        row.update(status="complete",scoring_ms=1000*(t2-t1),fit_ms=1000*(t3-t2),
            total_ms=1000*(t3-t),best_index=i+1,best_score=vals[i],
            best_lambda=lams[i],best_s=(i+1)/(M+1))
    except (ArithmeticError,ValueError,np.linalg.LinAlgError) as exc:
        row.update(error=str(exc),elapsed_until_failure_ms=1000*(perf_counter()-t));fit=None
    return row,np.array(vals),fit

def compare(result,reference,signal):
    row,v,f=result;rr,rv,rf=reference
    if f is not None:row["signal_rmse"]=float(np.sqrt(np.mean((f-signal)**2)))
    if rr["status"]!="complete" or row["status"]!="complete":return
    i=row["best_index"]-1;j=rr["best_index"]-1
    row.update(profile_error=float(np.max(np.abs(v-rv)/np.maximum(1,np.abs(rv)))),
        selected_score_error=float(abs(v[i]-rv[j])/max(1,abs(rv[j]))),
        fit_error=float(np.linalg.norm(f-rf)/max(1,np.linalg.norm(rf))),
        fit_rmse_vs_svd=float(np.sqrt(np.mean((f-rf)**2))),
        smoothness_error=abs(i-j)/(row["M"]+1),
        regret=float(rv[i]-rv[j]),same_minimum=int(i==j))
