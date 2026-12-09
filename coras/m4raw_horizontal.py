"""Manuscript4.2 band-energy pilot. Public fitting inputs contain no oracle labels."""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations
import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import nnls, minimize, lsq_linear

THETA=(np.arange(32,dtype=float)+1)/32
BETA=np.arange(81,dtype=float)/10
EPS=1e-12
TIE_ATOL=1e-12
TIE_RTOL=1e-12
FEASIBILITY=2e-11
OPTIMALITY=2e-8


def geometry(trajectory,height=32,width=32):
    columns=np.asarray(trajectory,dtype=np.int32)
    assert columns.shape==(width,) and np.array_equal(np.sort(columns),np.arange(width))
    assert width==32
    fx=np.fft.fftshift(np.fft.fftfreq(width))*width
    fy=np.fft.fftshift(np.fft.fftfreq(height))*height
    x=1+np.sqrt(fy[:,None]**2+fx[None,:]**2)
    profiles=np.stack([np.sum(x[:,columns]**(-b),axis=0)/(height*width) for b in BETA])
    np.testing.assert_allclose(profiles[0],1/32,atol=0,rtol=0)
    return dict(columns=columns,fx=fx,fy=fy,x=x,B=profiles,theta=THETA.copy(),band_sizes=np.full(32,height,np.int32))


def visible_residuals(acquired_coefficients,reconstruction_fft,columns):
    """Clean coefficients arrive in acquired-band order, only through maxR.

    recon[t] is the known reconstruction at code time t; no future target band
    is accepted by this interface. Both lags project onto band b, never b-1.
    """
    observed=np.asarray(acquired_coefficients,dtype=np.complex128)
    recon=np.asarray(reconstruction_fft,dtype=np.complex128)
    R=observed.shape[1]-1;height,width=recon.shape[1:]
    assert recon.shape[0]==R and observed.shape[0]==height
    one=np.full(R+1,np.nan);two=one.copy()
    for b in range(1,R+1):
        one[b]=np.sum(abs(observed[:,b]-recon[b-1,:,columns[b]])**2)/(height*width)
        if b>=2:two[b]=np.sum(abs(observed[:,b]-recon[b-2,:,columns[b]])**2)/(height*width)
    return one,two


def observation_indices(v):
    assert v>=3
    bands=np.r_[np.arange(1,v),np.arange(2,v)]
    ucode=np.r_[np.arange(v-1),np.arange(v-2)]
    assert len(bands)==2*v-3
    return bands,ucode


def observations(one,two,v,eps=EPS):
    assert len(one)>=v and len(two)>=v
    values=np.r_[one[1:v],two[2:v]].astype(float)
    assert np.isfinite(values).all() and (values>=0).all()
    bands,u=observation_indices(v)
    return np.log(np.maximum(values,eps)),bands,u,int((values<eps).sum())


@lru_cache(None)
def qp_system(v,q,penalty=0.,theta=None):
    assert 1<=q<=min(3,v-2) and penalty>=0
    rates=THETA if theta is None else np.asarray(theta)
    _,u=observation_indices(v);phi=rates[u,None]**np.arange(1,q+1)
    mean=phi.mean(0);center=phi-mean;V=center.T@center/len(phi)
    H=V+penalty*np.eye(q);L=np.linalg.cholesky(H)
    A=np.diff(rates[:,None]**np.arange(1,q+1),axis=0)
    normals=solve_triangular(L,A.T,lower=True).T
    normals/=np.linalg.norm(normals,axis=1)[:,None]
    projectors=[np.eye(q),np.zeros((q,q))]
    projectors.extend(np.eye(q)-np.outer(n,n) for n in normals)
    if q==3:
        for i,j in combinations(range(len(normals)),2):
            ray=np.cross(normals[i],normals[j]);length=np.linalg.norm(ray)
            if length<1e-12:continue
            ray/=length
            for r in (ray,-ray):
                if np.min(normals@r)>=-1e-12:
                    projectors.append(np.outer(r,r));break
    return phi,mean,center,V,H,L,A,normals,np.asarray(projectors)


def solve_profile(y,v,q,penalty=0.,*,theta=None):
    """Batch all beta QPs via exact low-dimensional cone-face projection.

    Cholesky whitening transforms objective AND constraints, including lambda.
    All feasible faces (interior/facets/rays/vertex) are enumerated; NNLS checks
    the projection KKT certificate independently of the candidate selection.
    """
    phi,mean,center,V,H,L,A,normals,projectors=qp_system(v,q,float(penalty),theta)
    y=np.asarray(y,float);bar=y.mean(1);yc=y-bar[:,None]
    c=yc@center/len(phi)
    if q==1:
        gamma=np.maximum(0,-c/H[0,0]);x=gamma@L
        target=-solve_triangular(L,c.T,lower=True).T
    else:
        target=-solve_triangular(L,c.T,lower=True).T
        candidate=np.einsum('kij,bj->bki',projectors,target)
        constraint=np.einsum('bki,ni->bkn',candidate,normals)
        valid=constraint.min(2)>=-FEASIBILITY*np.maximum(1,np.linalg.norm(target,axis=1))[:,None]
        if theta is not None:
            # On an irregular grid, whitening can amplify a tiny normalized violation.
            constraint_scale=np.linalg.norm(solve_triangular(L,A.T,lower=True),axis=0)
            valid &= (constraint*constraint_scale).min(2)>=-1e-8
        distance=np.sum((candidate-target[:,None,:])**2,axis=2)
        distance[~valid]=np.inf
        choice=np.argmin(distance,axis=1);x=candidate[np.arange(len(y)),choice]
        gamma=solve_triangular(L.T,x.T,lower=False).T
    a=bar+gamma@mean
    residual=y-a[:,None]+gamma@phi.T
    objective=np.mean(residual**2,axis=1)+penalty*np.sum(gamma**2,axis=1)
    violations=np.maximum(0,-np.min(gamma@A.T,axis=1))
    stationarity=[];complementarity=[];certificate_fallback=[]
    for xx,yy in zip(x,target):
        used_fallback=False
        slack=normals@xx;active=slack<=1e-8*max(1,np.linalg.norm(xx))
        if np.linalg.norm(xx-yy)<=1e-10*max(1,np.linalg.norm(yy)):
            error=np.linalg.norm(xx-yy);comp=0.
        else:
            try:
                dual,_=nnls(normals[active].T,xx-yy,maxiter=2000)
                # Some NNLS versions return an uncertified solution without raising.
                error=np.linalg.norm(xx-yy-normals[active].T@dual)
                comp=float(np.max(abs(dual*slack[active]))) if len(dual) else 0.
                used_fallback=(error>OPTIMALITY*max(1,np.linalg.norm(yy)) or
                    comp>OPTIMALITY*max(1,np.linalg.norm(yy)**2))
            except RuntimeError:
                used_fallback=True
            if used_fallback:
                # Certify the same selected primal projection with a different dual solver.
                certificate=lsq_linear(normals[active].T,xx-yy,bounds=(0,np.inf),method='bvls',tol=1e-13,max_iter=1000)
                assert certificate.success,certificate.message
                dual=certificate.x
                error=np.linalg.norm(xx-yy-normals[active].T@dual)
                comp=float(np.max(abs(dual*slack[active]))) if len(dual) else 0.
        stationarity.append(error/max(1,np.linalg.norm(yy)));complementarity.append(comp/max(1,np.linalg.norm(yy)**2));certificate_fallback.append(used_fallback)
    stationarity=np.asarray(stationarity);complementarity=np.asarray(complementarity)
    assert np.max(stationarity)<=OPTIMALITY,('stationarity',v,q,float(stationarity.max()))
    assert np.max(complementarity)<=OPTIMALITY
    assert np.max(violations)<=1e-8,('constraint',v,q,float(violations.max()))
    expanded=np.mean(yc**2,axis=1)+np.einsum('bi,ij,bj->b',gamma,H,gamma)+2*np.sum(c*gamma,axis=1)
    error=abs(expanded-objective)
    assert np.max(error/(1+objective))<=2e-9
    return dict(a=a,gamma=gamma,objective=objective,constraint_violation=violations,
        stationarity=stationarity,complementarity=complementarity,objective_recompute_error=error,
        certificate_fallback=np.asarray(certificate_fallback,bool))


def first_minimum(value):
    value=np.asarray(value,float);best=value.min()
    return int(np.flatnonzero(value<=best+TIE_ATOL+TIE_RTOL*abs(best))[0])


def fit_fixed(one,two,profiles,v,q,penalty=0.,eps=EPS,*,theta=None):
    Z,bands,u,floors=observations(one,two,v,eps)
    y=Z[None,:]-np.log(profiles[:,bands])
    result=solve_profile(y,v,q,penalty,theta=theta);j=first_minimum(result['objective'])
    result.update(beta_index=j,beta=float(BETA[j]),q=q,v=v,floor_count=floors,
        observed_band_max=v-1,observed_reconstruction_max=v-2,penalty=penalty)
    return result


def cv_scheme(paper_time,steps=32):
    assert 3<=paper_time<=steps
    if paper_time==3:return [],[1]
    origins=list(range(max(3,paper_time-2),paper_time))
    return origins,list(range(1,min(3,min(origins)-2)+1))


def tail_prediction(a,beta_index,gamma,profiles,R,threshold=.003,*,theta=None):
    rates=THETA if theta is None else np.asarray(theta)
    q=len(gamma);trend=(rates[:,None]**np.arange(1,q+1))@gamma
    assert np.min(np.diff(trend))>=-1e-8
    B=profiles[beta_index];sums=np.array([np.sum(B[t+1:]) for t in range(len(rates))])
    log_tail=np.full(len(rates),-np.inf);positive=sums>0
    log_tail[positive]=a-trend[positive]+np.log(sums[positive])
    assert np.all(np.diff(log_tail[R:])<=1e-8)
    N=int(np.flatnonzero(log_tail[R:]<=np.log(threshold))[0]+R)
    # Preserve overflow as infinity in the diagnostic curve; crossing stays in log domain.
    with np.errstate(over='ignore'):tail=np.exp(log_tail)
    tail[-1]=0.
    return N,tail,log_tail


def predict(one,two,profiles,R,penalties=(0.,0.,0.),*,theta=None,threshold=.003):
    """Only the visible prefix is retained before fitting or forward validation."""
    rates=THETA if theta is None else np.asarray(theta,dtype=float)
    if (profiles.shape != (len(BETA),len(rates)) or 2>R or R>=len(rates)
            or threshold<=0 or np.any(np.diff(rates)<=0)):
        raise ValueError('Invalid sampling grid, frequency profiles, decision step, or threshold')
    theta=None if theta is None else tuple(rates)
    one=np.asarray(one[:R+1],float);two=np.asarray(two[:R+1],float)
    paper_time=R+1;origins,degrees=cv_scheme(paper_time,len(rates))
    fits={};cv=np.full(3,np.nan);validation=[]
    for q in degrees:
        scores=[]
        for v in origins:
            f=fit_fixed(one,two,profiles,v,q,penalties[q-1],theta=theta);fits[v,q]=f;j=f['beta_index']
            a=f['a'][j];gamma=f['gamma'][j];horizon=min(2,paper_time-v)
            errors=[]
            for h in range(1,horizon+1):
                b=v+h-1;value=one[b] if h==1 else two[b]
                predicted=a+np.log(profiles[j,b])-rates[v-1]**np.arange(1,q+1)@gamma
                observed=np.log(max(float(value),EPS));errors.append((observed-predicted)**2)
                validation.append((q,v,h,b,v-1,observed,predicted))
            scores.append(np.mean(errors))
        cv[q-1]=np.mean(scores) if scores else 0.
    q=degrees[first_minimum(cv[np.array(degrees)-1])]
    final=fit_fixed(one,two,profiles,paper_time,q,penalties[q-1],theta=theta);fits[paper_time,q]=final
    j=final['beta_index'];a=final['a'][j];gamma=final['gamma'][j]
    N,tail,log_tail=tail_prediction(a,j,gamma,profiles,R,threshold,theta=theta)
    return dict(N=N,q=q,beta=final['beta'],beta_index=j,a=float(a),gamma=gamma,
        objective=float(final['objective'][j]),cv=cv,tail=tail,log_tail=log_tail,
        fits=fits,validation=np.asarray(validation,float).reshape(-1,7),origins=np.asarray(origins,np.int32),
        floor_count=final['floor_count'])


def joint_reference(one,two,profiles,v,q,beta_index,penalty=0.):
    """Independent direct joint intercept/trend SLSQP objective, no profile solver."""
    Z,bands,u,_=observations(one,two,v)
    phi=THETA[u,None]**np.arange(1,q+1);mean=phi.mean(0);center=phi-mean
    H=center.T@center/len(phi)+penalty*np.eye(q);L=np.linalg.cholesky(H)
    transform=solve_triangular(L.T,np.eye(q),lower=False)
    A=np.diff(THETA[:,None]**np.arange(1,q+1),axis=0)@transform
    A/=np.linalg.norm(A,axis=1)[:,None]
    y=Z-np.log(profiles[beta_index,bands]);D=center@transform
    def fun(w):
        gamma=transform@w[1:];residual=y-w[0]+D@w[1:]
        return np.mean(residual**2)+penalty*(gamma@gamma)
    def jac(w):
        residual=y-w[0]+D@w[1:]
        return np.r_[-2*residual.mean(),2*D.T@residual/len(y)+2*penalty*transform.T@transform@w[1:]]
    r=minimize(fun,np.r_[y.mean(),np.zeros(q)],jac=jac,method='SLSQP',
        constraints=[dict(type='ineq',fun=lambda w:A@w[1:],jac=lambda w:np.column_stack([np.zeros(len(A)),A]))],
        options=dict(ftol=1e-12,maxiter=1000))
    assert r.success,r.message
    gamma=transform@r.x[1:];a=r.x[0]+mean@gamma
    return float(fun(r.x)),float(a),gamma
