"""Forward circuit waveform evaluation helpers for the PZT charge-voltage fit."""
import numpy as np
from scipy.optimize import brentq
F=8500.
T=1/F
COUNTS={"simulations":0,"failures":0}

def drive(t,b):
 t=np.asarray(t);y=np.full_like(t,b[0],dtype=float)
 for n in range(1,(len(b)+1)//2):y+=b[2*n-1]*np.cos(2*np.pi*F*n*t)+b[2*n]*np.sin(2*np.pi*F*n*t)
 return y

def simulate(par,b,query,seed=0.,grid=800,warm=8):
 """Original event endpoint law, measured periodic voltage and exact pulse integral."""
 COUNTS['simulations']+=1
 cd,cg,vb,vs,kp=par;alpha=cd/(cd+cg);ceq=cd*cg/(cd+cg)
 end=(warm+1)*T;dt=T/grid
 mesh=np.arange(0,end+50e-6+dt*.5,dt);volts=drive(mesh,b)
 interp=lambda tt:np.interp(tt,mesh,volts)
 now=0.;memory=seed;events=[]
 while now<end:
  startidx=int(np.ceil(now/dt));available=np.abs(alpha*volts[startidx:]-memory)>=vb
  hits=np.flatnonzero(available)
  if not len(hits):break
  idx=startidx+hits[0]
  if idx>=len(mesh):break
  t0=mesh[idx]
  if t0>=end:break
  pol=np.sign(alpha*volts[idx]-memory)
  if idx>0 and mesh[idx-1]>=now and abs(alpha*volts[idx-1]-memory)<vb:
   t0=brentq(lambda tt:pol*(alpha*interp(tt)-memory)-vb,mesh[idx-1],mesh[idx],xtol=1e-13)
  def residual(width):return .5*kp*width*width/cd-alpha*(interp(t0+width)-interp(t0))/pol-(vb-vs)
  widths=np.linspace(1e-9,50e-6,48);rr=np.array([residual(a) for a in widths]);cross=np.flatnonzero(rr>=0)
  if not len(cross):raise ValueError('No event endpoint root within original 50 us bound')
  j=cross[0]
  if j==0:raise ValueError('Unresolved sub-ns event')
  width=brentq(residual,widths[j-1],widths[j],xtol=1e-13)
  charge=pol*.5*kp*width**2
  events.append((t0,width,charge,memory));memory+=charge/cd;now=t0+width
  if len(events)>500:raise ValueError('Event budget exceeded')
 tt=np.asarray(query)+warm*T;qex=np.full_like(tt,cd*seed);ip=np.zeros_like(tt)
 for t0,width,charge,mem in events:
  u=(tt-t0)/width;z=np.clip(u,0,1)
  frac=np.where(z<=.7,z*z/.7,1-(1-z)**2/.3);qex+=charge*frac
  density=np.where((u>=0)&(u<=1),np.where(u<=.7,2*u/.7,2*(1-u)/.3),0.)
  ip+=charge/width*density/alpha
 va=drive(tt,b);vg=alpha*va-qex/cd;q=ceq*va+qex
 return q,vg,ip,events
