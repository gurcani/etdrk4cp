#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Aug 18 22:14:14 2025

@author: ogurcan
"""
from .etdrk4cp import etdrk4cp as etd
import numpy as np
get = lambda x : x.get() if ('cupy' in str(type(x))) else x
dot = lambda x,y : np.einsum('ijk,ki->ji',x,y,optimize=True)

class callbacks:
    def __init__(self,dts,fncbs):
        self.fncbs=fncbs
        self.dts=dts
        self.ts=[0.0 for l in range(len(dts)) ]
        self.tnexts=dts.copy()
    def append(self,dt,fncb,t=0):
        self.fncbs.append(fncb)
        self.dts.append(dt)
        self.ts.append(t)
        self.tnexts.append(dt)
    def act(self,t,u):
        for l in range(len(self.dts)):
            if(t>=self.tnexts[l]):
                self.fncbs[l](t,u)
                self.tnexts[l]+=self.dts[l]
class gsol:
    def __init__(self,fexp,t0,y0,t1,L,dtstep,callbacks=None,tol=1e-7,**kwargs):
        self.t0=float(t0)
        self.t=float(t0)
        self.t1=float(t1)
        self.tol=tol
        if (L.size==y0.size): # means L is diagonal
            self.y=y0
            self.r_=etd(fexp,L,y0,dtstep,**kwargs)
        else:
            if ('cupy' in str(type(y0))):
                import cupy as xp
            else:
                xp=np
            gams,Tk=np.linalg.eig(get(L))
            Tinvk=np.linalg.inv(Tk)
            gams=xp.array(gams)
            Tk=xp.array(Tk)
            Tinvk=xp.array(Tinvk)
            yshp=L.shape[:-1][::-1]
            self.yshp=yshp
            xi0=dot(Tinvk,y0.reshape(yshp)).ravel()
            self.y=xi0
            self.Tk=Tk
            self.Tinvk=Tinvk
            def fexp_dia(t,zk):
                xik=zk.reshape(yshp)
                phink=dot(Tk,xik)
                dphinkdt=fexp(t,phink)
                dzkdt=dot(Tinvk,dphinkdt)
                return dzkdt.ravel()
            self.r_=etd(fexp_dia,gams.T.ravel(),xi0,dtstep,**kwargs)
        self.cbs=callbacks

    def act_callback(self):
        if hasattr(self, 'Tk'):
            self.cbs.act(self.t,dot(self.Tk,self.y.reshape(self.yshp)))
        else:
            self.cbs.act(self.t,self.y)
            
    def run(self,):
        r=self.r_
        while(self.t<self.t1):
            uk,err=r.step(self.t,self.y)
            self.y[:]=uk
            self.t+=r.h
            self.act_callback()
            r.recompute_stepsize(err,self.tol)
