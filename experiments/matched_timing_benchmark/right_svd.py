"""Five-backend joint-criterion pilot; use --full for matched 100/400 grids."""
import argparse, csv, ctypes as C
from time import perf_counter
import numpy as np
from scipy.linalg import svd, svdvals, eigh, inv, cholesky_banded, cho_solve_banded, cython_lapack
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import beta
from threadpoolctl import threadpool_limits


# Same right-only LAPACK entry point as Experiment005.
cap=cython_lapack.__pyx_capi__['dgesvd']; name=C.pythonapi.PyCapsule_GetName
name.argtypes=[C.py_object]; name.restype=C.c_char_p
ptr=C.pythonapi.PyCapsule_GetPointer; ptr.argtypes=[C.py_object,C.c_char_p];ptr.restype=C.c_void_p
sig=name(cap); assert sig.count(b'int *')==7 and sig.count(b'char *')==2
I=C.POINTER(C.c_int); F=C.POINTER(C.c_double); CH=C.POINTER(C.c_char)
call=C.CFUNCTYPE(None,CH,CH,I,I,F,I,F,F,I,F,I,F,I,I)(ptr(cap,sig))
def right_svd(D):
    A=np.array(D,order='F',dtype=float);m,n=A.shape
    U=np.empty((1,1),order='F');VT=np.empty((m,n),order='F');s=np.empty(m);work=np.empty(1)
    M,N,LDA,LDU,LDVT=map(C.c_int,(m,n,m,1,m)); ju,jv=C.c_char(b'N'),C.c_char(b'S');info=C.c_int();lw=C.c_int(-1)
    def go(w):
        call(C.byref(ju),C.byref(jv),C.byref(M),C.byref(N),A.ctypes.data_as(F),C.byref(LDA),s.ctypes.data_as(F),U.ctypes.data_as(F),C.byref(LDU),VT.ctypes.data_as(F),C.byref(LDVT),w.ctypes.data_as(F),C.byref(lw),C.byref(info))
        if info.value: raise ArithmeticError(f'DGESVD INFO={info.value}')
    go(work);lw.value=max(1,int(work[0]));go(np.empty(lw.value));return s,VT
