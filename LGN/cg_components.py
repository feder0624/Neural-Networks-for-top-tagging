import torch
import torch.nn as nn
import numpy as np
from scipy.special import factorial
import itertools

# ----------------------------------------- #
# ----------- # CG dictionary # ----------- #
# ----------------------------------------- #


class CGDict:
    """
    Container for Clebsch-Gordan coefficients used in CG-decomposition
    of irreps.

    Coefficients are stored as a nested dictionary:
        self._cg_dict[((k1,n1),(k2,n2))][(k,n)] = tensor

    Parameters
    ----------
    maxdim : int, optional
        Maximum weight to precompute CG coefficients.
    transpose : `bool`, default True
        If True, the CG matrices are transposed.
    device : `torch.device`, default cpu
        Device to store CG matrices.
    dtype : `torch.dtype`, default torch.float64
        Data type for the CG matrices.

    """

    def __init__(self, maxdim=None, transpose=True, device=torch.device('cpu'), dtype=torch.float64):
        self.device = device
        self.transpose = transpose
        self.dtype = dtype
        self._maxdim = None
        self._cg_dict = {}

        if maxdim is not None:
            self.update_maxdim(maxdim)

    @property
    def maxdim(self):
        return self._maxdim

    def update_maxdim(self, new_maxdim):
        """
        Update CGDict to include all coefficients up to new_maxdim.
        Only adds new entries; existing entries are preserved.

        Parameters
        ----------
        new_maxdim : int

        """
        if self._maxdim is not None and self._maxdim >= new_maxdim:
            return self

        for k1, n1, k2, n2 in itertools.product(range(new_maxdim + 1), repeat=4):
            key = ((k1, n1), (k2, n2))
            if key in self._cg_dict:
                continue

            inner = {}
            kmin, kmax = abs(k1 - k2), k1 + k2
            nmin, nmax = abs(n1 - n2), n1 + n2

            for k, n in itertools.product(range(kmin, kmax + 1, 2), range(nmin, nmax + 1, 2)):
                H_np = clebschmat((k1, n1), (k2, n2), (k, n))
                H_torch = torch.tensor(H_np, dtype=self.dtype, device=self.device).contiguous().view(-1, H_np.shape[-1])
                inner[(k, n)] = H_torch

            if self.transpose:
                inner = {irrep: mat.permute(1, 0).contiguous() for irrep, mat in inner.items()}

            self._cg_dict[key] = inner

        self._maxdim = new_maxdim
        return self

    def to(self, device=None, dtype=None):
        """
        method to move stored cgdict to a new device and dtype

        """
        if device is not None:
            self.device = device
            for key, val in self._cg_dict.items():
                self._cg_dict[key] = {irrep: mat.to(device=device) for irrep, mat in val.items()}

        if dtype is None:
            self.dtype = dtype
            for key, val in self._cg_dict.items():
                self._cg_dict[key] = {irrep: mat.to(dtype=dtype) for irrep, mat in val.items()}

        return self

    def __getitem__(self, key):
        if not self._cg_dict:
            raise ValueError("CGDict not initialized; call update_maxdim() first.")
        return self._cg_dict[key]

    def __bool__(self):
        return self._maxdim is not None

    def keys(self):
        return self._cg_dict.keys()

    def items(self):
        return self._cg_dict.items()

    def values(self):
        return self._cg_dict.values()


# -------------------------------------------- #
# ----------- # clebsh matrix op # ----------- #
# -------------------------------------------- #


def clebschSU2mat(j1, j2, j3):
    
    mat=np.zeros((int(2 * j1 + 1), int(2 * j2 + 1), int(2 * j3 + 1)))
    if int(2 * j3) in range(int(2 * abs(j1 - j2)), int(2 * (j1 + j2)) + 1, 2):
        for m1 in (x / 2 for x in range(-int(2 * j1), int(2 * j1) + 1, 2)):
            for m2 in (x / 2 for x in range(-int(2 * j2), int(2 * j2) + 1, 2)):
                if abs(m1 + m2) <= j3:
                    mat[int(j1 + m1), int(j2 + m2), int(j3 + m1 + m2)] = clebschSU2((j1, m1), (j2, m2), (j3, m1 + m2))
    return np.array(mat)


def clebschmat(rep1, rep2, rep, fastcgmat=None):
    """
    Compute the whole rank-3 tensor of CG coefficients over (l1,m1),(l2,m2),(l,m)
    using direct composition of SU(2) Clebsch-Gordan matrices.

    This mirrors the original code's einsum pattern and returns a numpy array.

    Parameters:
    ----------
    rep1, rep 2, rep: :obj: `GVec`
        first, second and resulting representations
    
    Returns:
    ------
    H: :obj:`numpy.ndarray`
        rank 3 tensor of C-G coefficients.

    """
    if fastcgmat is None:
        def fastcgmat(j1, j2, j3):
            return clebschSU2mat(j1, j2, j3)

    k1, n1 = rep1
    k2, n2 = rep2
    k, n = rep

    B1 = np.concatenate([fastcgmat(k / 2.0, n / 2.0, i / 2.0) for i in range(abs(k - n), k + n + 1, 2)], axis=-1)
    B2a = fastcgmat(k1 / 2.0, k2 / 2.0, k / 2.0)
    B2b = fastcgmat(n1 / 2.0, n2 / 2.0, n / 2.0)
    B3a = np.concatenate([fastcgmat(k1 / 2.0, n1 / 2.0, i1 / 2.0) for i1 in range(abs(k1 - n1), k1 + n1 + 1, 2)], axis=-1)
    B3b = np.concatenate([fastcgmat(k2 / 2.0, n2 / 2.0, i2 / 2.0) for i2 in range(abs(k2 - n2), k2 + n2 + 1, 2)], axis=-1)

    inner = np.einsum('abc,dea,ghb,dgk,ehn', B1, B2a, B2b, B3a, B3b)
    H = np.einsum('cab', inner)

    return H


# ----------------------------------------- #
# ------------- # CG Module # ------------- #
# ----------------------------------------- #

class CGModule(nn.Module):
    """
    Subclass of torch module constructed to handle to creation and
    manipulation of CG dictionaries

    Parameters
    ----------
    cg_dict : dict
        clebsh gordon dictioanry
    maxdim : int
        max l for which to calculate the cg coefficients
    device : torch.device
        device on which to perform the operations
    dtype : torch.dtype
        dtype to use in the operations
    """

    def __init__(self, cg_dict = None, maxdim = None, device = torch.device('cpu'), dtype=torch.float64):
        super().__init__()

        self._maxdim = None
        self.device = device
        self.dtype = dtype

        self._init_cg_dict(cg_dict, maxdim)


    def _init_cg_dict(self, cg_dict, maxdim):
        """
        method to initialise and construct a clebsh gordon dictionary

        Parameters
        ----------
        cg_dict : :obj: `CGDict
           it contains pre-computed Clebsch-Gordan coefficients
        maxdim : int
            The maximum dimension to store CG coefficients up to. 

        """
        if cg_dict is not None:
            if hasattr(cg_dict, "device") and cg_dict.device != self.device:
                try:
                    cg_dict.to(device=self.device)
                except:
                    raise ValueError('cg_dict cannot be moved to new dtype')
            if hasattr(cg_dict, "dtype") and cg_dict.dtype != self.device:
                try:
                    cg_dict.to(dtype=self.dtype)
                except:
                    raise ValueError('cg_dict cannot be moved to new dtype')

            if maxdim is not None:
                if getattr(cg_dict, "maxdim", None) is None or maxdim > getattr(cg_dict, "maxdim", 0):
                    cg_dict.update_maxdim(maxdim)
                self._maxdim = maxdim
            else:
                self._maxdim = getattr(cg_dict, "maxdim", None)

            self.cg_dict = cg_dict

        elif maxdim is not None:
            self.cg_dict = CGDict(maxdim=maxdim, device=self.device, dtype=self.dtype)
            self._maxdim = maxdim

        else:
            self.cg_dict = None
            self._maxdim = None

    def to(self, *args, **kwargs):
        """
        method to move the cg dictionary to a different device and dtype

        """
       
        parsed_args = torch._C._nn._parse_to(*args, **kwargs)
        
        # We only care about the first two items: device and dtype
        device = parsed_args[0]
        dtype = parsed_args[1]
       

        target_device = device if device is not None else self.device
        target_dtype = dtype if dtype is not None else self.dtype

        # Call the parent 'to' method to move all nn.Parameters
        super().to(*args, **kwargs)

        # Now, move the custom cg_dict
        if self.cg_dict is not None:
            try:
                self.cg_dict.to(device=target_device, dtype=target_dtype)
            except Exception:
                raise RuntimeError('could not convert cg_dict')

        # Update the module's internal device/dtype attributes
        if device is not None:
            self.device = target_device
        if dtype is not None:
            self.dtype = target_dtype
        return self

    


def cuda(self, device=None):
    """
    convenience: move module and internal cg_dict to CUDA device.
    Accepts None, int, or device-like strings/objects.

    """
    if device is None:
        target = torch.device('cuda')
    elif isinstance(device, int):
        tgt = torch.device(f'cuda:{device}')
    else:
        tgt = torch.device(device)

    super().cuda(device=tgt)

    if self.cg_dict is not None:
        try:
            self.cg_dict.to(device=tgt, dtype=self.dtype)
        except Exception as e:
            raise RuntimeError(f"Failed to move internal CGDict to device {tgt}: {e}")

    self.device = tgt
    self._device = tgt
    return self


def cpu(self):
    """
    convenience: move module and internal cg_dict to CPU.

    """
    tgt = torch.device('cpu')

    super().cpu()

    if self.cg_dict is not None:
        try:
            self.cg_dict.to(device=tgt, dtype=self.dtype)
        except Exception as e:
            raise RuntimeError(f"Failed to move internal CGDict to device {tgt}: {e}")

    self.device = tgt
    self._device = tgt
    return self


# ----------------------------------------- #
# ------------- # ClebshSU2 # ------------- #
# ----------------------------------------- #

# clebschSU2
# Taken from http://qutip.org/docs/3.1.0/modules/qutip/utilities.html

# This file is part of QuTiP: Quantum Toolbox in Python.
#
#    Copyright (c) 2011 and later, Paul D. Nation and Robert J. Johansson.
#    All rights reserved.
#
#    Redistribution and use in source and binary forms, with or without
#    modification, are permitted provided that the following conditions are
#    met:
#
#    1. Redistributions of source code must retain the above copyright notice,
#       this list of conditions and the following disclaimer.
#
#    2. Redistributions in binary form must reproduce the above copyright
#       notice, this list of conditions and the following disclaimer in the
#       documentation and/or other materials provided with the distribution.
#
#    3. Neither the name of the QuTiP: Quantum Toolbox in Python nor the names
#       of its contributors may be used to endorse or promote products derived
#       from this software without specific prior written permission.
#
#    THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
#    "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
#    LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
#    PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
#    HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
#    SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
#    LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
#    DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
#    THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
#    (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
#    OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
###############################################################################

def clebschSU2(idx1, idx2, idx3):
    """Calculates the Clebsch-Gordon coefficient
    for SU(2) coupling (j1,m1) and (j2,m2) to give (j3,m3).

    Parameters
    ----------
    j1 : float
        Total angular momentum 1.

    j2 : float
        Total angular momentum 2.

    j3 : float
        Total angular momentum 3.

    m1 : float
        z-component of angular momentum 1.

    m2 : float
        z-component of angular momentum 2.

    m3 : float
        z-component of angular momentum 3.

    Returns
    -------
    cg_coeff : float
        Requested Clebsch-Gordan coefficient.

    """
    j1, m1 = idx1
    j2, m2 = idx2
    j3, m3 = idx3

    if m3 != m1 + m2:
        return 0
    vmin = int(np.max([-j1 + j2 + m3, -j1 + m1, 0]))
    vmax = int(np.min([j2 + j3 + m1, j3 - j1 + j2, j3 + m3]))

    C = np.sqrt((2.0 * j3 + 1.0) * factorial(j3 + j1 - j2) *
                factorial(j3 - j1 + j2) * factorial(j1 + j2 - j3) *
                factorial(j3 + m3) * factorial(j3 - m3) /
                (factorial(j1 + j2 + j3 + 1) *
                factorial(j1 - m1) * factorial(j1 + m1) *
                factorial(j2 - m2) * factorial(j2 + m2)))
    S = 0
    for v in range(vmin, vmax + 1):
        S += (-1.0) ** (v + j2 + m2) / factorial(v) * \
            factorial(j2 + j3 + m1 - v) * factorial(j1 - m1 + v) / \
            factorial(j3 - j1 + j2 - v) / factorial(j3 + m3 - v) / \
            factorial(v + j1 - j2 - m3)
    C = C * S
    return C




