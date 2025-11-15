import torch
from torch.nn import Parameter, ParameterDict
import numpy as np
from math import pi
from cg_components import CGDict

# ------------------------------------------------------------- #
# ----------- # Group rep. multiplicity container # ----------- #
# ------------------------------------------------------------- #


class GTau:
    """
    Class to handle the multiplicity of a vector of representations stored within a :obj:`GTensor`.

    Parameters
    ----------
    tau : `dict` or obj:`GTau`
        Dictionary with keys (k, n) representing the irrep indices, where each key
        is associated with an integer value corresponding to the group multiplicity.
    """
    def __init__(self, tau):
        if isinstance(tau, dict):
            self._tau = tau
        elif isinstance(tau, GTau):
            self._tau = tau._tau
        else:
            raise ValueError("tau must be either a dict or a GTau instance")

    @staticmethod
    def construct_tau_from_representation(representation):
        """
        Constructs a :obj:`GTau` object by inferring the multiplicity from a :obj:`GTensor`'s data dict.

        Parameters
        ----------
        representation : obj:`GTensor`
            The input representation object from which to calculate the multiplicites.

        Returns
        -------
        obj:`GTau`
            The inferred multiplicity of the input representation.
        """
        tau = representation.tau
        if isinstance(tau, GTau):
            return tau
        elif isinstance(tau, dict):
            return GTau(tau)
        else:
            raise ValueError("tau must be either a dict or a GTau instance")

    @property
    def tau(self):
        return self._tau
    
    def values(self):
        return self._tau.values()

    def items(self):
        return self._tau.items()
    
    def keys(self):
        return self._tau.keys()
    
    def __eq__(self, other):
        """
        Overloaded method to check if two instances of :obj:`GTau` have the 
        same internal multiplicity dictionary `_tau`.

        Parameters
        ----------
        other : obj:`GTau` or `dict`
            The object to compare against.
        
        Returns
        -------
        `bool`
            True if the multiplicities are identical, False otherwise.
        """
        if isinstance(other, GTau):
            return self._tau == other._tau
        elif isinstance(other, dict):
            return self._tau == other
        return NotImplemented

    def __iter__(self):
        return iter(self._tau.items())

    def __getitem__(self, key):
        return self._tau[key]

    def __setitem__(self, key, val):
        self._tau[key] = int(val)


# ------------------------------------------------------- #
# ----------- # Group representation tensor # ----------- #
# ------------------------------------------------------- #


class GTensor:
    """
    Base class used to store representations of the Lorentz group.

    Data is stored in a dictionary where keys are the irrep indices (k, n) and 
    values are :obj:`torch.Tensor` objects.

    Parameters
    ----------
    data : `dict` or `obj:GTensor`
        Dictionary of :obj:`torch.Tensor` used to store representations of different weights.
    """
    def __init__(self, data):
        if isinstance(data, dict):
            self.data = data
        elif isinstance(data, GTensor):
            self.data = data.data
        else:
            raise ValueError("Data must be a dict or GTensor")
        
        # we explicitly initialise dtype and device otherwise later layers
        # have problems with casting the tensor to the correct device and dtype
        if not self.data:
            self._device = torch.device('cpu')
            self._dtype = torch.float64
        else:
            first_tensor = next(iter(self.data.values()))
            self._device = first_tensor.device
            self._dtype = first_tensor.dtype

    @property
    def device(self):
        return self._device
    
    @property
    def dtype(self):
        return self._dtype

    @property
    def tau(self):
        """
        Method to construct a :obj:`GTau` object by inferring the multiplicity from the data.
        The multiplicity (C) is extracted from the second-to-last dimension (shape[-2]) of each irrep tensor.

        Returns
        -------
        obj:`GTau`
            Multiplicity of the stored irreps.
        """
        tau_dict = {}
        for key, t in self.data.items():
            if not hasattr(t, "shape"):
                raise TypeError("tensor data must be of torch.tensor objects")
            try:
                multiplicity = int(t.shape[-2])
            except Exception:
                raise ValueError(f"Cannot get multiplicity for key {key}")
            tau_dict[key] = multiplicity
        return GTau(tau_dict)
    
    def to(self, device=None, dtype=None):
        """
        Casts the tensor data to a specified device and/or dtype.

        Parameters
        ----------
        device : `torch.device`, (optional)
            Target device on which to cast the data.
        dtype : `torch.dtype`, (optional)
            Target dtype on which to cast the data.

        Returns
        -------
        obj:`GTensor`
            The instance with updated tensor data.
        """
        target_device = device if device is not None else self.device
        target_dtype = dtype if dtype is not None else self.dtype

        # this creates an entirely new dictionary in the new device
        new_data = {}
        for key, tensor in self.data.items():
            new_data[key] = tensor.to(device=target_device, dtype=target_dtype)
        
        # updates the internal attributes
        self.data = new_data
        self._device = target_device
        self._dtype = target_dtype
        
        return self
    
    @staticmethod
    def cat(tensor_list, dim=-2):
        """
        Concatenates a list of :obj:`GTensor` objects along the multiplicity dimension.

        Parameters
        ----------
        tensor_list : list[obj:`GTensor`]
            List of tensors to concatenate.
        dim : `int`, (optional)
            Dimension along which to concatenate the tensors. Usually the multiplicity (C) dimension (-2).
            Default is -2.

        Returns
        -------
        obj:`GTensor`
            A new :obj:`GTensor` containing the concatenated data.
        """
        out = {}
        per_key = {}
        for g in tensor_list:
            g_obj = g if isinstance(g, GTensor) else GTensor(g)
            for key, t in g_obj.data.items():
                per_key.setdefault(key, []).append(t)
        for key, tlist in per_key.items():
            if len(tlist) == 1:
                out[key] = tlist[0].clone()
            else:
                out[key] = torch.cat(tlist, dim=dim)
        return GTensor(out)
    
    def items(self):
        return self.data.items()

    def keys(self):
        return self.data.keys()

    def values(self):
        return self.data.values()

    def __getitem__(self, key):
        return self.data[key]

    def __setitem__(self, key, value):
        self.data[key] = value

    def pop(self, key, default=None):
        """
        Method to overload the .pop() method of ordinary
        python dictionaries.
        """
        if default is None:
            return self.data.pop(key)
        return self.data.pop(key, default)

    def __iter__(self):
        return iter(self.data.items())

# ------------------------------------------------------- #

class GVec(GTensor):
    """
    Subclass of :obj:`GTensor` used to store the finite-dimensional irreducible
    representations (irreps) of the Lorentz Group.

    The internal tensors have keys (k, n) and the canonical shape: (Z, B, C, D).

    - Z (dim 0): Real/Imaginary part (size 2).
    - B (dim 1): Batch and atom dimensions.
    - C (dim -2): Multiplicity (tau) of the irrep.
    - D (dim -1): Size of the irrep for a given (k,n) (irrep dimension).

    Parameters
    ----------
    data : `dict`
        Dictionary containing the group representations for different weights.
    """
    @property
    def zdim(self): 
        return 0
    
    @property
    def cdim(self): 
        return -2
    
    @property
    def rdim(self):
        return -1
    
    @property
    def bdim(self): 
        return slice(1, -2)
    
    def truncate(self, maxdim):
        """
        Removes irreps with weights equal to or above a specified maximum.

        Parameters
        ----------
        maxdim : `int`
            Maximum value of (l). All irreps with larger weight are removed.
            
        Returns
        -------
        obj:`GVec`
            A new :obj:`GVec` containing only the retained irreps.
        """
        return GVec({key: val for key, val in self.data.items() if max(key) < maxdim})

    def apply_wigner_rotation(self, D_wigner, side='left'):
        """
        Applies a Wigner-D rotation matrix to the representation.

        Parameters
        ----------
        D_wigner : obj:`GWignerD`
            Wigner rotation matrix by which to transform the representation tensor.
        side : {'left', 'right'}, (optional)
            Whether to apply the Wigner rotation matrix on the left or on the right.
            Default is 'left'.
            
        Returns
        -------
        obj:`GVec`
            The rotated :obj:`GVec`.
        """
        rotated = {}
        for key, part in self.data.items():
            D_matrix = D_wigner[key]
            # calls the static method to implement the actual matrix multiplication
            # to each representation of the LG for a given pair of weights
            rotated[key] = self._rotate_by_wigner(part, D_matrix, side)
        return GVec(rotated)

    @staticmethod
    def _rotate_by_wigner(rep, D_matrix, side='left'):
        """
        Static method implementing the matrix multiplication for complex-valued
        Wigner rotation.

        Parameters
        ----------
        rep : `torch.Tensor`
            The irrep tensor to rotate.
        D_matrix : `torch.Tensor`
            The complex Wigner D matrix.
        side : {'left', 'right'}
            Side on which to perform the matrix multiplication.
        """
        # separate the real and imaginary parts fo the representation
        # and the wigner matrix
        rep_real, rep_imag = rep.unbind(0)
        D_real, D_imag = D_matrix.unbind(0)

        if side == 'left':
            r_new = torch.einsum('...d,id->...i', rep_real, D_real) - torch.einsum('...d,id->...i', rep_imag, D_imag)
            i_new = torch.einsum('...d,id->...i', rep_real, D_imag) + torch.einsum('...d,id->...i', rep_imag, D_real)
        
        elif side == 'right':
            r_new = torch.einsum('id,...d->...i', D_real, rep_real) - torch.einsum('id,...d->...i', D_imag, rep_imag)
            i_new = torch.einsum('id,...d->...i', D_imag, rep_real) + torch.einsum('id,...d->...i', D_real, rep_imag)
        else:
            raise ValueError("side must be 'left' or 'right'")

        return torch.stack((r_new, i_new), dim=0) # zdim=0

# ------------------------------------------------------- #

class GScalar(GTensor):
    """
    Subclass of :obj:`GTensor` used to store complex-valued scalar features,
    used to multiply representation vectors during convolution (radial functions).

    The internal tensors have keys (k, n) and the canonical shape: (Z, B, C).

    - Z (dim 0): Real/Imaginary part (size 2).
    - B (dim 1): Batch and atom dimensions.
    - C (dim -1): Multiplicity (tau) of the scalar.

    Parameters
    ----------
    data : `dict`
        Dictionary containing the scalar features for different weights.
    """
    @property
    def bdim(self):
        return slice(1, -1)

    @property
    def cdim(self):
        return -1

    @property
    def zdim(self):
        return 0
    
    def multiply_gvec(self, gvec):
        """
        Performs complex multiplication of this :obj:`GScalar` with a :obj:`GVec`.
        The scalar is broadcasted across the GVec's irrep dimension (D).

        Parameters
        ----------
        gvec : obj:`GVec`
            The GVec representation to multiply.

        Returns
        -------
        obj:`GVec`
            The resulting :obj:`GVec` after complex scalar multiplication.
        """
        out = {}
        if not isinstance(gvec, GVec):
            raise TypeError("GScalar can only be multiplied with GVec.")

        for key, s in self.data.items():
            gv = gvec.data[key]
            # this broadcasts the scalar to GVecs size of the irrep (D)
            s_unsq = s.unsqueeze(gvec.rdim)

            # separates again real and imaginary parts
            scalar_r, scalar_i = s_unsq.unbind(self.zdim)
            part_r, part_i = gv.unbind(gvec.zdim)

            # formula for the compelx multiplication
            out_r = part_r * scalar_r - part_i * scalar_i
            out_i = part_r * scalar_i + part_i * scalar_r
            
            out[key] = torch.stack([out_r, out_i], dim=self.zdim)
            
        return GVec(out)

    @staticmethod
    def _get_shape(batch, weight, channels):
        return (2,) + tuple(batch) + (channels,)


# --------------------------------------------------- #
# ----------- # Group weights container # ----------- #
# --------------------------------------------------- #


class ParameterDictNew(ParameterDict):
    """ We modify ParameterDict so that keys can be non-strings.
    In our case, tuples of integers, but this code is universal."""

    def __getitem__(self, key):
            return self._parameters[str(key)]

    def __setitem__(self, key, parameter):
            self.register_parameter(str(key), parameter)

    def keys(self):
        return set(map(eval,self._parameters.keys()))

    def items(self):
        return set(map(lambda k,v: (eval(k),v), self._parameters.items()))

# ------------------------------------------------------- #

class GWeight(GTensor):
    """
    Subclass of :obj:`GTensor` used to store complex-valued weight matrices for
    linear combinations of :obj:`GVec` objects.

    The internal tensors have keys (k, n) and the canonical shape: (Z, C_out, C_in).

    - Z (dim 0): Real/Imaginary part (size 2).
    - C_out (dim 1): Output multiplicity of the combination.
    - C_in (dim 2): Input multiplicity of the combination.

    Parameters
    ----------
    data : `dict`
        Dictionary containing the weight matrices for different irreps.
    """
    @staticmethod
    def _get_shape(batch, t_out, t_in):
        return (2, t_out, t_in)

    @property
    def tau_in(self):
        tau = {key: int(part.shape[2]) for key, part in self.items()}
        return GTau(tau)

    @property
    def tau_out(self):
        tau = {key: int(part.shape[1]) for key, part in self.items()}
        return GTau(tau)

    def as_parameter(self):
        """
        Getter for the weight data, converting it into a :obj:`ParameterDictNew`
        so that the weights are registered as trainable parameters in a :obj:`torch.nn.Module`.

        Returns
        -------
        obj:`ParameterDictNew`
            Dictionary of trainable weight parameters.
        """
        return ParameterDictNew({key: Parameter(weight) for key, weight in self.items()})


    @staticmethod
    def randn(tau_in, tau_out, device=torch.device('cpu'), dtype=torch.float64, requires_grad=False):
        """
        Static method used to initialize a new :obj:`GWeight` instance with normally
        distributed random complex weights.

        Parameters
        ----------
        tau_in : obj:`GTau`
            Input multiplicity of the weights.
        tau_out : obj:`GTau`
            Output multiplicity of the weights.
        device : `torch.device`, (optional)
            Device on which to store the weights. Default is 'cpu'.
        dtype : `torch.dtype`, (optional)
            Data type to use for the weight tensors. Default is torch.float64.
        requires_grad : `bool`, (optional)
            Controls whether the weights can be updated through backpropagation.
            Default is False.

        Returns
        -------
        obj:GWeight
            Initialized instance of GWeight.
        """
        assert set(tau_out.keys()) <= set(tau_in.keys())
        out = {}
        temp_out = tau_out.tau
        print(isinstance(temp_out, dict))
        temp_in = tau_in.tau
        print(isinstance(temp_in, dict))

        for key in tau_out.keys():
            Cout = int(temp_out[key])
            Cin = int(tau_in[key])
            out[key] = torch.randn((2, Cout, Cin), device=device, dtype=dtype, requires_grad=requires_grad)
        return GWeight(out)


# ------------------------------------------------------------ #
# ----------- # Wigner D matrices representation # ----------- #
# ------------------------------------------------------------ #

class GWignerD(GTensor):
    """
    Subclass of :obj:`GTensor` used to store the Wigner D matrices of the 
    Lorentz Group (boost and rotation matrices).

    The data is in the form of a dictionary where keys are the irrep indices (k, n).
    Each value is a :obj:`torch.Tensor` of shape (Z, D, D).

    - Z (dim 0): Real/Imaginary part (size 2).
    - D (dim 1, 2): Irrep dimension.

    Parameters
    ----------
    data : `dict`
        Dictionary of :obj:`torch.Tensor` containing the Wigner D matrices.
    """
    @property
    def zdim(self):
        return 0

    @property
    def rdim1(self):
        return 1

    @property
    def rdim2(self):
        return 2

    rdim = rdim2

    @staticmethod
    def complex_tensor_prod(d1, d2):
        """
        Computes the complex Kronecker tensor product of two complex matrices.

        Parameters
        ----------
        d1 : `torch.Tensor`
            First input complex matrix, shape (2, D1, D1).
        d2 : `torch.Tensor`
            Second input complex matrix, shape (2, D2, D2).

        Returns
        -------
        `torch.Tensor`
            Resulting complex matrix, shape (2, D1*D2, D1*D2).
        """
        d1_re, d1_im = d1.unbind(0)
        d2_re, d2_im = d2.unbind(0)
        s1 = d1.shape[1:]
        s2 = d2.shape[1:]
        if len(s1) != 2 or len(s2) != 2:
            raise ValueError("Both tensors must be rank-2 complex tensors")
        d_re = (d1_re.view(s1[0], 1, s1[1], 1) * d2_re.view(1, s2[0], 1, s2[1])
                - d1_im.view(s1[0], 1, s1[1], 1) * d2_im.view(1, s2[0], 1, s2[1]))
        d_im = (d1_re.view(s1[0], 1, s1[1], 1) * d2_im.view(1, s2[0], 1, s2[1])
                + d1_im.view(s1[0], 1, s1[1], 1) * d2_re.view(1, s2[0], 1, s2[1]))
        stacked = torch.stack((d_re, d_im), dim=0)
        return stacked.view(2, s1[0] * s2[0], s1[1] * s2[1])

    @staticmethod
    def lorentz_d(key, alpha, beta, gamma, device=torch.device('cpu'), cg_dict=None):
        """
        Builds the Lorentz D matrix for the irrep (k, n) from SU(2) Wigner matrices 
        and Clebsch-Gordan coefficients.

        Parameters
        ----------
        key : `tuple`
            The irrep indices (k, n).
        alpha, beta, gamma : `float`
            Euler angles specifying the rotation.
        device : `torch.device`, (optional)
            Device on which to store the matrix. Default is 'cpu'.
        cg_dict : obj:`CGDict`, (optional)
            Clebsch-Gordan dictionary. If None, one is generated internally.

        Returns
        -------
        `torch.Tensor`
            The Lorentz D matrix for (k, n), shape (2, D, D).
        """
        k, n = key
        if cg_dict is None:
            cg_dict = CGDict(maxdim=max(k, n) + 1, transpose=True, device=device)._cg_dict
        
        d1 = WignerD(k / 2, alpha, beta, gamma, device=device)
        d2 = WignerD(n / 2, -alpha, beta, -gamma, device=device)
        D = GWignerD.complex_tensor_prod(d1, GWignerD._conj_complex(d2))

        cg_mat = cg_dict[((k, 0), (0, n))][(k, n)]

        D_re, D_im = D.unbind(0)
        D_re = torch.matmul(torch.matmul(cg_mat, D_re), cg_mat.t())
        D_im = torch.matmul(torch.matmul(cg_mat, D_im), cg_mat.t())
        return torch.stack((D_re, D_im), dim=0)

    @staticmethod
    def _conj_complex(D):
        """
        Static method to compute the complex conjugate of a complex tensor.
        
        Parameters
        ----------
        D : `torch.Tensor`
            Complex tensor of shape (2, ...).
        
        Returns
        -------
        `torch.Tensor`
            Complex conjugate of D.
        """
        re, im = D.unbind(0)
        return torch.stack((re, -im), dim=0)
    
    @staticmethod
    def conj(D):
        """
        Computes the complex conjugate of the stored Wigner D matrix.
        """
        conj = torch.tensor([1, -1], dtype=D.dtype, device=D.device).view(2, 1, 1)
        D = D * conj
        return D

    @staticmethod
    def euler(maxdim, angles=None, device=None, requires_grad=False):
        """
        Creates a dictionary of Lorentz Wigner D matrices for all (k, n) irreps 
        up to a maximum weight determined by `maxdim`.

        Parameters
        ----------
        maxdim : `int`
            Maximum weight (l) for which to construct the matrices (all $k, n < \text{maxdim}$).
        angles : list[`float`], (optional)
            List of Euler angles (alpha, beta, gamma) representing the rotation in radians. 
            If None, angles are initialized from a uniform distribution.
        device : `torch.device`, optional
            Device on which to store the matrices.
        requires_grad : `bool`, (optional)
            Controls whether the resulting tensor requires gradient computation. Default is False.
            
        Returns
        -------
        obj:`GWignerD`
            Initialized instance of :obj:`GWignerD`.
        """
        if angles is None:
            alpha = torch.rand(1).item() * 2 * pi
            beta = torch.rand(1).item() * 2 * pi / 2.0
            gamma = torch.rand(1).item() * 2 * pi
        else:
            alpha, beta, gamma = angles

        wigner_d = {}
        for k in range(maxdim):
            for n in range(maxdim):
                wigner_d[(k, n)] = GWignerD.lorentz_d((k, n), alpha, beta, gamma, device=device)
        return GWignerD(wigner_d)

    def _get_shape(self, key):
        k, n = key
        d = (k + 1) * (n + 1)
        return (2, d, d)

    @staticmethod
    def complex_from_numpy(z: np.ndarray, dtype=torch.float, device=torch.device('cpu')) -> torch.Tensor:
        """
        Convert a numpy complex array `z` -> torch tensor shaped (2, ...),
        idx 0 = real part, idx 1 = imag part, on requested dtype/device.
        """
        zr = torch.from_numpy(np.ascontiguousarray(z.real)).to(dtype=dtype, device=device)
        zi = torch.from_numpy(np.ascontiguousarray(z.imag)).to(dtype=dtype, device=device)
        return torch.stack((zr, zi), dim=0)

    @staticmethod
    def WignerD(j, alpha, beta, gamma, dtype=torch.float64, device=torch.device('cpu')):
        """
        Static method to build the full Wigner D matrix for spin j.

        Parameters
        ----------
        j : `float`
            Spin (angular momentum) value.
        alpha, beta, gamma : `float`
            Euler angles parameterizing the rotation.
        device : `torch.device`, (optional)
            Device on which to store the matrix.
        dtype : `torch.dtype`, (optional)
            Data type to use for the matrix values.

        Returns
        -------
        `torch.Tensor`
            Full complex Wigner D matrix of shape (2, 2j+1, 2j+1).
        """
        alpha_f = float(alpha)
        beta_f  = float(beta)
        gamma_f = float(gamma)

        d = GWignerD.littled(j, beta_f)

        m = np.arange(-j, j + 1, 1.0)

        left = np.exp(1j * alpha_f * m[:, None])
        right = np.exp(1j * gamma_f * m)

        D = left * d * right

        #if numpy_test:
        #    return D
        return GWignerD.complex_from_numpy(D, dtype=dtype, device=device)

    @staticmethod
    def littled(j, beta):
        """
        Static method to compute the "little-d" matrix, this is defined as
        exp(-i beta J_y)
        This forms the core block of the Wigner D matrix.
        """
        Jy = GWignerD._create_Jy(j)
        evals, evecs = np.linalg.eigh(Jy)
        D_e = np.diag(np.exp(-1j * beta * evals))
        d = evecs @ D_e @ evecs.conj().T
        return d

    @staticmethod
    def _create_Jp_matrix(j):
        """
        Constructs the J+ raising operator matrix for spin j.
        """
        d = int(round(2 * j + 1))
        m = np.arange(-j, j + 1, 1.0)
        Jp = np.zeros((d, d), dtype=complex)
        for i in range(d - 1):
            m_i = m[i]
            val = np.sqrt((j - m_i) * (j + m_i + 1.0))
            Jp[i, i + 1] = val
        return Jp

    @staticmethod
    def _create_Jy(j):
        """
        Builds the Jy operator matrix for spin j using the ladder operators J+ and J-.
        """
        Jp = GWignerD._create_Jp_matrix(j)
        Jm = Jp.conj().T
        Jy = (Jp - Jm) / complex(0, 2)
        Jy = 0.5 * (Jy + Jy.conj().T)
        return Jy

    @staticmethod
    def _create_Jx(j):
        """
        Builds the Jx operator matrix for spin j using the ladder operators J+ and J-.
        """
        Jp = GWignerD._create_Jp_matrix(j)
        Jm = Jp.conj().T
        Jx = 0.5 * (Jp + Jm)
        Jx = 0.5 * (Jx + Jx.conj().T)
        return Jx









