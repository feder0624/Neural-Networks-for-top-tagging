import numpy as np
import torch
from torch.nn import Module
import torch.nn as nn
from cg_operations import cg_product
from g_containers import GScalar, GVec, GTau
from cg_components import CGModule

# ------------------------------------------------- #
# ------------- # Radial Functiions # ------------- #
# ------------------------------------------------- #


class RadialFilters(nn.Module):
    """
    Module used for the calculation of the radial functions applied in the edge
    convolution step.

    These radial filters are computed by combining a set of Lorentzian basis
    functions, which are parametrized by learnable weights (a, b, c).
    These parameters are initialized randomly and updated during training,
    acting similarly to learnable convolution filters in a regular CNN by
    modulating the features based on Minkowski distance.

    Parameters
    ----------
    max_zf : list[`int`]
        List of maximum weight (l) for which to calculate the radial functions,
        one entry per level.
    num_basis_fn : `int`
        Number of Lorentzian basis functions used for mixing.
    num_channels_out : list[`int`]
        Number of output channels (multiplicity) for the radial functions,
        one entry per level.
    num_levels : `int`
        Number of CG layers (convolutional levels) in the network.
    mix : `bool`, (optional)
        If True, applies a linear mixing layer after generating the basis
        functions. Default is True.
    device : `torch.device`, (optional)
        Device to use for the operations and tensor storage. Default is 'cpu'.
    dtype : `torch.dtype`, (optional)
        Data type to use for the tensors. Default is torch.float64.
    """
    def __init__(self, max_zf, num_basis_fn, num_channels_out, num_levels, mix=True, device=torch.device('cpu'), dtype=torch.float64):
            super().__init__()
            self.num_levels = num_levels
            self.max_zf = max_zf
            self.num_basis_fn = num_basis_fn
            self.num_channels_out = num_channels_out
            self.device = device
            self.dtype = dtype
            self.mix = mix
            
            # construct the list of parameters
            self.b_list = nn.ParameterList()
            self.a_list = nn.ParameterList()
            self.c_list = nn.ParameterList()
            self.linear_levels = nn.ModuleList()

            # iteration over all the CG layers to append the randomly generated weights
            for level in range(num_levels):
                basis_size = (1,1,1, 2*self.num_basis_fn)
                self.a_list.append( nn.Parameter(torch.randn(basis_size, device=device, dtype=dtype)) )
                self.b_list.append( nn.Parameter(torch.randn(basis_size, device=device, dtype=dtype)) )
                self.c_list.append( nn.Parameter(torch.randn(basis_size, device=device, dtype=dtype)) )

                linear = nn.ModuleList()
                if mix is True:
                    out_size = 2*self.num_channels_out[level]
                    for _ in range(self.max_zf[level] + 1):
                        linear.append( nn.Linear( 2*self.num_basis_fn, out_size ).to(device=device, dtype=dtype) )

                self.linear_levels.append(linear)

            self.register_buffer('zero', torch.tensor(0, device=device, dtype=dtype))

    def forward(self, norms, edge_mask):
        """
        Calculates the radial filter functions for all edges in the batch.

        The output is a list of `GScalar` objects, one for each level, which
        will later be multiplied by the angular (Zonal) GVecs.

        Parameters
        ----------
        norms : `torch.Tensor`
            Tensor of Minkowski distances between pairs of momenta (edges).
            Shape is typically (B, N, N).
        edge_mask : `torch.Tensor`
            Boolean tensor (often cast to byte) masking active edges (i.e.,
            non-padded particle pairs).

        Returns
        -------
        list of obj:`GScalar`
            List of radial output levels, where each GScalar contains the
            multiplicity-mixed radial factors.
        """
        s = norms.shape
        edge_mask = edge_mask.byte().unsqueeze(-1)
        norms = norms.unsqueeze(-1)
        out_levels = []

        for level in range(self.num_levels):
            a = self.a_list[level]
            b = self.b_list[level]
            c = self.c_list[level]

            radial = torch.where(edge_mask, b * (torch.ones_like(b) + (c * norms).pow(2)).pow(-1) + a, self.zero).unsqueeze(-1)
            radial_prod = radial.view(s + (1, 2*self.num_basis_fn,))
            radial_functions = []
            
            for l in range(self.max_zf[level] + 1):
                line = self.linear_levels[level][l]
                out = line(radial_prod)
                if self.mix is True:
                    if len(s) == 3:
                        view = out.view(s + (self.num_channels_out[level], 2))
                        permuted = view.permute(4,0,1,2,3)
                    else:
                        view = out.view(s + (self.num_channels_out[level], 2))
                        permuted = view.permute(3,0,1,2)
                    radial_functions.append( permuted )

            out_levels.append( GScalar( { (l,l): radial_functions[l] for l in range(len(radial_functions)) } ) )
        return out_levels
    
    @property
    def tau(self):
        """
        produces a list of GTau for the multiplicity at each level.

        Returns
        -------
        list[obj:GTau]
        multiplicity of the output channel for the radial functions at
        each cg layer under each irrep key (l,l)
        """
        taus = []
        for level in range(self.num_levels):
            max_l = self.max_zf[level]
            num_ch = self.num_channels_out[level]
            tau_dict = { (l, l): int(num_ch) for l in range(max_l + 1) }
            taus.append(GTau(tau_dict))
        return taus
    

# --------------------------------------------------- #
# ------------- # Spherical Harmonics # ------------- #
# --------------------------------------------------- #


class ZonalFunction(CGModule):
    """
    Subclass of CGModule that calculates the Lorentz-equivariant representation
    (Zonal Functions) for a single 4-momentum vector (node features).

    Parameters
    ----------
    maxdim : `int`
        Maximum weight $L$ for which to evaluate the irreps via the CG products.
    cg_dict : obj:`CGDict`, (optional)
        Precomputed Clebsch-Gordan dictionary used for recursive decomposition.
    device : `torch.device`, (optional)
        Device for the module and internal tensors.
    dtype : `torch.dtype`, (optional)
        Data type for the tensors.
    """
    def __init__(self, maxdim, cg_dict=None, device=None, dtype=None):
        super().__init__(cg_dict=cg_dict, maxdim=maxdim, device=device, dtype=dtype)

    def forward(self, pos):
       return zonal_functions_4(self.cg_dict, pos, self._maxdim, device=self.device, dtype=self.dtype)


# --------------------------------------------------- #

class ZonalFunctionsRel(CGModule):
    """
    Subclass of CGModule that calculates the Lorentz-equivariant representation
    for the relative 4-momentum vector (edge features).

    Parameters
    ----------
    maxdim : `int`
        Maximum weight $L$ for which to evaluate the irreps via the CG products.
    cg_dict : obj:`CGDict`, (optional)
        Precomputed Clebsch-Gordan dictionary used for recursive decomposition.
    device : `torch.device`, (optional)
        Device for the module and internal tensors.
    dtype : `torch.dtype`, (optional)
        Data type for the tensors.
    """
    def __init__(self, maxdim, cg_dict=None, device=None, dtype=None):
        super().__init__(cg_dict=cg_dict, maxdim=maxdim, device=device, dtype=dtype)

    def forward(self, pos1, pos2):
        relative_p = pos1.unsqueeze(-2) - pos2.unsqueeze(-3)
        return zonal_functions_4(self.cg_dict, relative_p, self._maxdim, device=self.device, dtype=self.dtype)

# --------------------------------------------------- #

def zonal_functions_4(cg_dict, p, maxdim, device=torch.device('cpu'), dtype=torch.float64):
    """
    Computes the Zonal Function GVec by recursively applying the 
    Clebsch-Gordan product on the 4-vector (1,1) representation.

    Parameters
    ----------
    cg_dict : obj:`CGDict`
        Dictionary of CG coefficients.
    p : `torch.Tensor`
        Input 4-momentum tensor, expected to be flattened to shape (B, 4).
    maxdim : `int`
        Maximum weight (l) for which to evaluate the irreps.
    device : `torch.device`, (optional)
        Device for tensor initialization. Default is 'cpu'.
    dtype : `torch.dtype`, (optional)
        Data type for tensor initialization. Default is torch.float64.

    Returns
    -------
    obj:`GVec`
        GVec containing the produced representations up to maxdim.
    `torch.Tensor`
        Tensor of vector norms.
    """
    vector_norm = normsq4(p).unsqueeze(-1)
    mask = (vector_norm != 0)
    vector_norm = torch.where(mask, vector_norm.abs().sqrt(), vector_norm)

    irrep_p = p_to_rep(p) 

    zf = {(0,0): torch.ones(irrep_p[(1,1)].shape[:-1] + (1,), device=device, dtype=dtype)}
    zf.update(irrep_p)
    new_zf = zf

    for l in range(2, maxdim+1):
       irrep_1 = GVec( {(l-1,l-1):zf[(l-1,l-1)]} )
       new_zf = cg_product(cg_dict, irrep_1, irrep_p, maxdim=l+1)[(l,l)]
       new_zf *= (2*l / (l+1))
       zf[(l,l)] = new_zf
    return GVec(zf), vector_norm.squeeze(-1)

# --------------------------------------------------- #

def p_to_rep(p):
    """
    Converts a batch of real 4-momentum vectors into its fundamental complex
    representation of weight (1,1).

    Parameters
    ----------
    p : `torch.Tensor`
        Input 4-momentum tensor, shape (B, 4).

    Returns
    -------
    obj:`GVec`
        GVec containing the complex representation, with a single entry:
        {(1,1): T}, where T is a tensor of shape (2, B, 1, 4).
    """
    device = p.device
    dtype = p.dtype
    cartesian = torch.tensor([[[1, 0, 0, 0], [0, 1 / np.sqrt(2.), 0, 0], 
                                [0, 0, 0, 1], [0, -1 / np.sqrt(2.), 0, 0]],
                                [[0, 0, 0, 0], [0, 0, -1 / np.sqrt(2.), 0], 
                                [0, 0, 0, 0], [0, 0, -1 / np.sqrt(2.), 0]]], 
                                device=device, dtype=dtype)
    
    p = torch.unsqueeze(p, -1)
    irrep_dict = torch.stack([torch.matmul(cartesian[0], p), torch.matmul(cartesian[1], p)], 0)
    irrep_dict = {(1,1): torch.squeeze(irrep_dict, -1).unsqueeze(-2)}  
    return GVec(irrep_dict)

# --------------------------------------------------- #

def normsq4(p):
    """
    Calculates the Minkowski squared norm of a 4-vector.

    Parameters
    ----------
    p : `torch.Tensor`
        Input 4-momentum vector, shape (B, 4).

    Returns
    -------
    `torch.Tensor`
        Squared norm of the input 4-vector, shape (B).
    """
    psq = torch.pow(p, 2)
    return 2 * psq[..., 0] - psq.sum(dim=-1)





