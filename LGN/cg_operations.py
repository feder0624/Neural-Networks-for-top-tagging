import torch
from math import inf

from cg_components import CGModule
from g_containers import GTau, GVec

# ------------------------------------------------------- #
# --------------- # CG - product class # ---------------- #
# ------------------------------------------------------- #


class CGProduct(CGModule):
    """
    Subclass of :obj:`CGModule` designed to handle Clebsch-Gordan products and 
    determine the resulting multiplicity of the output representation.

    Parameters
    ----------
    tau1 : obj:`GTau`
        Multiplicity of the first input representation.
    tau2 : obj:`GTau`
        Multiplicity of the second input representation.
    maxdim : `int`, (optional)
        Maximum weight (l) to include in the CG product. Default is 2.
    cg_dict : obj:`CGDict`, (optional)
        The precomputed Clebsch-Gordan dictionary.
    device : `torch.device`, (optional)
        Device on which to store the module and dictionary. Default is 'cpu'.
    dtype : `torch.dtype`, (optional)
        Data type for the tensors. Default is torch.float64.
    aggregate : `bool`, (optional)
        If True, signals that the operation includes an aggregation step 
        (example: when multiplying atom and edge features). Default is False.
    """
    def __init__(self, tau1=None, tau2=None, maxdim=2, cg_dict=None, device=torch.device('cpu'), dtype=torch.float64, aggregate=False):
        super().__init__(cg_dict=cg_dict, maxdim=maxdim, device=device, dtype=dtype)
        self.tau1 = tau1
        self.tau2 = tau2
        self._maxdim = maxdim
        self._aggregate= aggregate

    def forward(self, rep1, rep2):
        """
        Performs the Clebsch-Gordan product between two representations.

        Parameters
        ----------
        rep1 : obj:`GVec`
            First input representation.
        rep2 : obj:`GVec`
            Second input representation.

        Returns
        -------
        obj:`GVec`
            GVec containing the output representations after decomposition.
        """
        return cg_product(self.cg_dict, rep1, rep2, maxdim=self._maxdim, aggregate=self._aggregate)
    
    @property
    def tau_out(self):
        """
        Property used to return the output multiplicity in the form of a :obj:`GTau` object.
        Used to properly initialise subsequent layers in the network.

        Returns
        -------
        obj:`GTau`
            Output multiplicity of the Clebsch-Gordan product.
        """
        if not self.tau1 or not self.tau2:
            raise ValueError('Module not initialized with input type!')
            
        tau1_dict = self.tau1._tau if hasattr(self.tau1, '_tau') else dict(self.tau1.items())
        tau2_dict = self.tau2._tau if hasattr(self.tau2, '_tau') else dict(self.tau2.items())

        nchan = tau2_dict.get((0,0), 0)
        if nchan == 0:
             nchan = max([val for val in tau2_dict.values() if val > 0] + [1])
        
        tau1_indices = {key: 1 for key, val in tau1_dict.items() if val > 0}
        tau2_indices = {key: 1 for key, val in tau2_dict.items() if val > 0}
        
        tau_out_indices = {}
        maxdim = self._maxdim

        keys1 = list(tau1_indices.keys())
        keys2 = list(tau2_indices.keys())
        
        for (k1, n1) in keys1:
            if tau1_indices[(k1, n1)] == 0:
                continue
            for (k2, n2) in keys2:
                if tau2_indices[(k2, n2)] == 0:
                    continue
                    
                if max(k1, n1, k2, n2) >= maxdim:
                    continue
                    
                kmin, kmax = abs(k1 - k2), min(k1 + k2, maxdim - 1)
                nmin, nmax = abs(n1 - n2), min(n1 + n2, maxdim - 1)
                
                for k in range(kmin, kmax + 1, 2):
                    for n in range(nmin, nmax + 1, 2):
                        tau_out_indices.setdefault((k, n), 0)
                        tau_out_indices[(k, n)] += tau1_indices[(k1, n1)] * tau2_indices[(k2, n2)]

        tau_out = {key: nchan * t for key, t in tau_out_indices.items()}
        
        return GTau(tau_out)
        

# ------------------------------------------------------- #
# ----------- # CG - product implementation # ----------- #
# ------------------------------------------------------- #

def cg_product(cg_dict, rep1, rep2, aggregate=False, maxdim=float('inf'), debug=False):
    """
    Function to calculate the Clebsch-Gordan product explicitly between two representations.
    The product rep1 (x) rep2 is decomposed into a direct sum of irreps
    by contracting the complex Kronecker product with the CG matrices.

    Parameters
    ----------
    cg_dict : obj:`CGDict`
        The precomputed CG dictionary.
    rep1 : obj:`GVec`
        First representation.
    rep2 : obj:`GVec`
        Second representation.
    aggregate : `bool`, (optional)
        Whether to apply aggregation (sun) inside the complex Kronecker product.
        Default is False.
    maxdim : `int`, (optional)
        Maximum weight (l) for the output irreps to include in the result.
        Default is infinity.
    debug : `bool`, (optional)
        If True, prints debug information during the process. Default is False.

    Returns
    -------
    obj:`GVec`
        GVec containing the decomposed representations.
    """
    product = {}

    for (k1, n1), irrep1 in rep1.items():
        for (k2, n2), irrep2 in rep2.items():
            # the keys for the operation are taken form CGDict
            cg_matrix_keys = list(cg_dict[((k1, n1), (k2, n2))].keys())
            # we only allow keys in the range of maxdim
            cg_matrix_keys = [key for key in cg_matrix_keys if key[0] <= maxdim and key[1] <= maxdim]

            if not cg_matrix_keys:
                continue

            # Concatenate the CG matrices mulitplicity channel
            cg_matrix = torch.cat([cg_dict[((k1, n1), (k2, n2))][key].to(device=irrep1.device, dtype=irrep1.dtype) for key in cg_matrix_keys], dim=-2)
            
            # product of the two irreps
            irrep_product = complex_kron_product(irrep1.to(irrep1.dtype), irrep2.to(irrep1.dtype), aggregate)

            # Apply CG decomposition
            cg_decomposition = torch.squeeze(torch.matmul(cg_matrix, torch.unsqueeze(irrep_product, -1)), -1)
            
            split = [(k + 1) * (n + 1) for (k, n) in cg_matrix_keys]
            cg_decomposition = torch.split(cg_decomposition, split, dim=-1)

            if debug:
                print(f"rep1 keys: {rep1.data.keys()}, rep2 keys: {rep2.data.keys()}")
                print(f"Current pair: {(k1, n1), (k2, n2)}, CG keys: {list(cg_dict[((k1,n1),(k2,n2))].keys())}")
                print(f"cg_matrix_keys: {cg_matrix_keys}")

            for index, key in enumerate(cg_matrix_keys):
                product.setdefault(key, [])
                product[key].append(cg_decomposition[index])

    # then we concatenate everything along the multiplicty key
    product = {key: torch.cat(val, dim=-2) for key, val in product.items()}
    return GVec(product)

# ------------------------------------------------------- #

def complex_kron_product(z1, z2, aggregate=False):
    """
    Evaluates the complex Kronecker tensor product of two complex tensors z1 (x) z2.
    The function implements the complex matrix mutliplication.

    Parameters
    ----------
    z1 : `torch.Tensor`
        First input tensor.
    z2 : `torch.Tensor`
        Second input tensor.
    aggregate : `bool`, (optional)
        If True, performs aggregation (sum over a dimension)
        on the resulting tensor product. Default is False.

    Returns
    -------
    `torch.Tensor`
        Tensor representing the resulting complex tensor product.
    """
    s1 = z1.shape
    s2 = z2.shape
    #print(f'shape of tensor 1 = {s1}')
    #print(f'shape of tensor 2 = {s2}')
    assert(len(s1) >= 3), 'Must have batch dimension!'
    assert(len(s2) >= 3), 'Must have batch dimension!'

    b1, b2 = s1[1:-2], s2[1:-2]
    s1, s2 = s1[-2:], s2[-2:]

    #print(f'b1 = {b1}, b2 = {b2}')
    #print(f's1 = {s1}, s2 = {s2}')
    if not aggregate:
        assert(b1 == b2), 'Batch sizes must be equal! {} {}'.format(b1, b2)
        b = b1
    else:
        if (len(b1) == 3) and (len(b2) == 2):
            assert(b1[0] == b2[0]), 'Batch sizes must be equal! {} {}'.format(b1, b2)
            assert(b1[2] == b2[1]), 'Neighborhood sizes must be equal! {} {}'.format(b1, b2)

            z2 = z2.unsqueeze(2)
            b2 = z2.shape[1:-2]
            b = b1

            agg_sum_dim = 3

        elif (len(b1) == 2) and (len(b2) == 3):
            assert(b2[0] == b1[0]), 'Batch sizes must be equal! {} {}'.format(b1, b2)
            assert(b2[2] == b1[1]), 'Neighborhood sizes must be equal! {} {}'.format(b1, b2)

            z1 = z1.unsqueeze(2)
            b1 = z1.shape[1:-2]
            b = b2

            agg_sum_dim = 3

        else:
            raise ValueError('Batch size error! {} {}'.format(b1, b2))

    assert(s1[0] == s2[0]), 'Number of channels must match! {} {}'.format(s1[0], s2[0])

    s12 = (4,) + b + (s1[0], s1[1] * s2[1])

    # here we add extra empty dimensions to construct a tensor product
    s10 = (2, 1) + b1 + (s1[0],) + torch.Size([s1[1], 1])
    s20 = (1, 2) + b2 + (s1[0],) + torch.Size([1, s2[1]])

    z = (z1.view(s10) * z2.view(s20))
    z = z.contiguous().view(s12)
    if aggregate:
        # Aggregation is a sum over the dimension defined above
        z = z.sum(agg_sum_dim, keepdim=False)

    zrot = torch.tensor([[1., 0., 0., -1.], [0., 1., 1., 0.]], dtype=z.dtype, device=z.device)
    z = torch.einsum("ab,b...->a...", zrot, z)
    return z