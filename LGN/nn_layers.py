import torch
import torch.nn as nn
import numpy as np

from g_containers import GTau, GWeight, GVec
from cg_components import CGModule
from cg_operations import CGProduct
import mixing_functions

# ------------------------------------------------------- #
# ----------- # Representation mixing layer # ----------- #
# ------------------------------------------------------- #

class MixRepresentations(CGModule):
    """
    This is the module to linearly mix the reprsentations within the multiplicity space
    with tau_in into a multiplicity space with tau_out

    Parameters:
    ----------
    tau_in : obj:`GTau`
        this is the multiplicity of the input representation
    tau_out : obj:`GTau`
        this is the multiplicity of the output rerpesentation
    device : `torch.device`
        device to use for the oeprations

    """
    def __init__(self, tau_in, tau_out, device=torch.device('cpu'), dtype=torch.float64):
        super().__init__(device=device, dtype=dtype)

        # remove 0 multiplicity representations
        tau_in_new = {key: val for key, val in tau_in.items() if val}
        #print(f'mixreps tau in test {tau_in_new}') debug print

        # do the same for tau_out
        if isinstance(tau_out, GTau) or isinstance(tau_out, dict):
            tau_out_new = {key: val for key, val in tau_out.items() if val}
        elif isinstance(tau_out, int):
            tau_out_new = {key:tau_out for key, val in tau_in_new.items() if val}
        #print(f'mixreps tau out test {tau_out_new}') debug print

        self.tau_in = GTau(tau_in_new)
        self.tau_out = GTau(tau_out_new)

        #creates random initialized GWeight
        weights = GWeight.randn(self.tau_in, self.tau_out, device=device, dtype=dtype)
        self.weights = weights.as_parameter()

    def forward(self, rep):
        """
        This is the layer that takes the representations as torch tensors for a given weight (l,l)
        and linearly mixes them to produce new representations with the specified multiplicity

        Parameters:
        ----------
        rep : :obj:`torch.Tensor`
            This is the representation to mix

        Returns:
        -------
        :obj:`torch.Tensor`
            this is the tensor of the mixed representation

        """

        if GTau.construct_tau_from_representation(rep).tau != self.tau_in.tau:
            raise ValueError('input tau does not match initialised tau')
        return mixing_functions.mix(self.weights, rep.to(device=self.device, dtype=self.dtype))

    def return_tau_out(self):

        """
        Getter for the tau_out variable

        Returns:
        -------
        tau_out: obj:`GTau`

        """
        return self.tau_out

# ---------------------------------------------- #
# --------------- # CATMIXREPS # --------------- #
# ---------------------------------------------- #

class CatMixReps(CGModule):
    """
    Module to concatenate mix a list of representation
    and then linearly mix them using MixRepresentations.

    Parameters
    ----------
    taus_in : List of :obj:`GTau` (or compatible object).
        List of input tau of representation.
    tau_out : :obj:`GTau`
        Input tau of representation. If an :obj:`int` is input,
        the output type will be set to `tau_out` for each
        parameter in the network.
    maxdim : :obj:`bool`, optional
        Maximum weight to include in concatenation.
    real : :obj:`bool`, optional
        Use purely real mixing weights.
    weight_init : :obj:`str`, optional
        String to set type of weight initialization.
    device : :obj:`torch.device`, optional  
    dtype : :obj:`torch.dtype`, optional
        

    """
    def __init__(self, taus_in, tau_out, maxdim=None,
                real=False, weight_init='randn',
                device=None, dtype=None):
        super().__init__(device=device, dtype=dtype)

        #create GTau containers for the tau of each representation
        self.taus_in = [GTau(tau) for tau in taus_in if tau]

        #adjourn the maximum dimension
        if maxdim is None:
            maxdim = max(sum(dict(i for tau in taus_in for i in tau.items()), ())) + 1

        self.maxdim = maxdim

        tau_cat = {}
        #concatenation: taus addition for same representation
        for tau in taus_in:
            #print(f'the tau of test is {tau.tau}')
            for key, val in tau.items():

                if val > 0 and max(key) <= maxdim - 1:
                    tau_cat.setdefault(key, 0)
                    tau_cat[key] += val

        self._tau_cat = GTau(tau_cat)  # GTau on tau after concatenation

        # Mixing layer: linear map from concatenated tau to target tau
        self.mix_reps = MixRepresentations(self._tau_cat, tau_out, device=device, dtype=dtype)


        self.tau_out = GTau(self.mix_reps.return_tau_out())

    def forward(self, reps_in):

        """
        Forward pass: concatenate and mix input representations.

        Parameters
        ----------
        reps_in : list of :obj:`GTensor`
            List of input representation tensors.

        Returns
        -------
        reps_out: :obj:`GTensor`
            Output representation after concatenation and mixing.
        """

        # Truncate representations with index > maxdim
        if self.maxdim is not None:
            reps = [rep.truncate(self.maxdim) for rep in reps_in]

        reps_cat = mixing_functions.cat(reps)  #concatenation of representations
        #print(f'this is the actual input tau {GTau.construct_tau_from_representation(reps_cat).tau}') #debug print
        #print(f'this is the input expected tau {self._tau_cat.tau}') #debug print
        reps_out = self.mix_reps(reps_cat)  # Linear mix

        return reps_out


    def tau(self):
        return self.tau_out

# ---------------------------------------------------- #
# --------------- # Scalar MLP layer # --------------- #
# ---------------------------------------------------- #

class CGMLP(nn.Module):

    """
    Multilayer perceptron acting on scalar parts of GVec's.
    Operates only on scalars.

    Parameters:
    ---------
    tau : :obj: `GTau`
        multiplicity of representation
    num_hidden : int
        number of hidden layers
    layer_width_mul : int
        size of hidden layers
    device : :obj:`torch.device`, optional      
    dtype : :obj:`torch.dtype`, optional
      
    """

    def __init__(self, tau, num_hidden=3, layer_width_mul=2, device=torch.device('cpu'), dtype=torch.float64):
        super(CGMLP, self).__init__()

        self.tau = tau
        num_scalars = 2 * tau[(0, 0)]
        self.num_scalars = num_scalars
        layer_width = layer_width_mul * num_scalars

        self.linear = nn.ModuleList()
        self.linear.append(nn.Linear(num_scalars, layer_width))
        for i in range(num_hidden - 1):
            self.linear.append(nn.Linear(layer_width, layer_width))
        if num_hidden > 0:
            self.linear.append(nn.Linear(layer_width, num_scalars))
        else:
            self.linear.append(nn.Linear(num_scalars, num_scalars))

        activation_fn = nn.LeakyReLU()

        self.activations = nn.ModuleList()

        for i in range(num_hidden):

            self.activations.append(activation_fn)

        self.register_buffer('zero', torch.tensor(0, device=device, dtype=dtype))

        self.to(device=device, dtype=dtype)

    def forward(self, reps_in, mask=None):
        """
        Forward pass: basic MLP, loop over a linear layer followed by a non-linear activation

        Parameters:
        ----------
        reps_in: :obj: `GVec`
            input representation
        mask: :obj: `bool`, optional
            byte mask used to hide zero-padded elements in the atom data
        Returns:
        -------
        reps_out: :obj: `GVec`
            output representation
        """

        reps_out = reps_in
        x = reps_out.pop((0, 0)).squeeze(-1)
        s = x.shape

        x = x.permute(1,2,3,0).contiguous().view(s[1:3] + (self.num_scalars,))

        for (lin, activation) in zip(self.linear, self.activations):
            x = activation(lin(x))

        # After last non-linearity, apply a final linear mixing layer
        x = self.linear[-1](x)

        # If mask is included, mask the output

        if mask is not None:
            x = torch.where(mask, x, self.zero)

        reps_out[(0, 0)] = x.view(s[1:]+(2,)).permute(3,0,1,2).unsqueeze(-1)
        
        return reps_out

    def scale_weights(self, scale):
        self.linear[-1].weight *= scale
        if self.linear[-1].bias is not None:
            self.linear[-1].bias *= scale

# --------------------------------------------------- #
# ------------- # Convolutional layer # ------------- #
# --------------------------------------------------- #

class LGNCG(CGModule):

    """
    Convolutional layers of the LGN. At each level the atom representations
    are updated using CG products combined with learnable zonal and radial
    functions. This is followed by an equivariant MLP which combines the
    output representations of the CG layers within their multiplicities.

    Parameters
    ----------
    maxdim : list[int]
        max weight for which to evaluate the reps via the CG products
    tau_in_atom : list[:obj: `GTau`]
        Input representation of atoms.
    tau_pos : list[int]
        List of positional representation types per level.
    num_cg_levels : int
        number of CG layers
    num_channels : list[int]
        Output channels per level (len = num_cg_levels + 1).
    mlp_depth : int
        Number of hidden layers in each MLP.
    mlp_width : int
        Multiplier for MLP hidden layer width.
    device : `torch.device`
        device on which to perform the calculations and store the results
    cg_dict : obj:`CGDict`
        Precomputed Clebsch–Gordan dictionary.

    """

    def __init__(self, maxdim, tau_in_atom, tau_pos,
                num_cg_levels, num_channels, weight_init,
                mlp_depth=None, mlp_width=None, device=None, dtype=None, cg_dict=None):

        super().__init__(device=device, dtype=dtype, cg_dict=cg_dict)

        device, dtype, cg_dict = self.device, self.dtype, self.cg_dict

        # Determine initial atomic representation type
        tau_atom = tau_in_atom.tau if isinstance(tau_in_atom, CGModule) else tau_in_atom

        # Initialize the list with the Input Tau (Level 0)
        self.tau_levels_atom = [tau_atom] 

        self.cg_aggregates = nn.ModuleList()
        self.cg_powers = nn.ModuleList()
        self.cat_mixes = nn.ModuleList()
        self.mlp_levels = nn.ModuleList()

        for level in range(num_cg_levels):

            # CG aggregation (atom x edge)
            cg_aggregate = CGProduct(tau_atom, tau_pos[level], aggregate=True, maxdim=maxdim[level],
                                    device=device, dtype=dtype, cg_dict=cg_dict)

            tau_ag = cg_aggregate.tau_out

            # CG non-linearity (atom x atom)
            cg_power = CGProduct(tau_atom, tau_atom, maxdim=maxdim[level],
                                device=device, dtype=dtype, cg_dict=cg_dict)

            tau_sq = cg_power.tau_out
            
            #DEBUG PRINTS
            #print(f'la shape quadrata attesa è = {tau_sq._tau}') 
            #print(f'la shape agg attesa e = P{tau_ag._tau}') 
            #print(f'la shape atom attesa e = {tau_atom._tau}')
            
            # Concatenate and mix (aggregated, original, squared)
            cat_mix = CatMixReps([tau_ag, tau_atom, tau_sq],
                                num_channels[level + 1], maxdim=maxdim[level],
                                weight_init=weight_init, device=device, dtype=dtype)

            # Append to module lists
            self.cg_aggregates.append(cg_aggregate)
            self.cg_powers.append(cg_power)
            self.cat_mixes.append(cat_mix)

            # MLP on output representation
            mlp_level = CGMLP(cat_mix.tau_out,
                            num_hidden=mlp_depth,
                            layer_width_mul=mlp_width,
                            device=device, dtype=dtype)

            self.mlp_levels.append(mlp_level)

            # Update tau_atom for next level (tau_atom becomes the output tau of the level)
            # The MLP preserves the overall tau structure set by cat_mix.tau_out

            tau_atom = cat_mix.tau_out
            
            # Append the output tau of the current level to the list
            self.tau_levels_atom.append(tau_atom)

    

    def forward(self, atom_reps, atom_mask, rad_funcs, zonal_functions):
        
        """
        Forward pass through LGNCG layers.

        Parameters
        ----------
        atom_reps : obj:`GVec`
            input atomic representations
        atom_mask : torch.tensor
            byte mask used to hide zero-padded elements in the atom data
        rad_funcs : list[obj:`GScalar`]
            learnable radial filter functions, one per CG level
        zonal_functions : obj:`GVec`
            spherical harmonics representing angular dependencies

        Returns
        -------
        atoms_all : list[:ob:`GVec`]
            atomic representations after each CG-MLP level,
            including initial input representations.
        """
        atoms_all = [atom_reps]  # Keep initial representations

        for idx in range(len(self.cg_aggregates)):
            # Combine radial filters with angular (zonal) functions
            edge_reps = rad_funcs[idx].multiply_gvec( zonal_functions )

            # Aggregate neighbor info weighted by edge reps
            #print('Computing edge reps \n')
            reps_ag = self.cg_aggregates[idx](atom_reps, edge_reps)

            # CG self-interaction
            #print('computing atom reps \n')
            reps_sq = self.cg_powers[idx](atom_reps, atom_reps)

            #DEBUG PRINTS
            #print(f'tau delle reps aggregate = {reps_ag.tau._tau}')
            #print(f'tau delle reps quadrate = {reps_sq.tau._tau}')
            #print(f'tau delle reps atom = {atom_reps.tau._tau}')

            #print('Now cat mix the taus: first print the tau_constructed')

            #print(f'constructed tau_aggregate {GTau.construct_tau_from_representation(reps_ag).tau}')
            #print(f'constructed tau_square {GTau.construct_tau_from_representation(reps_sq).tau}')
            #print(f'constructed tau_atom {GTau.construct_tau_from_representation(atom_reps).tau}')

            # Concatenate: aggregated + input + squared, then mix
            reps_out = self.cat_mixes[idx]([reps_ag, atom_reps, reps_sq])

            #print('Now equivariant MLP')
            # Apply equivariant MLP
            atom_reps = self.mlp_levels[idx](reps_out)

            atoms_all.append(atom_reps)

        return atoms_all

# ------------------------------------------------------ #
# ------------- # Scalar extractor layer # ------------- #
# ------------------------------------------------------ #

class GetScalarsAtom(nn.Module):

    """
    This class extracts invariant scalar features from
    covariant atomic representations across multiple levels.

    Parameters
    ----------
    tau_levels : list[:obj: `GTau`]
        a list with the multiplicities of the irreps 
    device : :obj:`torch.device`, optional
    dtype : :obj:`torch.dtype`, optional
        
    """
    def __init__(self, tau_levels,  device=torch.device('cpu'), dtype=torch.float):
        super().__init__()

        self.device = device
        self.dtype = dtype

        self.maxdim = max(len(tau.tau) for tau in tau_levels) - 1

        split_l0 = [tau[(0, 0)] for tau in tau_levels] #it contains l=0 for each level
        split_full = [sum(tau.values()) for tau in tau_levels] #it contains all l

        self.num_scalars = sum(split_full)
        self.split = split_full

    
    def forward(self, reps_all_levels):
    
        reps = mixing_functions.cat(reps_all_levels)
        scalars = reps.pop((0, 0)) 

        if len(reps.keys())>0:

            # Calculation of the norms
            scalars_full = list(normsq(reps).values()) 
            
            # Scalar part (l=0)
            scalars = scalars.permute(1, 2, 3, 0, 4) # (B, N, C, Z, D)
            scalars = scalars.contiguous().view(scalars.shape[0], scalars.shape[1], -1) # (B, N, C*Z*D)

            # Norms part (l>0)
            
            scalars_full_flat = []
            for s_tensor in scalars_full:
                 s_tensor = s_tensor.permute(1, 2, 3, 0, 4) # (B, N, C, Z, D)
                 s_tensor = s_tensor.contiguous().view(s_tensor.shape[0], s_tensor.shape[1], -1)
                 scalars_full_flat.append(s_tensor)

            # Combine all scalars
            all_scalars = [scalars] + scalars_full_flat
            
            # Concatenate all scalar features along the feature dimension (index 2)
            scalars = torch.cat(all_scalars, dim=-1) # <--- FEATURE AXIS CONCAT

        # Return the final tensor of shape (B, N, Total_Scalars)
        return scalars


    def forward_old(self, reps_all_levels):
        """
        Forward step for :class:`GetScalarsAtom`

        Parameters
        ----------
        reps_all_levels : list[:obj: `GVec`]
            List of covariant atom features at each level 

        Returns
        -------
        scalars : :obj: `torch.tensor`
            invariant scalar atom features for each atom

        """

        reps = mixing_functions.cat(reps_all_levels) #concatenation of every GVec into a global one; reps maps (l,l) into a tensor for each rep.
        scalars = reps.pop((0, 0)) #takes the components with l=0 from reps, that now only has l>0.

        if len(reps.keys())>0:

        #Calculation of the norms: we have a scalar for each level which are then concatenated
            scalars_full = list(normsq(reps).values())
            scalars = [scalars] + scalars_full
            scalars = torch.cat(scalars, dim=reps.tau) #a tensor of invariant scalar for each atom

        return scalars


def normsq(p):

    """
    Computes the Lorentzian norm squared of reps presented in the canonical basis
    If the rep contains multiple irreps, it outputs a dictionary of tensors, otherwise a tensor.
    
    """
    if type(p) is dict or isinstance(p, GVec):
        pass
    else:
        p = {(1, 1): p}
    return repdot(p, p)

def metric(key):
    k, n = key
    met = [(1 if l == ll and m + mm == 0 else 0) * (-1)**(int(l + m))
           for l in np.arange(abs(k - n) / 2, (k + n) / 2 + 1, 1)
           for m in np.arange(-l, l + 1, 1)
           for ll in np.arange(abs(k - n) / 2, (k + n) / 2 + 1, 1)
           for mm in np.arange(-ll, ll + 1, 1)]
    return torch.tensor(met, dtype=torch.float).view([(k + 1) * (n + 1), (k + 1) * (n + 1)])

def repdot(rep1, rep2):

    """
    Lorentzian dot product of any two GVec's of the same representation type
    written in the canonical basis. This dot product is invariant under LorentzD matrices.
    
    """
    device = list(rep1.values())[0].device
    dtype = list(rep1.values())[0].dtype
    n = {}
    assert {key: part.shape for key, part in rep1.items()} == {key: part.shape for key, part in rep2.items()}, 'rep1 and rep2 must have all the same irreps of the same shapes!'
    for key in rep1.keys():
        met = metric(key).to(device=device, dtype=dtype)
        n.setdefault(key, torch.tensor([], device=device, dtype=dtype))
        n[key] = torch.stack((
            torch.einsum('...a,ab,...b->...', rep1[key][0], met, rep2[key][0]) - torch.einsum('...a,ab,...b->...', rep1[key][1], met, rep2[key][1]),
            torch.einsum('...a,ab,...b->...', rep1[key][0], met, rep2[key][1]) + torch.einsum('...a,ab,...b->...', rep1[key][1], met, rep2[key][0])), 0).unsqueeze(-1)
    #
    # if len(rep1.keys())==1:
    #     key=list(rep1.keys())[0]
    #     n=n[key]

    return n

# --------------------------------------------------- #
# ------------- # linear output layer # ------------- #
# --------------------------------------------------- #

class OutputLinear(nn.Module):
    """
    This module takes invariant scalar features from all atoms,
    aggregates them by summing over atoms to ensure permutation invariance
    and applies a linear layer to produce a final prediction.

    Parameters
    ----------

    num_scalars :int
     Number scalars that will be used in the prediction at the output of the network.

    """
    def __init__(self, num_scalars, device=torch.device('cpu'), dtype=torch.float64):

        super(OutputLinear, self).__init__()

        self.device = device
        self.dtype = dtype
        self.num_scalars = num_scalars

        if num_scalars > 0:
          #every scalar has two components (2*num_scalars) and the output has two channels
            self.lin = nn.Linear(2 * num_scalars, 2, bias=True) #controllare se bias=True (era messo così di default)
            self.lin.to(device=device, dtype=dtype)

        self.zero = torch.tensor(0, dtype=dtype, device=device)

    def forward(self, scalars, atom_mask=None): # Added atom_mask back for completeness
        """
        Forward step for :class:`OutputLinear`
        
        Parameters
        ----------
        scalars : :obj: `torch.tensor` 
            scalar features, expected shape (B, N, F)
        atom_mask : :obj: `torch.tensor`
            byte mask used to hide zero-padded elements in the atom data
        Returns
        -------
        predict : :obj: `torch.tensor`
        

        """
        if self.num_scalars > 0:
            
            # Masking: Apply atom_mask (B, N) across the feature dimension (F)
            if atom_mask is not None:
                # Unsqueeze mask to (B, N, 1) to broadcast over the features (F)
                scalars = scalars * atom_mask.unsqueeze(-1)
            
            # Sum over atoms (N), which is dimension 1 in the (B, N, F) structure.
            # This ensures permutation invariance (aggregation).
            scalars = scalars.sum(dim=1) # Result shape: (Batch, Total_Scalars)
            
            # Apply linear mixing. No complex permuting needed.
            predict = self.lin(scalars)

        else:
            predict = scalars

        return predict

   

