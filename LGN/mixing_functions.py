import torch
from g_containers import GVec, GScalar, GWeight, GTensor

# ------------------------------------------------------- #
# ----------- # Operations between GTensors # ----------- #
# ------------------------------------------------------- #

def cat(rep_list):
    """
    function to evaluate the direct sum of a list of GTensors along the
    multiplicity dimension.

    Parameters
    ----------
    rep_list : list[:obj:`GTensor`]
        list of representations of which to take the direct sum

    Return
    ------
    :obj:`GTensor`
        returns the direct sum of all GTensor objects in the list
    """
    keys_set = set().union(*[rep.keys() for rep in rep_list])
    concatenated = {key: [rep[key] for rep in rep_list if key in list(rep.keys())] for key in keys_set}
    return rep_list[0].__class__({key: torch.cat(reps, dim=rep_list[0].cdim) for key, reps in concatenated.items() if len(reps) > 0})


def mix(weights, rep):
    """
    function to linearly mix representations with weights contained
    in a GWeight object.

    Parameters
    ----------
    weights : :obj:`GWeight`
        weights to use for linear mixing
    rep : :obj:`GVec`
        representation containing the irreps to mix along the C dimension

    Return
    ------
    mixed: :obj:`Gvec`
        mixed direct sum of representations in a list of representations
    """
    if rep.keys() != weights.keys():
        raise ValueError('weights and reps must have the same l_max')
    
    if isinstance(rep, GVec):
        mixed = GVec({key: mix_zweight_zvec(weights[key], rep[key]) for key in weights.keys()})
    elif isinstance(rep, GScalar):
        mixed = GScalar({key: mix_zweight_zscalar(weights[key], rep[key]) for key in weights.keys()})
    elif isinstance(rep, GWeight):
        mixed = GWeight({key: mix_zweight_zvec(weights[key], rep[key]) for key in weights.keys()})
    else:
        raise ValueError('illegal operation, mixing is only implemented with GWeight, GVec, GScalar')
    
    return mixed


def cat_mix(weights, rep_list):
    """
    Function to take the direct sum of a list of representations and then
    mixed them with GWeights.

    Parameters
    ----------
    weights : :obj:`GWeight`
        weights to use for lienar mixing
    rep_list : list[:obj:`GVec`]
        list of representations to concatenate and mix
    
    Return
    ------
    :obj:`GVec`
        mixed direct sum of input representations
    """
    return mix(weights, cat(rep_list))


def dagger(D):
    conj = torch.tensor([1, -1], dtype=D.dtype, device=D.device).view(2, 1, 1)
    D = (D * conj).permute((0, 2, 1))
    return D

# ------------------------------------------------------- #
# ----------- # Operations between GTensors # ----------- #
# ------------------------------------------------------- #

def mix_zweight_zvec(weight, part, zdim=0):
    """
    Apply the linear matrix in :obj:`GWeight` and a part of a :obj:`GVec`.

    Parameters
    ----------
    weight : :obj:`torch.Tensor`
        A tensor of mixing weights to apply to `part`.
    part : :obj:`torch.Tensor`
        Part of :obj:`GVec` to multiply by scalars.

    """
    weight_r, weight_i = weight.unbind(zdim)
    part_r, part_i = part.unbind(zdim)

    return torch.stack([weight_r@part_r - weight_i@part_i,
                        weight_i@part_r + weight_r@part_i], dim=zdim)


def mix_zweight_zscalar(weight, part, zdim=0):
    """
    Apply the linear matrix in :obj:`GWeight` and a part of a :obj:`GScalar`.

    Parameters
    ----------
    scalar : :obj:`torch.Tensor`
        A tensor of mixing weights to apply to `part`.
    part : :obj:`torch.Tensor`
        Part of :obj:`GScalar` to multiply by scalars.

    """
    # Must permute first two dimensions
    weight_r, weight_i = weight.transpose(0, 1).unbind(zdim)
    part_r, part_i = part.unbind(zdim)

    # # Since the dimension to be mixed in part is the right-most,
    return torch.stack([part_r@weight_r - part_i@weight_i,
                        part_r@weight_i + part_i@weight_r], dim=zdim)


def mul_zscalar_zirrep(scalar, part, rdim=-1, zdim=0):
    """
    Multiply the part of a :obj:`GScalar` and a part of a :obj:`GVec`.

    Parameters
    ----------
    scalar : :obj:`torch.Tensor`
        A tensor of scalars to apply to `part`.
    part : :obj:`torch.Tensor`
        Part of :obj:`GVec` to multiply by scalars.

    """
    scalar_r, scalar_i = scalar.unsqueeze(rdim).unbind(zdim)
    part_r, part_i = part.unbind(zdim)

    return torch.stack([part_r * scalar_r - part_i * scalar_i, part_r * scalar_i + part_i * scalar_r], dim=zdim)


def mul_zscalar_zscalar(scalar1, scalar2, zdim=0):
    """
    Complex multiply the part of a :obj:`GScalar` and a part of a
    different :obj:`GScalar`.

    Parameters
    ----------
    scalar1 : :obj:`torch.Tensor`
        First tensor of scalars to multiply.
    scalar2 : :obj:`torch.Tensor`
        Second tensor of scalars to multiply.
    zdim : :obj:`int`
        Dimension for which complex multiplication is defined.


    """
    scalar1_r, scalar1_i = scalar1.unbind(zdim)
    scalar2_r, scalar2_i = scalar2.unbind(zdim)

    return torch.stack([scalar1_r*scalar2_r - scalar1_i*scalar2_i,
                        scalar1_r*scalar2_i + scalar1_i*scalar2_r], dim=zdim)


def _check_keys(val1, val2):

    if type(val1) in [list, tuple] or type(val2) in [list, tuple]:
        if len(val1) != len(val2):
            raise ValueError('Need as many scalars as irreps in the GTensor '
                             '({} {})!'.format(len(val1), len(val2)))
    elif val1.keys() != val2.keys():
        raise ValueError('Two GTensor subclasses contain different irreps '
                         '({} {})!'.format(val1.keys(), val2.keys()))


def _check_mult_compatible(val1, val2):
    """
    Function to check that two GTensors are compatible with regards
    to a specific binary operation.
    """
    
    if (val1.rdim is not None) and (val2.rdim is not None):
        # raise ValueError('Cannot multiply two GVecs together!')
        warnings.warn('Both Inputs have representation dimensions. '
                      'Multiplying them together may break covariance.',
                      RuntimeWarning)


def _dispatch_op(op, val1, val2):
    """
    Used to dispatch a binary operator where at least one of the two inputs is a
    GTensor.
    """
    if isinstance(val1, GScalar) and isinstance(val2, GVec):
        _check_keys(val1, val2)
        applied_op = {key: op(val1[key].unsqueeze(val2.rdim), val2[key]) for key in val1.keys()}
        output_class = GVec
    elif isinstance(val1, GVec) and isinstance(val2, GScalar):
        _check_keys(val1, val2)
        applied_op = {key: op(val1[key], val2[key].unsqueeze(val1.rdim)) for key in val1.keys()}
        output_class = GVec
    elif isinstance(val1, GVec) and type(val2) in (int, float):
        applied_op = {key: op(val2, val) for key, val in val1.items()}
        output_class = GVec
    elif isinstance(val2, GVec) and type(val1) in (int, float):
        applied_op = {key: op(val1, val) for key, val in val2.items()}
    elif (isinstance(val1, GVec) or isinstance(val1, GTensor)) and type(val2) is dict:
        _check_keys(val1, val2)
        applied_op = {key: op(val1[key], val2[key]) for key in val1.keys()}
        output_class = type(val1)
    elif (isinstance(val2, GVec) or isinstance(val2, GTensor)) and type(val1) is dict:
        _check_keys(val1, val2)
        applied_op = {key: op(val1[key], val2[key]) for key in val2.keys()}
        output_class = type(val2)
    # Both va1 and val2 are other instances of GTensor
    elif isinstance(val1, GTensor) and isinstance(val2, GTensor):
        _check_keys(val1, val2)
        applied_op = {key: op(val1[key], val2[key]) for key in val1.keys()}
        output_class = type(val2)
    # Multiply val1 with a list/tuple
    elif isinstance(val1, GTensor) and type(val2) is dict:
        _check_keys(val1, val2)
        applied_op = {key: op(val1[key], val2[key]) for key in val1.keys()}
        output_class = type(val1)
    # Multiply val1 with something else
    elif isinstance(val1, GTensor) and not isinstance(val2, GTensor):
        applied_op = {key: op(val2, part1) for key, part1 in val1.items()}
        output_class = type(val1)
    # Multiply val2 with a list/tuple
    elif not isinstance(val1, GTensor) and type(val1) is dict:
        _check_keys(val1, val2)
        applied_op = {key: op(val1[key], val2[key]) for key in val1}
        output_class = type(val1)
    # Multiply val2 with something else
    elif not isinstance(val1, GTensor) and isinstance(val2, GTensor):
        applied_op = {key: op(val1, part2) for key, part2 in val2.items()}
        output_class = type(val2)
    else:
        raise ValueError('Neither class inherits from GTensor!')

    return output_class(applied_op)


def _dispatch_mul(val1, val2):
    """
    Used to dispatch a binary operator where at least one of the two inputs is a
    GTensor.

    """
   
    if isinstance(val1, GScalar) and isinstance(val2, GVec):
        _check_keys(val1, val2)
        applied_op = {key: mul_zscalar_zirrep(val1[key], val2[key], rdim=val2.rdim)
                      for key in val1.keys()}
        output_class = GVec
    elif isinstance(val1, GVec) and isinstance(val2, GScalar):
        _check_keys(val1, val2)
        applied_op = {key: mul_zscalar_zirrep(val2[key], val1[key], rdim=val1.rdim)
                      for key in val1.keys()}
        output_class = GVec
    elif isinstance(val1, GScalar) and isinstance(val2, GScalar):
        _check_keys(val1, val2)
        applied_op = {key: mul_zscalar_zscalar(val1[key], val2[key])
                      for key in val1.keys()}
        output_class = GScalar
    # Both va1 and val2 are other instances of GTensor
    elif isinstance(val1, GTensor) and isinstance(val2, GTensor):
        _check_keys(val1, val2)
        _check_mult_compatible(val1, val2)
        applied_op = {key: mul_zscalar_zscalar(val1[key], val2[key])
                      for key in val1.keys()}
        output_class = type(val2)
    # Multiply val1 with a list/tuple
    elif not isinstance(val2, GTensor) and type(val2) in [list, tuple]:
        _check_keys(val1, val2)
        applied_op = [{key: torch.mul(scalar, part) for key, part in val1.items()} for scalar in val2]
        output_class = type(val1)
    # Multiply val1 with something else
    elif isinstance(val1, GTensor) and not isinstance(val2, GTensor):
        applied_op = {key: torch.mul(val2, val) for key, val in val1.items()}
        output_class = type(val1)
    # Multiply val2 with a list/tuple
    elif not isinstance(val1, GTensor) and type(val1) in [list, tuple]:
        _check_keys(val1, val2)
        applied_op = [{key: torch.mul(scalar, part) for key, part in val2.items()} for scalar in val1]
        output_class = type(val1)
    # Multiply val2 with something else
    elif not isinstance(val1, GTensor) and isinstance(val2, GTensor):
        applied_op = {key: torch.mul(val1, val) for key, val in val2.items()}
        output_class = type(val2)
    else:
        raise ValueError('Neither class inherits from GTensor!')

    return output_class(applied_op)


def mul(val1, val2):
    return _dispatch_mul(val1, val2)


def add(val1, val2):
    return _dispatch_op(torch.add, val1, val2)


def sub(val1, val2):
    return _dispatch_op(torch.sub, val1, val2)


def div(val1, val2):
    
    raise NotImplementedError('Complex Division has not been implemented yet')
    # return __dispatch_divtype(torch.div, val1, val2)













