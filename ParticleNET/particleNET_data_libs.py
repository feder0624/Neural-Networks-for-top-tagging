import torch
import numpy as np
import pandas as pd
import gc

# ----------------------------------------------------------------------- #
# -------------- # Dataset import and conversion wrapper # -------------- #
# ----------------------------------------------------------------------- #

def construct_dataset(data_path, num_entries):
    """
    Method to import data in a more RAM efficient way.

    Parameters
    ----------
    data_path : `str`
        string containing the data to import
    num_entries : `int`
        number of entries to import (uses .head(num_entries))
        to limit the number of imported events

    Returns
    -------
    obj:`Dataset`
        dataset containing the data used to train and test
        the network
    """
    N = int(num_entries)
    data = pd.read_hdf(data_path, 'table')
    data = data.head(N)

    data_labels = data['is_signal_new'].values
    data_points = four_momenta_to_kinematics(data, 200)
    data_features = data_points
    data_mask = (data_points[:,:,0] > 0).astype(np.float32)
    data_mask = torch.tensor(data_mask, dtype=torch.float32).unsqueeze(-1)

    del data
    gc.collect()

    built_dataset = Dataset(data_points, data_features, data_mask, data_labels)

    return built_dataset

# ------------------------------------------------- #
# -------------- # Data conversion # -------------- #
# ------------------------------------------------- #


def four_momenta_to_kinematics(df, n_particles=200):

    """
    Conversion the 4-momenta from cartesian coordinates (E, PX, PY, PZ) to polar ones (pt, eta, phi).

    Parameters:
    -----------
        df: DataFrame  E_0, PX_0, ..., PZ_(n_particles-1)
        n_particles: number of particles in the event

    Returns:
    --------
        numpy array (N, n_particles, 3)
    """
    # E, PX, PY, PZ: arrays of dimension (N, P)
    E  = df[[f"E_{i}"  for i in range(n_particles)]].values
    PX = df[[f"PX_{i}" for i in range(n_particles)]].values
    PY = df[[f"PY_{i}" for i in range(n_particles)]].values
    PZ = df[[f"PZ_{i}" for i in range(n_particles)]].values

    # Calculate pt, eta, phi
    pt  = np.sqrt(PX**2 + PY**2)
    eta = 0.5 * np.log((E + PZ + 1e-8) / (E - PZ + 1e-8))
    phi = np.arctan2(PY, PX)

    # Finalstack: (N, P, 3)
    return np.stack([pt, eta, phi], axis=-1)


# ------------------------------------------------------ #
# -------------- # Dataset construction # -------------- #
# ------------------------------------------------------ #

#TODO cambia la docstring
class Dataset(torch.utils.data.Dataset):
    """
    Creates dictonary of data

    Parameters
    ----------
    points : `idk`
        idk wtf they are
    features : `boooo`
        che cazz ne so
    mask : `forse bool`
        non so de che
    labels : `int`
        sono tipo isnewsignal o cose

    Returns
    -------
    `nooso`
        SIGNORA I LIMONI, SIGNORAAAAAAAAAA

    """
    def __init__(self, points, features, mask, labels):
        self.points = torch.tensor(points, dtype=torch.float32)
        self.features = torch.tensor(features, dtype=torch.float32)
        self.mask = mask
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            'points': self.points[idx],
            'features': self.features[idx],
            'mask': self.mask[idx],
            'label': self.labels[idx]
        }
    

