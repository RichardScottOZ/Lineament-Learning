# Module : Dataset
# Loading dataset from MATLAB files , Expanding fault lines
__author__ = "Amin Aghaee"
__copyright__ = "Copyright 2018, Amin Aghaee"

import sys
import numpy as np
import random
import scipy.io as sio
import scipy.ndimage

from globalVariables import *
from Utility import *
#from FILTER import *


if DEBUG_MODE:
    print("### Importing DATASET Class ###")


def gaussian2DMatrix(width = 5, epsilon = 0.9, type = 'manhattan'):
    matrix = np.zeros((width, width))
    s = int((width - 1) // 2)
    x, y = s, s

    if type == "manhattan":
        for i in range(-s, s + 1):
            for j in range(-s, s + 1):
                D = abs(i) + abs(j)
                if D <= s:
                    matrix[x + i, y + j] = pow(epsilon, D)
    elif type == "gaussian":
        for i in range(-s, s + 1):
            for j in range(-s, s + 1):
                matrix[x + i, y + j] = np.exp(-(i * i + j * j) / (2.0 * epsilon * epsilon))
    else:  # Simply expand by width pixels
        for i in range(-s, s + 1):
            for j in range(-s, s + 1):
                D = abs(i) + abs(j)
                if D <= s:
                    matrix[x + i, y + j] = 1.0
    return matrix


def labelAngel(radian, base = np.pi / 2.0):

    if base == np.pi / 2.0:
        return np.abs(np.abs(radian) - base) <= radianTH

    return np.abs(radian - base) <= radianTH

class DATASET:
    """ Dataset Class, Loads dataset from MATLAB file or PyData formats (NumPy, HDF5).
    
    This class now supports loading data from:
    - .mat files (original MATLAB format)
    - .npz files (NumPy compressed archive)
    - .h5 files (HDF5 format)
    
    Usage:
        # Load from .mat file (default)
        ds = DATASET('data.mat')
        
        # Load from .npz file
        ds = DATASET('data.npz', file_format='numpy')
        
        # Load from .h5 file
        ds = DATASET('data.h5', file_format='hdf5')
    """

    def __init__(self, directory, mode='normal', file_format='auto'):
        """Initialize dataset from file.
        
        Args:
            directory: Path to dataset file
            mode: 'normal' loads all fields, other modes skip test_mask and output
            file_format: Format of input file:
                - 'auto': Auto-detect from file extension (default)
                - 'mat': MATLAB .mat format
                - 'numpy' or 'npz': NumPy .npz format
                - 'hdf5' or 'h5': HDF5 format
        """
        # Auto-detect format from file extension
        if file_format == 'auto':
            if str(directory).endswith('.npz'):
                file_format = 'numpy'
            elif str(directory).endswith(('.h5', '.hdf5')):
                file_format = 'hdf5'
            else:
                file_format = 'mat'
        
        # Load data based on format
        if file_format in ['numpy', 'npz']:
            DS = self._load_numpy(directory)
        elif file_format in ['hdf5', 'h5']:
            DS = self._load_hdf5(directory)
        else:  # Default to .mat format
            DS = sio.loadmat(directory)
        
        # Initialize dimensions
        self.x = DS['I1'].shape[0]
        self.y = DS['I1'].shape[1]

        self.INPUTS = np.zeros((self.x, self.y, Layers))

        # Load input layers
        for i in range(Layers):
            self.INPUTS[:,:,i] = np.array(DS['I{}'.format(i+1)])

        # Load required fields
        self.MASK = np.array(DS['mask'])
        self.trainMask = np.array(DS['train_mask'])

        # Load optional fields for 'normal' mode
        if mode.__eq__('normal'):
            if 'test_mask' in DS:
                self.testMask = np.array(DS['test_mask'])
            if 'output' in DS:
                self.OUTPUT = np.array(DS['output'])
            if 'R2M' in DS:
                self.R2M = np.array(DS['R2M'])
            if 'M2R' in DS:
                self.M2R = np.array(DS['M2R'])

        self.DEGREES = np.array(DS['DEGREES'])

        # Normalize inputs
        for i in range(Layers):
            self.INPUTS[:, :, i] = myNormalizer(self.INPUTS[:, :, i])
    
    def _load_numpy(self, filepath):
        """Load data from NumPy .npz file."""
        data = np.load(filepath)
        # Convert to dict for consistent interface
        return {key: data[key] for key in data.files}
    
    def _load_hdf5(self, filepath):
        """Load data from HDF5 file."""
        try:
            import h5py
        except ImportError:
            raise ImportError(
                "h5py required to load HDF5 files. Install with: pip install h5py"
            )
        
        result = {}
        with h5py.File(filepath, 'r') as f:
            # Check if data is organized in groups (from mat_converter)
            if 'inputs' in f:
                # Load from organized structure
                for i in range(1, 9):
                    key = f'I{i}'
                    if key in f['inputs']:
                        result[key] = np.array(f['inputs'][key])
                
                if 'masks' in f:
                    for key in ['mask', 'train_mask', 'test_mask']:
                        if key in f['masks']:
                            result[key] = np.array(f['masks'][key])
                
                if 'labels' in f:
                    for key in ['output', 'DEGREES', 'R2M', 'M2R']:
                        if key in f['labels']:
                            result[key] = np.array(f['labels'][key])
            else:
                # Load from flat structure
                def load_recursive(group):
                    """Recursively load datasets from HDF5 group."""
                    for key in group.keys():
                        if isinstance(group[key], h5py.Dataset):
                            result[key] = np.array(group[key])
                        else:
                            load_recursive(group[key])
                
                load_recursive(f)
        
        return result


    def expandBy(self, width=3, epsilon = 1.0, type = 'manhattan', set = True):

        if width==0 and set==False:
            return self.OUTPUT

        matrix = np.array(self.OUTPUT).astype(float)
        [a,b] = np.where(matrix == 1)

        GMAT = gaussian2DMatrix(width, epsilon, type)
        s = int((width - 1) // 2)

        for k in range(len(a)):
            i, j = int(a[k]), int(b[k])

            if i < s or i >= self.x - s or j < s or j >= self.y - s:
                continue

            submat = matrix[i - s:i + s+1, j - s:j + s+1]
            matrix[i - s:i + s+1, j - s:j + s+1] = np.maximum(GMAT, submat)

        if set:
            self.OUTPUT = matrix
        else:
            return matrix

    def generateDS(self, output, mask, w = WindowSize, choosy = False, ratio = 1.0, output_type = np.pi / 2.0):
        # When choosy = TRUE : it only picks the fault locations
        # ratio coresponds to randomly selecting all possible locations
        # output_type: 1 --> Degree , Otherwise ---> Binary
        input = np.array(self.INPUTS)

        s = int((w - 1) // 2)
        O = np.array(output)
        O[np.where(mask == 0)] = 0

        if output_type == 0:
            O[O.nonzero()] = 1

        # Enforce spatial border guard so [i-s : i+s+1, j-s : j+s+1] is always valid
        valid_bounds = np.zeros_like(mask, dtype=bool)
        if self.x > 2 * s and self.y > 2 * s:
            valid_bounds[s:self.x - s, s:self.y - s] = True

        if choosy == True:
            IDX = np.where((O > 0) & valid_bounds) # Find where there is a fault
        else:
            IDX = np.where((mask == 1) & valid_bounds) # Use whole of mask

        # Choosing samples randomly : Shuffling data and randomly choosing them using "ratio"
        n_total = len(IDX[0])
        n_take = int(np.floor(ratio * n_total))
        subset = random.sample(range(n_total), n_take)
        subset = np.asarray(subset, dtype=np.int64)
        IDX = np.array(IDX)[:, subset]
        IDX = tuple(IDX)

        w = int(w)
        X = np.zeros([len(IDX[0]), w, w, Layers], dtype=np.float32)
        Y = np.zeros([len(IDX[0]), 1], dtype=np.float32)

        for k in range(len(IDX[0])):

            if DEBUG_MODE and np.random.rand() < 0.01:
                pct = k * 100 / len(IDX[0])
                print(slideBar(pct) + '-- Preparing dataset, about ' + '{}'.format(pct) + 'done!')

            i, j = int(IDX[0][k]), int(IDX[1][k])
            X[k, :, :, :] = input[i - s:i + s + 1, j - s:j + s + 1, :]


            if output_type == 0: # All areas, not only faults
                Y[k] = O[i, j]
            else:
                Y[k] = labelAngel(O[i, j], output_type)


        return [X,Y, IDX]


    def generateDSwithFilter(self, dstype, output, mask, w = WindowSize, choosy = False, ratio = 1.0):
        # When choosy = TRUE : it only picks the fault locations and labels are based on fault angels
        # ratio coresponds to randomly selecting all possible locations

        input = np.array(self.INPUTS)

        s = int((w - 1) // 2)
        O = np.array(output)
        O[np.where(mask == 0)] = 0

        valid_bounds = np.zeros_like(mask, dtype=bool)
        if self.x > 2 * s and self.y > 2 * s:
            valid_bounds[s:self.x - s, s:self.y - s] = True

        if choosy == True:
            IDX = np.where((O > 0) & valid_bounds) # Find where there is a fault
        else:
            IDX = np.where((mask == 1) & valid_bounds) # Use whole of mask

        # Choosing samples randomly : Shuffling data and randomly choosing them using "ratio"
        n_total = len(IDX[0])
        n_take = int(np.floor(ratio * n_total))
        subset = random.sample(range(n_total), n_take)
        subset = np.asarray(subset, dtype=np.int64)
        IDX = np.array(IDX)[:, subset]
        IDX = tuple(IDX)

        w = int(w)
        X = np.zeros([len(IDX[0]), w, w, Layers], dtype=np.float32)
        Y = np.zeros([len(IDX[0]), 1], dtype=np.float32)

        inverted_mask = ~circular_mask(w)

        for k in range(len(IDX[0])):

            if DEBUG_MODE and np.random.rand() < 0.01:
                pct = k * 100 / len(IDX[0])
                print(slideBar(pct) + '-- Preparing dataset, about ' + '{}'.format(pct) + 'done!')

            i, j = int(IDX[0][k]), int(IDX[1][k])
            xr = np.array(input[i - s:i + s + 1, j - s:j + s + 1, :])

            if dstype == 'train':
                X[k,:,:,:] = scipy.ndimage.rotate(xr, random.randrange(0, 360, 6), reshape=False, order=0)
            else:
                X[k, :, :, :] = scipy.ndimage.rotate(xr, 0, reshape=False, order=0)

            X[k,:,:,:][inverted_mask] = 0


            if choosy == False: # All areas, not only faults
                Y[k] = O[i, j]
            else:#TODO: Non choosy not supported yet
                Y[k] = O[i, j]

        return [X,Y, IDX]


    def shrinkMask(self, maskName = 'train', number = 9):
        # Shrink mask into 1/9 and return 9 masks:

        if maskName.__eq__('train'):
            M = np.array(self.trainMask)
        elif maskName.__eq__('all'):
            M = np.array(self.MASK)
        elif maskName.__eq__('whole'):
            M = np.ones(self.MASK.shape)
            offset = 100
            M[:, 0:offset] = 0
            M[0:offset, :] = 0
            M[:, 0 - offset:] = 0
            M[0 - offset:, :] = 0
        else:
            M = np.array(self.testMask)

        m = np.zeros((number, self.x, self.y))
        idx = np.where(M == 1)
        idx = np.array(idx)

        cnt = idx.shape[1] // number

        for i in range(number):
            mprim = m[i]
            subidx = idx[:, cnt*i : cnt*(i+1)]
            subidx = tuple(subidx)
            mprim[subidx] = 1
            m[i] = mprim

        return m


    def evaluate(self, _pmap, expand=0, mask = 'all', etype = 'our'):
        pmap = np.array(_pmap)
        labels = self.expandBy(width=expand, epsilon=0.9 ,type='normal', set=False)


        if mask.__eq__('train'):
            maskFilter = self.trainMask
            labels[np.where(self.trainMask == 0)] = 0
            pmap[np.where(self.trainMask == 0)] = 0
        elif mask.__eq__('test'):
            maskFilter = self.testMask
            labels[np.where(self.testMask == 0)] = 0
            pmap[np.where(self.testMask == 0)] = 0
        else:
            maskFilter = self.MASK
            labels[np.where(self.MASK == 0)] = 0
            pmap[np.where(self.MASK == 0)] = 0


        if etype == 'our':
            IDX_pos = labels > 0
            differror = np.square(labels - pmap)
            differror[~IDX_pos] = 0
            pos_score = differror.sum() / IDX_pos.sum()

            IDX_neg = labels <= 0
            differror = np.square(labels - pmap)
            differror[~IDX_neg] = 0
            neg_score = differror.sum() / max(1, (pmap[IDX_neg] >0 ).sum())

            IDXa = np.where(pmap > 0)

            return [pos_score, neg_score]
            
        else:
            EPS = np.finfo(float).eps

            yh = np.clip(pmap.astype(np.float64), EPS, 1.0 - EPS)
            y = np.clip(labels.astype(np.float64), 0.0, 1.0)

            # Proper binary cross-entropy: y * log(yh) + (1 - y) * log(1 - yh)
            loss = y * np.log(yh) + (1.0 - y) * np.log(1.0 - yh)

            err = -np.sum(loss[maskFilter == 1]) / max(1, np.sum(maskFilter == 1))
            return [err, err]
