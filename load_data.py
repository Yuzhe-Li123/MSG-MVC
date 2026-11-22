import numpy as np
from numpy import hstack
import scipy.io as scio
import warnings
warnings.filterwarnings("ignore")
from sklearn.preprocessing import normalize

path = './data'


def ALOI():
    import scipy.io as scio
    from sklearn import preprocessing
    from sklearn.preprocessing import normalize
    min_max_scaler = preprocessing.MinMaxScaler()
    data = scio.loadmat(path + "/ALOI.mat")
    x1 = data['X1']
    x2 = data['X2']
    x3 = data['X3']
    x4 = data['X4']
    x1 = min_max_scaler.fit_transform(x1)
    x2 = min_max_scaler.fit_transform(x2)
    x3 = min_max_scaler.fit_transform(x3)
    x4 = min_max_scaler.fit_transform(x4)
    Y = data['Y'][0]
    return [x1, x2, x3, x4], Y


def AWA():
    import scipy.io as scio
    from sklearn import preprocessing
    from sklearn.preprocessing import normalize
    min_max_scaler = preprocessing.MinMaxScaler()
    data = scio.loadmat(path + "/AWA.mat")
    x1 = data['X1']
    x2 = data['X2']
    x3 = data['X3']
    x4 = data['X4']
    x5 = data['X5']
    x6 = data['X6']
    x7 = data['X7']
    x1 = min_max_scaler.fit_transform(x1)
    x2 = min_max_scaler.fit_transform(x2)
    x3 = min_max_scaler.fit_transform(x3)
    x4 = min_max_scaler.fit_transform(x4)
    x5 = min_max_scaler.fit_transform(x5)
    x6 = min_max_scaler.fit_transform(x6)
    x7 = min_max_scaler.fit_transform(x7)
    Y = data['Y'][0]
    return [x1, x2, x3, x4, x5, x6, x7], Y


def BDGP():
    from sklearn import preprocessing
    min_max_scaler = preprocessing.MinMaxScaler()
    data = scio.loadmat(path + "/BDGP.mat")
    x1 = data['X1']
    x2 = data['X2']
    Y = data['Y'][0]
    print(x1.shape)
    print(x2.shape)
    print(Y.shape)
    return [x1, x2], Y


def Caltech101_4V():
    import scipy.io as scio
    from sklearn import preprocessing
    min_max_scaler = preprocessing.MinMaxScaler()
    data = scio.loadmat(path + "/Caltech-4V.mat")
    x1 = data['X1']
    x2 = data['X2']
    x3 = data['X3']
    x4 = data['X4']
    x1 = min_max_scaler.fit_transform(x1)
    x2 = min_max_scaler.fit_transform(x2)
    x3 = min_max_scaler.fit_transform(x3)
    x4 = min_max_scaler.fit_transform(x4)
    Y = data['Y'][0]
    return [x1, x2, x3, x4], Y


def Caltech101_5V():
    import scipy.io as scio
    from sklearn import preprocessing
    min_max_scaler = preprocessing.MinMaxScaler()
    data = scio.loadmat(path + "/Caltech-5V.mat")
    x1 = data['X1']
    x2 = data['X2']
    x3 = data['X3']
    x4 = data['X4']
    x5 = data['X5']
    x1 = min_max_scaler.fit_transform(x1)
    x2 = min_max_scaler.fit_transform(x2)
    x3 = min_max_scaler.fit_transform(x3)
    x4 = min_max_scaler.fit_transform(x4)
    x5 = min_max_scaler.fit_transform(x5)
    Y = data['Y'][0]
    return [x1, x2, x3, x4, x5], Y


def MSRC():
    import scipy.io as scio
    from sklearn import preprocessing
    min_max_scaler = preprocessing.MinMaxScaler()
    data = scio.loadmat(path + "/MSRC.mat")
    x1 = data['X1']
    x2 = data['X2']
    x3 = data['X3']
    x4 = data['X4']
    x5 = data['X5']
    x1 = min_max_scaler.fit_transform(x1)
    x2 = min_max_scaler.fit_transform(x2)
    x3 = min_max_scaler.fit_transform(x3)
    x4 = min_max_scaler.fit_transform(x4)
    x5 = min_max_scaler.fit_transform(x5)
    Y = data['Y'][0]
    return [x1, x2, x3, x4, x5], Y


def Scene_15():
    import scipy.io as scio
    from sklearn import preprocessing
    min_max_scaler = preprocessing.MinMaxScaler()
    data = scio.loadmat(path + "/Scene-15.mat")
    x1 = data['X1']
    x2 = data['X2']
    x3 = data['X3']
    x1 = min_max_scaler.fit_transform(x1)
    x2 = min_max_scaler.fit_transform(x2)
    x3 = min_max_scaler.fit_transform(x3)
    Y = data['Y'][0]
    return [x1, x2, x3], Y


def YTF10():
    import scipy.io as scio
    from sklearn import preprocessing
    from sklearn.preprocessing import normalize
    min_max_scaler = preprocessing.MinMaxScaler()
    data = scio.loadmat(path + "/YTF10.mat")
    x1 = data['X1']
    x2 = data['X2']
    x3 = data['X3']
    x4 = data['X4']
    x1 = min_max_scaler.fit_transform(x1)
    x2 = min_max_scaler.fit_transform(x2)
    x3 = min_max_scaler.fit_transform(x3)
    x4 = min_max_scaler.fit_transform(x4)
    Y = data['Y'][0]
    return [x1, x2, x3, x4], Y


def load_data(dataset):
    print("load:", dataset)
    if dataset == 'ALOI':
        return ALOI()
    elif dataset == 'AWA':
        return AWA()
    elif dataset == 'BDGP':
        return BDGP()
    elif dataset == 'Caltech-4V':
        return Caltech101_4V()
    elif dataset == 'Caltech-5V':
        return Caltech101_5V()
    elif dataset == 'MSRC':
        return MSRC()
    elif dataset == 'Scene-15':
        return Scene_15()
    elif dataset == 'YTF10':
        return YTF10()
    else:
        raise ValueError('Not defined for loading %s' % dataset)
