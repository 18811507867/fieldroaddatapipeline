r"""Contains definitions of the methods used by the _BaseDataLoaderIter to fetch data from an iterable-style or map-style dataset.

This logic is shared in both single- and multi-processing data loading.
"""
import numpy as np
import os
import pandas as pd
from .crop import crop_trace,crop_adj
from ..datapreprocessingmethods.getdata import get_43_features,get_adj
class _features_Processer:
    def __init__(self, filenames,path_save,mode):
        self._filenames = filenames
        self._path_save = path_save
        self._mode = mode
    def process(self, possibly_filename_index,scaler,window_len):
        os.makedirs(self._path_save+'_43', exist_ok=True)
        filename=self._filenames[possibly_filename_index]
        filename = filename.replace('\\', '/')
        if self._mode == '43_features':
            data,label=get_43_features(filename,self._path_save,window_len)
        if scaler is not None:
            scaler.fit(data)  # data 是数据
            # 对数据进行归一化
            data = scaler.transform(data)
        data = pd.concat([pd.DataFrame(data),pd.DataFrame(label)],ignore_index=True,axis=1)
        data = data.iloc[:-3]
        outputname=self._path_save+'_43/'+filename.split('/')[-1].split('.')[0]+'.xlsx'
        data.to_excel(outputname, index=False)
        return filename.split('/')[-1].split('.')[0]+'.xlsx'+"处理完成"
        
class _adj_Processer:
    def __init__(self, filenames,path_save,mode):
        self._filenames = filenames
        self._path_save = path_save
        self._mode = mode
    def process(self, possibly_filename_index):
        os.makedirs(self._path_save+'_adj', exist_ok=True)
        filename=self._filenames[possibly_filename_index]
        filename = filename.replace('\\', '/')
        if self._mode == 'adj_simple':
            adj=get_adj(filename,self._path_save)
        np.save(self._path_save+'_adj/'+filename.split('/')[-1].split('.')[0]+'.npy', adj)
        return filename.split('/')[-1].split('.')[0]+'.xlsx'+"的邻接矩阵处理完成"
