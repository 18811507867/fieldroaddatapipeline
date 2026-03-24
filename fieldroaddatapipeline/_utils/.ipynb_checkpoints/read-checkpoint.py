r"""Contains definitions of the methods used by the _BaseDataLoaderIter to fetch data from an iterable-style or map-style dataset.

This logic is shared in both single- and multi-processing data loading.
"""
import numpy as np
import pandas as pd
from .crop import crop_trace,crop_adj
class _TraceDatasetReader:
    def __init__(self, filenames):
        self._filenames = filenames
    def fetch(self, possibly_filename_index,max_len,drop_rate):
        filename=self._filenames[possibly_filename_index]
        data = pd.read_excel(filename, header=0)
        data = data.assign(new_column=possibly_filename_index)
        points = np.array(data)[:,:-2].astype('float32')
        cropped_points=crop_trace(points,max_len,drop_rate)
        trace_id = possibly_filename_index
        adj = np.load(filename[0:-4]+'npy').astype('float32')
        cropped_adjs=crop_adj(adj,max_len,drop_rate)
        try:
            labels = np.array(data)[:, -2].reshape(-1, 1).astype('int64')
            cropped_labels=crop_trace(labels,max_len,drop_rate)
            return (cropped_points ,cropped_labels ,trace_id ,cropped_adjs)
        except:
            return (cropped_points ,trace_id ,cropped_adjs)
class _PointDatasetReader:
    def __init__(self, filenames):
        self._filenames = filenames
    def fetch(self, possibly_filename_index):
        filename=self._filenames[possibly_filename_index]
        data = pd.read_excel(filename, header=0)
        data = data.assign(new_column=possibly_filename_index)
        return data
