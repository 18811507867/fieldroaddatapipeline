r"""Definition of the DataLoader and associated iterators that subclass _BaseDataLoaderIter.

To support these two classes, in `./_utils` we define many utility methods and
functions to be run in multiprocessing. E.g., the data loading worker loop is
in `./_utils/worker.py`.
"""
import functools
import itertools
import os
import queue
import threading
import warnings
import glob
import pandas as pd
from typing import Any, Callable, Iterable, TypeVar, Generic, List, Optional, Union
import json
import multiprocessing as python_multiprocessing
import torch
import torch.multiprocessing as multiprocessing
from .sampler import (
    Sampler,
    SequentialSampler,
    BatchSampler,
)

from . import _utils
from . import FieldRoadDataReader
from .dataprocessiter import (
    _SingleProcessDataWriterIter,
    _MultiProcessingDataWriterIter,
    _SingleProcessDataMoverIter,
    _MultiProcessingDataMoverIter,
)
__all__ = [
    "FieldRoadDataSpliter",
]
T_co = TypeVar('T_co', covariant=True)
T = TypeVar('T')
class _InfiniteConstantSampler(Sampler):
    r"""Analogous to ``itertools.repeat(None, None)``.

    Used as sampler for :class:`~torch.utils.data.IterableDataset`.
    """

    def __iter__(self):
        while True:
            yield None

class FieldRoadDataSpliter:
    num_workers: int
    timeout: float
    sampler: Sampler
    prefetch_factor: Optional[int]
    _iterator : Optional['_BaseDataProcessIter']
    __initialized = False

    def __init__(self,path:dict = None,num_workers: int = 0, 
                 timeout: float = 0,multiprocessing_context=None,
                 *, prefetch_factor: Optional[int] = None):
        if num_workers < 0:
            raise ValueError('num_workers option should be non-negative; '
                             'use num_workers=0 to disable multiprocessing.')

        if timeout < 0:
            raise ValueError('timeout option should be non-negative')

        if num_workers == 0 and prefetch_factor is not None:
            raise ValueError('prefetch_factor option could only be specified in multiprocessing.'
                             'let num_workers > 0 to enable multiprocessing, otherwise set prefetch_factor to None.')
        elif num_workers > 0 and prefetch_factor is None:
            prefetch_factor = 2
        elif prefetch_factor is not None and prefetch_factor < 0:
            raise ValueError('prefetch_factor option should be non-negative')
        assert isinstance(path, dict), "path must be a dictionary"
        self.path = path
        self.num_workers = num_workers
        self.prefetch_factor = prefetch_factor
        self.timeout = timeout
        self.multiprocessing_context = multiprocessing_context
        self.sampler = None
        self._reader_iterator = None
        self._writer_iterator = None
        self._mover_iterator = None
        self.old_features_iterator_mode = None
        self.old_adj_iterator_mode = None
        self.__initialized = True
        
        self.check_worker_number_rationality()
    def _get_reader_iterator(self) -> '_BaseDataProcesserIter':
        if self.num_workers == 0:
            return _SingleProcessDataReaderIter(self)

        else:
            self.check_worker_number_rationality()
            return _MultiProcessingDataReaderIter(self)
    def _get_writer_iterator(self,mode ,data_type ,data,filenames) -> '_BaseDataProcesserIter':
        if self.num_workers == 0:
            return _SingleProcessDataWriterIter(self,mode ,data_type ,data,filenames)

        else:
            self.check_worker_number_rationality()
            return _MultiProcessingDataWriterIter(self,mode ,data_type ,data,filenames)
    def _get_mover_iterator(self,mode ,data_type ,filenames) -> '_BaseDataProcesserIter':
        if self.num_workers == 0:
            return _SingleProcessDataMoverIter(self,mode ,data_type ,filenames)

        else:
            self.check_worker_number_rationality()
            return _MultiProcessingDataMoverIter(self,mode ,data_type ,filenames)
    def get_train_valid_split(self,split_format='json',mode='Non-Identically_Distributed',train_size:float = None,valid_size:float = None,random_seed = None):
        assert mode in ['Identically_Distributed', 'Non-Identically_Distributed']
        assert split_format in ['json','folder']
        assert train_size + valid_size == 1.0, "划分比例之和必须等于1.0"
        if split_format=='folder':
            if mode == 'Identically_Distributed':
                filenames = {
                    'gnss': sorted(glob.glob(os.path.join(self.path['gnss'], "*.xlsx"))) 
                    if self.path['gnss'] is not None else None,
                    'adj': sorted(glob.glob(os.path.join(self.path['adj'], "*.npy"))) 
                    if self.path['adj'] is not None else None
                }
                self.sampler = SequentialSampler(filenames['gnss'])
                fileiter = FieldRoadDataReader(self.path,dataset_format='folder',mode = 'Point',
                                               num_workers = self.num_workers,
                                               timeout = self.timeout,
                                               sampler = self.sampler,
                                               multiprocessing_context=self.multiprocessing_context,
                                               prefetch_factor = self.prefetch_factor)
                all_train_data = []
                all_valid_data = []
                for subdata in fileiter:
                    train_data ,valid_data = _utils.split.split_dataset(subdata,train_size,valid_size,0,random_seed)
                    all_train_data.append(train_data)
                    all_valid_data.append(valid_data)
                self._writer_iterator = self._get_writer_iterator(mode ,'train' ,all_train_data, filenames)
                for msg in self._writer_iterator:
                    print(msg)
                print('训练集划分完毕')
                self._writer_iterator = self._get_writer_iterator(mode ,'valid' ,all_valid_data ,filenames)
                for msg in self._writer_iterator:
                    print(msg)
                print('验证集划分完毕')    
            elif mode == 'Non-Identically_Distributed':
                train_filenames ,valid_filenames = _utils.split.split_files(self.path,train_size,valid_size,0,random_seed)
                self.sampler = SequentialSampler(train_filenames['gnss'])
                self._mover_iterator = self._get_mover_iterator(mode ,'train' ,train_filenames)
                for msg in self._mover_iterator:
                    print(msg)
                print('训练集划分完毕')
                self.sampler = SequentialSampler(valid_filenames['gnss'])
                self._mover_iterator = self._get_mover_iterator(mode ,'valid' ,valid_filenames)
                for msg in self._mover_iterator:
                    print(msg)
                print('验证集划分完毕')
        elif split_format=='json':
            if mode == 'Identically_Distributed':
                filenames = {
                    'gnss': sorted(glob.glob(os.path.join(self.path['gnss'], "*.xlsx"))) 
                    if self.path['gnss'] is not None else None,
                    'adj': sorted(glob.glob(os.path.join(self.path['adj'], "*.npy"))) 
                    if self.path['adj'] is not None else None
                }
                self.sampler = SequentialSampler(filenames['gnss'])
                fileiter = FieldRoadDataReader(self.path,dataset_format='folder',mode = 'Point',
                                               num_workers = self.num_workers,
                                               timeout = self.timeout,
                                               sampler = self.sampler,
                                               multiprocessing_context=self.multiprocessing_context,
                                               prefetch_factor = self.prefetch_factor)
                all_gnss=[]
                all_adj=[]
                all_train_indices = []
                all_valid_indices = []
                for subdata in fileiter:
                    train_indices ,valid_indices = _utils.split.split_index(subdata,train_size,valid_size,0,random_seed)
                    all_gnss.append(subdata['trace_id'])
                    all_adj.append(subdata['adj_id'])
                    all_train_indices.append(train_indices)
                    all_valid_indices.append(valid_indices)
                train_data = {
                    "gnss": all_gnss,
                    "adj": all_adj if self.path['adj'] is not None else None,
                    "index": all_train_indices,
                }
                valid_data = {
                    "gnss": all_gnss,
                    "adj": all_adj if self.path['adj'] is not None else None,
                    "index": all_valid_indices,
                }
                # 获取父路径
                parent_path = os.path.dirname(self.path['gnss'])
                # 新文件夹名称
                new_folder_name = "Identically_Distributed_Coco"
            elif mode == 'Non-Identically_Distributed':
                train_filenames ,valid_filenames = _utils.split.split_files(self.path,train_size,valid_size,0,random_seed)
                all_gnss_train = [os.path.basename(path) for path in train_filenames['gnss']]
                all_gnss_valid = [os.path.basename(path) for path in valid_filenames['gnss']]
                all_adj_train = [os.path.basename(path) for path in train_filenames['adj']] if train_filenames['adj'] is not None else None
                all_adj_valid = [os.path.basename(path) for path in valid_filenames['adj']] if valid_filenames['adj'] is not None else None
                train_data = {
                    "gnss": all_gnss_train,
                    "adj": all_adj_train,
                    "index": None,
                }
                valid_data = {
                    "gnss": all_gnss_valid,
                    "adj": all_adj_valid,
                    "index": None,
                }
                # 获取父路径
                parent_path = os.path.dirname(self.path['gnss'])
                # 新文件夹名称
                new_folder_name = "Non-Identically_Distributed_Coco"
            new_folder_path = os.path.join(parent_path, new_folder_name)
            os.makedirs(new_folder_path, exist_ok=True)
            train_coco = _utils.split.get_coco(train_data)
            # 将数据写入JSON文件
            train_json = os.path.join(new_folder_path, self.path['gnss'].split('/')[-1]+'_train.json')
            with open(train_json, 'w') as json_file:
                json.dump(train_coco, json_file, indent=4)
            print(train_json)
            print('训练集划分完毕')
            valid_coco = _utils.split.get_coco(valid_data)
            # 将数据写入JSON文件
            valid_json = os.path.join(new_folder_path, self.path['gnss'].split('/')[-1]+'_valid.json')
            with open(valid_json, 'w') as json_file:
                json.dump(valid_coco, json_file, indent=4)
            print(valid_json)
            print('验证集划分完毕')  

            
    def get_train_valid_test_split(self,split_format='json',mode='Non-Identically_Distributed',train_size:float = None,valid_size:float = None,
                                   test_size:float = None,random_seed = None):
        assert mode in ['Identically_Distributed','Non-Identically_Distributed']
        assert train_size + valid_size + test_size == 1.0, "划分比例之和必须等于1.0"
        if split_format=='folder':
            if mode == 'Identically_Distributed':
                filenames = {
                    'gnss': sorted(glob.glob(os.path.join(self.path['gnss'], "*.xlsx"))) 
                    if self.path['gnss'] is not None else None,
                    'adj': sorted(glob.glob(os.path.join(self.path['adj'], "*.npy"))) 
                    if self.path['adj'] is not None else None
                }
                self.sampler = SequentialSampler(filenames['gnss'])
                fileiter = FieldRoadDataReader(self.path,dataset_format='folder',mode = 'Point',
                                               num_workers = self.num_workers,
                                               timeout = self.timeout,
                                               sampler = self.sampler,
                                               multiprocessing_context=self.multiprocessing_context,
                                               prefetch_factor = self.prefetch_factor)
                all_train_data = []
                all_valid_data = []
                all_test_data = []
                for subdata in fileiter:
                    train_data ,valid_data ,test_data= _utils.split.split_dataset(subdata,train_size,valid_size,test_size,random_seed)
                    all_train_data.append(train_data)
                    all_valid_data.append(valid_data)
                    all_test_data.append(test_data)

                self._writer_iterator = self._get_writer_iterator(mode ,'train' ,all_train_data, filenames)
                for msg in self._writer_iterator:
                    print(msg)
                print('训练集划分完毕')
                self._writer_iterator = self._get_writer_iterator(mode ,'valid' ,all_valid_data ,filenames)
                for msg in self._writer_iterator:
                    print(msg)
                print('验证集划分完毕')    
                self._writer_iterator = self._get_writer_iterator(mode ,'test' ,all_test_data ,filenames)
                for msg in self._writer_iterator:
                    print(msg)
                print('测试集划分完毕')   
            elif mode == 'Non-Identically_Distributed':
                train_filenames ,valid_filenames ,test_filenames = _utils.split.split_files(self.path,train_size,valid_size,test_size,random_seed)
                self.sampler = SequentialSampler(train_filenames['gnss'])
                self._mover_iterator = self._get_mover_iterator(mode ,'train' ,train_filenames)
                for msg in self._mover_iterator:
                    print(msg)
                print('训练集划分完毕')
                self.sampler = SequentialSampler(valid_filenames['gnss'])
                self._mover_iterator = self._get_mover_iterator(mode ,'valid' ,valid_filenames)
                for msg in self._mover_iterator:
                    print(msg)
                print('验证集划分完毕')
                self.sampler = SequentialSampler(test_filenames['gnss'])
                self._mover_iterator = self._get_mover_iterator(mode ,'valid' ,test_filenames)
                for msg in self._mover_iterator:
                    print(msg)
                print('测试集划分完毕')
        elif split_format=='json':
            if mode == 'Identically_Distributed':
                filenames = {
                    'gnss': sorted(glob.glob(os.path.join(self.path['gnss'], "*.xlsx"))) 
                    if self.path['gnss'] is not None else None,
                    'adj': sorted(glob.glob(os.path.join(self.path['adj'], "*.npy"))) 
                    if self.path['adj'] is not None else None
                }
                self.sampler = SequentialSampler(filenames['gnss'])
                fileiter = FieldRoadDataReader(self.path,dataset_format='folder',mode = 'Point',
                                               num_workers = self.num_workers,
                                               timeout = self.timeout,
                                               sampler = self.sampler,
                                               multiprocessing_context=self.multiprocessing_context,
                                               prefetch_factor = self.prefetch_factor)
                all_gnss=[]
                all_adj=[]
                all_train_indices = []
                all_valid_indices = []
                all_test_indices = []
                for subdata in fileiter:
                    train_indices ,valid_indices,test_indices = _utils.split.split_index(subdata,train_size,valid_size,test_size,random_seed)
                    all_gnss.append(subdata['trace_id'])
                    all_adj.append(subdata['adj_id'])
                    all_train_indices.append(train_indices)
                    all_valid_indices.append(valid_indices)
                    all_test_indices.append(test_indices)
                train_data = {
                    "gnss": all_gnss,
                    "adj": all_adj if self.path['adj'] is not None else None,
                    "index": all_train_indices,
                }
                valid_data = {
                    "gnss": all_gnss,
                    "adj": all_adj if self.path['adj'] is not None else None,
                    "index": all_valid_indices,
                }
                test_data = {
                    "gnss": all_gnss,
                    "adj": all_adj if self.path['adj'] is not None else None,
                    "index": all_test_indices,
                }
                # 获取父路径
                parent_path = os.path.dirname(self.path['gnss'])
                # 新文件夹名称
                new_folder_name = "Identically_Distributed_Coco"
            elif mode == 'Non-Identically_Distributed':
                train_filenames ,valid_filenames ,test_filenames= _utils.split.split_files(self.path,train_size,valid_size,test_size,random_seed)
                all_gnss_train = [os.path.basename(path) for path in train_filenames['gnss']]
                all_gnss_valid = [os.path.basename(path) for path in valid_filenames['gnss']] 
                all_gnss_test = [os.path.basename(path) for path in test_filenames['gnss']]
                all_adj_train = [os.path.basename(path) for path in train_filenames['adj']] if train_filenames['adj'] is not None else None
                all_adj_valid = [os.path.basename(path) for path in valid_filenames['adj']] if valid_filenames['adj'] is not None else None
                all_adj_test = [os.path.basename(path) for path in test_filenames['adj']] if test_filenames['adj'] is not None else None
                train_data = {
                    "gnss": all_gnss_train,
                    "adj": all_adj_train,
                    "index": None,
                }
                valid_data = {
                    "gnss": all_gnss_valid,
                    "adj": all_adj_valid,
                    "index": None,
                }
                test_data = {
                    "gnss": all_gnss_test,
                    "adj": all_adj_test,
                    "index": None,
                }
                # 获取父路径
                parent_path = os.path.dirname(self.path['gnss'])
                # 新文件夹名称
                new_folder_name = "Non-Identically_Distributed_Coco"
            new_folder_path = os.path.join(parent_path, new_folder_name)
            os.makedirs(new_folder_path, exist_ok=True)
            train_coco = _utils.split.get_coco(train_data)
            # 将数据写入JSON文件
            train_json = os.path.join(new_folder_path, self.path['gnss'].split('/')[-1]+'_train.json')
            with open(train_json, 'w') as json_file:
                json.dump(train_coco, json_file, indent=4)
            print(train_json)
            print('训练集划分完毕')
            valid_coco = _utils.split.get_coco(valid_data)
            # 将数据写入JSON文件
            valid_json = os.path.join(new_folder_path, self.path['gnss'].split('/')[-1]+'_valid.json')
            with open(valid_json, 'w') as json_file:
                json.dump(valid_coco, json_file, indent=4)
            print(valid_json)
            print('验证集划分完毕')  
            test_coco = _utils.split.get_coco(test_data)
            # 将数据写入JSON文件
            test_json = os.path.join(new_folder_path, self.path['gnss'].split('/')[-1]+'_test.json')
            with open(test_json, 'w') as json_file:
                json.dump(test_coco, json_file, indent=4)
            print(test_json)
            print('测试集划分完毕') 
    @property
    def multiprocessing_context(self):
        return self.__multiprocessing_context

    @multiprocessing_context.setter
    def multiprocessing_context(self, multiprocessing_context):
        if multiprocessing_context is not None:
            if self.num_workers > 0:
                if isinstance(multiprocessing_context, str):
                    valid_start_methods = multiprocessing.get_all_start_methods()
                    if multiprocessing_context not in valid_start_methods:
                        raise ValueError(
                            'multiprocessing_context option '
                            f'should specify a valid start method in {valid_start_methods!r}, but got '
                            f'multiprocessing_context={multiprocessing_context!r}')
                    multiprocessing_context = multiprocessing.get_context(multiprocessing_context)

                if not isinstance(multiprocessing_context, python_multiprocessing.context.BaseContext):
                    raise TypeError('multiprocessing_context option should be a valid context '
                                    'object or a string specifying the start method, but got '
                                    f'multiprocessing_context={multiprocessing_context}')
            else:
                raise ValueError('multiprocessing_context can only be used with '
                                 'multi-process loading (num_workers > 0), but got '
                                 f'num_workers={self.num_workers}')

        self.__multiprocessing_context = multiprocessing_context

    def __setattr__(self, attr, val):
        if self.__initialized and attr in (
                'path'):
            raise ValueError(f'{attr} attribute should not be set after {self.__class__.__name__} is initialized')
        super().__setattr__(attr, val)

    @property
    def _index_sampler(self):
        # The actual sampler used for generating indices for `_DatasetFetcher`
        # (see _utils/fetch.py) to read data at each time. This would be
        # `.batch_sampler` if in auto-collation mode, and `.sampler` otherwise.
        # We can't change `.sampler` and `.batch_sampler` attributes for BC
        # reasons.
         return self.sampler
    

    def __len__(self) -> int:
         return len(self._index_sampler)

    def check_worker_number_rationality(self):
        # This function check whether the dataloader's worker number is rational based on
        # current system's resource. Current rule is that if the number of workers this
        # Dataloader will create is bigger than the number of logical cpus that is allowed to
        # use, than we will pop up a warning to let user pay attention.
        #
        # eg. If current system has 2 physical CPUs with 16 cores each. And each core support 2
        #     threads, then the total logical cpus here is 2 * 16 * 2 = 64. Let's say current
        #     DataLoader process can use half of them which is 32, then the rational max number of
        #     worker that initiated from this process is 32.
        #     Now, let's say the created DataLoader has num_works = 40, which is bigger than 32.
        #     So the warning message is triggered to notify the user to lower the worker number if
        #     necessary.
        #
        #
        # [Note] Please note that this function repects `cpuset` only when os.sched_getaffinity is
        #        available (available in most of Linux system, but not OSX and Windows).
        #        When os.sched_getaffinity is not available, os.cpu_count() is called instead, but
        #        it doesn't repect cpuset.
        #        We don't take threading into account since each worker process is single threaded
        #        at this time.
        #
        #        We don't set any threading flags (eg. OMP_NUM_THREADS, MKL_NUM_THREADS, etc)
        #        other than `torch.set_num_threads` to 1 in the worker process, if the passing
        #        in functions use 3rd party modules that rely on those threading flags to determine
        #        how many thread to create (eg. numpy, etc), then it is caller's responsibility to
        #        set those flags correctly.
        def _create_warning_msg(num_worker_suggest, num_worker_created, cpuset_checked):

            suggested_max_worker_msg = ((
                "Our suggested max number of worker in current system is {}{}, which is smaller "
                "than what this DataLoader is going to create.").format(
                    num_worker_suggest,
                    ("" if cpuset_checked else " (`cpuset` is not taken into account)"))
            ) if num_worker_suggest is not None else (
                "DataLoader is not able to compute a suggested max number of worker in current system.")

            warn_msg = (
                "This DataLoader will create {} worker processes in total. {} "
                "Please be aware that excessive worker creation might get DataLoader running slow or even freeze, "
                "lower the worker number to avoid potential slowness/freeze if necessary.").format(
                    num_worker_created,
                    suggested_max_worker_msg)
            return warn_msg

        if not self.num_workers or self.num_workers == 0:
            return

        # try to compute a suggested max number of worker based on system's resource
        max_num_worker_suggest = None
        cpuset_checked = False
        if hasattr(os, 'sched_getaffinity'):
            try:
                max_num_worker_suggest = len(os.sched_getaffinity(0))
                cpuset_checked = True
            except Exception:
                pass
        if max_num_worker_suggest is None:
            # os.cpu_count() could return Optional[int]
            # get cpu count first and check None in order to satisfy mypy check
            cpu_count = os.cpu_count()
            if cpu_count is not None:
                max_num_worker_suggest = cpu_count

        if max_num_worker_suggest is None:
            warnings.warn(_create_warning_msg(
                max_num_worker_suggest,
                self.num_workers,
                cpuset_checked))
            return

        if self.num_workers > max_num_worker_suggest:
            warnings.warn(_create_warning_msg(
                max_num_worker_suggest,
                self.num_workers,
                cpuset_checked))