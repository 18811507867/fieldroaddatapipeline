r"""Definition of the DataLoader and associated iterators that subclass _BaseDataLoaderIter.

To support these two classes, in `./_utils` we define many utility methods and
functions to be run in multiprocessing. E.g., the data loading worker loop is
in `./_utils/worker.py`.
"""
from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTE
from imblearn.over_sampling import ADASYN
import pandas as pd
import numpy as np
from sdv.single_table import CTGANSynthesizer
from sdv.metadata import SingleTableMetadata
from sdv.sampling import Condition
def databalancing(data=None,mode=None):
    assert mode in ['CTGAN','Undersampling','Oversampling','SMOTE']
    if mode == 'CTGAN':
        # 创建一个随机的训练数据集，特征维度为10，共1000个样本
        data.columns=data.columns.astype(str)
        # 创建元数据对象并探测元数据信息
        metadata = SingleTableMetadata()
        metadata.detect_from_dataframe(data)

        # 创建CTGANSynthesizer对象
        model = CTGANSynthesizer(metadata, epochs=100, verbose=True)

        # 训练模型
        model.fit(data)
        ser=data.iloc[:, -1].value_counts()
        num_rows=abs(ser[0]-ser[1])
        cnd=0
        if ser[0]>ser[1]:
            cnd=1
        condition = Condition({data.columns[-1]: cnd}, num_rows=num_rows)
        synthetic_train = model.sample_from_conditions(conditions=[condition])
        data=pd.concat([data,synthetic_train], axis=0)
    elif mode == 'Undersampling':
        X = data.iloc[:,:-1]
        y = data.iloc[:,-1]
        undersampler = RandomUnderSampler()

        # 进行欠采样
        X_resampled, y_resampled = undersampler.fit_resample(X, y)
    elif mode == 'Oversampling':
        X = data.iloc[:,:-1]
        y = data.iloc[:,-1]
        oversampler = RandomOverSampler()

        # 进行欠采样
        X_resampled, y_resampled = oversampler.fit_resample(X, y)
    elif mode == 'SMOTE':
        X = data.iloc[:,:-1]
        y = data.iloc[:,-1]
        smote = SMOTE()

        # 进行合成抽样
        X_resampled, y_resampled = smote.fit_resample(X, y)
    elif mode == 'ADASYN': 
        X = data.iloc[:,:-1]
        y = data.iloc[:,-1]

        # 进行合成抽样
        X_resampled, y_resampled = ADASYN().fit_resample(X, y)
def gaussian_noise(mean, std_dev, size):
    noise = np.random.normal(mean, std_dev, size)
    return noise
def uniform_noise(low, high, size):
    noise = np.random.uniform(low, high, size)
    return noise
def pulse_noise(size):
    noisy_indices = np.random.choice(len(original_data), num_noisy_points, replace=False)
    return noisy_indices,pulse_noise_value

    

class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, img):
        for t in self.transforms:
            img = t(img)
        return img

    def __repr__(self) -> str:
        format_string = self.__class__.__name__ + "("
        for t in self.transforms:
            format_string += "\n"
            format_string += f"    {t}"
        format_string += "\n)"
        return format_string
class Gaussian_Noise:
    def __init__(self,p,std,high):
        
    

