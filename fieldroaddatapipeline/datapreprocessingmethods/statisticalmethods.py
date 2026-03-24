import numpy as np
from scipy import stats
from scipy.stats import kurtosis
from scipy.stats import skew
import math
import pandas as pd

def convert_to_standard_format(timestamp):
    timestamp = str(timestamp)
    try:
        # 尝试将第一种和第二种格式转换为datetime对象
        timestamp = pd.to_datetime(timestamp)
    except ValueError:
        # 处理第三种格式
        if len(timestamp) == 14 and timestamp.isdigit():
            year = timestamp[:4]
            month = timestamp[4:6]
            day = timestamp[6:8]
            hour = timestamp[8:10]
            minute = timestamp[10:12]
            second = timestamp[12:14]
            timestamp = f"{year}/{month}/{day} {hour}:{minute}:{second}"
        else:
            raise ValueError(f"Unrecognized date format: {timestamp}")

    return pd.to_datetime(timestamp).strftime('%Y/%m/%d %H:%M:%S')

##计算标准差
def SD(num,lst):
    SD=[0 for x in range(len(lst))]
    SD[0]=np.std([lst[0]])
    for i in range(1,len(lst)):
        if(i<=num):
            SD[i]=np.std(lst[:i+1])
        else:
            SD[i] = np.std(lst[i-num:i+1])
    return SD
##滑动窗口标准差
def sliding_window_std(num, lst):
    window_std = [0] * len(lst)  # 创建一个与 lst 长度相同的列表，用于存储滑动窗口内的标准差值

    for i in range(len(lst)):
        if i < num:
            window = lst[:i+1]  # 当前窗口包含的元素为从列表开头到当前索引
        else:
            window = lst[i-num+1:i+1]  # 当前窗口包含的元素为从当前索引向前数 num 个元素到当前索引
        window_std[i] = np.std(window)  # 计算当前窗口内的标准差，并将结果赋值给 window_std 列表的当前索
    return window_std
##计算均值
def AVER(num,lst):
    AVER=[0 for x in range(len(lst))]
    AVER[0]=np.mean([lst[0]])
    for i in range(1,len(lst)):
        if(i<=num):
            AVER[i]=np.mean(lst[:i+1])
        else:
            AVER[i] = np.mean(lst[i-num:i+1])
    return AVER
##滑动窗口均值
def sliding_window_average(num, lst):
    window_avg = [0] * len(lst)  # 创建一个与 lst 长度相同的列表，用于存储滑动窗口内的平均值
    for i in range(len(lst)):
        if i < num:
            window = lst[:i+1]  # 当前窗口包含的元素为从列表开头到当前索引
        else:
            window = lst[i-num+1:i+1]  # 当前窗口包含的元素为从当前索引向前数 num 个元素到当前索引
        window_avg[i] = np.mean(window)  # 计算当前窗口内的平均值，并将结果赋值给 window_avg 列表的当前索引
    return window_avg

def get_median(lst):
    return np.median(lst)
##中位数
def sliding_window_median(num, lst):
    window_med = [0] * len(lst)  # 创建一个与 lst 长度相同的列表，用于存储滑动窗口内的中位数值
    for i in range(len(lst)):
        if i < num:
            window = lst[:i+1]  # 当前窗口包含的元素为从列表开头到当前索引
        else:
            window = lst[i-num+1:i+1]  # 当前窗口包含的元素为从当前索引向前数 num 个元素到当前索引
        window_med[i] = get_median(window)  # 计算当前窗口内的中位数，并将结果赋值给 window_med 列表的当前索引
    return window_med
##滑窗中位数
def sliding_window_max(num, lst):
    window_max = [0] * len(lst)  # 创建一个与 lst 长度相同的列表，用于存储滑动窗口内的最大值
    for i in range(len(lst)):
        if i < num:
            window = lst[:i+1]  # 当前窗口包含的元素为从列表开头到当前索引
        else:
            window = lst[i-num+1:i+1]  # 当前窗口包含的元素为从当前索引向前数 num 个元素到当前索引
        window_max[i] = max(window)  # 计算当前窗口内的最大值，并将结果赋值给 window_max 列表的当前索引
    return window_max
##滑动最小值
def sliding_window_min(num, lst):
    window_min = [0] * len(lst)  # 创建一个与 lst 长度相同的列表，用于存储滑动窗口内的最小值
    for i in range(len(lst)):
        if i < num:
            window = lst[:i+1]  # 当前窗口包含的元素为从列表开头到当前索引
        else:
            window = lst[i-num+1:i+1]  # 当前窗口包含的元素为从当前索引向前数 num 个元素到当前索引
        window_min[i] = min(window)  # 计算当前窗口内的最小值，并将结果赋值给 window_min 列表的当前索引
    return window_min
##计算偏度
def Skew(num,lst):
    Skew = [0 for x in range(len(lst))]
    Skew[0] = lst[0]
    for i in range(1, len(lst)):
        if (i <= num):
            Skew[i] = stats.skew(lst[:i + 1], bias=False)
        else:
            Skew[i] = stats.skew(lst[i - num:i + 1], bias=False)
    return Skew
##滑动窗口偏度
def sliding_window_skew(num, lst):
    window_skew = [0] * len(lst)  # 创建一个与 lst 长度相同的列表，用于存储滑动窗口内的偏度
    for i in range(len(lst)):
        if i < num:
            window = lst[:i+1]  # 当前窗口包含的元素为从列表开头到当前索引
        else:
            window = lst[i-num+1:i+1]  # 当前窗口包含的元素为从当前索引向前数 num 个元素到当前索引
        window_skew[i] = skew(window, bias=False)  # 计算当前窗口内的偏度，并将结果赋值给 window_skew 列表的当前索引
    return window_skew
##计算峰度
def Kurt(num,lst):
    Kurt = [0 for x in range(len(lst))]
    Kurt[0] = lst[0]
    for i in range(1, len(lst)):
        if (i <= num):
            Kurt[i] = stats.kurtosis(lst[:i + 1], bias=False)
        else:
            Kurt[i] = stats.kurtosis(lst[i - num:i + 1], bias=False)
    return Kurt
##滑动窗口峰度
def sliding_window_kurt(num, lst):
    window_kurt = [0] * len(lst)  # 创建一个与 lst 长度相同的列表，用于存储滑动窗口内的峰度
    for i in range(len(lst)):
        if i < num:
            window = lst[:i+1]  # 当前窗口包含的元素为从列表开头到当前索引
        else:
            window = lst[i-num+1:i+1]  # 当前窗口包含的元素为从当前索引向前数 num 个元素到当前索引
        window_kurt[i] = kurtosis(window, bias=False)  # 计算当前窗口内的峰度，并将结果赋值给 window_kurt 列表的当前索引
    return window_kurt
##变异系数
def CV(num,lst):
    CV = [0 for x in range(len(lst))]
    CV[0] = lst[0]
    for i in range(1, len(lst)):
        if (i <= num):
            CV[i] = stats.variation(lst[:i+1], axis=0)
        else:
            CV[i] = stats.variation(lst[i-num:i+1], axis=0)
    CV = np.array(CV)
    CV = np.nan_to_num(CV)
    CV = CV.tolist()
    return CV
##滑窗变异系数
def sliding_window_cv(num, lst):
    cv = [0 for x in range(len(lst))]  # 创建一个与 lst 长度相同的列表，用于存储滑动窗口内的变异系数
    cv[0] = lst[0]
    for i in range(1, len(lst)):
        if i <= num:
            cv[i] = stats.variation(lst[:i+1], axis=0)
        else:
            cv[i] = stats.variation(lst[i-num:i+1], axis=0)
    cv = np.array(cv)
    cv = np.nan_to_num(cv)
    cv = cv.tolist()
    return cv


