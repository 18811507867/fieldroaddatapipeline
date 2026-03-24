'''
create by zxq on 2020/11/1
'''
import pandas as pd
from . graphmethods import getd1 ,gett12, haversine,data_pre_process,vin
from . statisticalmethods import (sliding_window_std,sliding_window_average,sliding_window_median,sliding_window_max,sliding_window_min,sliding_window_cv,
                                 sliding_window_skew,sliding_window_kurt,convert_to_standard_format)
import glob
import os
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def get_43_features(filename,path_save,window_len):
    data1 = pd.read_excel(filename, header=0)
    try:
        cleandata = data1.loc[:,['经度', '纬度', '时间', '速度', '方向', '高度', '标记']] 
    except:
        try:
            cleandata = data1.loc[:,['time', 'latitude', 'longitude', 'speed', 'dir', 'tags']]
            cleandata['高度'] = 0
            new_column_names = {'time': '时间', 'latitude': '纬度', 'longitude': '经度', 'speed': '速度', 'dir': '方向', 'tags': '标记'}
        except:
            cleandata = data1.loc[:,['经度', '纬度', '时间', '速度', '方向', '高度', '标签']]
            new_column_names = {'标签': '标记'}
        cleandata.rename(columns=new_column_names, inplace=True)
    # 将时间标签列格式化为统一格式
    cleandata['时间'] = cleandata['时间'].apply(convert_to_standard_format)
    cleandata=data_pre_process(cleandata)
    cleandata = pd.DataFrame(cleandata)
    cleandata=cleandata.reset_index(drop=True)
    #result_excel = vin(cleandata)
    #特征处理
    #getd1(path_save, result_excel, filename.split('/')[-1])
    #gett12(path_save, result_excel, filename.split('/')[-1])
    #根据算法需要读取清洗好数据的属性 
    ## n个临近点距离
    clean_x = cleandata['经度']
    clean_y = cleandata['纬度']
    clean_speed = cleandata['速度']
    newrow_tag = cleandata['标记']
    direct = cleandata['方向']
    distance=[i for i in range(len(clean_x))]
    for i in range(0,len(clean_x)-10):
        dis = 0
        for j in range(i+1,i+11):
            temp=haversine(clean_x[i],clean_y[i],clean_x[j],clean_y[j])
            dis=dis+temp
        distance[i]=dis
    for i in range(len(clean_x)-10,len(clean_x)):
        dis = 0
        for j in range(i-1,i-11,-1):
            temp=haversine(clean_x[i],clean_y[i],clean_x[j],clean_y[j])
            dis = dis + temp
        distance[i]=dis
    ## n个临近点平均距离
    ave_distance=[i for i in range(len(clean_x))]
    for i in range(0,len(clean_x)-10):
        dis = 0
        for j in range(i+1,i+11):
            temp=haversine(clean_x[i],clean_y[i],clean_x[j],clean_y[j])
            dis=dis+temp
        aver_dis=dis/10
        ave_distance[i]=aver_dis
    for i in range(len(clean_x)-10,len(clean_x)):
        dis = 0
        for j in range(i-1,i-11,-1):
            temp=haversine(clean_x[i],clean_y[i],clean_x[j],clean_y[j])
            dis = dis + temp
        aver_dis=dis/10
        ave_distance[i]=aver_dis
    # #加速度
    acc=[i for i in range(len(clean_speed))]
    speed_diff=[i for i in range(len(clean_speed))]
    for j in range(len(list(clean_speed))):
        if j == 0:
            speed_diff[j] = 0
            acc[j] = 0
        else:
            speed_diff[j] = clean_speed[j] - clean_speed[j - 1]
            acc[j] = float(speed_diff[j]) / 1
    # #角度差
    angular_diff=[i for i in range(len(direct))]
    for l in range(len(list(clean_speed))):
        if l == 0:
            angular_diff[l] = 0
        else:
            angular_diff[l] = direct[l] - direct[l - 1]
    # #角速度
    angular_speed=[i for i in range(len(direct))]
    for temp in range(len(list(clean_speed))):
        if temp == 0:
            angular_speed[temp] = 0
        else:
            if clean_speed[temp] == 0:
                angular_speed[temp] = 0
            else:
                angular_speed[temp] = direct[temp] / 1

    # #角加速度
    angular_acclec=[i for i in range(len(direct))]
    angular_speed_diff=[i for i in range(len(direct))]
    for k in range(len(list(clean_speed))):
        if k == 0:
            angular_speed_diff[k] = 0
            angular_acclec[k] = 0
        else:
            angular_speed_diff[k] = angular_speed[k] - angular_speed[k - 1]
            angular_acclec[k] = angular_speed_diff[k] / 1
    # 标准差滑动窗口
    speed_SD = sliding_window_std(window_len, clean_speed)
    acc_SD = sliding_window_std(window_len, acc)
    angular_diff_SD = sliding_window_std(window_len, angular_diff)
    angular_speed_SD = sliding_window_std(window_len, angular_speed)
    angular_acclec_SD = sliding_window_std(window_len, angular_acclec)
    # 均值
    speed_AVER = sliding_window_average(window_len, clean_speed)
    acc_AVER = sliding_window_average(window_len, acc)
    angular_diff_AVER = sliding_window_average(window_len, angular_diff)
    angular_speed_AVER = sliding_window_average(window_len, angular_speed)
    angular_acclec_AVER = sliding_window_average(window_len, angular_acclec)
    # 中位数
    speed_med = sliding_window_median(window_len, clean_speed)
    acc_med = sliding_window_median(window_len, acc)
    angular_diff_med = sliding_window_median(window_len, angular_diff)
    angular_speed_med = sliding_window_median(window_len, angular_speed)
    angular_acclec_med = sliding_window_median(window_len, angular_acclec)
    # 最大值
    speed_max = sliding_window_max(window_len, clean_speed)
    acc_max = sliding_window_max(window_len, acc)
    angular_diff_max = sliding_window_max(window_len, angular_diff)
    angular_speed_max = sliding_window_max(window_len, angular_speed)
    angular_acclec_max = sliding_window_max(window_len, angular_acclec)
    # 最小值
    speed_min = sliding_window_min(window_len, clean_speed)
    acc_min = sliding_window_min(window_len, acc)
    angular_diff_min = sliding_window_min(window_len, angular_diff)
    angular_speed_min = sliding_window_min(window_len, angular_speed)
    angular_acclec_min = sliding_window_min(window_len, angular_acclec)
    # 变异系数
    speed_cv = sliding_window_cv(window_len, clean_speed)
    acc_cv = sliding_window_cv(window_len, acc)
    angular_diff_cv = sliding_window_cv(window_len, angular_diff)
    angular_speed_cv = sliding_window_cv(window_len, angular_speed)
    angular_acclec_cv = sliding_window_cv(window_len, angular_acclec)
    # 偏度
    speed_d = sliding_window_skew(window_len, clean_speed)
    acc_d = sliding_window_skew(window_len, acc)
    angular_diff_d = sliding_window_skew(window_len, angular_diff)
    angular_speed_d = sliding_window_skew(window_len, angular_speed)
    angular_acclec_d = sliding_window_skew(window_len, angular_acclec)
    # 峰度
    speed_e = sliding_window_kurt(window_len, clean_speed)
    acc_e = sliding_window_kurt(window_len, acc)
    angular_diff_e = sliding_window_kurt(window_len, angular_diff)
    angular_speed_e = sliding_window_kurt(window_len, angular_speed)
    angular_acclec_e = sliding_window_kurt(window_len, angular_acclec)

    x = clean_x
    label = newrow_tag
    # 设置聚类函数所需的数据格式
    # 下面是更多属性 - 测试显示，更多特征向量并没有增加模型的准确率，反而降低了
    dataset = [[0 for j in range(43)] for h in range(len(x))]
    for j in range(len(x)):
        dataset[j][0] = clean_speed[j] if not np.isnan(clean_speed[j]) else 0
        dataset[j][1] = acc[j] if not np.isnan(acc[j]) else 0
        dataset[j][2] = angular_diff[j] if not np.isnan(angular_diff[j]) else 0
        dataset[j][3] = angular_speed[j] if not np.isnan(angular_speed[j]) else 0
        dataset[j][4] = angular_acclec[j] if not np.isnan(angular_acclec[j]) else 0
        dataset[j][5] = distance[j] if not np.isnan(distance[j]) else 0

        dataset[j][6] = acc_SD[j] if not np.isnan(acc_SD[j]) else 0
        dataset[j][7] = angular_acclec_SD[j] if not np.isnan(angular_acclec_SD[j]) else 0
        dataset[j][8] = angular_diff_SD[j] if not np.isnan(angular_diff_SD[j]) else 0
        dataset[j][9] = angular_speed_SD[j] if not np.isnan(angular_speed_SD[j]) else 0
        dataset[j][10] = speed_SD[j] if not np.isnan(speed_SD[j]) else 0

        dataset[j][11] = acc_med[j] if not np.isnan(acc_med[j]) else 0
        dataset[j][12] = angular_acclec_med[j] if not np.isnan(angular_acclec_med[j]) else 0
        dataset[j][13] = angular_diff_med[j] if not np.isnan(angular_diff_med[j]) else 0
        dataset[j][14] = angular_speed_med[j] if not np.isnan(angular_speed_med[j]) else 0
        dataset[j][15] = speed_med[j] if not np.isnan(speed_med[j]) else 0

        dataset[j][16] = angular_acclec_max[j] if not np.isnan(angular_acclec_max[j]) else 0
        dataset[j][17] = speed_max[j] if not np.isnan(speed_max[j]) else 0
        dataset[j][18] = angular_diff_max[j] if not np.isnan(angular_diff_max[j]) else 0
        dataset[j][19] = angular_speed_max[j] if not np.isnan(angular_speed_max[j]) else 0
        dataset[j][20] = acc_max[j] if not np.isnan(acc_max[j]) else 0

        dataset[j][21] = angular_acclec_min[j] if not np.isnan(angular_acclec_min[j]) else 0
        dataset[j][22] = speed_min[j] if not np.isnan(speed_min[j]) else 0
        dataset[j][23] = angular_diff_min[j] if not np.isnan(angular_diff_min[j]) else 0
        dataset[j][24] = angular_speed_min[j] if not np.isnan(angular_speed_min[j]) else 0
        dataset[j][25] = acc_min[j] if not np.isnan(acc_min[j]) else 0

        dataset[j][26] = speed_d[j] if not np.isnan(speed_d[j]) else 0
        dataset[j][27] = acc_d[j] if not np.isnan(acc_d[j]) else 0
        dataset[j][28] = angular_diff_d[j] if not np.isnan(angular_diff_d[j]) else 0
        dataset[j][29] = angular_speed_d[j] if not np.isnan(angular_speed_d[j]) else 0
        dataset[j][30] = angular_acclec_d[j] if not np.isnan(angular_acclec_d[j]) else 0

        dataset[j][31] = angular_acclec_e[j] if not np.isnan(angular_acclec_e[j]) else 0
        dataset[j][32] = speed_e[j] if not np.isnan(speed_e[j]) else 0
        dataset[j][33] = angular_diff_e[j] if not np.isnan(angular_diff_e[j]) else 0
        dataset[j][34] = angular_speed_e[j] if not np.isnan(angular_speed_e[j]) else 0
        dataset[j][35] = acc_e[j] if not np.isnan(acc_e[j]) else 0

        dataset[j][36] = acc_AVER[j] if not np.isnan(acc_AVER[j]) else 0
        dataset[j][37] = angular_acclec_AVER[j] if not np.isnan(angular_acclec_AVER[j]) else 0
        dataset[j][38] = angular_diff_AVER[j] if not np.isnan(angular_diff_AVER[j]) else 0
        dataset[j][39] = angular_speed_AVER[j] if not np.isnan(angular_speed_AVER[j]) else 0
        dataset[j][40] = speed_AVER[j] if not np.isnan(speed_AVER[j]) else 0

        dataset[j][41] = clean_x[j] if not np.isnan(clean_x[j]) else 0
        dataset[j][42] = clean_y[j] if not np.isnan(clean_y[j]) else 0
    return dataset, label

def get_adj(filename,path_save):
    data1 = pd.read_excel(filename, header=0)
    try:
        cleandata = data1.loc[:,['经度', '纬度', '时间', '速度', '方向', '高度', '标记']] 
    except:
        try:
            cleandata = data1.loc[:,['time', 'latitude', 'longitude', 'speed', 'dir', 'tags']]
            cleandata['高度'] = 0
            new_column_names = {'time': '时间', 'latitude': '纬度', 'longitude': '经度', 'speed': '速度', 'dir': '方向', 'tags': '标记'}
        except:
            cleandata = data1.loc[:,['经度', '纬度', '时间', '速度', '方向', '高度', '标签']]
            new_column_names = {'标签': '标记'}
        cleandata.rename(columns=new_column_names, inplace=True)
    # 将时间标签列格式化为统一格式
    cleandata['时间'] = cleandata['时间'].apply(convert_to_standard_format)
    cleandata=data_pre_process(cleandata)
    cleandata = pd.DataFrame(cleandata)
    cleandata=cleandata.reset_index(drop=True)
    result_excel = vin(cleandata)
    #特征处理
    data_first , data_second = getd1(path_save, result_excel, filename.split('/')[-1])
    data_down , data_up = gett12(path_save, result_excel, filename.split('/')[-1])
    data_graph = []
    begin_temp = list(data_down['begin_point'])
    middle_temp = list(data_down['middle_point'])
    end_temp = list(data_down['end_point'])
    dict_point = list(zip(begin_temp, middle_temp, end_temp))
    matrix = np.zeros((len(begin_temp), len(begin_temp)))
    j = 0
    for dic in dict_point:
        if j == len(begin_temp) - 1:
            continue
        elif j == len(begin_temp) - 2:
            matrix[dic[0]][dic[1]] = 0.1
            matrix[dic[1]][dic[0]] = 0.1
        else:
            matrix[dic[0]][dic[1]] = 0.1
            matrix[dic[1]][dic[0]] = 0.1
            matrix[dic[0]][dic[2]] = 0.2
            matrix[dic[2]][dic[0]] = 0.2
        j += 1
    begin_temp = list(data_up['begin_point'])
    middle_temp = list(data_up['middle_point'])
    end_temp = list(data_up['end_point'])
    dict_point = list(zip(begin_temp, middle_temp, end_temp))
    j = 0
    for dic in dict_point:
        if j == 0:
            continue
        elif j == 1:
            matrix[dic[0]][dic[1]] = 0.3
            matrix[dic[1]][dic[0]] = 0.3
        else:
            matrix[dic[0]][dic[1]] = 0.3
            matrix[dic[1]][dic[0]] = 0.3
            matrix[dic[0]][dic[2]] = 0.4
            matrix[dic[2]][dic[0]] = 0.4
        j += 1
    begin_temp = list(data_first['begin_point'])
    end_temp = list(data_first['end_point'])
    dict_point = dict(zip(begin_temp, end_temp))
    for dic in dict_point.items():
        matrix[dic[0]][dic[1]] = 0.5
        matrix[dic[1]][dic[0]] = 0.5

    begin_temp = list(data_second['begin_point'])
    end_temp = list(data_second['end_point'])
    dict_point = dict(zip(begin_temp, end_temp))
    for dic in dict_point.items():
        matrix[dic[0]][dic[1]] = 0.6
        matrix[dic[1]][dic[0]] = 0.6
    # 大于0的元素设置为1，其余设置为0
    binary_array = np.where(matrix > 0, 1, 0)

    # 获取为1的元素的二维索引
    indices = np.argwhere(binary_array == 1)
    return indices