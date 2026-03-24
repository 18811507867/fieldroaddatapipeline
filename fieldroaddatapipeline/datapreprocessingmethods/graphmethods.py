import pandas as pd
from math import radians, cos, sin, asin, sqrt,atan2
import numpy as np
import datetime
from sklearn.metrics import pairwise_distances_chunked
from geopy.distance import geodesic
DEFINEMAXSPEED = 60
##直线距离
def geodistance(begin_lon_lat, end_lon_lat):
    lng1 = begin_lon_lat[0]
    lat1 = begin_lon_lat[1]
    lng2 = end_lon_lat[0]
    lat2 = end_lon_lat[1]
    distance = sqrt(
        pow((float(lng2) - float(lng1)), 2) +
        pow((float(lat2) - float(lat1)), 2))
    distance = round(distance, 10)
    return distance

##球面距离
def haversine(lon1, lat1, lon2, lat2):  # 经度1，纬度1，经度2，纬度2 （十进制度数）
    # 将十进制度数转化为弧度
    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
    # haversine公式
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = sin(dlat / 2)**2 + cos(lat1) * cos(lat2) * sin(dlon / 2)**2
    c = 2 * asin(sqrt(a))
    r = 6371  # 地球平均半径，单位为公里
    return c * r * 1000

#时间处理函数
# 当 p 为 1 时，将时间信息转换为字符串形式；
# 当 p 为 0 时，从时间信息中提取出小时、分钟和秒；
# 否则，从时间信息中提取出小时、分钟和秒，并去除小时的开头零。
def getrowtime(data2, p):
    rowtimes = data2['时间']
    rowtimes = rowtimes.tolist()
    try:

        if p == 1:
            for i in range(len(rowtimes)):
                rowtimes[i] = str(rowtimes[i])
        if p == 0:
            for i in range(len(rowtimes)):
                rowtimes[i] = rowtimes[i][10:19]
        else:
            for i in range(len(rowtimes)):
                rowtimes[i] = rowtimes[i][11:19]
                if int(rowtimes[i][0]) == 0:
                    rowtimes[i] = rowtimes[i][1:8]
    except:
        pass
    for i in range(len(rowtimes)):
        rowtimes[i] = str(rowtimes[i])
        rowtimes[i] = rowtimes[i].replace(":", "")
        rowtimes[i] = int(rowtimes[i])
    return rowtimes

##计算时间差
def gettimedist(rowtimes, i, j):
    hour = int(rowtimes[i] / 10000)
    minute = int(rowtimes[i] % 10000 / 100)
    second = int(rowtimes[i] % 100)
    hour0 = int(rowtimes[j] / 10000)
    minute0 = int(rowtimes[j] % 10000 / 100)
    second0 = int(rowtimes[j] % 100)
    timedist = (hour - hour0) * 3600 + (minute -minute0) * 60 + second - second0
    return timedist

##异常点处理
def data_pre_process(data,anomalousPointEnable=True,stopPointEnable=False,whitePointEnable=True):
    """
    data:未处理前的经纬度等原始数据
    anomalousPointEnable:启用处理异常点
    stopPointEnable:启用处理停止点
    whitePointEnable:启用处理空白点
    """

    if whitePointEnable:
        data.drop(data[(data["经度"] < 1) & (data["纬度"] < 1)].index,
                  inplace=True)

    if stopPointEnable:
        i = 1
        while i < len(data):
            preRow = data.iloc[i - 1]
            nextRow = data.iloc[i]
            if preRow["经度"] == nextRow["经度"] and preRow["纬度"] == nextRow[
                    "纬度"] and preRow["速度"] == 0 and nextRow["速度"] == 0:
                data.drop(labels=data.index[i], inplace=True)
                continue
            i += 1
            # print(data.index)
            # print(i, len(data))

    if anomalousPointEnable:
        deletedIndex = []

        lon = data['经度'].tolist()
        lat = data['纬度'].tolist()
        speed = data['速度'].tolist()

        # maxspeed = 0
        # for i in range(len(speed)):
        #     if speed[i] > maxspeed:
        #         maxspeed = speed[i]
        # maxspeed = maxspeed * 0.2777778

        speed_iszero = (np.array(speed) == 0).all()  ## 如果所有的速度都是0，则出发为True

        maxspeed = DEFINEMAXSPEED * 0.2777778
        rowtimes = getrowtime(data, 3)
        # 默认第一点是没有问题的点
        for i in range(1, len(data)):  # 遍历各点
            timedist = gettimedist(rowtimes, i, i - 1)
            d = haversine(lon[i - 1], lat[i - 1], lon[i], lat[i])

            if timedist > 1200:  # 如果时间差超过1200秒，则不进行修改
                continue

            if speed_iszero:
                speed[i] = d * 1.0 / timedist  ##使用经纬度更新速度

            if d > maxspeed * timedist:  # 速度超出最大
                j = i
                while j + 1 < len(data) and d > maxspeed * timedist:
                    j += 1
                    d = haversine(lon[i - 1], lat[i - 1], lon[j], lat[j])
                    timedist = gettimedist(rowtimes, j, i - 1)
                    if j - i > 10:  # 如果出现超出10个点不正常的情况，则放弃修改
                        j = i
                        break
                if j + 1 != len(data):
                    xDelta = (lon[j] - lon[i - 1]) / (j - i + 1)
                    yDelta = (lat[j] - lat[i - 1]) / (j - i + 1)
                    for ti in range(i, j):
                        lon[ti] = lon[ti - 1] + xDelta
                        lat[ti] = lat[ti - 1] + yDelta
                        deletedIndex.append(ti)
                else:
                    for ti in range(i, j):
                        lon[ti] = lon[ti - 1]
                        lat[ti] = lat[ti - 1]
                        deletedIndex.append(ti)

        # 默认第一点是没有问题的点
        # 反向遍历，查找漏网之鱼
        for i in range(len(data) - 1, 1, -1):  # 遍历各点
            timedist = gettimedist(rowtimes, i, i - 1)
            d = haversine(lon[i - 1], lat[i - 1], lon[i], lat[i])
            if timedist > 1200:  # 如果时间差超过1200秒，则不进行修改
                continue
            if speed_iszero:
                speed[i] = d * 1.0 / timedist  ##使用经纬度更新速度
            if d > maxspeed * timedist:  # 速度超出最大
                j = i
                while j + 1 < len(data) and d > maxspeed * timedist:
                    j += 1
                    d = haversine(lon[i - 1], lat[i - 1], lon[j], lat[j])
                    timedist = gettimedist(rowtimes, j, i - 1)
                    if j - i > 10:  # 如果出现超出10个点不正常的情况，则放弃修改
                        j = i
                        break
                if j + 1 != len(data):
                    xDelta = (lon[j] - lon[i - 1]) / (j - i + 1)
                    yDelta = (lat[j] - lat[i - 1]) / (j - i + 1)
                    for ti in range(i, j):
                        lon[ti] = lon[ti - 1] + xDelta
                        lat[ti] = lat[ti - 1] + yDelta
                        deletedIndex.append(ti)
                else:
                    for ti in range(i, j):
                        lon[ti] = lon[ti - 1]
                        lat[ti] = lat[ti - 1]
                        deletedIndex.append(ti)
        deletedIndexs = []
        for i in deletedIndex:
            if i not in deletedIndexs:
                deletedIndexs.append(i)
        deletedIndexLabel = [data.index[i] for i in deletedIndexs]
        if len(deletedIndexLabel) > 0:
            data.drop(labels=deletedIndexLabel, inplace=True)
        
    return data

##查询文件
def findfiles(files_path, result):
    # 查找文件代码
    files = os.listdir(files_path)
    for s in files:
        # cit_name.append(s)
        s_path = os.path.join(files_path, s)
        if os.path.isdir(s_path):
            findfiles(s_path, result)
        elif os.path.isfile(s_path):
            result.append(s_path)
    return result, files

##获取文件名
def getfilename(path):
    result = []
    cit_name = []
    result_list, file_name = findfiles(path, result)
    dict2020 = []
    kkk = [i for item in file_name for i in item]
    for i in range(len(result_list)):
        dict2020.append(result_list[i])
    return dict2020, kkk

##获取数据距离相关数据
def getd1(path, result_excel, allfileq):
    min_dist = []
    min_next_dist = []
    min_index = []
    min_next_index = []
    min_dist_info = []
    min_next_dist_info = []
    lng = list(result_excel["lon"])
    lat = list(result_excel["lat"])
    x = list(zip(lng, lat))
    chunked_results = next(pairwise_distances_chunked(x))
    for i in range(len(chunked_results)):
        dist_lst = list(enumerate(chunked_results[i]))
        if i == 0:
            dist_lst = dist_lst[2:]
        elif i == 1:
            dist_lst = dist_lst[3:]
        else:
            dist_lst = dist_lst[:i - 1] + dist_lst[i + 2:]
        new_dist_lst = sorted(dist_lst, key=lambda x: x[1])
        min_dist.append(new_dist_lst[0][1])
        min_index.append(new_dist_lst[0][0])
        min_next_dist.append(new_dist_lst[1][1])
        min_next_index.append(new_dist_lst[1][0])

    for i in range(len(min_dist)):
        min_dist_info.append([i, min_index[i], min_dist[i]])
        min_next_dist_info.append([i, min_next_index[i], min_next_dist[i]])

    df_min = pd.DataFrame(min_dist_info)
    df_min.columns = ["begin_point", "end_point", "distance"]
    df_min_next = pd.DataFrame(min_next_dist_info)
    df_min_next.columns = ["begin_point", "end_point", "distance"]
    return df_min ,df_min_next
    
##获取时间相关数据
def gett12(path, result, allfileq):
    data = result
    count_file_num = 0
    data_list_lon = data['lon'].values.flatten().tolist()
    if "lon" in data_list_lon:
        data_list_lon.remove("lon")
    data_list_lat = data['lat'].values.flatten().tolist()
    if "lat" in data_list_lat:
        data_list_lat.remove("lat")
    t_1andt_2begin_point = []
    t_1andt_2middle_point = []
    t_1andt_2end_point = []
    distance_begintomiddle = []
    distance_middletoend = []
    for j in range(len(data_list_lon)):
        begin_point = j
        if j != len(data_list_lon) - 2 and j != len(data_list_lon) - 1:
            middle_point = j + 1
            end_point = j + 2
            t_1andt_2begin_point.append(begin_point)
            t_1andt_2middle_point.append(middle_point)
            t_1andt_2end_point.append(end_point)
            d_begintomiddle = geodistance(
                [data_list_lon[begin_point], data_list_lat[begin_point]],
                [data_list_lon[middle_point], data_list_lat[middle_point]])
            d_middletoend = geodistance(
                [data_list_lon[middle_point], data_list_lat[middle_point]],
                [data_list_lon[end_point], data_list_lat[end_point]])
            distance_begintomiddle.append(d_begintomiddle)
            distance_middletoend.append(d_middletoend)
        elif j == len(data_list_lon) - 2:
            middle_point = j + 1
            end_point = 0
            t_1andt_2begin_point.append(begin_point)
            t_1andt_2middle_point.append(middle_point)
            t_1andt_2end_point.append(end_point)
            d_begintomiddle = geodistance(
                [data_list_lon[begin_point], data_list_lat[begin_point]],
                [data_list_lon[middle_point], data_list_lat[middle_point]])
            d_middletoend = 0
            distance_begintomiddle.append(d_begintomiddle)
            distance_middletoend.append(d_middletoend)
        else:
            middle_point = 0
            end_point = 0
            t_1andt_2begin_point.append(begin_point)
            t_1andt_2middle_point.append(middle_point)
            t_1andt_2end_point.append(end_point)
            d_begintomiddle = 0
            d_middletoend = 0
            distance_begintomiddle.append(d_begintomiddle)
            distance_middletoend.append(d_middletoend)
    all_oneandtwo_points_dis_to_csv = pd.DataFrame({
        'begin_point':
        t_1andt_2begin_point,
        'middle_point':
        t_1andt_2middle_point,
        'end_point':
        t_1andt_2end_point,
        'begintomiddle_distance':
        distance_begintomiddle,
        'middletoend_distance':
        distance_middletoend
    })
    down=all_oneandtwo_points_dis_to_csv
    t_1andt_2begin_point = []
    t_1andt_2middle_point = []
    t_1andt_2end_point = []
    d_begintomiddle = 0
    d_middletoend = 0
    distance_begintomiddle = []
    distance_middletoend = []
    for j in range(len(data_list_lon)):
        begin_point = j
        if j != 0 and j != 1:
            middle_point = j - 1
            end_point = j - 2
            t_1andt_2begin_point.append(begin_point)
            t_1andt_2middle_point.append(middle_point)
            t_1andt_2end_point.append(end_point)
            d_begintomiddle = geodistance(
                [data_list_lon[begin_point], data_list_lat[begin_point]],
                [data_list_lon[middle_point], data_list_lat[middle_point]])
            d_middletoend = geodistance(
                [data_list_lon[middle_point], data_list_lat[middle_point]],
                [data_list_lon[end_point], data_list_lat[end_point]])
            distance_begintomiddle.append(d_begintomiddle)
            distance_middletoend.append(d_middletoend)
        elif j == 1:
            middle_point = j - 1
            end_point = 0
            t_1andt_2begin_point.append(begin_point)
            t_1andt_2middle_point.append(middle_point)
            t_1andt_2end_point.append(end_point)
            d_begintomiddle = geodistance(
                [data_list_lon[begin_point], data_list_lat[begin_point]],
                [data_list_lon[middle_point], data_list_lat[middle_point]])
            d_middletoend = 0
            distance_begintomiddle.append(d_begintomiddle)
            distance_middletoend.append(d_middletoend)
        else:
            middle_point = 0
            end_point = 0
            t_1andt_2begin_point.append(begin_point)
            t_1andt_2middle_point.append(middle_point)
            t_1andt_2end_point.append(end_point)
            d_begintomiddle = 0
            d_middletoend = 0
            distance_begintomiddle.append(d_begintomiddle)
            distance_middletoend.append(d_middletoend)

    all_oneandtwo_points_dis_to_csv = pd.DataFrame({
        'begin_point':
        t_1andt_2begin_point,
        'middle_point':
        t_1andt_2middle_point,
        'end_point':
        t_1andt_2end_point,
        'begintomiddle_distance':
        distance_begintomiddle,
        'middletoend_distance':
        distance_middletoend
    })
    up=all_oneandtwo_points_dis_to_csv
    return down , up
#计算经纬度方向高度差值
def cal_diff_main(path, result, allfileq):
    data = result
    col_name = data.columns.tolist()
    col_name.insert(11, 'lon_diff')
    col_name.insert(12, "lat_diff")
    col_name.insert(13, 'height_diff')
    col_name.insert(14, "dir_diff")  #TODO
    data_list_lon = data['lon'].values.flatten().tolist(
    )  # flatten函数实现降维，将多维降成一维
    if "lon" in data_list_lon:
        data_list_lon.remove("lon")
    data_list_lat = data['lat'].values.flatten().tolist()
    if "lat" in data_list_lat:
        data_list_lat.remove("lat")
    data_list_height = data['height'].values.flatten().tolist()
    if "height" in data_list_height:
        data_list_height.remove("height")
    data_list_dir = data['dir'].values.flatten().tolist()
    if "dir" in data_list_dir:
        data_list_dir.remove("dir")
    lon_diff = []
    lon_diff.append(0)
    lat_diff = []
    lat_diff.append(0)
    height_diff = []
    height_diff.append(0)
    dir_diff = []
    dir_diff.append(0)
    for i in range(len(data_list_lon)):
        if i == 0:
            continue
        else:
            lon_diff.append(
                float(data_list_lon[i]) - float(data_list_lon[i - 1]))
    for i in range(len(data_list_lat)):
        if i == 0:
            continue
        else:
            lat_diff.append(
                float(data_list_lat[i]) - float(data_list_lat[i - 1]))
    for i in range(len(data_list_height)):
        if i == 0:
            continue
        else:
            height_diff.append(
                float(data_list_height[i]) - float(data_list_height[i - 1]))
    for i in range(len(data_list_dir)):
        if i == 0:
            continue
        else:
            dir_diff.append(
                float(data_list_dir[i]) - float(data_list_dir[i - 1]))
    data['lon_diff'] = lon_diff
    data['lat_diff'] = lat_diff
    data['height_diff'] = height_diff
    data['dir_diff'] = dir_diff
    c = pd.DataFrame(data)
    c.to_csv(path + "_计算差值/" + allfileq.split('.')[0] + ".csv", index=False)

#计算多个特征
def vin(result):
    # 存入数据：
    data = result
    data_list = data['时间'].tolist()
    data_list_lon = data['经度'].tolist()
    data_list_lat = data['纬度'].tolist()
    try:
        data_list_tag = data["标记"].tolist()
    except:
        import traceback
        traceback.print_exc()
        data_list_tag = [0 for _ in data_list_lat]

    # vin速度
    final_vincety = []
    for j in range(len(data_list)):
        if j == 0:
            continue
        else:
            try:
                d1 = datetime.datetime.strptime(str(data_list[j - 1]),
                                                '%Y/%m/%d %H:%M:%S')
                d2 = datetime.datetime.strptime(str(data_list[j]),
                                                '%Y/%m/%d %H:%M:%S')
            except:
                try:
                    d1 = datetime.datetime.strptime(str(data_list[j - 1]),
                                                    '%Y-%m-%d %H:%M:%S')
                    d2 = datetime.datetime.strptime(str(data_list[j]),
                                                    '%Y-%m-%d %H:%M:%S')
                except:
                    d1 = datetime.datetime.strptime(str(data_list[j - 1]),
                                                    '%Y%m%d%H%M%S')
                    d2 = datetime.datetime.strptime(str(data_list[j]),
                                                    '%Y%m%d%H%M%S')

            temp = (d2 - d1).seconds#时间
            if temp==0:
                temp=1
            newport_ri = (data_list_lat[j - 1], data_list_lon[j - 1])
            cleveland_oh = (data_list_lat[j], data_list_lon[j])
            distance = geodesic(newport_ri, cleveland_oh).m  #距离
            final_vincety.append(distance / temp)   #速度
    final_vincety.append(0)
    col_name = data.columns.tolist()
    col_name.insert(10, 'vindistance')
    data['vindistance'] = final_vincety
    # ap
    data_list_vin = data['vindistance'].values.flatten().tolist()
    if "vindistance" in data_list_vin:
        data_list_vin.remove("vindistance")
    final_ap = []
    for j in range(len(data_list)):
        if j == 0:
            continue
        else:
            try:
                d1 = datetime.datetime.strptime(str(data_list[j - 1]),
                                                '%Y/%m/%d %H:%M:%S')
                d2 = datetime.datetime.strptime(str(data_list[j]),
                                                '%Y/%m/%d %H:%M:%S')
            except:
                try:
                    d1 = datetime.datetime.strptime(str(data_list[j - 1]),
                                                    '%Y-%m-%d %H:%M:%S')
                    d2 = datetime.datetime.strptime(str(data_list[j]),
                                                    '%Y-%m-%d %H:%M:%S')
                except:
                    d1 = datetime.datetime.strptime(str(data_list[j - 1]),
                                                    '%Y%m%d%H%M%S')
                    d2 = datetime.datetime.strptime(str(data_list[j]),
                                                    '%Y%m%d%H%M%S')
            temp = (d2 - d1).seconds
            if temp==0:
                temp=1
            final_ap.append((data_list_vin[j] - data_list_vin[j - 1]) / temp)
    final_ap.append(0)
    col_name = data.columns.tolist()
    col_name.insert(11, 'Ap')
    data['Ap'] = final_ap
    # jp
    data_list_ap = data['Ap'].values.flatten().tolist()
    if "Ap" in data_list_ap:
        data_list_ap.remove("Ap")
    final_jp = []
    for j in range(len(data_list)):
        if j == 0:
            continue
        else:
            try:
                d1 = datetime.datetime.strptime(str(data_list[j - 1]),
                                                '%Y/%m/%d %H:%M:%S')
                d2 = datetime.datetime.strptime(str(data_list[j]),
                                                '%Y/%m/%d %H:%M:%S')
            except:
                try:
                    d1 = datetime.datetime.strptime(str(data_list[j - 1]),
                                                    '%Y-%m-%d %H:%M:%S')
                    d2 = datetime.datetime.strptime(str(data_list[j]),
                                                    '%Y-%m-%d %H:%M:%S')
                except:
                    d1 = datetime.datetime.strptime(str(data_list[j - 1]),
                                                    '%Y%m%d%H%M%S')
                    d2 = datetime.datetime.strptime(str(data_list[j]),
                                                    '%Y%m%d%H%M%S')
            temp = (d2 - d1).seconds
            if temp==0:
                temp=1
            final_jp.append((data_list_ap[j] - data_list_ap[j - 1]) / temp)
    final_jp.append(0)

    col_name = data.columns.tolist()
    col_name.insert(12, 'Jp')
    data['Jp'] = final_jp
    # br
    final_br = []
    bearings = []
    for j in range(len(data_list_lon)):
        if j == 0:
            continue
        else:
            y = (sin(data_list_lon[j] -data_list_lon[j - 1])) * (cos(data_list_lat[j]))
            x = cos(data_list_lat[j - 1]) * sin(data_list_lat[j]) - sin(data_list_lat[j - 1]) \
            * cos(data_list_lat[j]) * cos(data_list_lon[j] -data_list_lon[j - 1])
            bearings.append(atan2(y, x))
    for k in range(len(bearings)):
        if k == 0:
            continue
        else:
            final_br.append(bearings[k] - bearings[k - 1])
    for ss in range(2):
        final_br.append(0)
    col_name = data.columns.tolist()
    col_name.insert(13, 'BR')
    data['BR'] = final_br
    # 删去最后三个的
    length = len(data)
    data = data.iloc[0:length - 3, :]
    # 速度变为m/s的
    data_list_lon = data['经度'].values.flatten().tolist()
    if "经度" in data_list_lon:
        data_list_lon.remove("经度")
    data_list_lat = data['纬度'].values.flatten().tolist()
    if "纬度" in data_list_lat:
        data_list_lat.remove("纬度")

    #TODO
    data_list_dir = data['方向'].values.flatten().tolist()
    if "方向" in data_list_dir:
        data_list_dir.remove("方向")
    #TODO

    data_list_vin = data['vindistance'].values.flatten().tolist()
    if "vindistance" in data_list_vin:
        data_list_vin.remove("vindistance")
    data_list_speed = data['速度'].values.flatten().tolist()
    if "速度" in data_list_speed:
        data_list_speed.remove("速度")
    data_list_height = data['高度'].values.flatten().tolist()
    if "高度" in data_list_height:
        data_list_height.remove("高度")
    data_list_ap = data['Ap'].values.flatten().tolist()
    if "Ap" in data_list_ap:
        data_list_ap.remove("Ap")
    data_list_jp = data['Jp'].values.flatten().tolist()
    if "Jp" in data_list_jp:
        data_list_jp.remove("Jp")
    data_list_br = data['BR'].values.flatten().tolist()
    if "BR" in data_list_br:
        data_list_br.remove("BR")
    data_list_time = data['时间'].values.flatten().tolist()
    if "时间" in data_list_time:
        data_list_time.remove("时间")
    data_list_tag = data['标记'].values.flatten().tolist()
    if "标记" in data_list_tag:
        data_list_tag.remove("标记")

    for jjj in range(len(data_list_speed)):
        data_list_speed[jjj] = data_list_speed[jjj] / 3.6
    x = np.array([
        data_list_speed, data_list_ap, data_list_jp, data_list_br,
        data_list_lon, data_list_lat, data_list_dir, data_list_vin,
         data_list_time, data_list_height, data_list_tag
    ])
    result = x
    data_result_speed = result[0]
    data_result_ap = result[1]
    data_result_jp = result[2]
    data_result_br = result[3]
    data_result_lon = result[4]
    data_result_lat = result[5]
    data_result_dir = result[6]  #TODO
    data_result_vin = result[7]
    data_result_time = result[8]
    data_result_height = result[9]
    data_result_tag = result[10]
    #重新计算后的特征，数量变多了
    dict_zip = {
        "time": data_result_time,
        "lon": data_result_lon,
        "lat": data_result_lat,
        "dir": data_result_dir,  # TODO
        "height": data_result_height,
        "vin": data_result_vin,
        "speed": data_result_speed,
        "ap": data_result_ap,
        "jp": data_result_jp,
        "br": data_result_br,
        "tag": data_result_tag
    }
    result_excel = pd.DataFrame(dict_zip)
    return result_excel