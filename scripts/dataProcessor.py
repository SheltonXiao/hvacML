# -*- coding:utf-8 -*-
'''
@File    :   data_processor.py
@Time    :   2022/07/14 12:46:15
@Author  :   SheltonXiao
@Version :   1.0
@Contact :   pi620903@163.com
@Desc    :   None
@License :

    (c) Copyright 2022 SheltonXiao

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or(at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY;without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.See the
    GNU General Public License
    for more details.

    You should have received a copy of the GNU General Public License
    along with this program.If not, see < https: //www.gnu.org/licenses/>.
'''

# here put the import lib
import pandas as pd
from hvacML.preprocessing.anomolyGroup import isabnomaly_group_biodelta
from hvacML.preprocessing.anomolyPoint import isabnomaly_point

def cop_preprocessing(data,col):
    ind1 = isabnomaly_point(data.y, method = 'KNN')
    ind2 = isabnomaly_group_biodelta(data.X, col_name = col, use_name = True,
                                     upperdelta = 10, lowerdelta = 2)
    ind = ind1 | ind2
    ind = ~ind
    data.X = data.X[ind]
    data.y = data.y[ind]
    return data

def load_preprocessing(data):
    ind = isabnomaly_point(pd.concat([data.X,data.y/data.X],axis=1), method = 'HBOS', contamination = 0.2)
    ind = ~ind
    data.X = data.X[ind]
    data.y = data.y[ind]
    try:
        data.weight = data.weight[ind]
    except:
        pass
    return data

def result_combine(re,sym):
    result = dict()
    for eachkey in re.keys():
        result[eachkey] = re[eachkey] * sym
    return result

if __name__ == '__main__':
    pass
