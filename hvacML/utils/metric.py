# -*- coding:utf-8 -*-
'''
@File    :   metric
@Time    :   2022/05/30 14:10:20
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

import numpy as np
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
from sklearn.metrics import mean_squared_log_error

def cv_rmse(y_target,y_pred):
    y_target = np.array(y_target)
    y_pred = np.array(y_pred)
    rmse = np.sqrt(mean_squared_error(y_target,y_pred))
    cvrmse = rmse/(np.mean(y_target)+1e-6)
    return cvrmse

def mape(y_target,y_pred):
    y_target = np.array(y_target)
    y_pred = np.array(y_pred)
    mape = np.mean(np.abs((y_target-y_pred)/(y_pred+1e-6))) * 100
    return mape

METRIC_DICT = {
    "cvrmse":cv_rmse,
    "rmse":mean_squared_error,
    "mae":mean_absolute_error,
    "mape":mape,
    "r2":r2_score,
    "msle":mean_squared_log_error,
}

class regressionMetric(object):
    def __init__(self,metricType):
        metricType = [metricType] if type(metricType) != list else metricType
        self.metricType = metricType
    
    def calculate(self,y_target,y_pred):
        result = dict()
        for each in self.metricType:
            result[each] = METRIC_DICT[each](y_target,y_pred)
        return result

if __name__ == '__main__':
    y1 = np.array([0.8,0.9,1.0,1.1,1.2,1.3,1.2,1.1])
    y2 = np.ones(8)
    me = regressionMetric(["cvrmse","rmse","mae","mape","r2","msle"])
    re = me.calculate(y2,y1)
    re2 = me.calculate(y2,y2)
    print(re)
