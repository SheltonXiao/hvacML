# -*- coding:utf-8 -*-
'''
@File    :   pipeline.py
@Time    :   2022/06/27 15:44:45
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

from hvacML.utils.metric import regressionMetric

class BaseTrainer(object):
    def __init__(self,metric_type = ["cvrmse","rmse","mae","mape","r2","msle"]):
        self.metric_type = metric_type
    
    def create_model(self):
        self.cls = None
        ...
        pass

    def predict(self,X_test,y_test):
        y_pred = self._predict(X_test)
        accu = self._cal_accuracy(y_test,y_pred)
        symbol = self._judge_symbol(y_test,y_pred)
        return accu,symbol

    def _predict(self,X_test):
        return self.cls.predict(X_test)

    def _cal_accuracy(self,y_test,y_pred):
        self.me = regressionMetric(self.metric_type)
        result = self.me.calculate(y_test,y_pred)
        return result

    def _judge_symbol(self,target,pred):
        tar_mean = np.mean(target)
        pred_mean = np.mean(pred)
        try:
            tar_mean = tar_mean[0]
        except:
            pass
        try:
            pred_mean = pred_mean[0]
        except:
            pass
        if tar_mean > pred_mean:
            return -1
        else:
            return 1
