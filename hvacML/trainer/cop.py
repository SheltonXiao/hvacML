# -*- coding:utf-8 -*-
'''
@File    :   cop
@Time    :   2022/06/27 11:25:51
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

from hvacML.trainer.basemodel import baselinemodel
from hvacML.utils.metric import regressionMetric
from hvacML.trainer.basetrainer import BaseTrainer

class COPTrainer(BaseTrainer):
    def __init__(self,metric_type = ["cvrmse","rmse","mae","mape","r2","msle"]):
        self.metric_type = metric_type

    def create_model(self,X,y):
        self.cls = baselinemodel(model_type = "lgbm",n_trials = 80)
        self.cls.set_data(X,y)
        self.cls.fit()


if __name__ == '__main__':
    pass
