# -*- coding:utf-8 -*-
'''
@File    :   data.py
@Time    :   2022/06/27 18:31:35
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
from hvacML.utils.schedule import EquipmentSchedule

class Data(object):
    def __init__(self,X,y,weight = None):
        self.X = X
        self.y = y
        if weight is not None:
            self.weight = weight

class LoadData(Data):
    def cal_cooling_sch(self,cooling_start,cooling_end):
        #generate weight matrix from timestamp
        start = self.X.index.tolist()[0]
        end = self.X.index.tolist()[-1]
        sch = EquipmentSchedule(start,end)
        self.weight = sch.get_daily_schedule(cooling_start,cooling_end)

if __name__ == '__main__':
    pass
