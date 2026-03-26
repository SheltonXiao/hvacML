# -*- coding:utf-8 -*-
'''
@File    :   schedule.py
@Time    :   2022/07/18 10:27:31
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
from chinese_calendar import is_holiday, is_workday
import numpy as np
import pandas as pd

class Schedule(object):
    def __init__(self,start,end):
        """
        start,end : pd.TimeStamp
        """
        self.start = start
        self.end = end

    def get_daily_schedule(self):
        """
        base on chinese calender
        """
        ind_w = pd.date_range(self.start,self.end,freq = "D")
        occu_w = np.array([is_workday(each) for each in ind_w])
        self.daily = pd.DataFrame(occu_w,index = ind_w)
        return self.daily

class EquipmentSchedule(Schedule):
    def get_daily_schedule(self,cooling_start,cooling_end):
        """
        cooling_start,cooling_end : "xx-xx" day string without year
        """
        occu_df = super().get_daily_schedule()
        ind_w = occu_df.index.tolist()
        occu_w = occu_df.iloc[:,0].values.tolist()
        occu_c = pd.DataFrame([False] * (len(ind_w)),index = ind_w)
        for eachyear in np.unique(np.array([each.year for each in ind_w])):
            try:
                occu_c.loc[pd.date_range(str(eachyear)+"-"+cooling_start,
                                         str(eachyear)+"-"+cooling_end,
                                         freq = "D")] = True
            except:
                new_sli = pd.date_range(str(eachyear)+"-"+cooling_start,
                                        str(eachyear)+"-"+cooling_end,
                                        freq = "D")
                occu_c.loc[new_sli & ind_w] = True
        occu_c = np.array(occu_c.iloc[:,0].values.tolist())
        occu = np.array(occu_w & occu_c)
        occu = occu.astype(np.int32)
        self.daily = pd.DataFrame(occu,index = ind_w)
        return self.daily



if __name__ == '__main__':
    start = pd.Timestamp('2006-01-01 00:00:00')
    end =pd.Timestamp('2008-01-01 00:00:00')
    sch = EquipmentSchedule(start,end)
    print(sch.get_daily_schedule("05-01","09-01"))
