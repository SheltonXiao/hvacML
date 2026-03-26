# -*- coding:utf-8 -*-
'''
@File    :   anomolyGroup.py
@Time    :   2022/06/28 15:58:54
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

def isabnomaly_group_delta(data, col_name = None, 
                           use_name = True,
                           col_index = None, 
                           delta = 2, greater = True):
    """
    params
    data    : pd.DataFrame
              data that in need of cleaning
    col_name: list of two items
              columns name, used when use_name is True
    use_name: bool
              True for use col_name, False for use col_index
    col_index:list of two items
              columns index, used when use_name is False
    delta   : float
              limit of value
    greater : bool
              True for upper limit, False for lower limit
    ——————
    return
    label  : np.array
             False normal
             True  abnormal

    """
    if use_name:
        col1 = data.loc[:,col_name[0]]
        col2 = data.loc[:,col_name[1]]
    else:
        col1 = data.iloc[:,col_index[0]]
        col2 = data.iloc[:,col_index[1]]
    label = np.abs(col1 - col2)
    if greater:
        label = np.array(label > delta)
    else:
        label = np.array(label < delta)
    return label

def isabnomaly_group_biodelta(data, col_name = None, 
                              use_name = True,
                              col_index = None, 
                              upperdelta = 10, lowerdelta = 2):
    """
    params
    data    : pd.DataFrame
              data that in need of cleaning
    col_name: list of two items
              columns name, used when use_name is True
    use_name: bool
              True for use col_name, False for use col_index
    col_index:list of two items
              columns index, used when use_name is False
    upperdelta: float
              upper limit of value
    lowerdelta: bool
              lower limit of value
    ——————
    return
    label  : np.array
             False normal
             True  abnormal

    """
    label1 = isabnomaly_group_delta(data, col_name = col_name, 
                                    use_name = use_name,
                                    col_index = col_index, 
                                    delta = upperdelta, greater = True)
    label2 = isabnomaly_group_delta(data, col_name = col_name, 
                                    use_name = use_name,
                                    col_index = col_index, 
                                    delta = lowerdelta, greater = False)
    label = label1 | label2
    return label

if __name__ == '__main__':
    pass
