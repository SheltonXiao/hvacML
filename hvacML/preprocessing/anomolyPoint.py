# -*- coding:utf-8 -*-
'''
@File    :   anomolyPoint.py
@Time    :   2022/06/28 15:30:01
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

from pyod.models.knn import KNN
from pyod.models.lof import LOF
from pyod.models.hbos import HBOS
import numpy as np

MODEL = {
    "KNN":KNN,
    "LOF":LOF,
    "HBOS":HBOS,
}

def isabnomaly_point(data, method = 'KNN', contamination = 0.1):
    """
    params
    data   : pd.DataFrame
             data that in need of cleaning
    method : string
             method name
    ——————
    return
    label  : np.array
             False normal
             True  abnormal

    """
    clf = MODEL[method](contamination = contamination)
    clf.fit(data)

    label = clf.labels_
    label = np.array(label,dtype = bool)
    return label


if __name__ == '__main__':
    pass
