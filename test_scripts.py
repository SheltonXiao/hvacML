# -*- coding:utf-8 -*-
'''
@File    :   test_scripts.py
@Time    :   2022/05/30 16:32:47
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
import numpy as np 
import os

from hvacML.trainer.load import LoadTrainer
from hvacML.trainer.cop import COPTrainer

from scripts.dataProcessor import result_combine
from example.dataGenerator import load_data,cop_data

if __name__ == '__main__':
    testType = ["cop","load"]
    if "load" in testType:
        # Import example data via example.dataGenerator
        # The example data has been standardized into hvacML.utils.data format, separated into train and test sets
        train,test = load_data()
        
        # Specify metric
        metric = ["cvrmse"]
        # Initialize LoadTrainer for load data
        model = LoadTrainer(metric)
        # Call the create_model method of LoadTrainer to build and train the model
        model.create_model(train.X,train.y,train.weight)
        
        # Predict on both test and train data using the built model
        # Return the evaluated metric value (re) and the prediction deviation (sym) (+1 for over-prediction, -1 for under-prediction)
        re,sym = model.predict(test.X,test.y,test.weight,plot=True)
        rer,symr = model.predict(train.X,train.y,train.weight,plot=True) # Prediction on train data is merely for reference
        
        # The following code aggregates re and sym
        result = result_combine(re,sym)
        result_raw = result_combine(rer,symr)

        
    if "cop" in testType:
        # Import example data via example.dataGenerator
        # The example data has been standardized into hvacML.utils.data format, separated into train and test sets
        train,test = cop_data()

        # Specify metric
        metric = ["cvrmse"]
        # Initialize COPTrainer for COP data
        model = COPTrainer(metric)
        # Call the create_model method of COPTrainer to build and train the model
        model.create_model(train.X,train.y)
        
        # Predict on both test and train data using the built model
        # Return the evaluated metric value (re) and the prediction deviation (sym) (+1 for over-prediction, -1 for under-prediction)
        re,sym = model.predict(test.X,test.y)
        rer,symr = model.predict(train.X,train.y) # Prediction on train data is merely for reference
        
        # The following code aggregates re and sym
        result = result_combine(re,sym)
        result_raw = result_combine(rer,symr)
        
    print("end")