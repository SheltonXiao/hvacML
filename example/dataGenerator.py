# -*- coding:utf-8 -*-
'''
@File    :   data_generator.py
@Time    :   2022/07/14 10:39:57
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
from hvacML.utils.data import LoadData,Data
from scripts.dataProcessor import cop_preprocessing,load_preprocessing

def load_data(cooling_start="05-01",cooling_end="09-01"):
    # read data
    # Read training data
    df_raw = pd.read_csv("data//meterdata.csv",index_col = 0,parse_dates = True).resample("D").sum()
    weather_raw = pd.read_csv("data//weather.csv",index_col = 0,parse_dates = True).resample("D").mean()
    # Process and align load and weather data
    start = df_raw.index.tolist()[0]
    end = df_raw.index.tolist()[-1]

    for source in range(len(df_raw.columns.tolist())):
        new_start = start + pd.Timedelta(days=365*source)
        new_end = end + pd.Timedelta(days=365*source)
        newind = pd.date_range(new_start,new_end,freq = "D")
        df_sli = df_raw.iloc[:,[source]]
        df_sli.columns = ["value"]
        df_sli.index = newind
        weather_sli = weather_raw.iloc[:,[source]]
        weather_sli.columns = ["value"]
        weather_sli.index = newind
        try:
            df = pd.concat([df,df_sli],axis = 0)
            weather = pd.concat([weather,weather_sli],axis = 0)
        except:
            df = df_sli
            weather = weather_sli

    # create data structure
    # Weather data as X, load data as y, call to create hvacML.utils.data
    train = LoadData(weather,df)
    # Calculate schedule
    train.cal_cooling_sch(cooling_start,cooling_end)
    # Clean outliers to facilitate training
    train = load_preprocessing(train)

    # Read test data
    df_test = pd.read_csv("data//meterdata_new.csv",index_col = 0,parse_dates = True)
    weather_test = pd.read_csv("data//weather_new.csv",index_col = 0,parse_dates = True)
    # Weather data as X, load data as y, call to create hvacML.utils.data
    test = LoadData(weather_test,df_test)
    # Calculate schedule
    test.cal_cooling_sch(cooling_start,cooling_end)
    return train,test

def cop_data():
    # read data
    # Read training data
    X = pd.read_csv("data/chiller_test_Xraw.csv",index_col = 0,parse_dates = True).dropna()
    y = pd.read_csv("data/chiller_test_yraw.csv",index_col = 0,parse_dates = True).dropna()
    X = X.loc[y.index]

    # Read test data
    X_test = pd.read_csv("data/chiller_test_Xraw2020.csv",index_col = 0,parse_dates = True).dropna()
    y_test = pd.read_csv("data/chiller_test_yraw2020.csv",index_col = 0,parse_dates = True).dropna()
    X_test = X_test.loc[y_test.index]

    # create data structure
    # Create hvacML.utils.data
    train = Data(X,y)
    test = Data(X_test,y_test)
    
    # preprocessing:data cleaning
    col = ["temp_sup_chi_1","temp_ret_chi_1"] # Specify column names for combinatorial cleaning
    train = cop_preprocessing(train,col)
    test = cop_preprocessing(test,col)
    return train,test


if __name__ == '__main__':
    pass
