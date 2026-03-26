# -*- coding:utf-8 -*-
'''
@File    :   load.py
@Time    :   2022/05/30 09:34:01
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
import matplotlib.pyplot as plt

from datetime import datetime
import pytz

import eemeter
#from hvacML.utils.metric import regressionMetric
from hvacML.trainer.basetrainer import BaseTrainer

class LoadTrainer(BaseTrainer):
    def __init__(self,metric_type = ["cvrmse","rmse","mae","mape","r2","msle"],
                 timezone = "UTC"):
        super().__init__(metric_type)
        self.timezone = timezone

    def create_model(self,weather,df,occu):
        self.cls,self._matrix = create_baselinemodel(weather,df,occu,self.timezone)

    def predict(self,weather,y_test,occu, plot = False):
        y_pred = self._predict(weather)
        y_test,y_pred = cal_prediction_accuracy_data(y_test,y_pred,occu)
        if plot:
            plot_result(y_test,y_pred,weather)
        accu = super()._cal_accuracy(y_test,y_pred)
        symbol = super()._judge_symbol(y_test,y_pred)
        return accu,symbol

    def _predict(self,weather):
        return predict_baselinemodel(self.cls, weather, self.timezone)
    
    def get_cdd(self, weather = None, df = None, occu = None,cdd = 26):
        # need data if not create model
        cdd = int(np.floor(9 * cdd/5 + 32))
        try:
            return self._matrix["cdd_"+str(cdd)].sum()
        except:
            self._matrix = create_matrix(weather,df,occu,self.timezone)
            return self._matrix["cdd_"+str(cdd)].sum()
    


def create_baselinemodel(weather,df,occu,timezone = "UTC"):
    """
    params
    weather: pd.DataFrame
             weather data freq in "H" or sub-hour
    df     : pd.DataFrame
             energy data freq in "H" or sub-hour
    occu   : pd.DataFrame
             occupancy data freq in "H" or sub-hour
    ——————
    return
    model  : eemeter.model
    baseline_design_matrix  : eemeter.designmatrix
    """
    baseline_design_matrix = create_matrix(weather,df,occu,timezone)
    
    baseline_model = eemeter.fit_caltrack_usage_per_day_model(baseline_design_matrix,fit_cdd_hdd = True,weights_col = "weight")
    
    model = baseline_model.model
    
    return model,baseline_design_matrix

def create_matrix(weather,df,occu,timezone = "UTC"):
    """
    params
    weather: pd.DataFrame
             weather data freq in "H" or sub-hour
    df     : pd.DataFrame
             energy data freq in "H" or sub-hour
    occu   : pd.DataFrame
             occupancy data freq in "H" or sub-hour
    ——————
    return
    baseline_design_matrix  : eemeter.designmatrix

    """
    start = weather.index.tolist()[0]
    end = weather.index.tolist()[-1]
    
    dt = pd.date_range(start,end,freq="H",tz="UTC",name="start").tz_convert(timezone)
    building_data = df.sort_index().truncate(before=start,after=end).resample("H").sum()
    building_data.index = dt
    
    weight = occu.sort_index().truncate(before=start,after=end).resample("D").sum().tz_localize(timezone)
    weight = weight>0
    weight = weight.astype(np.int)
    
    y1,m1,d1 = start.year,start.month,start.day
    y2,m2,d2 = end.year,end.month,end.day
    
    baseline_start_date = datetime(y1,m1,d1, tzinfo=pytz.UTC)
    baseline_end_date = datetime(y2,m2,d2, tzinfo=pytz.UTC)
    baseline_meter_data,warnings = eemeter.get_baseline_data(building_data, 
                                                             start=baseline_start_date,
                                                             end=baseline_end_date,
                                                             max_days=None)
    
    outdoor_temp = weather.iloc[:,[0]].resample("H").mean().tz_localize(timezone)#.ffill().resample("H").mean().tz_localize(timezone)
    outdoor_temp2 = outdoor_temp.iloc[:,0]
    outdoor_temp2 = 9 * outdoor_temp2/5 + 32
    outdoor_temp2.name = "Temperature"
    
    baseline_meter_data2 = baseline_meter_data.resample("D").sum()
    baseline_meter_data2.columns = ["value"]
    
    baseline_design_matrix = eemeter.create_caltrack_daily_design_matrix(baseline_meter_data2,outdoor_temp2)
    baseline_design_matrix["weight"] = weight
    
    return baseline_design_matrix
    

def predict_baselinemodel(model, weather, timezone = "UTC"):
    """
    params
    model  : eemeter.model
    weather: pd.DataFrame
             weather data freq in "H" or sub-hour
    ——————
    return
    df     : pd.DataFrame
             prediction energy data, freq in "D"

    """
    outdoor_temp = weather.iloc[:,[0]].resample("H").mean().tz_localize(timezone)#.ffill().resample("H").mean().tz_localize(timezone)
    outdoor_temp2 = outdoor_temp.iloc[:,0]
    outdoor_temp2 = 9 * outdoor_temp2/5 + 32
    outdoor_temp2.name = "Temperature"
    temp = outdoor_temp2.resample("D").mean()

    predict = eemeter.caltrack_usage_per_day_predict(model.model_type,model_params = model.model_params,
                                                     prediction_index = temp.index,
                                                     temperature_data = outdoor_temp2,
                                                     degree_day_method = "daily",
                                                     with_disaggregated = True)
    
    df = predict.result[["predicted_usage"]]
    df.columns = ["value"]
    df = df.ffill().resample("D").sum().tz_localize(None)

    return df

def cal_prediction_accuracy_data(target,pred,occu):
                                  #metric_type = ["cvrmse","rmse","mae","mape","r2","msle"]):
    """
    params
    target : pd.DataFrame
             energy data
    pred   : pd.DataFrame
             prediction energy data, freq in "D"
    occu   : pd.DataFrame
             occupancy data
    #metric_type: list
    #         use metric, chose from ["cvrmse","rmse","mae","mape","r2","msle"]
    ——————
    return
    target : pd.DataFrame
             energy data, freq in "D", choice by occu
    pred   : pd.DataFrame
             prediction energy data, freq in "D", choice by occu

    """
    start = occu.index.tolist()[0]
    end = occu.index.tolist()[-1]

    #me = regressionMetric(metric_type)

    weight = occu.sort_index().truncate(before=start,after=end).resample("D").sum()
    weight = weight>0
    weight.columns = ["value"]

    target = target.resample("D").sum()
    target.columns = ["value"]

    #pred = pred.ffill().resample("D").sum().tz_localize(None)
    #pred.columns = weight.columns

    #result = me.calculate(target[weight].dropna(),pred[weight].dropna())
    #symbol = __judge_symbol(target[weight].dropna(),pred[weight].dropna())

    return target[weight].dropna(),pred[weight].dropna()

def plot_result(y_test,y_pred,weather):
    df_m = pd.concat([y_test,y_pred],axis = 1).fillna(0)
    df_m.columns = ["true value","predict value"]
    df_m.plot(figsize=(15,5))

    weather = weather.resample("D").mean()

    plt.figure(figsize=(6,6))
    plt.scatter(weather.loc[y_test.index], y_test, label = "true value")
    plt.scatter(weather.loc[y_test.index], y_pred, label = "predict value")


if __name__ == '__main__':
    pass
