# -*- coding:utf-8 -*-
'''
@File    :   basemodel
@Time    :   2022/06/23 11:09:33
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
import optuna
import lightgbm as lgb
from sklearn.model_selection import train_test_split

from hvacML.utils.metric import regressionMetric

def _create_LGBMmodel(trial):
    num_leaves = trial.suggest_int('num_leaves', 10, 30)#2,20,50
    max_depth = trial.suggest_int('max_depth', 5, 15)#2,20
    learning_rate = trial.suggest_uniform('learning_rate', 0.0001, 0.99)
    min_child_samples = trial.suggest_int('min_child_samples', 2, 30)#2,100,80
    bagging_freq = trial.suggest_int('bagging_freq', 1, 7)#7
    bagging_fraction = trial.suggest_uniform('bagging_fraction', 0.5, 1.0)#0.0001,10 0.4
    feature_fraction = trial.suggest_uniform('feature_fraction', 0.8, 1.0)#0.0001,10 0.5
    reg_alpha = 0
    reg_lambda = 10
        
    model = lgb.LGBMRegressor(
            num_leaves=num_leaves,
            n_estimators=50,#n_estimators,
            learning_rate=learning_rate,#0.1,#learning_rate,
            max_depth=max_depth, 
            min_child_samples=min_child_samples, 
            bagging_freq=bagging_freq,
            bagging_fraction=bagging_fraction,
            feature_fraction=feature_fraction,
            reg_alpha = reg_alpha,
            reg_lambda = reg_lambda,
            metric='rmse',
            random_state=233)
    return model

class baselinemodel(object):
    """
    usage:
    set_data->fit->predict
    """
    MODEL_D = {
        "lgbm":_create_LGBMmodel
    }
    MODEL = {
        "lgbm":lgb.LGBMRegressor
    }

    def __init__(self,model_type = "lgbm",n_trials = 80):
        self.n_trials = n_trials
        self.modelType = model_type
        self.study = optuna.create_study(direction='minimize')

    def set_data(self,X,y):
        self.X = X
        self.y = y
        X_tr,X_val,y_tr,y_val = train_test_split(X, y, train_size = 0.8, 
                                                random_state = 233)
        self.X_tr = X_tr
        self.X_val = X_val
        self.y_tr = y_tr
        self.y_val = y_val

    def fit(self):
        self.study.optimize(self._objective, n_trials=self.n_trials)
        params = self.study.best_params

        params['metric'] = 'rmse'
        self.params = params

        self.get_model()

    def get_model(self):
        cls = self.MODEL[self.modelType](**self.params)
        cls.fit(self.X,self.y)
        self.model = cls

    def predict(self,X):
        return self.model.predict(X)
    
    def _objective(self,trial):
        model = self.MODEL_D[self.modelType](trial)
        model.fit(self.X_tr, self.y_tr)
        y_pred = model.predict(self.X_val)
        me = regressionMetric("cvrmse")
        cvrmse = me.calculate(self.y_val,y_pred)
        return cvrmse["cvrmse"]


if __name__ == '__main__':
    pass
