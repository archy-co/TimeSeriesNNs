import pandas as pd
import wandb
import lightgbm as lgb

class LightGBMModel:
    def __init__(self, params=None, use_wandb=False):
        default_params = {
            "objective": "regression",
            "metric": "rmse",
            "verbosity": -1,
            "boosting_type": "gbdt",
            "n_estimators": 300,
            "learning_rate": 0.05,         # Increased from your 0.01
            "num_leaves": 31,              # Reduced from your 64
            "max_depth": 5,                # Reduced from your 6
            "min_data_in_leaf": 50,        # Added to prevent overfitting
            "min_gain_to_split": 0.1,      # Added minimum gain threshold
            "feature_fraction": 0.8,       # Feature bagging
            "bagging_fraction": 0.8,       # Data bagging
            "bagging_freq": 5,             # Bagging frequency
            "lambda_l1": 0.1,              # L1 regularization
            "lambda_l2": 0.1,              # L2 regularization
            "random_state": 42,
            "force_col_wise": True,        # Better for many features
        }

        if params:
            default_params.update(params)

        self.params = default_params
        self.model = lgb.LGBMRegressor(**self.params)
        self.use_wandb = use_wandb

    def fit(self, X_train, y_train, X_val=None, y_val=None, early_stopping_rounds=50):
        if self.use_wandb:
            wandb.init(project="price-prediction", config=self.params)
            
        if X_val is not None and y_val is not None:
            def wandb_callback(env):
                if self.use_wandb:
                    for i, record in enumerate(env.evaluation_result_list):
                        name, dataset, value, _ = record
                        wandb.log({f"{dataset}_{name}": value}, step=env.iteration)
            
            callbacks = []
            if self.use_wandb:
                callbacks.append(wandb_callback)
            
            self.model.fit(
                X_train, y_train,
                eval_set=[(X_train, y_train), (X_val, y_val)],
                eval_names=['train', 'valid'],
                eval_metric=self.params['metric'],
                callbacks=callbacks if callbacks else None
            )
        else:
            val_size = min(int(len(X_train) * 0.15), 1000)
            if val_size > 50:
                X_val_auto = X_train.iloc[-val_size:]
                y_val_auto = y_train[-val_size:]
                X_train_auto = X_train.iloc[:-val_size]
                y_train_auto = y_train[:-val_size]
                
                def wandb_callback(env):
                    if self.use_wandb:
                        for i, record in enumerate(env.evaluation_result_list):
                            name, dataset, value, _ = record
                            wandb.log({f"{dataset}_{name}": value}, step=env.iteration)
                
                callbacks = []
                if self.use_wandb:
                    callbacks.append(wandb_callback)
                
                self.model.fit(
                    X_train_auto, y_train_auto,
                    eval_set=[(X_train_auto, y_train_auto), (X_val_auto, y_val_auto)],
                    eval_names=['train', 'valid'],
                    eval_metric=self.params['metric'],
                    callbacks=callbacks if callbacks else None
                )
            else:
                self.model.fit(X_train, y_train)

        if self.use_wandb and hasattr(X_train, 'columns'):
            if self.use_wandb:
                wandb.log({"feature_importance": wandb.plot.bar(
                    wandb.Table(
                        data=[[f, v] for f, v in zip(X_train.columns, self.model.feature_importances_)],
                        columns=["feature", "importance"]
                    ),
                    "feature",
                    "importance"
                )})
    
    def predict(self, X):
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """For classification tasks"""
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X)
        else:
            raise AttributeError("Model does not support probability prediction. Use classification objective.")
    
    def get_feature_importance(self, importance_type='gain'):
        """Get feature importance with different types"""
        if importance_type == 'gain':
            return self.model.feature_importances_
        else:
            return self.model.booster_.feature_importance(importance_type=importance_type)
    
    def get_feature_importance_df(self, feature_names=None, importance_type='gain', top_n=None):
        importance = self.get_feature_importance(importance_type)
        
        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(len(importance))]
        
        df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        if top_n:
            df = df.head(top_n)
            
        return df
    
    def save_model(self, filepath):
        self.model.booster_.save_model(filepath)
    
    def load_model(self, filepath):
        self.model = lgb.Booster(model_file=filepath)
    
    def get_params(self):
        return self.params
    
    def set_params(self, **params):
        self.params.update(params)
        self.model = lgb.LGBMRegressor(**self.params)
