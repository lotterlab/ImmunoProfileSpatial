# functions for evaluating mIP graph models
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import seaborn as sns

from lifelines import KaplanMeierFitter, CoxPHFitter
from scipy import stats
from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay


def plot_training_progress(training_progress_df, results_root, metric="AUROC"):
    plt.subplots(1,2,figsize=(10,4))
    plt.subplot(1,2,1)
    sns.lineplot(data=training_progress_df[['train_AUROC','val_AUROC']])
    plt.ylabel(metric)
    plt.xlabel('evaluation n')
    plt.subplot(1,2,2)
    sns.lineplot(data=training_progress_df['graph_loss_train'])
    plt.xlabel('evaluation n')
    plt.savefig(os.path.join(results_root,'training_progress.png'), dpi=300)
    plt.show()
    plt.close()


def comb_case_pred(pred_df):
    """Aggregate ROI-level predictions up to case (sample) level by mean."""
    case_ids = np.unique(pred_df['case_id'])
    pred_dict = dict()
    for case_id in case_ids:
        temp_df = pred_df.loc[pred_df['case_id'] == case_id]
        temp_preds = temp_df['pred'].to_numpy()
        time = np.unique(temp_df.time_days.to_numpy())[0]
        event = np.unique(temp_df.event.to_numpy())[0]
        survival = np.unique(temp_df['2y_survival'].to_numpy())[0]
        temp_cd8 = temp_df['cd8_density'].to_numpy()
        pred_dict[case_id] = [np.mean(temp_preds), time, event, survival, np.mean(temp_cd8)]

    case_pred_df = pd.DataFrame.from_dict(
        pred_dict, orient='index',
        columns=['mean_pred', 'time_days', 'event', 'survival_bin', 'cd8']
    )
    case_pred_df = case_pred_df.reset_index()
    case_pred_df.columns = ['case_id', 'mean_pred', 'time_days', 'event', 'survival_bin', 'cd8']
    return case_pred_df


def test_KM(idx_list, df):
    """Cox p-value testing separation between KM groups."""
    df_list = list()
    for i in range(len(idx_list)):
        idx = idx_list[i]
        temp_df = df.loc[idx, ['event', 'time_days']]
        temp_df['group'] = [i for k in range(temp_df.shape[0])]
        df_list.append(temp_df)
    df2 = pd.concat(df_list)
    coxph = CoxPHFitter()
    coxph.fit(df2, duration_col='time_days', event_col='event')
    return coxph.summary.p


def KM_curve(case_pred_df, save_dir=None):
    idx = (case_pred_df['time_days'] >= 0)
    m = np.median(case_pred_df.loc[idx, 'mean_pred'])
    high_idx = idx & (case_pred_df['mean_pred'] >= m)
    low_idx = idx & (case_pred_df['mean_pred'] < m)

    kmf = KaplanMeierFitter()
    kmf.fit((case_pred_df.loc[high_idx, 'time_days'].values/365),
            case_pred_df.loc[high_idx, 'event'].values.astype(bool))
    kmf.plot(show_censors=True, ci_alpha=0.05, ci_show=True, label='high')

    kmf = KaplanMeierFitter()
    kmf.fit((case_pred_df.loc[low_idx, 'time_days'].values/365),
            case_pred_df.loc[low_idx, 'event'].values.astype(bool))
    kmf.plot(show_censors=True, ci_alpha=0.05, ci_show=True, label='low')

    plt.xlabel('Time')
    plt.ylabel('Survival Probability')
    plt.title('Kaplan-Meier Curve')
    p_val = test_KM([low_idx, high_idx], case_pred_df)
    print(p_val)
    if save_dir is not None:
        plt.savefig(os.path.join(save_dir, 'KM_curve.png'))
    plt.show()
    plt.close()