import numpy as np
import pandas as pd
from pathlib import Path
from glob import glob
import os
from decoders_yield_availability import (community_map, custom_map,
                                          level_map)

HERE = (Path(__file__).resolve().parent if "__file__" in globals()
        else Path.cwd())
SIMPLIFIED_REGIONS = (HERE / "decoders_data" / "histology_files"
                      / "simplified_regions.csv")

LASER_ONLY_ABB = [
'/dop_56/2023-09-30/001',
'/dop_56/2023-10-01/001',
'/dop_56/2023-10-02/001',
'/dop_56/2023-10-03/001',
'/dop_56/2023-10-05/001',
'/dop_57/2023-10-17/002',
'/dop_57/2023-10-19/002',
'/dop_57/2023-10-20/001',
'/dop_59/2023-10-23/003',
'/dop_59/2023-10-24/001',
'/dop_59/2023-10-25/001',
'/dop_59/2023-10-26/001',
'/dop_59/2023-10-28/001',
'/dop_59/2023-10-29/001',
'/dop_49/2022-06-27/003',
'/dop_49/2022-06-20/001',
'/dop_49/2022-06-19/001',
'/dop_49/2022-06-18/002',
'/dop_49/2022-06-17/001',
'/dop_49/2022-06-16/001',
'/dop_49/2022-06-15/001',
'/dop_49/2022-06-14/001',
'/dop_48/2022-06-28/001',
'/dop_48/2022-06-27/002',
'/dop_48/2022-06-20/001',
'/dop_48/2022-06-19/002',
'/dop_47/2022-06-10/002',
'/dop_47/2022-06-09/003',
'/dop_47/2022-06-06/001',
'/dop_47/2022-06-05/001',
'/dop_50/2022-09-18/001',
'/dop_50/2022-09-17/001',
'/dop_50/2022-09-16/003',
'/dop_50/2022-09-14/003',
'/dop_50/2022-09-13/001',
'/dop_50/2022-09-12/001',
'/dop_53/2022-10-07/001',
'/dop_53/2022-10-05/001',
'/dop_53/2022-10-04/001',
'/dop_53/2022-10-03/001',
'/dop_53/2022-10-02/001'
]


######## Classes
class probe:
    def __init__(self,path):
        self.path = path
        self.spike_times = np.load(path+'/spikes.times.npy')
        self.spike_clusters = np.load(path+'/spikes.clusters.npy')
        self.cluster_channels = np.load(path+'/clusters.channels.npy')
        self.channel_locations = np.load(path+'/channels.locations.npy', allow_pickle = True)
        self.channel_xyz = pd.read_json(path + '/channel_locations.json', orient='index').iloc[:-1,:3].to_numpy()/1000000
        self.cluster_xyz = np.zeros([len(self.cluster_channels),3])
        self.cluster_xyz[:] = np.nan
        self.cluster_xyz[~np.isnan(self.cluster_channels),:]=  self.channel_xyz[self.cluster_channels[~np.isnan(self.cluster_channels)].astype(int),:]
        self.channel_xyz  = np.load(path+'/channels.localCoordinates.npy')
        self.channel_hem = np.load(path+'/channels.hemisphere.npy')
        self.cluster_hem = np.zeros([len(self.cluster_channels)])
        self.cluster_hem[:] = np.nan
        self.cluster_hem[~np.isnan(self.cluster_channels)] = \
            self.channel_hem[self.cluster_channels[~np.isnan(self.cluster_channels)].astype(int)]
        self.cluster_locations = np.array(['nan']*len(self.cluster_channels), dtype='<U100')
        self.cluster_locations[~np.isnan(self.cluster_channels)] = self.channel_locations[self.cluster_channels[~np.isnan(self.cluster_channels)].astype(int)]
        metrics = pd.read_csv(path+'/clusters.metrics.csv')
        self.cluster_metrics = [None] * (metrics['cluster_id'].max()+1)
        for i in metrics.cluster_id.to_numpy():
            self.cluster_metrics[i] = metrics.loc[metrics['cluster_id']==i, 'group'].to_list()[0]
        self.cluster_selection = np.load(path+'/clusters_selection.npy')
        self.cluster_goodmuaselection = np.load(path+'/clusters_goodmua_selection.npy')
        try:
            self.cluster_id = pd.read_csv(path+'/clusters.metrics.csv')['cluster_id']
        except:
            self.cluster_id = pd.read_csv(path+'/clusters.metrics.csv')['id']           
        try:
            groups = pd.read_csv(SIMPLIFIED_REGIONS)
            groups = groups.iloc[:,1:3]
            groups = groups.set_index('original')
            group_dict = groups.to_dict()['group']
            self.cluster_group_locations = \
                pd.Series(self.cluster_locations).map(group_dict)
            self.channel_group_locations = \
                pd.Series(self.channel_locations).map(group_dict)
            self.cluster_com_locations = \
                pd.Series(self.cluster_locations).map(community_map)
            self.channel_com_locations = \
                pd.Series(self.channel_locations).map(community_map)
            self.cluster_custom_locations = \
                pd.Series(self.cluster_locations).map(custom_map)
            self.channel_custom_locations = \
                pd.Series(self.channel_locations).map(custom_map)
            self.cluster_level_locations = \
                pd.Series(self.cluster_locations).map(level_map)
            self.channel_level_locations = \
                pd.Series(self.channel_locations).map(level_map)
        except:
            print("Simplified locations not available")

class alf_ephys:
    def __init__(self, n_probes):
        self.probes = [None]*n_probes
    def __setitem__(self, probe_number, data):
        self.probes[probe_number] = data
    def __getitem__(self, probe_number):
        return self.probes[probe_number]

class alf:
    def __init__(self,path, ephys=False):
        self.choice  = -1*(np.load(path+'/alf/_ibl_trials.choice.npy'))
        self.outcome  = (np.load(path+'/alf/_ibl_trials.feedbackType.npy')>0)*1
        self.left_reward  = np.load(path+'/alf/_ibl_trials.left_reward.npy')
        self.right_reward  = np.load(path+'/alf/_ibl_trials.right_reward.npy')
        self.probabilityLeft  = np.load(path+'/alf/_ibl_trials.probabilityLeft.npy')
        self.opto_block = np.zeros(len(self.choice))
        self.goCue_trigger_times = np.load(path+'/alf/_ibl_trials.goCue_times.npy')
        self.stimOn_times = np.load(path+'/alf/_ibl_trials.stimOn_times.npy')
        self.response_times = np.load(path+'/alf/_ibl_trials.response_times.npy')
        self.feedback_times = np.load(path+'/alf/_ibl_trials.feedback_times.npy')
        self.start_time = np.load(path+'/alf/_ibl_trials.intervals.npy')[:,0]
        self.end_time = np.load(path+'/alf/_ibl_trials.intervals.npy')[:,1]
        self.first_move = np.load(path+'/alf/_ibl_trials.firstMovement_times.npy')
        if os.path.isfile(path+'/alf/QFS_median_QL.npy'):
            self.fQL = np.load(path+'/alf/QFS_median_QL.npy')
            self.fQR = np.load(path+'/alf/QFS_median_QR.npy')
            self.fV = np.load(path+'/alf/QFS_median_V.npy')
            self.seq_ac_propensity = np.load(path+'/alf/SeqAC_noawin_m_avchoice_median_pi_choice.npy')
            self.seq_ac_vchoice = np.load(path+'/alf/SeqAC_noawin_m_avchoice_median_V_choice.npy')
            self.seq_ac_pi_lick = np.load(path+'/alf/SeqAC_noawin_m_avchoice_median_pi_lick.npy')
            self.seq_ac_vcs = np.load(path+'/alf/SeqAC_noawin_m_avchoice_median_V_cs.npy')
            self.seq_ac_choice_prediction = np.load(path+'/alf/SeqAC_noawin_m_avchoice_median_choice_prediction.npy')
            self.seq_ac_lick_prediction = np.load(path+'/alf/SeqAC_noawin_m_avchoice_median_lick_prediction.npy')
            self.fQLstay  = np.load(path+'/alf/QFS_median_QLstay.npy')
            self.fQRstay  = np.load(path+'/alf/QFS_median_QRstay.npy')
            self.fQLreward  = np.load(path+'/alf/QFS_median_QLreward.npy')
            self.fQRreward  = np.load(path+'/alf/QFS_median_QRreward.npy')
            self.fchoice_prediction  = np.load(path+'/alf/QFS_median_choice_prediction.npy')
            self.V =  np.load(path+'/alf/QFS_median_V.npy') # redundtant, it is the same as fV
            p_right = np.where(self.choice==-1, 1-self.fchoice_prediction, self.fchoice_prediction)
            self.wEQ = p_right*self.fQR + (1-p_right)*self.fQL
            self.unEQ = self.fQR + self.fQL
        if os.path.isfile(path+'/alf/REINFORCE_median_reward.npy'):
            self.propensity = np.load(path+'/alf/REINFORCE_median_reward.npy')
            self.reinforce_choice_prediction  = np.load(path+'/alf/REINFORCE_median_choice_prediction.npy')

        if ephys==True: # Clunky section to be streamlined
            probe_paths = sorted(glob(path +'/alf/*[0-9]*/'))
            self.probe = alf_ephys(len(probe_paths))
            for p, p_path in enumerate(probe_paths):
                if Path(p_path+'/pykilosort').is_dir():
                    p_path=p_path+'/pykilosort'
                self.probe[p] = probe(p_path)

    def to_df(self):
        dl = len(self.choice)
        ses_dict = self.__dict__
        include_var = []
        for i in np.arange(len(ses_dict)):
            if len(list(ses_dict.values())[i])==dl:
                include_var.append(list(ses_dict)[i])
        df = pd.DataFrame()
        for var in include_var:
            df[var] = ses_dict[var]     
        return df
