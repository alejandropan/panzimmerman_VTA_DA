"""
Behavioural model code shared by the figure and pipeline scripts.

Data
    load_data_sessions_stan, load_data_reduced   mouse sessions
    make_stan_data_reduced                       sessions -> Stan data arrays
    stan_data_to_df_reduced                      Stan data arrays -> trial table
    load_sim_data_reduced                        Stan data arrays for simulated sessions

Forward passes with fitted parameters (one per model)
    1 QFS                     q_learning_model_reduced_stay_forgetting
    2 QFS RPE laser           q_learning_model_reduced_stay_forgetting_RPE_laser
    3 QFS variable alpha      q_learning_model_reduced_stay_forgetting_variable_alpha
    4 REINFORCE               reinforce_model_reduced_new
    5 Actor-critic            actor_critic
    6 Sequential actor-critic sequential_actor_critic_forward

Simulation
    Model 1: simulate_q_learning_w_forgetting (Fig. 1).
    Models 1, 4, 5: simulators used for parameter recovery and the confusion
        matrix live in data/stan_fits/recovery_models/<model>_recovery/.
    Model 6 (conditioned reinforcer): figure6_data.simulate_seqac and
        figure6_data.simulate_session (manipulations);
        extended_data_figure11.forward_pass replays it over simulated choices.
    Models 2 and 3 are not simulated (model comparison only).

Helpers
    inv_logit
"""
# Import packages
import numpy as np
import seaborn as sns
import pandas as pd
from pathlib import Path
from matplotlib import pyplot as plt
from session_maker import TrialParamHandler   
# Common Functions

def inv_logit(arr):
    '''Elementwise inverse logit (logistic) function.'''
    return 1.0 / (1.0 + np.exp(-arr))


 
def load_data_sessions_stan(sessions, ROOT_FOLDER, trial_start=0, trial_end=None,
                            consumed=False, REEXTRACT=False, expect_sessions=None):

    root = Path(ROOT_FOLDER)
 
    # The same normalisation `load_data_reduced`'s `sessions=` branch applies,
    # repeated here only so the paths can be checked and named before the load
    # starts. The list handed on is the normalised one, which that branch
    # accepts unchanged.
    relative = [str(s).replace('\\', '/').strip('/') for s in sessions]
 
    duplicates = sorted({p for p in relative if relative.count(p) > 1})
    if duplicates:
        raise ValueError(
            f"{len(duplicates)} session(s) listed more than once: "
            + ", ".join(duplicates))
 
    missing = [p for p in relative if not (root / p).is_dir()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} of {len(relative)} sessions are not under {root}:\n  "
            + "\n  ".join(missing)
            + "\n(load_data_reduced skips missing sessions silently, which "
              "would return a grid with the wrong number of slots.)")
 
    psy = load_data_reduced(ROOT_FOLDER=str(root), sessions=relative,
                            trial_start=trial_start, trial_end=trial_end,
                            consumed=consumed, REEXTRACT=REEXTRACT)
 
    loaded = psy.groupby(['mouse', 'date', 'ses']).ngroups
    wanted = len(relative) if expect_sessions is None else expect_sessions
    if loaded != wanted:
        raise ValueError(
            f"asked for {wanted} sessions, got {loaded}. A session directory "
            "exists but produced no trials - check its alf folder.")
 
    return psy


def load_data_reduced(ROOT_FOLDER = '/Volumes/witten/Alex/Data/ephys_bandit/data_reduced', 
                        REEXTRACT=False, trial_start=0,trial_end=None,consumed=False, sessions=None):
    """
    Load reduced data from session folders.
    
    Args:
        ROOT_FOLDER: Root directory containing session data
        REEXTRACT: Whether to re-extract data
        trial_start: Starting trial index
        trial_end: Ending trial index (None for all)
        consumed: Whether to use consumed feedback type
        sessions: Optional list of session paths (relative to ROOT_FOLDER, e.g., '/dop_59/2023-10-29/001')
                  If None, loads all sessions. If provided, only loads specified sessions directly (faster).
    
    Returns:
        DataFrame with trial data
    """
    root_path = Path(ROOT_FOLDER)
    psy = pd.DataFrame()
    
    # If sessions list is provided, load directly from those paths (much faster)
    if sessions is not None:
        for ses_path in sessions:
            # Normalize path separators and ensure it starts with /
            normalized = ses_path.replace('\\', '/')
            if not normalized.startswith('/'):
                normalized = '/' + normalized
            
            # Construct full path to session
            ses_full_path = root_path / normalized.lstrip('/')
            
            # Skip if session doesn't exist
            if not ses_full_path.exists() or not ses_full_path.is_dir():
                continue
            
            # Extract animal, date, and session name from path
            parts = normalized.strip('/').split('/')
            if len(parts) >= 3:
                animal_name = parts[0]
                date_name = parts[1]
                ses_name = parts[2]
            else:
                continue
            
            if REEXTRACT==True:
                full_bandit_fix(ses_full_path.as_posix())
            mouse_psy = pd.DataFrame()
            if consumed==True:
                mouse_psy['feedback'] = \
                    1*(np.load(ses_full_path.joinpath('alf', '_ibl_trials.feedbackTypeConsumed.npy'))>0)[trial_start:trial_end]
            else:
                mouse_psy['feedback'] = \
                    1*(np.load(ses_full_path.joinpath('alf', '_ibl_trials.feedbackType.npy'))>0)[trial_start:trial_end]
            mouse_psy['choices'] = \
                1*((-1*np.load(ses_full_path.joinpath('alf', '_ibl_trials.choice.npy')))>0)[trial_start:trial_end]
            mouse_psy['laser_consumed'] = \
                    1*(np.load(ses_full_path.joinpath('alf', '_ibl_trials.feedbackTypeConsumed.npy'))>0)
            mouse_psy['reward'] = mouse_psy['feedback']
            mouse_psy['decision_times'] = np.load(ses_full_path.joinpath('alf', '_ibl_trials.response_times.npy')) - \
                                                    np.load(ses_full_path.joinpath('alf', '_ibl_trials.goCueTrigger_times.npy'))
            mouse_psy['r_times'] = np.load(ses_full_path.joinpath('alf', '_ibl_trials.firstMovement_times.npy')) - \
                                                    np.load(ses_full_path.joinpath('alf', '_ibl_trials.goCueTrigger_times.npy'))
            mouse_psy['mouse'] = animal_name
            mouse_psy['ses'] = ses_name
            mouse_psy['date'] = date_name
            mouse_psy['probabilityLeft'] = \
                np.load(ses_full_path.joinpath('alf', '_ibl_trials.probabilityLeft.npy'))[trial_start:trial_end]
            psy = pd.concat([psy, mouse_psy])
    else:
        # Original behavior: iterate through all directories
        for animal in sorted(root_path.iterdir()):
            if animal.is_dir():
                for day in sorted(animal.iterdir()):
                    if day.is_dir():
                        for ses in sorted(day.iterdir()):
                            if ses.is_dir():
                                if REEXTRACT==True:
                                    full_bandit_fix(ses.as_posix())
                                mouse_psy = pd.DataFrame()
                                if consumed==True:
                                    mouse_psy['feedback'] = \
                                        1*(np.load(ses.joinpath('alf', '_ibl_trials.feedbackTypeConsumed.npy'))>0)[trial_start:trial_end]
                                else:
                                    mouse_psy['feedback'] = \
                                        1*(np.load(ses.joinpath('alf', '_ibl_trials.feedbackType.npy'))>0)[trial_start:trial_end]
                                mouse_psy['choices'] = \
                                    1*((-1*np.load(ses.joinpath('alf', '_ibl_trials.choice.npy')))>0)[trial_start:trial_end]
                                mouse_psy['laser_consumed'] = \
                                        1*(np.load(ses.joinpath('alf', '_ibl_trials.feedbackTypeConsumed.npy'))>0)
                                mouse_psy['reward'] = mouse_psy['feedback']
                                mouse_psy['decision_times'] = np.load(ses.joinpath('alf', '_ibl_trials.response_times.npy')) - \
                                                                    np.load(ses.joinpath('alf', '_ibl_trials.goCueTrigger_times.npy'))
                                mouse_psy['r_times'] = np.load(ses.joinpath('alf', '_ibl_trials.firstMovement_times.npy')) - \
                                                                    np.load(ses.joinpath('alf', '_ibl_trials.goCueTrigger_times.npy'))
                                mouse_psy['mouse'] = animal.name
                                mouse_psy['ses'] = ses.name
                                mouse_psy['date'] = day.name
                                mouse_psy['probabilityLeft'] = \
                                    np.load(ses.joinpath('alf', '_ibl_trials.probabilityLeft.npy'))[trial_start:trial_end]
                                psy = pd.concat([psy, mouse_psy])
                            else:
                                continue
                    else:
                        continue
            else:
                continue
    return psy


def make_stan_data_reduced(psy, n_trials=None):
    # Prepara data for Stan​
    # 0) First check if there is a limit on trials
    if n_trials is not None:
        psy = psy.reset_index()
        psy = psy.loc[psy['index']<=n_trials]
    # 1) optomization variables
    NS = len(psy['mouse'].unique())
    NSESS = psy.groupby(['mouse','date','ses']).size().reset_index()['mouse'].value_counts().max() # Maximum number of sessions
    NT = psy.groupby(['mouse','date','ses']).size().reset_index()[0].max()
    NSxNSESS = NS*NSESS
    NT_all = np.zeros(NSxNSESS)
    sub_idx = np.zeros(NSxNSESS) #  Mapping parameter to subject
    for i in np.arange(psy['mouse'].unique().shape[0]):
        sub_idx[i*NSESS:(i+1)*NSESS]=i
    sess_idx =  np.zeros(NSxNSESS) # Mapping parameter to session

    # 2) trial variables
    r = np.zeros([NS,NSESS,NT])
    c = np.zeros([NS,NSESS,NT])
    l = np.zeros([NS,NSESS,NT])
    tb = np.zeros([NS,NSESS,NT])
    for ns, mouse in enumerate(sorted(psy['mouse'].unique())):
        animal = psy.loc[psy['mouse']==mouse]
        counter=0
        for d, day in enumerate(sorted(animal['date'].unique())):
            day_s = animal.loc[animal['date']==day]
            for nsess, ses in enumerate(sorted(day_s['ses'].unique())):
                session = day_s.loc[day_s['ses']==ses]
                r[ns, counter, :len(session)] = session['reward']
                c[ns, counter, :len(session)] = session['choices']
                l[ns, counter, :len(session)] = session['laser_consumed']
                bchange = 1*(np.diff(session['probabilityLeft'])!=0)
                for t in np.arange(len(session)):
                    if t==0:
                        twb = 1
                        tb[ns, counter, t] = twb
                        twb+=1
                    elif t==len(session)-1:
                        tb[ns, counter, t] = twb
                    else:
                        if bchange[t]==1:
                            tb[ns, counter, t] = twb
                            twb = 1
                        if bchange[t]==0:
                            tb[ns, counter, t] = twb
                            twb+=1
                sess_idx[(ns*NSESS)+counter] = counter
                NT_all[(ns*NSESS)+counter] = len(session)
                counter+=1

    standata = {'NS': int(NS) ,'NT': int(NT),'NSESS': int(NSESS),
               'r':r.astype(int), 'c':c.astype(int),'l':l.astype(int),
               'tb':tb.astype(int),
               'NT_all':np.array(NT_all).astype(int), 'NSxNSESS':int(NSxNSESS),
               'sess_idx':np.array(sess_idx).astype(int)+1,
               'sub_idx':np.array(sub_idx).astype(int)+1}

    return standata

def load_sim_data_reduced(ROOT_FOLDER = '/Volumes/witten/Alex/Data/ephys_bandit/data_reduced', LOAD_DF = False, REEXTRACT=False, trial_start=0,trial_end=-150, sessions=None):
    if LOAD_DF==False:
        root_path = Path(ROOT_FOLDER)
        psy = pd.DataFrame()
        
        # If sessions list is provided, load directly from those paths (much faster)
        if sessions is not None:
            for ses_path in sessions:
                # Normalize path separators and ensure it starts with /
                normalized = ses_path.replace('\\', '/')
                if not normalized.startswith('/'):
                    normalized = '/' + normalized
                
                # Construct full path to session
                ses_full_path = root_path / normalized.lstrip('/')
                
                # Skip if session doesn't exist
                if not ses_full_path.exists() or not ses_full_path.is_dir():
                    continue
                
                # Skip passive sessions
                if ses_full_path.name.lower() == 'passive':
                    continue
                
                # Extract animal, date, and session name from path
                parts = normalized.strip('/').split('/')
                if len(parts) >= 3:
                    animal_name = parts[0]
                    date_name = parts[1]
                    ses_name = parts[2]
                else:
                    continue
                
                if REEXTRACT==True:
                    full_bandit_fix(ses_full_path.as_posix())
                mouse_psy = pd.DataFrame()
                mouse_psy['feedback'] = \
                    1*(np.load(ses_full_path.joinpath('alf', '_ibl_trials.feedbackType.npy'))>0)[trial_start:trial_end]
                mouse_psy['choices'] = \
                    1*((-1*np.load(ses_full_path.joinpath('alf', '_ibl_trials.choice.npy')))>0)[trial_start:trial_end]
                mouse_psy['probabilityLeft'] = \
                    np.load(ses_full_path.joinpath('alf', '_ibl_trials.probabilityLeft.npy'))[trial_start:trial_end]
                mouse_psy['reward'] = mouse_psy['feedback']
                mouse_psy['mouse'] = animal_name
                mouse_psy['ses'] = ses_name
                mouse_psy['date'] = date_name
                psy = pd.concat([psy, mouse_psy])
        else:
            # Original behavior: iterate through all directories
            for animal in sorted(root_path.iterdir()):
                if animal.is_dir():
                    for day in sorted(animal.iterdir()):
                        if day.is_dir():
                            for ses in sorted(day.iterdir()):
                                if ses.is_dir():
                                    # Skip passive sessions
                                    if ses.name.lower() == 'passive':
                                        continue
                                    if REEXTRACT==True:
                                        full_bandit_fix(ses.as_posix())
                                    mouse_psy = pd.DataFrame()
                                    mouse_psy['feedback'] = \
                                        1*(np.load(ses.joinpath('alf', '_ibl_trials.feedbackType.npy'))>0)[trial_start:trial_end]
                                    mouse_psy['choices'] = \
                                        1*((-1*np.load(ses.joinpath('alf', '_ibl_trials.choice.npy')))>0)[trial_start:trial_end]
                                    mouse_psy['probabilityLeft'] = \
                                        np.load(ses.joinpath('alf', '_ibl_trials.probabilityLeft.npy'))[trial_start:trial_end]
                                    mouse_psy['reward'] = mouse_psy['feedback']
                                    mouse_psy['mouse'] = animal.name
                                    mouse_psy['ses'] = ses.name
                                    mouse_psy['date'] = day.name
                                    psy = pd.concat([psy, mouse_psy])
                                else:
                                    continue
                        else:
                            continue
                else:
                    continue
    else:
        psy = pd.read_pickle("psy.pkl")
    # Prepara data for Stan​
    # 1) optomization variables
    NS = len(psy['mouse'].unique())
    NSESS = psy.groupby(['mouse','date','ses']).size().reset_index()['mouse'].value_counts().max() # Maximum number of sessions
    NT = psy.groupby(['mouse','date','ses']).size().reset_index()[0].max()
    NSxNSESS = NS*NSESS
    NT_all = np.zeros(NSxNSESS)
    sub_idx = np.zeros(NSxNSESS) #  Mapping parameter to subject
    for i in np.arange(psy['mouse'].unique().shape[0]):
        sub_idx[i*NSESS:(i+1)*NSESS]=i
    sess_idx =  np.zeros(NSxNSESS) # Mapping parameter to session
    folder_dic = pd.DataFrame(columns=['mouse', 'day', 'ses', 'sess_idx', 'NT_all']) # Will hold relation between arrays and folders
    # 2) trial variables
    r = np.zeros([NS,NSESS,NT])
    c = np.zeros([NS,NSESS,NT])
    p = np.zeros([NS,NSESS,NT])
    tb = np.zeros([NS,NSESS,NT])
    for ns, mouse in enumerate(sorted(psy['mouse'].unique())):
        animal = psy.loc[psy['mouse']==mouse]
        counter=0
        for d, day in enumerate(sorted(animal['date'].unique())):
            day_s = animal.loc[animal['date']==day]
            for nsess, ses in enumerate(sorted(day_s['ses'].unique())):
                session = day_s.loc[day_s['ses']==ses]
                r[ns, counter, :len(session)] = session['reward']
                c[ns, counter, :len(session)] = session['choices']
                p[ns, counter, :len(session)] = session['probabilityLeft']
                bchange = 1*(np.diff(session['probabilityLeft'])!=0)
                for t in np.arange(len(session)):
                    if t==0:
                        twb = 1
                        tb[ns, counter, t] = twb
                        twb+=1
                    elif t==len(session)-1:
                        tb[ns, counter, t] = twb
                    else:
                        if bchange[t]==1:
                            tb[ns, counter, t] = twb
                            twb = 1
                        if bchange[t]==0:
                            tb[ns, counter, t] = twb
                            twb+=1
                sess_idx[(ns*NSESS)+counter] = counter
                NT_all[(ns*NSESS)+counter] = len(session)
                counter+=1
                ses_df = pd.DataFrame()
                ses_df['mouse'] = [mouse]
                ses_df['day'] = [day]
                ses_df['ses'] = [ses]
                ses_df['sess_idx'] = [counter]
                ses_df['NT_all'] = [len(session)]
                folder_dic = pd.concat([folder_dic, ses_df])

    standata_recovery = {'NS': int(NS) ,'NT': int(NT),'NSESS': int(NSESS),
            'p':p.astype(float), 'tb':tb.astype(int),
               'NT_all':np.array(NT_all).astype(int), 'NSxNSESS':int(NSxNSESS),
               'sess_idx':np.array(sess_idx).astype(int)+1,
               'sub_idx':np.array(sub_idx).astype(int)+1}

    return standata_recovery


def stan_data_to_df_reduced(standata_recovery,standata):
    r =  standata['r']
    c =  standata['c']
    tb = standata_recovery['tb']
    p = standata_recovery['p']
    sub_idx =  standata_recovery['sub_idx']-1
    sess_idx = standata_recovery['sess_idx']-1
    NSxNSESS = standata_recovery['NSxNSESS']
    NT_all = standata_recovery['NT_all']
    data = pd.DataFrame()
    for ms_i in np.arange(NSxNSESS):
        if NT_all[ms_i]>0:
                ses_data = pd.DataFrame()
                ses_data['choices'] = c[sub_idx[ms_i], sess_idx[ms_i],:int(NT_all[ms_i])]
                ses_data['water'] = r[sub_idx[ms_i], sess_idx[ms_i],:int(NT_all[ms_i])]
                ses_data['tb'] = tb[sub_idx[ms_i], sess_idx[ms_i],:int(NT_all[ms_i])]
                ses_data['probabilityLeft'] = p[sub_idx[ms_i], sess_idx[ms_i],:int(NT_all[ms_i])]
                ses_data['mouse'] = sub_idx[ms_i]
                ses_data['ses'] = sess_idx[ms_i]
                data = pd.concat([data,ses_data])
    return data


def q_learning_model_reduced_stay_forgetting(standata,saved_params=None):
    r =  standata['r']
    c =  standata['c']
    sub_idx =  standata['sub_idx']-1
    sess_idx = standata['sess_idx']-1
    NSxNSESS = standata['NSxNSESS']
    NT_all = standata['NT_all']
    data = pd.DataFrame()
    for ms_i in np.arange(NSxNSESS):
        if NT_all[ms_i]>0:
            beta_mouse = float(saved_params.loc[saved_params['name']=='beta_ses['+str(ms_i+1)+']', 'Mean'])
            stay_mouse = float(saved_params.loc[saved_params['name']=='stay_ses['+str(ms_i+1)+']', 'Mean'])
            side_mouse = float(saved_params.loc[saved_params['name']=='sides['+str(ms_i+1)+']', 'Mean'])
            alpha = float(saved_params.loc[saved_params['name']=='alpha_ses['+str(ms_i+1)+']', 'Mean'])
            alphastay = float(saved_params.loc[saved_params['name']=='alphastay_ses['+str(ms_i+1)+']', 'Mean'])
            forget = float(saved_params.loc[saved_params['name']=='alphaforgetting_ses['+str(ms_i+1)+']', 'Mean'])
            q = np.zeros(2)
            qstay = np.zeros(2)
            V = 0
            predicted_choices=[]
            QL=[]
            QR=[]
            QLstay=[]
            QRstay=[]
            choices=[]
            QLgeneral=[]
            QRgeneral=[]
            QRew = []
            for t in np.arange(NT_all[ms_i]):
                t = int(t)
                predicted_choice = inv_logit(side_mouse
                    + beta_mouse * (q[1] - q[0])
                    + stay_mouse * (qstay[1] - qstay[0]))
                choice = c[sub_idx[ms_i], sess_idx[ms_i], t]
                unchoice = 1*(choice==0)
                q[choice] = (1-alpha) * q[choice] + alpha * (r[sub_idx[ms_i], sess_idx[ms_i],t]) # Join r+l for reduced model
                q[unchoice] =  q[unchoice] - forget* q[unchoice]
                qstay = qstay * (1 - alphastay)
                qstay[choice] = qstay[choice] + alphastay
                V = V + alpha * (r[sub_idx[ms_i], sess_idx[ms_i],t] - V)
                # Store variables
                predicted_choices.append(predicted_choice)
                choices.append(choice)
                QL.append(q[0])
                QR.append(q[1])
                QRew.append(V)
                QLstay.append(qstay[0])
                QRstay.append(qstay[1])
                QLgeneral.append((beta_mouse*q[0])+(stay_mouse*qstay[0]))
                QRgeneral.append((beta_mouse*q[1])+(stay_mouse*qstay[1]))
            acc = []
            for i in np.arange(len(choices)):
                acc.append(1*(choices[i]==(1*(predicted_choices[i]>0.5))))
            #print(np.mean(acc))

            if NT_all[ms_i]!=0:
                ses_data = pd.DataFrame()
                ses_data['predicted_choice'] = predicted_choices
                ses_data['QL'] = QLgeneral
                ses_data['QR'] = QRgeneral
                ses_data['V'] = QRew
                ses_data['QLreward'] = np.array(QL) * beta_mouse # Note this QL is the reward  - TODO change name
                ses_data['QRreward'] =  np.array(QR) * beta_mouse
                ses_data['QLstay'] =  np.array(QLstay) * stay_mouse
                ses_data['QRstay'] =  np.array(QRstay) * stay_mouse
                ses_data['deltaQ'] = ses_data['QR'] - ses_data['QL']
                ses_data['choices'] = choices
                ses_data['mouse'] = sub_idx[ms_i]
                ses_data['ses'] = sess_idx[ms_i]
                ses_data['acc'] = np.mean(acc)
                ses_data['id'] = ses_data['mouse']*100 + ses_data['ses']
                ses_data['beta_mouse'] = beta_mouse
                ses_data['stay_mouse'] = stay_mouse
                ses_data['side_mouse'] = side_mouse
                ses_data['alpha'] = alpha
                ses_data['alphastay'] = alphastay
                ses_data['forget'] = forget
                data = pd.concat([data,ses_data])
    return data


            
def q_learning_model_reduced_stay_forgetting_variable_alpha(standata,saved_params=None):
    r =  standata['r']
    c =  standata['c']
    sub_idx =  standata['sub_idx']-1
    sess_idx = standata['sess_idx']-1
    NSxNSESS = standata['NSxNSESS']
    NT_all = standata['NT_all']
    data = pd.DataFrame()
    for ms_i in np.arange(NSxNSESS):
        if NT_all[ms_i]>0:
            beta_mouse = float(saved_params.loc[saved_params['name']=='beta_ses['+str(ms_i+1)+']', 'Mean'])
            stay_mouse = float(saved_params.loc[saved_params['name']=='stay_ses['+str(ms_i+1)+']', 'Mean'])
            side_mouse = float(saved_params.loc[saved_params['name']=='sides['+str(ms_i+1)+']', 'Mean'])
            alpha = float(saved_params.loc[saved_params['name']=='alpha_ses['+str(ms_i+1)+']', 'Mean'])
            alphastay = float(saved_params.loc[saved_params['name']=='alphastay_ses['+str(ms_i+1)+']', 'Mean'])
            forget = float(saved_params.loc[saved_params['name']=='alphaforgetting_ses['+str(ms_i+1)+']', 'Mean'])
            eta = float(saved_params.loc[saved_params['name']=='eta_ses['+str(ms_i+1)+']', 'Mean'])

            q = np.zeros(2)
            qstay = np.zeros(2)
            V = 0
            predicted_choices=[]
            QL=[]
            QR=[]
            QLstay=[]
            QRstay=[]
            choices=[]
            QLgeneral=[]
            QRgeneral=[]
            QRew = []
            alphas_t = []
            var_alpha = 0.5

            for t in np.arange(NT_all[ms_i]):
                t = int(t)
                predicted_choice = inv_logit(side_mouse
                    + beta_mouse * (q[1] - q[0])
                    + stay_mouse * (qstay[1] - qstay[0]))
                choice = c[sub_idx[ms_i], sess_idx[ms_i], t]
                unchoice = 1*(choice==0)
                delta = r[sub_idx[ms_i], sess_idx[ms_i],t] - q[choice]
                q[choice] = q[choice] + alpha * alpha * var_alpha * delta
                q[unchoice] =  q[unchoice] - forget* q[unchoice]
                qstay = qstay * (1 - alphastay)
                qstay[choice] = qstay[choice] + alphastay
                var_alpha = (eta * abs(delta)) + ((1-eta)*var_alpha)
                V = V + alpha * var_alpha * (r[sub_idx[ms_i], sess_idx[ms_i],t] - V)
                # Store variables
                predicted_choices.append(predicted_choice)
                choices.append(choice)
                QL.append(q[0])
                QR.append(q[1])
                QRew.append(V)
                QLstay.append(qstay[0])
                QRstay.append(qstay[1])
                QLgeneral.append((beta_mouse*q[0])+(stay_mouse*qstay[0]))
                QRgeneral.append((beta_mouse*q[1])+(stay_mouse*qstay[1]))
                alphas_t.append(var_alpha)
            acc = []
            for i in np.arange(len(choices)):
                acc.append(1*(choices[i]==(1*(predicted_choices[i]>0.5))))
            #print(np.mean(acc))

            if NT_all[ms_i]!=0:
                ses_data = pd.DataFrame()
                ses_data['predicted_choice'] = predicted_choices
                ses_data['QL'] = QLgeneral
                ses_data['QR'] = QRgeneral
                ses_data['V'] = QRew
                ses_data['QLreward'] = np.array(QL) * beta_mouse # Note this QL is the reward  - TODO change name
                ses_data['QRreward'] =  np.array(QR) * beta_mouse
                ses_data['QLstay'] =  np.array(QLstay) * stay_mouse
                ses_data['QRstay'] =  np.array(QRstay) * stay_mouse
                ses_data['deltaQ'] = ses_data['QR'] - ses_data['QL']
                ses_data['choices'] = choices
                ses_data['mouse'] = sub_idx[ms_i]
                ses_data['ses'] = sess_idx[ms_i]
                ses_data['acc'] = np.mean(acc)
                ses_data['id'] = ses_data['mouse']*100 + ses_data['ses']
                ses_data['beta_mouse'] = beta_mouse
                ses_data['stay_mouse'] = stay_mouse
                ses_data['side_mouse'] = side_mouse
                ses_data['alpha'] = alpha
                ses_data['var_alpha'] = alphas_t
                ses_data['effective_alpha'] = ses_data['alpha'] * ses_data['var_alpha']
                ses_data['alphastay'] = alphastay
                ses_data['forget'] = forget
                data = pd.concat([data,ses_data])
    return data


def q_learning_model_reduced_stay_forgetting_RPE_laser(standata,saved_params=None):
    r =  standata['r'] * standata['l']
    c =  standata['c']
    sub_idx =  standata['sub_idx']-1
    sess_idx = standata['sess_idx']-1
    NSxNSESS = standata['NSxNSESS']
    NT_all = standata['NT_all']
    data = pd.DataFrame()
    for ms_i in np.arange(NSxNSESS):
        if NT_all[ms_i]>0:
            beta_mouse = float(saved_params.loc[saved_params['name']=='beta_ses['+str(ms_i+1)+']', 'Mean'])
            stay_mouse = float(saved_params.loc[saved_params['name']=='stay_ses['+str(ms_i+1)+']', 'Mean'])
            side_mouse = float(saved_params.loc[saved_params['name']=='sides['+str(ms_i+1)+']', 'Mean'])
            alpha = float(saved_params.loc[saved_params['name']=='alpha_ses['+str(ms_i+1)+']', 'Mean'])
            alphastay = float(saved_params.loc[saved_params['name']=='alphastay_ses['+str(ms_i+1)+']', 'Mean'])
            forget = float(saved_params.loc[saved_params['name']=='alphaforgetting_ses['+str(ms_i+1)+']', 'Mean'])
            q = np.zeros(2)
            qstay = np.zeros(2)
            V = 0
            predicted_choices=[]
            QL=[]
            QR=[]
            QLstay=[]
            QRstay=[]
            choices=[]
            QLgeneral=[]
            QRgeneral=[]
            QLgeneral_raw=[]
            QRgeneral_raw=[]
            QRew = []
            for t in np.arange(NT_all[ms_i]):
                t = int(t)
                predicted_choice = inv_logit(side_mouse
                    + beta_mouse * (q[1] - q[0])
                    + stay_mouse * (qstay[1] - qstay[0]))
                choice = c[sub_idx[ms_i], sess_idx[ms_i], t]
                unchoice = 1*(choice==0)
                if r[sub_idx[ms_i], sess_idx[ms_i],t]==0:
                    q[choice] = (1-alpha) * q[choice] + alpha * (r[sub_idx[ms_i], sess_idx[ms_i],t]) # Join r+l for reduced model
                else:
                    q[choice] = q[choice] + alpha * (r[sub_idx[ms_i], sess_idx[ms_i],t]) # Join r+l for reduced model
                q[unchoice] =  q[unchoice] - forget* q[unchoice]
                qstay = qstay * (1 - alphastay)
                qstay[choice] = qstay[choice] + alphastay
                V = V + alpha * (r[sub_idx[ms_i], sess_idx[ms_i],t] - V)
                # Store variables
                predicted_choices.append(predicted_choice)
                choices.append(choice)
                QL.append(q[0])
                QR.append(q[1])
                QRew.append(V)
                QLstay.append(qstay[0])
                QRstay.append(qstay[1])
                QLgeneral.append((beta_mouse*q[0])+(stay_mouse*qstay[0]))
                QRgeneral.append((beta_mouse*q[1])+(stay_mouse*qstay[1]))
                QLgeneral_raw.append((q[0])+(qstay[0]))
                QRgeneral_raw.append((q[1])+(qstay[1]))
            acc = []
            for i in np.arange(len(choices)):
                acc.append(1*(choices[i]==(1*(predicted_choices[i]>0.5))))
            #print(np.mean(acc))

            if NT_all[ms_i]!=0:
                ses_data = pd.DataFrame()
                ses_data['predicted_choice'] = predicted_choices
                ses_data['QL'] = QLgeneral
                ses_data['QR'] = QRgeneral
                ses_data['QL_raw'] = QLgeneral_raw
                ses_data['QR_raw'] = QRgeneral_raw
                ses_data['V'] = QRew
                ses_data['QLreward'] = np.array(QL)  # Note this QL is the reward  - TODO change name
                ses_data['QRreward'] =  np.array(QR) 
                ses_data['QLstay'] =  np.array(QLstay) 
                ses_data['QRstay'] =  np.array(QRstay) 
                ses_data['deltaQ'] = ses_data['QR'] - ses_data['QL']
                ses_data['choices'] = choices
                ses_data['mouse'] = sub_idx[ms_i]
                ses_data['ses'] = sess_idx[ms_i]
                ses_data['acc'] = np.mean(acc)
                ses_data['id'] = ses_data['mouse']*100 + ses_data['ses']
                ses_data['beta_mouse'] = beta_mouse
                ses_data['stay_mouse'] = stay_mouse
                ses_data['side_mouse'] = side_mouse
                ses_data['alpha'] = alpha
                ses_data['alphastay'] = alphastay
                ses_data['forget'] = forget
                data = pd.concat([data,ses_data])
    return data


    


def simulate_q_learning_w_forgetting(standata_recovery,saved_params=None, fit=None, csv=True):
    NS =standata_recovery['NS']
    NSESS=standata_recovery['NSESS']
    NT =standata_recovery['NT']
    NT_all =standata_recovery['NT_all']
    c_sim = np.zeros([NS,NSESS,NT])
    o_sim = np.zeros([NS,NSESS,NT])
    sub_idx =  standata_recovery['sub_idx']-1
    sess_idx = standata_recovery['sess_idx']-1
    NSxNSESS = standata_recovery['NSxNSESS']
    sim_data = pd.DataFrame()
    for ms_i in np.arange(NSxNSESS):
        if NT_all[ms_i]>0:
            if saved_params is not None:
                if ms_i==0:
                    print('Using saved parameters')
                if csv==True:
                    beta_mouse = float(saved_params.loc[saved_params['name']=='beta_ses['+str(ms_i+1)+']', 'Mean'])
                    stay_mouse = float(saved_params.loc[saved_params['name']=='stay_ses['+str(ms_i+1)+']', 'Mean'])
                    side_mouse = float(saved_params.loc[saved_params['name']=='sides['+str(ms_i+1)+']', 'Mean'])
                    alpha = float((saved_params.loc[saved_params['name']=='alpha_ses['+str(ms_i+1)+']', 'Mean']))
                    alphastay = float((saved_params.loc[saved_params['name']=='alphastay_ses['+str(ms_i+1)+']', 'Mean']))
                    alphaforgetting= float((saved_params.loc[saved_params['name']=='alphaforgetting_ses['+str(ms_i+1)+']', 'Mean']))
                else:
                    raise ValueError('Only the CSV version of saved_params is supported')

            tph = TrialParamHandler()
            qrewstay = np.zeros(2)
            q = np.zeros(2)
            qstay = np.zeros(2)
            predicted_choices=[]
            outcome=[]
            side_blocks=[]
            trial_within_block=[]
            right_reward=[]
            left_reward=[]
            QR = [0]
            QL = [0]

            for t in np.arange(NT_all[ms_i]): #np.arange(NT_all[ms_i])
                t = int(t)
                p_choice = inv_logit(side_mouse
                    + beta_mouse  * (q[1] - q[0])
                    + stay_mouse * (qstay[1] - qstay[0]))
                choice =  np.random.choice(2,p= [1-p_choice,p_choice])
                tph.response_side_buffer.append(choice)  # Add choice to response buffer
                p_left= tph.stim_probability_left
                if choice==1:
                    f = tph.right_reward
                if choice==0:
                    f = tph.left_reward
                q[choice] = (1-alpha) * q[choice] + alpha * (1*f)
                q[choice^1] = q[choice^1] - (q[choice^1] * alphaforgetting)
                qstay = qstay * (1 - alphastay)
                qstay[choice] = qstay[choice] + alphastay
                # Store variables
                outcome.append(f)
                side_blocks.append(p_left)
                predicted_choices.append(choice)
                trial_within_block.append(tph.block_trial_num)
                right_reward.append(tph.right_reward)
                left_reward.append(tph.left_reward)
                QR.append(beta_mouse  * q[1] + stay_mouse * qstay[1])
                QL.append(beta_mouse  * q[0] + stay_mouse * qstay[0])
                # Init next trial
                tph =  tph.next_trial()

            if NT_all[ms_i]!=0:
                c_sim[sub_idx[ms_i], sess_idx[ms_i], :len(predicted_choices)]= predicted_choices
                o_sim[sub_idx[ms_i], sess_idx[ms_i], :len(outcome)] = outcome
                ses_data = pd.DataFrame()
                ses_data['choices'] = predicted_choices
                ses_data['QR'] = QR[:-1]
                ses_data['QL'] = QL[:-1]
                ses_data['tb'] = trial_within_block
                ses_data['probabilityLeft'] = side_blocks
                ses_data['outcome'] = outcome
                ses_data['mouse'] = sub_idx[ms_i]
                ses_data['ses'] = sess_idx[ms_i]
                ses_data['right_reward'] = right_reward
                ses_data['left_reward'] = left_reward
                sim_data = pd.concat([sim_data,ses_data])
    return c_sim, o_sim, sim_data

 


def reinforce_model_reduced_new(standata,saved_params=None, fit=None, csv=True):
    if saved_params is not None:
        r =  standata['r']
        c =  standata['c']
        sub_idx =  standata['sub_idx']-1
        sess_idx = standata['sess_idx']-1
        NSxNSESS = standata['NSxNSESS']
        NT_all = standata['NT_all']
    else:
        r =  fit.data['r']
        c =  fit.data['c']
        sub_idx =  fit.data['sub_idx']-1
        sess_idx = fit.data['sess_idx']-1
    data = pd.DataFrame()

    for ms_i in np.arange(NSxNSESS):
        if NT_all[ms_i]>0:
            if saved_params is not None:
            #    if ms_i==0:
            #        print('Using saved parameters')
                if csv==True:
                    dmwater_ses = float(saved_params.loc[saved_params['name']=='dmwater_ses['+str(ms_i+1)+']', 'Mean'])
                    beta_ses = float(saved_params.loc[saved_params['name']=='beta_ses['+str(ms_i+1)+']', 'Mean'])
                    side_ses = float(saved_params.loc[saved_params['name']=='sides['+str(ms_i+1)+']', 'Mean'])
                    alpha = float(saved_params.loc[saved_params['name']=='alpha_ses['+str(ms_i+1)+']', 'Mean'])
                    alphaforgetting= float(saved_params.loc[saved_params['name']=='alphaforgetting_ses['+str(ms_i+1)+']', 'Mean'])
                else:
                    raise ValueError('Only the CSV version of saved_params is supported')
            q = 0
            predicted_choices=[]
            Q=[]
            choices=[]
            for t in np.arange(NT_all[ms_i]):
                t = int(t)
                choices.append(c[sub_idx[ms_i], sess_idx[ms_i], t])
                predicted_choice = inv_logit(side_ses + q)
                choice = 2 * c[sub_idx[ms_i], sess_idx[ms_i], t] -1
                o = r[sub_idx[ms_i], sess_idx[ms_i], t]
                if o == 1:
                    q = (1 - alpha) * q + choice * beta_ses * (1-inv_logit(choice*(side_ses + q)))
                if o == 0:
                    q = (1 - alphaforgetting) * q + choice * dmwater_ses * (1-inv_logit(choice*(side_ses + q)))
                # Store variables
                predicted_choices.append(predicted_choice)
                Q.append(q)

            acc = []
            for i in np.arange(len(choices)):
                acc.append(1*(choices[i]==(1*(predicted_choices[i]>0.5))))
            #print(np.mean(acc))

            if NT_all[ms_i]!=0:
                ses_data = pd.DataFrame()
                ses_data['predicted_choice'] = predicted_choices
                ses_data['Qwater'] = Q
                ses_data['deltaQ'] = ses_data['Qwater']
                ses_data['choices'] = choices
                ses_data['mouse'] = sub_idx[ms_i]
                ses_data['ses'] = sess_idx[ms_i]
                ses_data['id'] = ses_data['mouse']*100 + ses_data['ses']
                ses_data['acc'] = np.mean(acc)
                data = pd.concat([data,ses_data])
    return data

def actor_critic(standata,saved_params=None, fit=None, csv=True):
    if saved_params is not None:
        r =  standata['r']
        c =  standata['c']
        sub_idx =  standata['sub_idx']-1
        sess_idx = standata['sess_idx']-1
        NSxNSESS = standata['NSxNSESS']
        NT_all = standata['NT_all']
    else:
        r =  fit.data['r']
        c =  fit.data['c']
        sub_idx =  fit.data['sub_idx']-1
        sess_idx = fit.data['sess_idx']-1
    data = pd.DataFrame()

    for ms_i in np.arange(NSxNSESS):
        if NT_all[ms_i]>0:
            if saved_params is not None:
            #    if ms_i==0:
            #        print('Using saved parameters')
                if csv==True:
                    dmwater_ses = float(saved_params.loc[saved_params['name']=='dmwater_ses['+str(ms_i+1)+']', 'Mean'])
                    beta_ses = float(saved_params.loc[saved_params['name']=='beta_ses['+str(ms_i+1)+']', 'Mean'])
                    side_ses = float(saved_params.loc[saved_params['name']=='sides['+str(ms_i+1)+']', 'Mean'])
                    alpha = float(saved_params.loc[saved_params['name']=='alpha_ses['+str(ms_i+1)+']', 'Mean'])
                    alpha_rew = float(saved_params.loc[saved_params['name']=='alpharew_ses['+str(ms_i+1)+']', 'Mean'])
                    alphaforgetting= float(saved_params.loc[saved_params['name']=='alphaforgetting_ses['+str(ms_i+1)+']', 'Mean'])
                else:
                    raise ValueError('Only the CSV version of saved_params is supported')
            q = 0
            v = 0
            predicted_choices=[]
            Q=[]
            V=[]
            choices=[]
            for t in np.arange(NT_all[ms_i]):
                t = int(t)
                choices.append(c[sub_idx[ms_i], sess_idx[ms_i], t])
                predicted_choice = inv_logit(side_ses + q)
                choice = 2 * c[sub_idx[ms_i], sess_idx[ms_i], t] -1
                o = r[sub_idx[ms_i], sess_idx[ms_i], t]
                
                #Critic
                rpe  = o - v
                v = v + (alpha_rew * rpe)

                #Actor
                if o == 1:
                    q = (1 - alpha) * q + choice * beta_ses * (1-inv_logit(choice*(side_ses + q)))*rpe
                if o == 0:
                    q = (1 - alphaforgetting) * q + choice * dmwater_ses * (1-inv_logit(choice*(side_ses + q)))*rpe
                # Store variables
                predicted_choices.append(predicted_choice)
                Q.append(q)
                V.append(v)

            acc = []
            for i in np.arange(len(choices)):
                acc.append(1*(choices[i]==(1*(predicted_choices[i]>0.5))))
            #print(np.mean(acc))

            if NT_all[ms_i]!=0:
                ses_data = pd.DataFrame()
                ses_data['predicted_choice'] = predicted_choices
                ses_data['Qwater'] = Q
                ses_data['V'] = V
                ses_data['deltaQ'] = ses_data['Qwater']
                ses_data['choices'] = choices
                ses_data['mouse'] = sub_idx[ms_i]
                ses_data['ses'] = sess_idx[ms_i]
                ses_data['id'] = ses_data['mouse']*100 + ses_data['ses']
                ses_data['acc'] = np.mean(acc)
                data = pd.concat([data,ses_data])
    return data


    


def sequential_actor_critic_forward(standata, saved_params):
    params = saved_params
    NS = standata["NS"]
    NSxNSESS = standata["NSxNSESS"]
    NT_all = standata["NT_all"]
    sub_idx = standata["sub_idx"] - 1
    sess_idx = standata["sess_idx"] - 1
    o, c, l = standata["o"], standata["c"], standata["l"]

    def p(name):
        try:
            return params[name]
        except KeyError:
            raise KeyError(f"Parameter '{name}' not found in posterior sample")

    def pa(base, index):
        return p(f"{base}[{index}]")

    # Population means. V_*_init_m_l are on the logit scale.
    alpha_v_cs_m, alpha_v_choice_m = p("alpha_v_cs_m"), p("alpha_v_choice_m")
    alpha_loss_m, alpha_lick_m = p("alpha_loss_m"), p("alpha_lick_m")
    V_cs_init_m_l, V_choice_init_m_l = p("V_cs_init_m_l"), p("V_choice_init_m_l")
    beta_win_m, beta_loss_m = p("beta_win_m"), p("beta_loss_m")
    beta_lick_m, pi_lick_init_m, side_m = p("beta_lick_m"), p("pi_lick_init_m"), p("side_m")

    alpha_v_cs_sd, alpha_v_choice_sd = p("alpha_v_cs_sd"), p("alpha_v_choice_sd")
    alpha_loss_sd, alpha_lick_sd = p("alpha_loss_sd"), p("alpha_lick_sd")
    V_cs_init_sd, V_choice_init_sd = p("V_cs_init_sd"), p("V_choice_init_sd")
    beta_win_sd, beta_loss_sd = p("beta_win_sd"), p("beta_loss_sd")
    beta_lick_sd, pi_lick_init_sd, side_sd = p("beta_lick_sd"), p("pi_lick_init_sd"), p("side_sd")

    # Mouse level
    a_v_cs_mouse = np.zeros(NS); a_v_choice_mouse = np.zeros(NS)
    a_loss_mouse = np.zeros(NS); a_lick_mouse = np.zeros(NS)
    V_cs_init_mouse_l = np.zeros(NS); V_choice_init_mouse_l = np.zeros(NS)
    beta_win_mouse = np.zeros(NS); beta_loss_mouse = np.zeros(NS)
    beta_lick_mouse = np.zeros(NS); pi_lick_init_mouse = np.zeros(NS)
    side_mouse = np.zeros(NS)

    for mouse in range(NS):
        mi = mouse + 1
        a_v_cs_mouse[mouse] = alpha_v_cs_m + alpha_v_cs_sd * pa("alpha_v_cs_mouse_z", mi)
        a_v_choice_mouse[mouse] = alpha_v_choice_m + alpha_v_choice_sd * pa("alpha_v_choice_mouse_z", mi)
        a_loss_mouse[mouse] = alpha_loss_m + alpha_loss_sd * pa("alpha_loss_mouse_z", mi)
        a_lick_mouse[mouse] = alpha_lick_m + alpha_lick_sd * pa("alpha_lick_mouse_z", mi)
        V_cs_init_mouse_l[mouse] = V_cs_init_m_l + V_cs_init_sd * pa("V_cs_init_mouse_z", mi)
        V_choice_init_mouse_l[mouse] = V_choice_init_m_l + V_choice_init_sd * pa("V_choice_init_mouse_z", mi)
        beta_win_mouse[mouse] = beta_win_m + beta_win_sd * pa("beta_win_mouse_z", mi)
        beta_loss_mouse[mouse] = beta_loss_m + beta_loss_sd * pa("beta_loss_mouse_z", mi)
        beta_lick_mouse[mouse] = beta_lick_m + beta_lick_sd * pa("beta_lick_mouse_z", mi)
        pi_lick_init_mouse[mouse] = pi_lick_init_m + pi_lick_init_sd * pa("pi_lick_init_mouse_z", mi)
        side_mouse[mouse] = side_m + side_sd * pa("side_mouse_z", mi)

    # Session level
    alpha_loss_ses_sd = p("alpha_loss_ses_sd")
    V_cs_init_ses_sd, V_choice_init_ses_sd = p("V_cs_init_ses_sd"), p("V_choice_init_ses_sd")
    beta_win_ses_sd, beta_loss_ses_sd = p("beta_win_ses_sd"), p("beta_loss_ses_sd")
    pi_lick_init_ses_sd, side_ses_sd = p("pi_lick_init_ses_sd"), p("side_ses_sd")

    alpha_loss_ses = np.zeros(NSxNSESS); V_cs_init_ses = np.zeros(NSxNSESS)
    V_choice_init_ses = np.zeros(NSxNSESS); beta_win_ses = np.zeros(NSxNSESS)
    beta_loss_ses = np.zeros(NSxNSESS); pi_lick_init_ses = np.zeros(NSxNSESS)
    side_ses = np.zeros(NSxNSESS)

    for ms_i in range(NSxNSESS):
        si, stan_i = sub_idx[ms_i], ms_i + 1
        alpha_loss_ses[ms_i] = a_loss_mouse[si] + alpha_loss_ses_sd * pa("alpha_loss_ses_z", stan_i)
        # Logit-scale add, then squash back to [0,1].
        V_cs_init_ses[ms_i] = inv_logit(
            V_cs_init_mouse_l[si] + V_cs_init_ses_sd * pa("V_cs_init_ses_z", stan_i))
        V_choice_init_ses[ms_i] = inv_logit(
            V_choice_init_mouse_l[si] + V_choice_init_ses_sd * pa("V_choice_init_ses_z", stan_i))
        beta_win_ses[ms_i] = beta_win_mouse[si] + beta_win_ses_sd * pa("beta_win_ses_z", stan_i)
        beta_loss_ses[ms_i] = beta_loss_mouse[si] + beta_loss_ses_sd * pa("beta_loss_ses_z", stan_i)
        pi_lick_init_ses[ms_i] = pi_lick_init_mouse[si] + pi_lick_init_ses_sd * pa("pi_lick_init_ses_z", stan_i)
        side_ses[ms_i] = side_mouse[si] + side_ses_sd * pa("side_ses_z", stan_i)

    all_rows = []
    for ms_i in np.arange(NSxNSESS):
        si, sei, n_trials = sub_idx[ms_i], sess_idx[ms_i], NT_all[ms_i]
        if n_trials <= 0:
            continue

        a_v_cs = inv_logit(a_v_cs_mouse[si])
        a_lick = inv_logit(a_lick_mouse[si])
        a_v_choice = inv_logit(a_v_choice_mouse[si])
        a_loss = inv_logit(alpha_loss_ses[ms_i])

        V_cs, V_choice = V_cs_init_ses[ms_i], V_choice_init_ses[ms_i]
        pi_choice, pi_lick = 0.0, pi_lick_init_ses[ms_i]
        predicted_choices, choices = [], []

        for t in range(int(n_trials)):
            choice, outcome, lick = c[si, sei, t], o[si, sei, t], l[si, sei, t]
            action_sign = 2 * choice - 1

            # Decision time, pre-update: predictions only.
            p_right = inv_logit(side_ses[ms_i] + pi_choice)
            p_chosen = p_right if choice == 1 else 1.0 - p_right

            row = {"mouse": si, "ses": sei, "trial": t, "choices": choice,
                   "outcomes": outcome, "licks": lick, "p_chosen": p_chosen,
                   "predicted_choice": p_right, "predicted_lick": np.nan,
                   "delta_cs": np.nan, "delta_laser": np.nan, "p_lick": np.nan,
                   "side_bias": side_ses[ms_i]}

            if outcome == 1:
                delta_cs = V_cs - V_choice
                V_choice += a_v_choice * delta_cs
                pi_choice = pi_choice + action_sign * beta_win_ses[ms_i] * delta_cs * (1.0 - p_chosen)

                p_lick = inv_logit(pi_lick)          # pre-update, a prediction
                row["predicted_lick"] = p_lick
                row["p_lick"] = p_lick
                row["delta_cs"] = delta_cs

                if lick == 1:
                    delta_laser = 1.0 - V_cs
                    V_cs += a_v_cs * delta_laser
                    pi_lick = ((1.0 - a_lick) * pi_lick
                               + beta_lick_mouse[si] * delta_laser * (1.0 - p_lick))
                else:
                    delta_laser = 0.0 - V_cs
                    V_cs += a_v_cs * delta_laser
                    pi_lick = (1.0 - a_lick) * pi_lick
                row["delta_laser"] = delta_laser
            else:
                delta_cs = 0.0 - V_choice
                V_choice += a_v_choice * delta_cs
                pi_choice = ((1.0 - a_loss) * pi_choice
                             + action_sign * beta_loss_ses[ms_i] * delta_cs * (1.0 - p_chosen))
                row["delta_cs"] = delta_cs

            # Post-update state, matching model_comparison_accu, where QR/QL/V
            # are appended after the update - exact for every trial including
            # the last, since the update has already run.
            row["V_cs"], row["V_choice"] = V_cs, V_choice
            row["pi_choice"], row["pi_lick"] = pi_choice, pi_lick

            predicted_choices.append(p_right)
            choices.append(choice)
            all_rows.append(row)

        acc = np.mean([1 * (ch == (1 * (pc > 0.5)))
                       for ch, pc in zip(choices, predicted_choices)])
        for row in all_rows[-len(choices):]:
            row["acc"] = acc
            row["id"] = si * 100 + sei

    return pd.DataFrame(all_rows)


