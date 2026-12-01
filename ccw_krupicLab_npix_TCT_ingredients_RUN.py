
remote = True

import os
import sys
import pickle as pk

import numpy as np
import pandas as pd

# Path setup
if remote:
    path_functions = 'C:/Users/Marino/Documents/ccw/py/'
else:
    path_functions = '/Users/Marino/Documents/ccwilliams/py/'

sys.path.append(path_functions)


import emd
import tmEMD as temd


import ccw_krupicLab_baseFunctions as kbf
import ccw_krupicLab_npix_handlingFunctions as khf
import ccw_krupicLab_npix_personalDefaults as defaults
import ccw_krupicLab_manuscript_S305N_hTau_osc_functions as man
import ccw_krupicLab_npix_TCT_functions as ctf




script_info = defaults.script_info

sesh_labels, sample_rate0, sample_rate, sample_rate_trk, batchID_path_dates, batchID_metadata, batchIDs, batchID_group_aniIDs, \
batchID_ani_shankDepthMapping, batchID_ani_mapping_info, batchID_aniID_mixs, groups, group_colors, groupColors, \
batchID_sorting_complete, group_bsnms, fontsize, fontsize_title, fontsize_large, fontsize_small, emdStr, imfi_imfTits, \
imfTit_imfis, nImfs, imf_colors, region_regTits, regTit_colors, batchID_titles = man.get_roots()

hardware_mapping, nDepths, nChannels_npix, ch_shankGroups, nShanks, depths = khf.get_npix_harware_info()

#cellClassification = pd.concat([khf.load_cellClassification(batchID, script_info) for batchID in batchIDs])

implantRegion_splitID_info = man.get_spks_implantRegion_splitID_info()








script_id = 'thetaCyHz_markovModel_ingredients'


# load version settings
path_output, v, minchain, use_floor = [defaults.script_info[script_id][k] for k in ['path_output', 'v', 'minchain', 'use_floor']]

# note the above inputs can be fetched here:
# script_info['thetaCyHz_markovModel_ingredients'] = {'v' : '1', 
#                                                     'path_output' : path_derivitives+'thetaCyHz_markovModel/ingredients/', 
#                                                     'minchain' : 4, 
#                                                     'use_floor' : False
#                                                    }



def run_for_path_date(path_date): 


    seshi = 0
    #env = '2D'
    bsnm = khf.get_bsnm(path_date)
    
    batchID = kbf.get_batchID_4_bsnm(bsnm, batchID_path_dates)
    path_date = kbf.get_path_date_4_bsnm(bsnm, batchID_path_dates[batchID])
    path_root = khf.path_date_2_path_root(path_date)
    metadata = batchID_metadata[batchID]

    
    folder_sesh = khf.get_folder_seshs(path_date)[seshi]

    # env_folder_sesh = khf.get_env_folder_sesh(path_date, batchID)
    # folder_sesh = env_folder_sesh[env]
    
    
    bsnmSeshStr = khf.get_bsnmSeshStr(bsnm, folder_sesh)
    
    
    trk = khf.load_trk_(bsnm, path_root)

    protocol_ = kbf.get_protocol_(bsnm, metadata)
                
    edges_trk_lfp = kbf.cens2edges(trk['time_lfp'])
    
    timeAx_mins, reward_coordinate, lap_windows, lap_rewardeds, lap_trialNs, lickInds, inds_before_reward, \
    inds_after_reward, lap_medianLickInds, metrics, trial_windows = kbf.get_beh_1D_protocol_(trk, protocol_, use_floor)
    # replace None MLPs to np.nan
    inds_noMLP = np.array([i for i, x in enumerate(lap_medianLickInds) if x is None])
    lap_medianLickInds[inds_noMLP] = np.nan
    
    imfs, IP, IA, IF, cycles, cycles6, cyFreqs, cySpeeds, cyImfAmps = man.load_figure_2_cycle_stuff_(bsnm, seshi, return_IP=True)
    
    # spike_clusters, spike_times, _ = khf.get_spike_times(path_date, seshi, sorting_complete)
    # cell_info = kbf.get_cell_info_(path_date, sorting_complete, ani_shankDepthMapping, metadata, ani_mapping_info, 
    #                                ch_shankGroups, hardware_mapping, script_info, cellClassification, batchID)
    
    data = {}
    for k in ['freq_0', 'freq_1', 'speed_0', 'speed_1']:
        data[k] = []
    for imfi in range(nImfs):
        for k in ['imfi_'+str(imfi)+'_amp_'+n for n in ['0', '1']]:
            data[k] = []
    for k in ['cySt_0', 'cyEn_0', 'cySt_1', 'cyEn_1', 'lapi', 'mlp', 'n_in_chain', 'chaini']:
        data[k] = []
        
    
    cyChain = kbf.get_cyChain(cycles)
    
    inds_edge = kbf.get_cyChain_inds_edge(cyChain)
    edgeInds = kbf.get_cyChain_edgeInds(inds_edge)
    
    for chaini, sten in enumerate(edgeInds):
        st, en = sten
        nInChain = int(cyChain[st])
        if not nInChain >= minchain:
            continue
    
        cyFreqs_chain = cyFreqs[st:en+1]
        cyImfAmps_chain = cyImfAmps[st:en+1, :]
        cySpeeds_chain = cySpeeds[st:en+1]
        
        cyTrkInds_chain = np.digitize(cycles[st:(en+1), 1], edges_trk_lfp)-1
        cy_lapis_chain = np.array([kbf.get_lapi_4_trkInd(trkInd, lap_windows) for trkInd in cyTrkInds_chain])
        cy_mlps_chain = ctf.get_cy_mlps_chain(cy_lapis_chain, trk, lap_medianLickInds)
    
    
        for k, x in zip(['freq_0', 'freq_1', 'speed_0', 'speed_1', 
                         'cySt_0', 'cyEn_0', 'cySt_1', 'cyEn_1', 
                         'lapi', 'mlp', 'n_in_chain', 'chaini'], 
                        [cyFreqs_chain[:-1], cyFreqs_chain[1:], cySpeeds_chain[:-1], cySpeeds_chain[1:], 
                         cycles[st:en, 0], cycles[st:en, 1], cycles[(st+1):(en+1), 0], cycles[(st+1):(en+1), 1], 
                         cy_lapis_chain[:-1], cy_mlps_chain[:-1], np.repeat(nInChain, nInChain-1), np.repeat(chaini, nInChain-1)]):
            data[k].append(x)
        for n, cyImfAmps_chain_n in zip(['0', '1'], [cyImfAmps_chain[:-1, :], cyImfAmps_chain[1:, :]]):
            for imfi in range(nImfs):
                data['imfi_'+str(imfi)+'_amp_'+n].append(cyImfAmps_chain_n[:, imfi])
        
    for k in data:
        data[k] = np.concat(data[k])
    data = pd.DataFrame(data)

    kOutputs = {}
    for k, x in zip(['data', 'lap_windows', 'cycles', 'cyChain'], 
                    [data, lap_windows, cycles, cyChain]):
        kOutputs[k] = x
    

    saveStr = khf.get_saveStr(script_id, v)
    filename =  bsnmSeshStr+'.'+saveStr

    os.chdir(path_output)
    kbf.save_pickle(filename, kOutputs)
    

#path_dates = np.concat([batchID_path_dates[batchID] for batchID in batchID_path_dates])


path_dates = batchID_path_dates['batch20e']


# split_path_dates = kbf.get_split_list(path_dates, nPerSplit=np.ceil(len(path_dates)/4).astype(int))
# spliti = 3
# print('-------', 'spliti='+str(spliti), '-------')


if __name__ == '__main__':
    
    for path_date in path_dates: #split_path_dates[spliti]:
        print(path_date)
        #try:
        run_for_path_date(path_date)
        kbf.print_time('saved '+path_date+'  :   ')
        # except KeyboardInterrupt:
        #     raise KeyboardInterrupt
        # except:
        #     print('fail...')
        #     continue 