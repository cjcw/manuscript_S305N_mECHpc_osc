remote = True

import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd
import sys
from scipy import stats
import seaborn as sns
import pickle as pk
import statsmodels.api as sm
from statsmodels.formula.api import ols


from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import umap
from sklearn.cluster import DBSCAN


import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.decomposition import NMF

import itertools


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
import differenceEstimation as de

#import ccw_krupicLab_manuscript_S305N_hTau_osc_functions as man


import statsmodels.api as sm
from sklearn.decomposition import fastica
from sklearn.manifold import TSNE




script_info = defaults.script_info


# sesh_labels, sample_rate0, sample_rate, sample_rate_trk, batchID_path_dates, batchID_metadata, batchIDs, batchID_group_aniIDs, \
# batchID_ani_shankDepthMapping, batchID_ani_mapping_info, batchID_aniID_mixs, groups, group_colors, groupColors, \
# batchID_sorting_complete, group_bsnms, fontsize, fontsize_title, fontsize_large, fontsize_small, emdStr, imfi_imfTits, \
# imfTit_imfis, nImfs, imf_colors, region_regTits, regTit_colors, batchID_titles = man.get_roots()


hardware_mapping, nDepths, nChannels_npix, ch_shankGroups, nShanks, depths = khf.get_npix_harware_info()

# cellClassification = pd.concat([khf.load_cellClassification(batchID, script_info) for batchID in batchIDs])







def get_X_4_logReg(data, cols=None):
    '''
    Returns:
    X, y
    If cols is provided, ensures X has same columns (including any missing dummies)
    '''
    X = pd.get_dummies(data['fi_0'], prefix='fi_1', drop_first=True)
    X['speed'] = data['speed']
    #X = sm.add_constant(X)
    X = X.astype(float)
    
    # Reindex if we know the original columns
    if cols is not None:
        X = X.reindex(columns=cols, fill_value=0)
    
    y = data['f_t1']
    return X, y


def get_model(data):
    inds = np.flatnonzero(~np.isnan(data['speed']))
    data = data.iloc[inds]
    X, y = get_X_4_logReg(data)
    model_ = sm.MNLogit(y, X)
    model = model_.fit(disp=False)
    return model, X.columns  # return columns used during training


def get_perc_edges_thetaCyHz(obs, edges_perc_thetaCyHz):
    '''
    returns:
    edges_thetaCyHz
    '''
    edges_thetaCyHz = np.array([np.percentile(obs, p) for p in edges_perc_thetaCyHz])
    edges_thetaCyHz[-1] = edges_thetaCyHz[-1]+0.000001 # so maximum is included in last bin 
    return edges_thetaCyHz

def get_pairwiseInds(nBins_thetaCyHz):
    pairwiseInds = np.row_stack([i for i in itertools.product(np.arange(nBins_thetaCyHz), repeat=2)])
    return pairwiseInds

    
def transMat_2_vec1d(transMat, pairwiseInds):
    vec = np.array([transMat[i, j] for i, j in pairwiseInds])
    return vec


def vec1d_2_transMat(vec, pairwiseInds, nBins_thetaCyHz):
    transMat = np.zeros([nBins_thetaCyHz, nBins_thetaCyHz])
    for x, i, j in zip(vec, pairwiseInds[:, 0], pairwiseInds[:, 1]):
        transMat[i, j] = x
    return transMat

def get_transMat_probNorm(transMat_):
        transMat = np.copy(transMat_)
        for i in range(transMat_.shape[0]):
            transMat[i, :] = np.divide(transMat_[i, :], transMat_[i, :].sum())
        return transMat

def get_data_4_transMat(data, edges_thetaCyHz):
    binInds_0, binInds_1 = [np.digitize(data[k], edges_thetaCyHz) - 1 for k in ['freq_0', 'freq_1']]
    data['fi_0'] = binInds_0
    data['fi_1'] = binInds_1
    return data
    
def data_2_transMat(data_, nBins_thetaCyHz, probNorm=True):
    transMat = np.zeros([nBins_thetaCyHz, nBins_thetaCyHz])

    for i_0, i_1 in zip(data_['fi_0'], data_['fi_1']):
        transMat[i_0, i_1] += 1

    if probNorm:
        transMat = get_transMat_probNorm(transMat)
    
    return transMat



def data_2_binned_4_k(data, k, nPercBins, shift_edgemax=True):
    ''' works for any input where _0 and _1 have keys '''
    
    k_0, k_1 = [k+s for s in ['_0', '_1']]
    obs = np.concat(([data[k_] for k_ in [k_0, k_1]]))
    edges_perc = np.linspace(0, 100, nPercBins+1)
    edges = np.array([np.percentile(obs, p) for p in edges_perc])
    if shift_edgemax: 
        edges[-1] += 0.00001
    data['bini_0'] = np.digitize(data[k_0], edges) -1
    data['bini_1'] = np.digitize(data[k_1], edges) -1

    return data



def data_2_transMat_v2(data_, nBins_thetaCyHz, k_bini0='bini_0', k_bini1='bini_1', probNorm=True):
    transMat = np.zeros([nBins_thetaCyHz, nBins_thetaCyHz])

    for i_0, i_1 in zip(data_[k_bini0], data_[k_bini1]):
        transMat[i_0, i_1] += 1

    if probNorm:
        transMat = get_transMat_probNorm(transMat)
    
    return transMat



def data_2_transMat_4_k(data, k, nPercBins, probNorm=True, shift_edgemax=True):
    ''' works for any input where _0 and _1 have keys '''
    
    k_0, k_1 = [k+s for s in ['_0', '_1']]
    obs = np.concat(([data[k_] for k_ in [k_0, k_1]]))
    edges_perc = np.linspace(0, 100, nPercBins+1)
    edges = np.array([np.percentile(obs, p) for p in edges_perc])
    if shift_edgemax: 
        edges[-1] += 0.00001
    data['bini_0'] = np.digitize(data[k_0], edges) -1
    data['bini_1'] = np.digitize(data[k_1], edges) -1

    transMat = np.zeros([nPercBins, nPercBins])
    
    for i_0, i_1 in zip(data['bini_0'], data['bini_1']):
        transMat[i_0, i_1] += 1

    if probNorm:
        transMat = get_transMat_probNorm(transMat)
    
    return transMat



def get_cy_mlps_chain(cy_lapis_chain, trk, lap_medianLickInds):
    cy_mlps_chain = []
    for lapi in cy_lapis_chain:
        if not np.isnan(lapi):
            trki = lap_medianLickInds[int(lapi)]
            if not np.isnan(trki):
                mlp = trk.iloc[trki]['x']
            else:
                mlp = np.nan
        else:
            mlp = np.nan
        cy_mlps_chain.append(mlp)
    cy_mlps_chain = np.array(cy_mlps_chain)
    return cy_mlps_chain


def get_states_norm(states, pairwiseInds, nBins_thetaCyHz):
    states_norm = []
    for state in states:
        transMat = vec1d_2_transMat(state, pairwiseInds, nBins_thetaCyHz)
        transMat = get_transMat_probNorm(transMat)
        state_norm = transMat_2_vec1d(transMat, pairwiseInds)
        states_norm.append(state_norm)
    states_norm = np.vstack(states_norm)
    return states_norm




def plot_thetaCyFreqHist_4_aniID(aniID, group, edges_f, bsnm_kData, imfTit_amp, percThresh_high=80, alpha=1, yShift=0, 
                                 return_kCounts=True):
    '''
    if return_kCounts:
    returns:
    cens, kCounts
    '''
    imfi_amp = imfTit_imfis[imfTit_amp]
    bsnms = np.array([bsnm for bsnm in list(bsnm_kData) if aniID in bsnm])
    obs_all = []
    obs_highAmp = []
    for bsnm in bsnms:
        data = bsnm_kData[bsnm]['data']
        obs_all.append(np.array(data['freq_0']))
        
        amps = np.array(data['imfi_'+str(imfi_amp)+'_amp_0'])
        inds = np.flatnonzero(amps > np.nanpercentile(amps, percThresh_high))
        obs_highAmp.append(np.array(data.iloc[inds]['freq_0']))
    obs_all = np.concat(obs_all)
    obs_highAmp = np.concat(obs_highAmp)
    kCounts = {} 
    for k, obs_ in zip(['all', 'high_'+imfTit_amp], [obs_all, obs_highAmp]):
        
        
        cens, counts, _ = kbf.get_hist(obs_, edges_f, norm=True)
        
        kCounts[k] = counts
        
        x, y = kbf.get_xy_4_histFill(cens, counts)
        if k == 'all':
            plt.fill_between(x, np.zeros_like(x)+yShift, y+yShift, color=group_colors[group], zorder=2, alpha=alpha)
            #plt.fill_between(cens, np.zeros_like(cens), counts, color=group_colors[group], zorder=2)
            fmax = np.percentile(obs_, 95)
            plt.vlines(fmax, yShift, yShift+y.max(), linestyles=':', lw=2, color=group_colors[group])
        else:
            #plt.plot(cens, counts, color='k', zorder=3)
            plt.plot(x, y+yShift, color='k', zorder=3)
            fmax = np.percentile(obs_, 95)
            plt.vlines(fmax, yShift, yShift+y.max(), linestyles=':', lw=2, color='k')
    if return_kCounts:
        return cens, kCounts


def plot_transMat(transMat, cmap='viridis', vmin=None, vmax=None, square=True, cbar=False, lohi=True,
                  from_vec=False, pairwiseInds=None, nBins_thetaCyHz=None, norm_transProb=False,
                  xlabel_2add=None, ylabel_2add=None, xlabel_ticks=['slow', 'fast'], ylabel_ticks=['slow', 'fast'],
                  add_xticks=True, add_yticks=True, add_xlabel=True, add_ylabel=True, fontsize=12, grid=True, color_grid='k', lw_grid=1):
    '''
    This will transpose the transition matrix for plotting purposes only - as from is more intuitively along the horizontal-axis
    '''

    if not lohi:
        raise ValueError('we are going lohi...')
    
    if from_vec:
        transMat = vec1d_2_transMat(transMat, pairwiseInds, nBins_thetaCyHz)

    if lohi:
        transMat = np.vstack([transMat[fi, ::-1] for fi in range(transMat.shape[0])])

    if norm_transProb:
        for fi in range(transMat.shape[0]):
            norm = transMat[fi, :].sum()
            if norm != 0:
                transMat[fi, :] = np.divide(transMat[fi, :], norm)
                
    
    transMat_T = transMat.T

    

    
    nDim_x, nDim_y = transMat_T.shape
    
    sns.heatmap(transMat_T, cmap=cmap, vmin=vmin, vmax=vmax, square=square, cbar=cbar)
    if grid:
        plt.vlines(np.arange(nDim_x)[1:], 0, nDim_y, color=color_grid, lw=lw_grid)
        plt.hlines(np.arange(nDim_y)[1:], 0, nDim_x, color=color_grid, lw=lw_grid)
    
    
    if add_xticks:
        plt.xticks([0.5, nDim_x-0.5], xlabel_ticks, fontsize=fontsize, color='k')
    if add_yticks:
        #plt.yticks([0.5, nDim_x-0.5], ylabel_ticks, fontsize=fontsize, color='k')
        plt.yticks([0.5, nDim_x-0.5], ylabel_ticks[::-1], fontsize=fontsize, color='k')
    if add_xlabel:
        if xlabel_2add:
            plt.xlabel(xlabel_2add, fontsize=fontsize, color='k')
        else:
            plt.xlabel('Theta cy. freq. [N]', fontsize=fontsize, color='k')
    if add_ylabel:
        if ylabel_2add:
            plt.ylabel(ylabel_2add, fontsize=fontsize, color='k')
        else:
            plt.ylabel('Theta cy. freq. [N+1]', fontsize=fontsize, color='k')





def get_freqDist_simulated_binis_(transMat, nBins_thetaCyHz, nIterations=10000):
    '''
    returns:
    obs, cens, counts
    '''
    
    fis = np.arange(nBins_thetaCyHz)
    
    transMat = get_transMat_probNorm(transMat)
    
    obs = []
    for fi in range(nBins_thetaCyHz):
        f_sim = [fi]
        for _ in range(nIterations):
            f_0 = f_sim[-1]
            f_1 = np.random.choice(fis, p=transMat[f_0, :])
            f_sim.append(f_1)
        obs.append(f_sim)
    obs = np.concat(obs)
    edges = np.arange(-0.5, nBins_thetaCyHz+0.5, 1)
    cens, counts, _ = kbf.get_hist(obs, edges, norm=True)
    return obs, cens, counts


