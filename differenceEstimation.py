import numpy as np
import scipy
import matplotlib.pyplot as plt
import pandas as pd

fontsizes={'reg' : None, 'stage' : None, 'tSC' : None, 'x' : None, 'y' : None}

def edges2cens(edges):
    cens = np.convolve(edges,[.5,.5],'same')
    cens = cens[1::]
    return cens

def cens2edges(cens):
    d = np.diff(cens)/2.
    edges = np.add(cens, d[0])
    edges = np.concatenate([[cens[0]-d[0]], edges])
    return edges

def hist(data, bins, weights=None):
    counts, edges = np.histogram(data, bins, weights=weights)
    cens = edges2cens(edges)
    return counts, cens, edges

def random_sign():
    return np.random.choice([-1, 1], 1)[0]

def get_xy_4_histFill(cens, Ys):
    edges = cens2edges(cens)

    x=[]
    y=[]
    for i in range(1, cens.shape[0]):
        x.append([edges[i], edges[i]])
        y.append([Ys[i-1], Ys[i]])

    x = np.concatenate([[edges[0], edges[0], edges[1]], np.concatenate(x), [edges[-2], edges[-1], edges[-1]]])
    y = np.concatenate([[0, Ys[0], Ys[0]], np.concatenate(y), [Ys[-1], Ys[-1], 0]])

    return x, y

def sd_smooth(x, smoothSDs=1, axis=0):
    return scipy.ndimage.filters.gaussian_filter1d(x, smoothSDs, axis=axis)

def fix_data_for_de(data, y, f=np.concatenate):
    for k in data:
        data[k] = f(data[k])
    if y is not None:
        data[y] = data[y].astype(float)
    data = pd.DataFrame(data)
    return data

def get_meanDiffs4idxi(idxi, data, x, y, id_col=None, paired=False, nBootStrap=2000,
                       nShuffles=1000, shuffleProp=None):
    ''' difference estimation plot. for a single comparison/element in idx
    this returns a vector of length nShuffles (how many times u shuffle the group identities)
    which is used to make a histogram for the difference estimation plot

    b, a = idxi
    a-b

    '''
    #
    if shuffleProp is not None:
        ''' here need to cal total number of shuffle combos to define nShuffles'''
        print('ccw to code this')
        #nShuffles=
    ''' for now - randomly shuffle group IDs and calculate mean differences'''
    #
    #
    b, a = idxi
    '''a-b'''
    #
    if paired:
        if id_col is None:
            print('if using paired test, need to specify id_col')
            return
        else:
            prepInfo={}
            for group in [a, b]:
                prepInfo[group] = {}
                groupInds = np.where(data[x]==group)[0]
                #data.iloc[groupInds][id_col].ravel()
                prepInfo[group]['pairIDs'] = np.array(data.iloc[groupInds][id_col])
                prepInfo[group]['y'] = np.array(data.iloc[groupInds][y])
            #
            obs = [[], []] # a, b
            for ia, id_a in enumerate(prepInfo[a]['pairIDs']):
                try:
                    matchInd = np.where(prepInfo[b]['pairIDs']==id_a)[0][0]
                except:
                    continue
                #
                obs[0].append(prepInfo[a]['y'][ia])
                obs[1].append(prepInfo[b]['y'][matchInd])

            obs = np.row_stack(obs)
            meanDiff0 = np.nanmean(obs[0])-np.nanmean(obs[1])
            n = obs.shape[1]
            meanDiffs = []
            for shi in range(nShuffles):
                swapInds = np.where([np.random.choice([True, False]) for i in range(n)])[0]
                keepInds = np.setdiff1d(np.arange(n), swapInds)
                a_ = np.concatenate([obs[0, keepInds], obs[1, swapInds]])
                b_ = np.concatenate([obs[1, keepInds], obs[0, swapInds]])
                meanDiffs.append(meanDiff0 - (np.nanmean(a_)-np.nanmean(b_)))
    #
    else:
        obs = []
        for group in a, b:
            obs.append(np.array(data[y])[np.where(data[x] == group)[0]])

        null = np.concatenate(obs) # null distribution

        leastObs = np.min([len(obs[0]), len(obs[1])])
        if nBootStrap > leastObs:
            nBootStrap = leastObs

        meanDiff0 = np.nanmean(obs[0]) - np.nanmean(obs[1])
        meanDiffs = []
        for shi in range(nShuffles):
            null_a, null_b = [np.nanmean(np.random.choice(null, nBootStrap, replace=True)) for i in range(2)]
            meanDiffs.append(meanDiff0 - (null_a - null_b))
            #boot_a, boot_b = [np.nanmean(np.random.choice(obs[i], nBootStrap, replace=True)) for i in range(2)]
            #meanDiffs.append((boot_a - boot_b) - (null_a - null_b))
    meanDiffs = np.array(meanDiffs)
    return meanDiffs


def _get_diffEsts(args):
    '''
    Used in get_meanDiffs_2D
    '''
    A, B, i, paired = args
    data = {'x' : [], 'y' : []}
    if paired:
        data['id_col'] = []
    for k, X in zip(['A', 'B'], [A, B]):
        obs = X[:, i]
        data['y'].append(obs)
        data['x'].append(np.repeat(k, len(obs)))
        if paired:
            data['id_col'].append(np.arange(len(obs)))
    data = fix_data_for_de(data, 'y')
    if paired:
        diffEsts = get_meanDiffs4idxi(['B', 'A'], data, 'x', 'y', id_col='id_col', paired=paired)
    else:
        diffEsts = get_meanDiffs4idxi(['B', 'A'], data, 'x', 'y')
    return diffEsts, i

def get_meanDiffs_2D(A, B, paired=False, nProcesses=1):
    '''
    A - B
    gives meanDiffs list of length corresponding to A.shape[1] (which should match B.shape)

    returns:
    dimDiffs
    '''
    nA, nDim_A = A.shape
    nB, nDim_B = B.shape

    if not nDim_A == nDim_B:
        raise ValueError('Different number of dimensions for A and B')
    if paired and nA != nB:
        raise ValueError('Number of observations for A and B should be the same if paired=True')
    nDim = nDim_A
    del nDim_A, nDim_B

    if nProcesses != 1:
        import multiprocessing
        import multiprocessing.pool
        class NoDaemonProcess(multiprocessing.Process):
            def _get_daemon(self):
                return False
            def _set_daemon(self, value):
                pass
            daemon = property(_get_daemon, _set_daemon)
        class _pool(multiprocessing.pool.Pool):
            Process = NoDaemonProcess

    if nProcesses == 1:
        dim_outputs = [_get_diffEsts(args) for args in [[A, B, i, paired] for i in range(nDim)]]
    else:
        pool = _pool(nProcesses)
        dim_outputs = pool.map(_get_diffEsts, [[A, B, i, paired] for i in range(nDim)])
        pool.close()
        pool.join()

    dim_is = np.array([dim_outputsi[1] for dim_outputsi in dim_outputs])
    dimDiffs = [dim_outputs[np.flatnonzero(dim_is == i)[0]][0] for i in range(nDim)]

    return dimDiffs


def plot_dimDiffs_2D(dimDiffs, x=None, color='gray', confInt=97.5, dimWeights=None, alpha=0.5, lw=3, zorder=2, plot_data=True, hist=False, return_data=False):
    '''
    
    if return_data:
        returns:
        m, err_lo, err_hi
    '''
    if x is None:
        x = np.arange(len(dimDiffs))

    if dimWeights is None:
        m = np.array([np.nanmean(dimDiffsi) for dimDiffsi in dimDiffs])
        err_lo, err_hi = [np.array([np.nanpercentile(dimDiffsi, p) for dimDiffsi in dimDiffs]) for p in [(100-confInt), confInt]]
    else:
        m = np.array([np.nansum(np.multiply(dimDiffsi, dimWeightsi) / np.nansum(dimWeightsi)) for dimDiffsi, dimWeightsi in zip(dimDiffs, dimWeights)])
        err_lo, err_hi = [np.array([np.nanpercentile(dimDiffsi, p, weights=dimWeightsi, method='inverted_cdf') \
                                    for dimDiffsi, dimWeightsi in zip(dimDiffs, dimWeights)]) for p in [(100-confInt), confInt]]

    if plot_data:
        plt.hlines(0, x[0], x[-1], linestyles='--', color='gray', zorder=zorder-1)
        if hist:
            x_, y_ = get_xy_4_histFill(x, m)
            y_lo, y_hi = [get_xy_4_histFill(x, err_)[1] for err_ in [err_lo, err_hi]]
            plt.fill_between(x_, y_lo, y_hi, color=color, alpha=alpha, zorder=zorder)          
            plt.plot(x_, y_, color='k', lw=2, zorder=zorder)
        else:
            plt.fill_between(x, err_lo, err_hi, color=color, alpha=alpha, zorder=zorder)
            plt.plot(x, m, color='k', lw=2, zorder=zorder)

    if return_data:
        return m, err_lo, err_hi


def plot_meanDiff(meanDiffs, color='gray', weights=None, confInt=97.5, xshift=0., smooth=[True, 3], nHistBins=100, alpha=0.5,
                  ms=12, lw=3, zorder=2, plot_hist=False, lw_hist=2):
    # plots the difference estimation obtained in get_meanDiffs4idxi
    if meanDiffs is not None:
        confInts = [np.percentile(meanDiffs, p) for p in [(100-confInt), 50, confInt]]

        minBinEdge = np.min(meanDiffs) #- np.abs(confInts[0]-np.min(meanDiffs))
        maxBinEdge = np.max(meanDiffs) #+ np.abs(confInts[-1]-np.max(meanDiffs))

        extend = 0 #[0., (maxBinEdge-minBinEdge)*0.01][plot_hist]

        counts, cens, edges = hist(meanDiffs, np.linspace(minBinEdge-extend, maxBinEdge+extend, nHistBins), weights=weights)
        counts = np.divide(counts, np.sum(counts, dtype=float))
        if smooth[0]:
            counts = sd_smooth(counts, smooth[1])
        #
        counts += xshift
        #
        zero = [np.min(counts), xshift][plot_hist]
        plt.plot(zero, confInts[1], 'o', color='k', ms=ms, zorder=zorder+1)
        plt.vlines(x=zero, ymin=confInts[0], ymax=confInts[2], color='k', lw=lw, zorder=zorder+1)

        if not np.array_equal(meanDiffs, np.zeros_like(meanDiffs)):
            if plot_hist:
                x, y = get_xy_4_histFill(cens, counts)
                #x = x[1:-1]
                y = np.concatenate([[xshift], y[1:-1], [xshift]])
                plt.plot(y, x, color=color, zorder=zorder, lw=lw_hist)
                #plt.fill_between(y, np.zeros_like(x)+xshift, x, color=color, alpha=alpha, zorder=zorder) #charlie
                plt.fill_betweenx(x, y, xshift, color=color, alpha=alpha, zorder=zorder) # Kou
                
            else:
                plt.fill_betweenx(cens, counts, xshift, color=color, alpha=alpha, zorder=zorder) # Kou
                #plt.fill(counts, cens, color=color, alpha=alpha, zorder=zorder) # Charlie



def plot_diffEsts(diffs, colors, xLabs=None, xWeights=None, fontsizes=fontsizes, color_x=False, confInt=97.5, nHistBins=100, insigcolor=[True, 'gray'],
                  ms=10, lw=2.5, alpha=0.7, smooth=[True, 3], plot_hist=False, d=None, y_null=0, color_null='gray', space=0.05, lw_hist_2force=None):
    #
    
    xExt=1
    gap=[0.05, 0.2][plot_hist]
    n = len(diffs)
    
    #
    stageXs = np.array([si*space for si in range(n)])
    stageXs = np.add(stageXs, np.cumsum(np.repeat(gap, n)))

    if xWeights is None:
        xWeights = [None]*len(diffs)



    #yRange = np.round(np.round(np.max(np.abs([d for d in diffs if d is not None])), 3), 1)
    #yRange = np.round(np.max([np.abs(d).max() for d in diffs if d is not None]), 3)

    # should never have NAs here - unless for weighted??
    #yRange = np.nanmax([np.nanmax(np.abs(d)) for d in diffs if d is not None])
    yRange = np.max([np.abs(d).max() for d in diffs if d is not None])

    for diff in diffs:
        if diff is not None:
            if np.isnan(diff.max()):
                print(diff)

    plt.ylim(-yRange, yRange)
    if xLabs is not None:
        plt.xticks(stageXs, xLabs, fontweight='bold', fontsize=fontsizes['x'])
    #
    if color_x and xLabs is not None:
        for xi, color in enumerate(colors):
            plt.gca().get_xticklabels()[xi].set_color(color)
        #
    if d is not None:
        extend = (stageXs[1]-stageXs[0])*d
        xmin = stageXs[0]-extend
        xmax = stageXs[-1]+extend
    else:
        xmin = stageXs[0]-(space*xExt)
        xmax = stageXs[-1]+(space*xExt)
        
    plt.hlines(y=y_null, xmin=xmin, xmax=xmax, linestyles='--', color=color_null)
    for i, diffsi in enumerate(diffs):
        if diffsi is not None:
            if insigcolor[0]:
                # will color them insigcolor[1] if they are insignificant
                m = np.mean(diffsi)

                minConf, maxConf = [np.percentile(diffsi, p) for p in [(100-confInt), confInt]]
                if np.sign(m) >= 0:
                    color = [insigcolor[1], colors[i]][int(minConf > 0)]
                else:
                    color = [insigcolor[1], colors[i]][int(maxConf < 0)]
            else:
                color = colors[i]
            weights = xWeights[i]
            if lw_hist_2force is not None:
                lw_hist = lw_hist_2force
            else:
                lw_hist = [2, 0][plot_hist]
            plot_meanDiff(diffsi, color=color, weights=weights, confInt=confInt, xshift=stageXs[i], smooth=smooth, lw_hist=lw_hist,
                          nHistBins=nHistBins, alpha=alpha, ms=ms, lw=lw, zorder=2, plot_hist=plot_hist)
    #
    return stageXs


def get_pStr_diffEsts(diffs, null=0., nComps=1, two_sided=True, str_nonSig='n.s.'):

    nSides = [1, 2][two_sided]
    if np.median(diffs) > null:
        percs = (100-np.array([95, 99, 99.9]))/(nSides*nComps)
        def sig_test(percVal):
            return percVal > null
    else:
        percs = 100-(100-np.array([95, 99, 99.9]))/(nSides*nComps)
        def sig_test(percVal):
            return percVal < null

    pStr = np.array([str_nonSig, '*', '**', '***'])[np.concatenate([[True], [sig_test(np.percentile(diffs, p)) for p in percs]])][-1]
    return pStr


# def print_pStr_diffEsts(meanDiffs, return_str=False, null=0., nComps=1, two_sided=True):

#     nSides = [1, 2][two_sided]
#     if np.median(meanDiffs) > null:

#         percs = (100-np.array([95, 99, 99.9]))/(nSides*nComps)
#         def sig_test(percVal):
#             return percVal > null
#     else:
#         percs = 100-(100-np.array([95, 99, 99.9]))/(nSides*nComps)
#         def sig_test(percVal):
#             return percVal < null

#     pStr = np.array(['n.s.', '*', '**', '***'])[np.concatenate([[True], [sig_test(np.percentile(meanDiffs, p)) for p in percs]])][-1]
#     if return_str:
#         return pStr
#     print(pStr)

def plot_beeswarm(obs, color='gray', nHistBins=100, sh=1, ms=2, edges=None, symetrical=True,
                  alpha=0.5, marker='o', xShift=0, smoothSDs=2, expFactor=1, zorder=2, plot=True):

    if edges is None:
        d = np.nanstd(obs)*0.1
        edges = np.linspace(np.nanmin(obs)-d, np.nanmax(obs)+d, nHistBins+1)

    cens, counts, _ = hist(obs, edges)
    counts = sd_smooth(counts, smoothSDs)

    counts = np.divide(counts, counts.max())

    binInds = np.digitize(obs, edges)-1

    x = np.zeros_like(obs)
    for bi in np.unique(binInds):
        if bi >= len(counts):
            continue
        for i in np.where(binInds==bi)[0]:
            if symetrical:
                x[i] = counts[bi]*sh*np.random.random()*random_sign()
            else:
                x[i] = counts[bi]*sh*np.random.random()

    x += xShift
    if plot:
        plt.plot(x, obs, marker, lw=0, ms=ms, color=color, alpha=alpha, zorder=zorder)
    else:
        return x, obs

''' example:

data['strength'] = data['strength'].astype(float)

data is your dataframe used for dabest
idx, x, y, id_col are the same as in dabest fuctions


meanDiffs = [get_meanDiffs4idxi(idxi, data, x, y, id_col, nShuffles=1000, shuffleProp=None) for idxi in idx]


colors = np.repeat('red', len(idx))

plot_diffEsts(meanDiffs, colors, xLabs=None, confInt=97.5, insigcolor=[False, 'gray'])

'''
