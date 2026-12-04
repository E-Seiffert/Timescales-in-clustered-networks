# -*- coding: utf-8 -*-
"""
Code to compute single-neuron and global autocorrelation of spike data from calcium recordings in flat and patterned cultures (For flat cultures: require file with Index, X_pos, Y_pos and file with index, spike_time. For patterned culture require additionally two position files for bottom and top stripes to color code layout). Neurons are binned in time bins of size 50ms.
Creates plot of layout and exemplary rasterplots (100s of activity chosen to be representative of recording)
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path
from tqdm import tqdm

def get_autocorrelation(data, T_max=100, T_min=0, identifier='',color='black', plot=True):
    '''computes single-neuron autocorrelations and mean single-neuron autocorrelation of a neurons x time matrix where the entries indicate spike-count'''
    N,T=np.shape(data)
    mu=np.mean(data, axis=1)
    sigma=np.std(data, axis=1)
    print(np.amin(sigma),np.amax(sigma))
    sigma[sigma==0]=1 #catch neurons w/o activity (contribute 0)
    
    print(np.amin(sigma),np.amax(sigma))
    '''store AC in files'''
    Path('storage').mkdir(parents=True, exist_ok=True)
    for t in tqdm(range(T_min,T_max)):
        if os.path.exists('AC_exp'+identifier+str(t)+'.npy')==False:
            AC=np.mean(np.subtract(data.T,mu)*np.subtract(np.roll(data,t).T,mu),axis=0)/sigma**2
            np.save('storage/AC_single_'+identifier+'_t_'+str(t)+'.npy',AC)
    '''load AC'''
    AC=np.full((N,T_max),0.)
    for t in tqdm(range(T_max)):
        AC[:,t]=np.load('storage/AC_single_'+identifier+'_t_'+str(t)+'.npy')
    '''average over units'''
    AC_avg=np.mean(AC, axis=0)
    '''and plot!'''
    if plot==True:
        fig, ax=plt.subplots()
        fig.set_size_inches(3,2)
        ax.plot(AC_avg, color=color, label='avg AC')
        ax.set_yscale('log')
        ax.set_xticks([0,100],[0,5])
        ax.set_ylabel('single-neuron AC')
        ax.set_xlabel('dt')    
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.set_xlabel('$\\Delta$t in s')
        plt.legend(frameon=False)
        plt.show()
    return AC, AC_avg

def get_global_autocorrelation(data,color='black', plot=True):
    '''computes autocorrelation of the population activity of a neurons x time matrix where the entries indicate spike-count'''
    N,T=np.shape(data)
    data=np.sum(data, axis=0)
    T_max=100
    AC=np.full((T_max),0.)
    mu=np.mean(data)
    sigma=np.std(data)
    for t in range(T_max):
        AC[t]=np.mean(np.subtract(data.T,mu)*np.subtract(np.roll(data,t).T,mu),axis=0)/sigma**2

    if plot==True:
        fig, ax=plt.subplots()
        fig.set_size_inches(3,2)
        ax.plot(AC, color=color, label='avg AC')
        ax.set_yscale('log')
        ax.set_xticks([0,100],[0,5])
        ax.set_ylabel('global autocorrelation')
        ax.set_xlabel('dt')    
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.set_xlabel('$\\Delta$t in s')
        plt.legend(frameon=False)
        plt.show()
    return AC


def analyse_Ctrl(PO_file, DATA_file,identifier, color):
    '''Import data, plot layout and example activity, compute and save single-neuron and global autocorrelation!'''
    POS=np.loadtxt(PO_file, delimiter=',')
    All=np.unique(POS[:,0]).astype(int)
    Path('results').mkdir(parents=True, exist_ok=True)
    Path('plots').mkdir(parents=True, exist_ok=True)
    
    
    ''' Plot layout of the ROIS on culture'''
    
    fig, ax=plt.subplots()
    fig.set_size_inches(3,3)
    ax.scatter(POS[:,1],POS[:,2],color='grey', s=0.1, alpha=0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.set_xlim(0, 1000)
    ax.set_ylim(0, 1000)
    ax.set_yticks([],[])
    ax.set_xticks([],[])
    plt.savefig('plots/Layout_'+identifier+'_.pdf')
    plt.show()
    
    
    '''Plot full activity during first 100s:'''
    DATA=np.loadtxt(DATA_file, delimiter=',', skiprows=1)
    t_max=100
    indices=np.where(DATA[:,1]<t_max)[0]
    fig, ax=plt.subplots()
    fig.set_size_inches(3,2)
    plt.scatter(DATA[indices,1],DATA[indices,0], s=0.01, color=color, alpha=0.4)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_xlabel('time / s')
    ax.set_ylabel('neuron')
    ax.set_xticks([0,100],[0,100])
    ax.set_yticks([],[])
    
    plt.savefig('plots/Raster_'+identifier+'_.pdf')
    plt.show()
    
    '''Create raster with bins of size 50ms:'''
    DATA[:,1]=20*DATA[:,1]
    DATA=DATA.astype(int)
    N=np.amax(All)
    T=int(np.amax(DATA[:,1]))
    raster=np.full((N,T),0)
    raster[DATA[:,0]-1,DATA[:,1]-1]+=1
    
    '''compute single-neuron autocorrelation:'''
    _,AC=get_autocorrelation(raster[All-1,:], T_min=0,T_max=100, identifier=identifier,color=color)
    np.save('results/AC_single_'+identifier+'.npy', AC)
    
    '''compute global autocorrelation:'''
    AC_global=get_global_autocorrelation(raster[All-1,:],color=color)
    np.save('results/AC_global_'+identifier+'.npy', AC_global)


def analyse_Tracks(PO_file,PO_low,PO_top, DATA_file,identifier, color, plot=True):
    '''Import data, plot layout and example activity, compute and save single-neuron and global autocorrelation!'''
    
    POS=np.loadtxt(PO_file, delimiter=',')
    
    PO_low=np.loadtxt('2023_04_28_B_stripes/ROIs_B_outside(bottom)_bands.csv', delimiter=',', skiprows=1)
    PO_top=np.loadtxt('2023_04_28_B_stripes/ROIs_B_inside(top)_bands.csv', delimiter=',', skiprows=1)
    
    All=np.concatenate([PO_low[:,0], PO_top[:,0]]).astype(int)

    '''create repository to store results'''
    Path('results').mkdir(parents=True, exist_ok=True)
    Path('plots').mkdir(parents=True, exist_ok=True)
    
    
    ''' Plot layout of the ROIS on culture'''
    if plot==True:
        fig, ax=plt.subplots()
        fig.set_size_inches(3,3)
        ax.scatter(PO_low[:,1],PO_low[:,2],color='grey', s=0.1, alpha=0.5)
        ax.scatter(PO_top[:,1],PO_top[:,2],color='black', s=0.1, alpha=0.5)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.set_xlim(-3, 3)
        ax.set_ylim(-3, 3)
        ax.set_yticks([],[])
        ax.set_xticks([],[])
        plt.savefig('plots/Layout_'+identifier+'_.pdf')
        plt.show()
    
    
    '''Plot full activity during 100s:'''
    DATA=np.loadtxt(DATA_file, delimiter=',', skiprows=1)
    t_max=100
    indices=np.where(DATA[:,1]<t_max)[0]
    if plot==True:
        fig, ax=plt.subplots()
        fig.set_size_inches(3,2)
        plt.scatter(DATA[indices,1],DATA[indices,0], s=0.01, color=color, alpha=0.4)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.set_xlabel('time / s')
        ax.set_ylabel('neuron')
        ax.set_xticks([0,100],[0,100])
        ax.set_yticks([],[])
        plt.savefig('plots/Raster_'+identifier+'_.pdf')
        plt.show()
    
    '''Create raster with bins of size 50ms:'''
    DATA[:,1]=20*DATA[:,1]
    DATA=DATA.astype(int)
    N=int(np.amax(DATA[:,0]))
    T=int(np.amax(DATA[:,1]))
    raster=np.full((N,T),0)
    raster[DATA[:,0]-1,DATA[:,1]-1]+=1
    
    '''compute single-neuron autocorrelation:'''
    _,AC=get_autocorrelation(raster[All-1,:], T_min=0,T_max=100, identifier=identifier,color=color)
    np.save('results/AC_single_'+identifier+'.npy', AC)
    
    '''compute global autocorrelation:'''
    AC_global=get_global_autocorrelation(raster[All-1,:],color=color)
    np.save('results/AC_global_'+identifier+'.npy', AC_global)

    
    
if __name__=='__main__':
    '''Put in your file names here;)'''
    analyse_Tracks(PO_file='TracksB/PO.csv', PO_low='TracksB/PO_low.csv',PO_top='TracksB/PO_top.csv',DATA_file='TracksB/SpikesData.csv', identifier='TracksB',color= plt.cm.Blues(np.linspace(0, 1,6))[4])
    analyse_Ctrl(PO_file='Control2/PO.csv', DATA_file='Control2/SpikesData.csv', identifier='Ctrl2', color=plt.cm.Oranges(np.linspace(0, 1,6))[3])