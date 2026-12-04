# -*- coding: utf-8 -*-
"""
Code to plot ACs and tau_eff for 4 flat and 4 patterned cultures each.

"""

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

'''create folder for figures if not there'''
Path('plots').mkdir(parents=True, exist_ok=True)

def get_tau(AC):
    '''integration by upper sum, clipping of at 4s to exclude resurrection, removing AC(0)=1 and setting negative values to 0. Dividing by 20 to set units to seconds'''
    return np.sum(np.clip(AC[1:80], a_min=0, a_max=1))/20

'''load data'''
AC_single_TracksB=np.load('results/AC_single_TracksB.npy')
AC_single_TracksA=np.load('results/AC_single_TracksA.npy')
AC_single_TracksC=np.load('results/AC_single_TracksC.npy')
AC_single_Tracks0=np.load('results/AC_single_Tracks0.npy')
AC_single_Ctrl1=np.load('results/AC_single_Ctrl1.npy')
AC_single_Ctrl2=np.load('results/AC_single_Ctrl2.npy')
AC_single_Ctrl3=np.load('results/AC_single_Ctrl3.npy')
AC_single_Ctrl4=np.load('results/AC_single_Ctrl4.npy')




AC_global_TracksB=np.load('results/AC_global_TracksB.npy')
AC_global_TracksA=np.load('results/AC_global_TracksA.npy')
AC_global_TracksC=np.load('results/AC_global_TracksC.npy')
AC_global_Tracks0=np.load('results/AC_global_Tracks0.npy')
AC_global_Ctrl1=np.load('results/AC_global_Ctrl1.npy')
AC_global_Ctrl2=np.load('results/AC_global_Ctrl2.npy')
AC_global_Ctrl3=np.load('results/AC_global_Ctrl3.npy')
AC_global_Ctrl4=np.load('results/AC_global_Ctrl4.npy')

'''compute tau_eff'''
tau_single_TracksA=get_tau(AC_single_TracksA)
tau_single_TracksB=get_tau(AC_single_TracksB)
tau_single_TracksC=get_tau(AC_single_TracksC)
tau_single_Tracks0=get_tau(AC_single_Tracks0)

tau_single_Ctrl1=get_tau(AC_single_Ctrl1)
tau_single_Ctrl2=get_tau(AC_single_Ctrl2)
tau_single_Ctrl3=get_tau(AC_single_Ctrl3)
tau_single_Ctrl4=get_tau(AC_single_Ctrl4)

tau_global_TracksA=get_tau(AC_global_TracksA)
tau_global_TracksB=get_tau(AC_global_TracksB)
tau_global_TracksC=get_tau(AC_global_TracksC)
tau_global_Tracks0=get_tau(AC_global_Tracks0)

tau_global_Ctrl1=get_tau(AC_global_Ctrl1)
tau_global_Ctrl2=get_tau(AC_global_Ctrl2)
tau_global_Ctrl3=get_tau(AC_global_Ctrl3)
tau_global_Ctrl4=get_tau(AC_global_Ctrl4)


taus=((tau_single_TracksB,tau_single_TracksA,tau_single_TracksC,tau_single_Tracks0),(tau_global_TracksB,tau_global_TracksA,tau_global_TracksC,tau_global_Tracks0),(tau_single_Ctrl1,tau_single_Ctrl2,tau_single_Ctrl4,tau_single_Ctrl3),(tau_global_Ctrl1,tau_global_Ctrl2,tau_global_Ctrl4,tau_global_Ctrl3))
tau_mean=np.mean(taus, axis=1)
tau_std=np.std(taus, axis=1)

'''set colors'''
colors_B = plt.cm.Blues(np.linspace(0, 1,6))
colors_O = plt.cm.Oranges(np.linspace(0, 1,6))

'''plot tau_eff'''
fig, ax=plt.subplots(ncols=2)
fig.set_size_inches(5,4)

ax[0].errorbar((0,1), tau_mean[0:4:2], tau_std[0:4:2], fmt='.', linewidth=2, capsize=6,color='grey')
ax[0].scatter(1, tau_single_Ctrl1, color=colors_O[4], alpha=1)
ax[0].scatter(1, tau_single_Ctrl2, color=colors_O[3], alpha=1)
ax[0].scatter(1, tau_single_Ctrl4, color=colors_O[5], alpha=1)
ax[0].scatter(1, tau_single_Ctrl3, color=colors_O[2], alpha=1)
ax[0].scatter(0, tau_single_TracksB, color=colors_B[4], alpha=1)
ax[0].scatter(0, tau_single_TracksA, color=colors_B[3], alpha=1)
ax[0].scatter(0, tau_single_TracksC, color=colors_B[2], alpha=1)
ax[0].scatter(0, tau_single_Tracks0, color=colors_B[5], alpha=1)
ax[0].set_yticks([0,0.0025,0.005,0.0075],[0,2.5,5,7.5]) #set axis to ms
ax[1].errorbar((0,1), tau_mean[1:4:2], tau_std[1:4:2], fmt='.', linewidth=2, capsize=6,color='grey')
ax[1].scatter(1, tau_global_Ctrl1, color=colors_O[4], alpha=1)
ax[1].scatter(1, tau_global_Ctrl2, color=colors_O[3], alpha=1)
ax[1].scatter(1, tau_global_Ctrl4, color=colors_O[5], alpha=1)
ax[1].scatter(1, tau_global_Ctrl3, color=colors_O[2], alpha=1)
ax[1].scatter(0, tau_global_TracksB, color=colors_B[4], alpha=1)
ax[1].scatter(0, tau_global_TracksA, color=colors_B[3], alpha=1)
ax[1].scatter(0, tau_global_TracksC, color=colors_B[2], alpha=1)
ax[1].scatter(0, tau_global_Tracks0, color=colors_B[5], alpha=1)
ax[0].set_xlim(left=-0.5, right=1.5)
ax[1].set_xlim(left=-0.5, right=1.5)
ax[0].spines['right'].set_visible(False)
ax[0].spines['top'].set_visible(False)
ax[0].set_ylabel('$\\tau_{\\text{eff}}-1$ / ms')
ax[0].set_xlabel('SN')
ax[0].set_xticks([0,1],['Tracks', 'Ctrl'])
ax[1].spines['right'].set_visible(False)
ax[1].spines['top'].set_visible(False)
ax[1].set_ylabel('$\\tau_{\\text{eff}}-1$ / s')
ax[1].set_xlabel('Global')
ax[1].set_xticks([0,1],['Tracks', 'Ctrl'])

plt.legend(frameon=False)
plt.savefig('plots/tau_eff.pdf')
plt.show()

'''plot the autocorrelations'''
fig, ax=plt.subplots(ncols=2)
fig.set_size_inches(8,3.5)#8,3

T_max=100
ax[0].plot(AC_single_Ctrl1[:T_max],label='Flat 1', color=colors_O[4])
ax[0].plot(AC_single_Ctrl2[:T_max],label='Flat 2', color=colors_O[3])
ax[0].plot(AC_single_Ctrl4[:T_max],label='Flat 4', color=colors_O[5])
ax[0].plot(AC_single_Ctrl3[:T_max],label='Flat 3', color=colors_O[2])
ax[0].plot(AC_single_TracksB[:T_max], label='tracks B', color=colors_B[4])
ax[0].plot(AC_single_TracksA[:T_max],label='tracks A', color=colors_B[3])
ax[0].plot(AC_single_TracksC[:T_max],label='tracks C', color=colors_B[2])
ax[0].plot(AC_single_Tracks0[:T_max],label='tracks 0', color=colors_B[5])

ax[0].set_yscale('log')
ax[0].spines['right'].set_visible(False)
ax[0].spines['top'].set_visible(False)
ax[0].set_ylabel('single-neuron AC')
ax[0].set_xlabel('$\\Delta t$ in s')
ax[0].set_xticks([0,100],[0,5])

ax[1].plot(AC_global_TracksB, label='tracks B', color=colors_B[4])
ax[1].plot(AC_global_TracksA,label='tracks A', color=colors_B[3])
ax[1].plot(AC_global_TracksC,label='tracks C', color=colors_B[2])
ax[1].plot(AC_global_Tracks0,label='tracks 0', color=colors_B[5])
ax[1].plot(AC_global_Ctrl1,label='Flat 1', color=colors_O[4])
ax[1].plot(AC_global_Ctrl2,label='Flat 2', color=colors_O[3])
ax[1].plot(AC_global_Ctrl3,label='Flat 3', color=colors_O[2])
ax[1].plot(AC_global_Ctrl4,label='Flat 4', color=colors_O[5])
ax[1].set_yscale('log')
ax[1].spines['right'].set_visible(False)
ax[1].spines['top'].set_visible(False)
ax[1].set_ylabel('global AC')
ax[1].set_xlabel('$\\Delta t$ in s')
ax[1].set_xticks([0,100],[0,5])
plt.legend()
plt.savefig('plots/ACs.pdf')
plt.show()