# -*- coding: utf-8 -*-
"""
Created on Wed Sep 24 20:50:58 2025

@author: Petar
"""

import numpy as np

def mse_loss(y,tx,w):
    N = len(y)
    e = y - tx@w
    loss = np.sum(e**2)/2/N
    return loss
    
def mse_grad(y,tx,w):
    e = y - tx@w
    N = len(y)
    g = -tx.T@e/N
    return g
    
def mean_squared_error_gd(y, tx, initial_w,max_iters, gamma):
    w = initial_w
    for n_iter in range(max_iters):
        g = mse_grad(y,tx, w)
        loss = mse_loss(y, tx,w)
        w = w - gamma*g
    return w,loss

def mean_squared_error_sgd(y, tx, initial_w,max_iters, gamma):
    w = initial_w
    for n_iter in range(max_iters):
        for yi, txi in range(len(y)):
            g= mse_grad(yi, txi, w)
            #loss  = compute_loss(y1,tx1,w)
            w = w - gamma*g
            #loss_b.append(loss) 
    loss = mse_loss(y,tx,w)
        
    return w,loss


    


