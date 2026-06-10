import matplotlib.pyplot as plt
import os
import sys 
import time 

import torch
import numpy as np 

import lightning as L

import Forecasting.training_inference_module as training_inference_module
from Forecasting.nn_lstm import ModelLSTM
from Forecasting.model_trainer import load_weights

L.seed_everything(32)

#-------------------------- Auxiliary functions --------------------------#

def findPretrainedPath(folder_path, train_size, num_modes, version_num, process_id):

    try:
    
        dirList = os.listdir(folder_path)

    except:

        return 'None'

    for i1 in dirList:
        
        path = f'snaps_{train_size}_modes_{num_modes}'

        if path == i1:

            newPath = os.path.join(
                folder_path, 
                i1, 
                f'lstm/lightning_logs/version_{version_num}/checkpoints/'
            )

            try:

                newPath = os.path.join(
                    newPath, 
                    os.listdir(newPath)[0]
                )

                return newPath

            except:

                return 'None'
        
        else:

            continue

    return 'None'


def LCSVD(tensor, sensors, Time, sel):
    shape = tensor.shape
    Tensor = tensor 
    Ared = Tensor[sensors, :]
    Ared = Ared[:, Time]

    T0 = time.time()

    # SVD applied to the reduced matrix
    Ured, Sred, Vred = torch.linalg.svd(Ared, full_matrices = False)

    Sred = torch.diag(Sred)
    Ured = Ured[:, :sel]
    Sred = Sred[:sel, :sel]
    Vred = Vred.conj().T
    Vred = Vred[:, :sel]

    Q, R = torch.linalg.qr(Ured)
    Ured = Ured @ torch.linalg.inv(R[:sel, :])
    Q1, R1 = torch.linalg.qr(Vred)
    Vred = Vred @ torch.linalg.inv(R1[:sel, :])

    ss = Ured.conj().T @ Ared @ Vred
    ss1 = torch.sign(torch.diag(torch.diag(ss)))

    Vred = Vred @ ss1

    # Calculate the original SVD modes using the reduced modes
    U = (Tensor[:, Time] @ Vred) @ torch.linalg.inv(Sred)
    V = (Tensor[sensors, :].conj().T @ Ured) @ torch.linalg.inv(Sred)
    S = Sred

    TensorAprox = torch.reshape((U @ S) @ V.conj().T, (shape))

    T1 = time.time()

    print(f'Low Cost SVD reconstruction completed in {(T1 - T0):.5f} seconds')

    Norm2V = torch.linalg.norm(Tensor.flatten(), 2)
    diff = (tensor - TensorAprox).flatten()
    Norm2diff = torch.linalg.norm(diff, ord=2)
    RelativeErrorRMS = Norm2diff/Norm2V
    print(f'Low Cost SVD reconstruction error: {(RelativeErrorRMS * 100):.5f} %')

    return U, torch.diag(S), V.conj().T 


def forecasting_and_uq(args): 

    """
    Predicción y estimación de incertidumbre para un chunk del tensor de datos.
 
    Args (desempaquetados desde tuple):
        data_ten              : torch.Tensor  — chunk de datos [1, n_cells, n_snap]
        train_schedule        : dict          — configuración CE/TE/snap
        last_train_schedule_ce: dict          — schedule CE de iteración anterior
        last_train_schedule_te: dict          — schedule TE de iteración anterior
        num_preds             : int           — snapshots a predecir
        ce_threshold          : float         — umbral Consistency Error
        te_threshold          : float         — umbral Truncation Error
        folder_path           : str           — ruta base checkpoints LSTM
        version_num           : int           — versión del experimento
        inp_seq               : int           — longitud ventana entrada LSTM
        out_seq               : int           — longitud salida LSTM
        stride                : int           — stride RollingWinDataset
        step                  : int           — paso RollingWinDataset
        batch_size            : int           — tamaño batch
        epochs                : int           — épocas máximas
        loss_threshold        : float         — umbral early stopping
        model_name            : str           — nombre arquitectura ('lstm')
        device                : torch.device  — CPU/CUDA
        optimizer_name        : str           — nombre optimizador
        optimizer_hparams     : dict          — lr, weight_decay
        hidden_size           : int           — unidades ocultas LSTM  ← desde yaml
        num_layers            : int           — capas LSTM             ← desde yaml
        svd_model             : str           — 'SVD' o 'lcSVD'
        process_id            : int           — ID del proceso paralelo
        sensors_dir           : str           — directorio sensores .npy ← desde yaml
    """

    (data_ten, train_schedule, last_train_schedule_ce, last_train_schedule_te,
     num_preds, ce_threshold, te_threshold, folder_path, version_num,
     inp_seq, out_seq, stride, step, batch_size, epochs, loss_threshold,
     model_name, device, optimizer_name, optimizer_hparams,
     hidden_size, num_layers, svd_model, process_id, sensors_dir) = args
    
    
    print("#####################################################")
    print(data_ten.shape[-1])
    print("#####################################################")
    
    # 
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


    #--------------------- Create tensor for predictions ---------------------#

    predictions = torch.empty([
        len(train_schedule['te']) + len(train_schedule['ce']),
        *data_ten.shape[:-1],
        num_preds
    ]).to(device) 

    #------------------------------ Perform SVD ------------------------------#

    print("\nPerforming SVD ...", end='\r')

    flattenShape    = torch.prod(torch.tensor(data_ten.shape[:-1]))

    U_list  = []
    S_list  = []
    VT_list = []

    mean_flow_list = torch.zeros([2, flattenShape, 1]).to(device) 

    # ***************** SVD for CE ***************** #
    max_modes = max(m for _, m in train_schedule['ce'] + train_schedule['te'])

    trainSize = train_schedule['ce'][0][0]

    dataset = torch.clone(data_ten[..., :trainSize])

    dataset = torch.reshape(dataset, [flattenShape, dataset.shape[-1]] )

    mean_flow = torch.mean(dataset, dim = -1, keepdim = True)

    dataset = dataset - mean_flow

    if svd_model == "SVD":
        U, S, V = torch.svd_lowrank(dataset, q=max_modes, niter=4)
        VT = V.mT
    elif svd_model == "lcSVD":
        
        # ORIGINAL: sensors = np.load(f'./pyPseudo_Adaptive_parallel/sensors/sensors_{process_id}.npy') 
        sensors_path = os.path.join(sensors_dir, f"sensors_{process_id}.npy")
        sensors = np.load(sensors_path)

        Time = list(np.arange(0, dataset.shape[-1], 1))  # # To select certain snapshots (Every n snapshot)
        sel = train_schedule['ce'][0][1] 
        U, S, VT = LCSVD(dataset, sensors, Time, sel) 
    else: 
        print("SVD model is invalid ...")

    mean_flow_list[0, :, :] = mean_flow
    U_list.append(U)
    S_list.append(torch.diag(S))
    VT_list.append(VT)

    # ***************** SVD for dataset ***************** #
    dataset = torch.clone(data_ten) # CE calculation, for larger snapshots

    dataset = torch.reshape(dataset, [flattenShape, dataset.shape[-1]] )

    mean_flow = torch.mean(dataset, dim = -1, keepdim = True)

    dataset = dataset - mean_flow

    if svd_model == "SVD":
        U, S, V = torch.svd_lowrank(dataset, q=max_modes, niter=4)
        VT = V.mT
    elif svd_model == "lcSVD": 
        sensors = np.load(f'./pyPseudo_Adaptive_parallel/sensors/sensors_{process_id}.npy') 
        Time = list(np.arange(0, dataset.shape[-1], 1))  # # To select certain snapshots (Every n snapshot)
        sel = train_schedule['ce'][0][1] 
        U, S, VT = LCSVD(dataset, sensors, Time, sel) 
    else: 
        print("SVD model is invalid ...")

    mean_flow_list[1, :, :] = mean_flow
    U_list.append(U)
    S_list.append(torch.diag(S))
    VT_list.append(VT)

    print("Performing SVD: DONE\n")

    del dataset

    # ***************** Consistency estimate ***************** #
    mat_train = []

    for i1 in range(len(train_schedule['ce'])):

        train_size, num_modes = train_schedule['ce'][i1]
        num_snap = train_schedule['snap'][0]

        pretrained_path = findPretrainedPath(
            folder_path, 
            num_snap, 
            num_modes, 
            version_num, 
            process_id
        ) 

        if (len(last_train_schedule_ce.keys()) > 0):

            train_size_last, num_modes_last = last_train_schedule_ce['ce'][i1]
            last_num_snap = last_train_schedule_ce['snap'][0]

            last_pretrained_path = findPretrainedPath(
                folder_path, 
                last_num_snap, 
                num_modes_last, 
                version_num,
                process_id
            ) 

        else:

            last_pretrained_path = None


        CHECKPOINT_PATH = folder_path + f"/snaps_{num_snap}_modes_{num_modes}_proc_{process_id}/"

        U   = torch.clone(U_list[i1][:, :num_modes])
        S   = torch.clone(S_list[i1][:num_modes, :num_modes])
        VT  = torch.clone(VT_list[i1][:num_modes, :])

        min_val     = VT.mean(dim = 1, keepdim = True) 
        range_val   = VT.std(dim = 1, keepdim = True) # Auto scaling
        #range_val   = torch.sqrt(VT.std(dim = 1, keepdim = True) ) # Pareto scaling
        #range_val   = torch.max(VT, dim = 1, keepdim = True) - torch.min(VT, dim = 1, keepdim = True) # Range scaling 

        train_set   = (torch.clone(VT) - min_val) / (range_val + torch.tensor(1e-7))

        #FIX: model_hparams del bloque TE ahora usa hidden_size y num_layers
        # desde los args (yaml), igual que el bloque CE.
        
        model_hparams = {
            'num_modes':    num_modes,
            'act_fn':       torch.nn.ReLU(),
            'hidden_size':  hidden_size, 
            'num_layers':   num_layers, 
            'p':            out_seq,
            'device':       device 
        } 
        
        fitted_model, saved_weights_path, \
            dl_tr_entire = training_inference_module.training_module(
                train_set, 
                inp_seq, 
                out_seq, 
                stride, 
                step, 
                batch_size, 
                epochs, 
                loss_threshold, 
                model_name, 
                device, 
                CHECKPOINT_PATH, 
                pretrained_path, 
                last_pretrained_path, 
                num_modes, 
                model_hparams, 
                optimizer_name, 
                optimizer_hparams
        )

        last_entry = train_set[:, -inp_seq -3:]

        ten_pred = training_inference_module.autoreg_pred(
            fitted_model, 
            last_entry, 
            num_preds, 
            out_seq,
            warmup_steps = 3
        )

        ten_pred = ten_pred.detach().to(device)
        ten_pred = ten_pred * range_val + min_val
        ten_pred = U @ S @ ten_pred
        ten_pred += mean_flow_list[i1, :]

        ten_pred = torch.reshape(
            ten_pred, 
            [*data_ten.shape[:-1], num_preds]
        )

        predictions[i1, ...] = torch.clone(ten_pred)

    # original 
    U   = torch.clone(U_list[1][:, :num_modes])
    S   = torch.clone(S_list[1][:num_modes, :num_modes])
    VT  = torch.clone(VT_list[1][:num_modes, :])
    
    ten_orig = U @ S @ VT
    ten_orig += mean_flow_list[1, :]
    ten_orig = torch.reshape(ten_orig, [*data_ten.shape[:-1], ten_orig.shape[-1]])
    ten_orig = ten_orig[..., train_schedule['ce'][0][0] - data_ten.shape[-1]:]

    ten_pred = predictions[0, ..., :data_ten.shape[-1] - train_schedule['ce'][0][0]].to(device)


    norm_1 = torch.linalg.norm(ten_orig.flatten() - ten_pred.flatten(), ord = 2)
    norm_2 = torch.linalg.norm(ten_orig.flatten(), ord = 2)

    ce = norm_1 / norm_2

    print("\n########## Consistency Error ###########")
    print(ce)
    print("########################################\n")

    if (ce > ce_threshold):

        return None, ce, data_ten.shape[-1]



    #---------------------------- Truncation error ----------------------------#

    for i1 in range(len(train_schedule['te'])):

        train_size, num_modes = train_schedule['te'][i1]
        num_snap = train_schedule['snap'][1]

        pretrained_path = findPretrainedPath(
            folder_path, 
            num_snap, 
            num_modes, 
            version_num,
            process_id
        ) 

        if (len(last_train_schedule_te.keys()) > 0):

            train_size_last, num_modes_last = last_train_schedule_te['te'][i1]
            last_num_snap = last_train_schedule_te['snap'][1]

            last_pretrained_path = findPretrainedPath(
                folder_path, 
                last_num_snap, 
                num_modes_last, 
                version_num, 
                process_id 
            ) 

        else:

            last_pretrained_path = None

        CHECKPOINT_PATH = folder_path + f"/snaps_{num_snap}_modes_{num_modes}_proc_{process_id}/"

        U   = torch.clone(U_list[-1][:, :num_modes])
        S   = torch.clone(S_list[-1][:num_modes, :num_modes])
        VT  = torch.clone(VT_list[-1][:num_modes, :]) 

        VT_mode_orig = torch.clone(VT) 

        min_val     = VT.mean(dim = 1, keepdim = True) 
        range_val   = VT.std(dim = 1, keepdim = True) # Auto scaling
        #range_val   = torch.sqrt(VT.std(dim = 1, keepdim = True) ) # Pareto scaling
        #range_val   = torch.max(VT, dim = 1, keepdim = True) - torch.min(VT, dim = 1, keepdim = True) # Range scaling 

        train_set   = (torch.clone(VT) - min_val) / (range_val + torch.tensor(1e-7))

        model_hparams = {
            'num_modes':    num_modes,
            'act_fn':       torch.nn.ReLU(),
            'hidden_size':  hidden_size, 
            'num_layers':   num_layers,
            'p':            out_seq,
            'device':       device 
        } 

        fitted_model, saved_weights_path, \
            dl_tr_entire = training_inference_module.training_module(
                train_set, 
                inp_seq, 
                out_seq, 
                stride, 
                step, 
                batch_size, 
                epochs, 
                loss_threshold, 
                model_name, 
                device, 
                CHECKPOINT_PATH, 
                pretrained_path, 
                last_pretrained_path, 
                num_modes, 
                model_hparams, 
                optimizer_name, 
                optimizer_hparams
        )

        last_entry = train_set[:, -inp_seq -3:]

        ten_pred = training_inference_module.autoreg_pred(
            fitted_model, 
            last_entry, 
            num_preds, 
            out_seq,
            warmup_steps = 3
        )

        ten_pred = ten_pred.detach().to(device)
        ten_pred = ten_pred * range_val + min_val
        VT_mode_pred = torch.clone(ten_pred) 
        ten_pred = U @ S @ ten_pred

        ten_pred += mean_flow_list[1, :]

        ten_pred = torch.reshape(
            ten_pred, 
            [*data_ten.shape[:-1], num_preds]
        )

        predictions[1 + i1, ...] = torch.clone(ten_pred)


    data_std = torch.std(predictions[1:, ...], dim = 0)

    diff_mean = torch.zeros(num_preds) 

    _ = diff_mean <= te_threshold

    count = 0
    i1 = _[count]

    while (i1 and count < len(_) - 1):

        count += 1
        i1 = _[count]
    print("\n########## Prediction number TE  ###########")
    print(count)
    print("########################################\n")
    pred_ten = predictions[-1, ..., :count + 1]

    return pred_ten, ce, data_ten.shape[-1], VT_mode_orig, VT_mode_pred 

    
