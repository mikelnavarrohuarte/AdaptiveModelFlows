import os
import time
import numpy as np
import torch
import pysensors as ps


def lcsvd_sensors(args):
    Tensor, n_sensors, sel, RRMSE_criti, process_id, sensors_dir = args 
    Tensor = Tensor.numpy() 

    def sensor_opt(Tensor0, n_sensors):

        shape = Tensor0.shape 

        norm = np.linalg.norm(Tensor0.reshape(shape[0], np.prod(shape[1:])), axis = 0) 

        norm = np.reshape(norm, (1, *shape[1:])) 

        Matrix = np.reshape(norm, (np.prod(shape[1:-1]), shape[-1])) # Matrix loses 1 dimensions since there is now only 1 vel component (the norm) 

        mesh_size = shape[1:-1]


        # Incorporar escalado de datos
        X_train = np.transpose(Matrix, (1, 0))

        n_samples, n_features = X_train.shape
        print('Number of samples:', n_samples)
        print('Number of possible sensors:', n_features)

        # Should we scale the data? The results seem to be OK...

        model = ps.SSPOR(basis = ps.basis.SVD(n_basis_modes = sel), n_sensors=n_sensors) # n_basis_modes = 2, Effect of n_basis_modes value

        model.fit(X_train)
        sensors = model.get_selected_sensors() # Sensor positions refering to the flattened out spatial mesh

        return sensors

    def SVD_sensorChecker(tensor, sensors, sel):

        shape = tensor.shape
        dims_prod = np.prod(shape[:-1])
        Tensor = np.reshape(tensor, (dims_prod, shape[-1])) # dims_prod is the compression of the spatial data, shape[-1] y the shape of the spatial data
        Ared = Tensor[sensors, :]

        Ured, Sred, Vred = np.linalg.svd(Ared, full_matrices = False)

        Sred = np.diag(Sred)
        Ured = Ured[:, :sel]
        Sred = Sred[:sel, :sel]
        Vred = Vred.conj().T
        Vred = Vred[:, :sel]

        Q, R = np.linalg.qr(Ured)
        Ured = Ured @ np.linalg.inv(R[:sel, :])
        Q1, R1 = np.linalg.qr(Vred)
        Vred = Vred @ np.linalg.inv(R1[:sel, :])

        ss = Ured.conj().T @ Ared @ Vred
        ss1 = np.sign(np.diag(np.diag(ss)))

        Vred = Vred @ ss1

        # Calculate the original SVD modes using the reduced modes
        U = (Tensor @ Vred) @ np.linalg.inv(Sred)
        V = (Tensor[sensors, :].conj().T @ Ured) @ np.linalg.inv(Sred)
        S = Sred

        TensorCheck = np.reshape((U @ S) @ V.conj().T, (shape))

        return TensorCheck

    RelativeErrorRMS = 1

    i = 1

    while RelativeErrorRMS * 100 > RRMSE_criti: # 1 for Cyl2D, BL and JET, 2.5 for Cyl3D

        print(f'Iteration number {i}')

        i += 1

        if i >= 10000: 
            print('Iterations for selecting sensors exceed 10000, break!')
            exit() 

        #sensors, x, y, z = sensor_opt(Tensor, n_sensors)
        sensors = sensor_opt(Tensor, n_sensors)

        t0 = time.time()

        TensorCheck = SVD_sensorChecker(Tensor, sensors, sel)

        t1 = time.time()

        print(f'Low Cost SVD execution time: {(t1 - t0):.5f} seconds')

        Norm2V = np.linalg.norm(Tensor.flatten(), 2)
        diff = (Tensor - TensorCheck).flatten()
        Norm2diff = np.linalg.norm(diff, ord=2)
        RelativeErrorRMS = Norm2diff/Norm2V

        print(f'Low Cost SVD reconstruction error for the sensors combination: {(RelativeErrorRMS * 100):.5f} %')

    print(f'Low Cost SVD reconstruction error for the optimal sensors combination: {(RelativeErrorRMS * 100):.5f} %')
    write_folder = sensors_dir
    if not os.path.exists(write_folder):
        try:
            os.mkdir(write_folder) 
        except PermissionError:
            print(f"No permission to create {write_folder}!")    
    np.save(f'{write_folder}/sensors_{process_id}.npy', sensors) 
