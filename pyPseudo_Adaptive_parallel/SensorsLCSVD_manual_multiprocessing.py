import os
import sys
import time
import matplotlib.pyplot as plt
import numpy as np
import torch
import pysensors as ps
from mplcursors import cursor
import field_read_write as frw 

def lcsvd_sensors(Tensor, n_sensors, sel, RRMSE_criti):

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

        model = ps.SSPOR(basis = ps.basis.SVD(n_basis_modes = 2), n_sensors=n_sensors) # Effect of n_basis_modes value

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

    return sensors, RelativeErrorRMS * 100 


def LCSVD(tensor, sensors, Time, sel):
    # def LCSVD(tensor, Ared, sel):
    # Ared = np.reshape(Ared, (np.prod(Ared.shape[:-1]), Ared.shape[-1]))
    # sensors = Ared.shape[0]
    # time = Ared.shape[1]

    print(f'High resolution dataset shape: {tensor.shape}')

    shape = tensor.shape
    Tensor = np.reshape(tensor, (np.prod(tensor.shape[:-1]), tensor.shape[-1]))
    Ared = Tensor[sensors, :]
    Ared = Ared[:, Time]

    print(f'Low resolution dataset shape: {Ared.shape}') # This is the downsampled data, which has been downsampled with "interval" and "time", but will eventually
    # Be passed to this program as another dataset which will be experimental data that requires reconstruction

    T0 = time.time()

    # SVD applied to the reduced matrix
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
    U = (Tensor[:, Time] @ Vred) @ np.linalg.inv(Sred)
    V = (Tensor[sensors, :].conj().T @ Ured) @ np.linalg.inv(Sred)
    S = Sred

    TensorAprox = np.reshape((U @ S) @ V.conj().T, (shape))

    T1 = time.time()

    print(f'Low Cost SVD reconstruction completed in {(T1 - T0):.5f} seconds')

    print(f'lcSVD Reconstructed data shape: {TensorAprox.shape}')

    Norm2V = np.linalg.norm(Tensor.flatten(), 2)
    diff = (tensor - TensorAprox).flatten()
    Norm2diff = np.linalg.norm(diff, ord=2)
    RelativeErrorRMS = Norm2diff/Norm2V
    print(f'Low Cost SVD reconstruction error: {(RelativeErrorRMS * 100):.5f} %')

    return TensorAprox




# Main 
#input_data = sys.stdin.read().split() 
input_data = ["0", "0.1", "0.2", "0.001"]
num_processes = 20 
overlap_points = 100 

n_modes = 20
n_sensors = np.linspace(100, 1000, 10)
RRMSE_criti = 30

# Select folders saved by the OF simulation 
present_dir = os.path.abspath(os.path.join(os.getcwd(), '.')) 
selected_folders = [] 
for item in os.listdir(present_dir):
    item_path = os.path.join(present_dir, item)
    if os.path.isdir(item_path): 
        try:
            num = float(item)
            if float(input_data[0])-1e-10 <= num <= float(input_data[1]) + 1e-10:
                selected_folders.append(item)
        except ValueError:
            continue
selected_folders = sorted(selected_folders, key=float)
selected_folders = selected_folders[1:]
print(f"selected folders: {selected_folders}")
 
# Read variavle names from the latest data time file of OpenFOAM
entries = os.listdir(f"./{selected_folders[-1]}") # load file name in time_folder/T, p...
variables = []
uniform = []
for entry in entries:
    if os.path.isfile(f"./{selected_folders[-1]}/{entry}")  and ( not entry.endswith('_0') and (entry != 'phi')):
        variables.append(entry)
    else:
        uniform.append(entry)
print(f"Variables considered: {variables}") 


# Read cell centres, to order the data in x, y, z direction 
with open("./0/C", "r") as f:
    content = f.readlines()
is_binary = frw.is_binary_format(content)
cell_centres = frw.parse_internal_field_content(content, is_binary) 
sorted_indices = np.lexsort((cell_centres[:, 2], cell_centres[:, 1], cell_centres[:, 0]))
sorted_indices_back = np.argsort(sorted_indices)

# Read all the variables in the "data_orig"
data_orig = np.array([]) 
dim_comp = [] 
for i in range(len(variables)): 
    print(f"Read data from: {variables[i]}") 
    data_snap = [] 
    initial_snap = 0 
    is_binary = False 
    is_scalar = True 
    for j in range(len(selected_folders)):
        initial_snap += 1 
        input_file = f"./{selected_folders[j]}/{variables[i]}"
        if os.path.exists(input_file):
            with open(input_file, "r") as f:
                content = f.readlines()
            is_binary = frw.is_binary_format(content)
            data = frw.parse_internal_field_content(content, is_binary)
        data_snap.append(data)
    # Assign the value of initial_snap to the new_data_solver and num_preds, or else
    new_data_solver = initial_snap
    num_preds = initial_snap
    # 
    is_scalar = frw.is_scalar_field(content) 
    data_snap = np.array(data_snap)
    if is_scalar: 
        data_snap = data_snap[..., None]
    # Transpose to dim of [components_number * grid_number * snapshots]
    data_snap = np.transpose(data_snap, [2,1,0])
    if data_orig.size == 0:
        data_orig = data_snap
    else:
        data_orig = np.concatenate((data_orig, data_snap))
    dim_comp.append(data_snap.shape[0]) 
    del data_snap 
#
data_orig = torch.tensor(data_orig)
data_orig = data_orig[:, sorted_indices, :] 


# Parallel 
prediction = []
overlap = overlap_points
if num_processes > data_orig.shape[0]:
    # First, decompose by dim 0
    dim0_chunks = [data_orig[i].unsqueeze(0) for i in range(data_orig.shape[0])] 
    # Decomposing number of each 0 dim 
    base_sub_chunks_num = num_processes // data_orig.shape[0]
    sub_chunks_nums = [base_sub_chunks_num] * data_orig.shape[0]
    remainder = num_processes % data_orig.shape[0]
    for i in range(remainder):
        sub_chunks_nums[-1 - i] += 1
    #
    accumulators = [ torch.zeros_like(z) for z in dim0_chunks ]
    counters = [ torch.zeros_like(z) for z in dim0_chunks ]
    #
    dim1_chunks = [] 
    flat_coords = []
    group_sizes = []
    for dim0_idx, dim0_chunk in enumerate(dim0_chunks):
        sub_n = sub_chunks_nums[dim0_idx]
        group_sizes.append(sub_n)
        L = dim0_chunk.size(1)
        base = L // sub_n
        # Length of every chunk, and start and end of each chunk 
        lengths = [base] * sub_n
        lengths[-1] += L - base*sub_n
        starts  = [sum(lengths[:j]) for j in range(sub_n)]
        ends    = [starts[j] + lengths[j] for j in range(sub_n)]
        for s, e in zip(starts, ends):
            # overlap
            s_ov = max(0, s - overlap_points)
            e_ov = min(L, e + overlap_points)
            dim1_chunks.append(dim0_chunk[:, s_ov:e_ov, :])
            flat_coords.append((dim0_idx, s_ov, e_ov))
    # Detect sensors 
    for m in range(len(dim1_chunks)): 
        fig = plt.figure(num = m, figsize = (8, 6) )
        RRMSE_tot = []
        for n in range(len(n_sensors)): 
            sensors_res, RRMSE = lcsvd_sensors(dim1_chunks[m], int(n_sensors[n]), n_modes, RRMSE_criti) 
            RRMSE_tot.append(RRMSE)
        plt.plot(n_sensors, RRMSE_tot)
        plt.xlabel("Number of sensor positions")
        plt.ylabel("RRMSE(%)")
        plt.savefig(f"./pyPseudo_Adaptive_parallel/sensors/Img_chunk{m}.png") 

else:
    # The core number is less than data_orig.shape[0] 
    num_runs = data_orig.shape[0] // num_processes if data_orig.shape[0] % num_processes == 0 else (
            data_orig.shape[0] // num_processes + 1)
    #
    for run in range(num_runs):
        start_idx = run * num_processes
        end_idx = min((run + 1) * num_processes, data_orig.shape[0])
        partial_data_orig = data_orig[start_idx:end_idx]

        dim0_chunks = [partial_data_orig[i].unsqueeze(0) for i in range(partial_data_orig.shape[0])]

        dim1_chunks = []
        for dim0_chunk in dim0_chunks:
            dim1_chunks.append(dim0_chunk) 
        # Detect sensors 
        for m in range(len(dim1_chunks)): 
            fig = plt.figure(num = m + run*len(dim1_chunks), figsize = (8, 6) )
            RRMSE_tot= []
            for n in range(len(n_sensors)): 
                sensors_res, RRMSE = lcsvd_sensors(dim1_chunks[m], int(n_sensors[n]), n_modes, RRMSE_criti) 
                RRMSE_tot.append(RRMSE)
            plt.plot(n_sensors, RRMSE_tot)
            plt.xlabel("Number of sensor positions")
            plt.ylabel("RRMSE(%)")
            plt.savefig(f"./pyPseudo_Adaptive_parallel/sensors/Img_chunk{m + run*len(dim1_chunks)}.png") 
